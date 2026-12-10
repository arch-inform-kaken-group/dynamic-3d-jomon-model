"""Full JEPA v2 pipeline: train (A -> B -> C1..C6) + eval + export replay bundles.

Uses the PREPROCESSED v2 data directly (dense mesh caches + aligned trajectories).
Run first:
    uv run python -m processing.ingest_gaze
    uv run python -m processing.geometry_align --force-cache --num-points 262144
    uv run python -m scripts.rebuild_mesh_cache --mesh-dir <cfg.mesh_feature_dir>

Then:
    uv run python -m scripts.export_replay_bundle --pipeline abc --c_stages 1 2 3
"""
import argparse
import inspect
import json
import os
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
warnings.filterwarnings("ignore", message=".*LeafSpec.*")
warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")
warnings.filterwarnings("ignore", message=".*torch_dtype.*")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from config import KinematicsConfig
from models.sequence_dataset import (
    GLOBAL_PTS, FOVEAL_PTS, UtteranceEmbedder, build_dataset_splits,
    collate_gaze_windows, strip_speech_conditioning,
)
from models.text_heads import banned_word_rate, content_word_rate
from models.trajectory_jepa import SurfaceGroundedTrajectoryJEPA
from models.trajectory_jepa_text import SurfaceGroundedTrajectoryJEPAWithText
from training.eval_horizons import (
    chunk_drift, compute_head_metrics, compute_horizon_metrics, compute_text_metrics,
    evaluate_generation, evaluate_trajectory, load_weights_into, make_dataset,
    phase_a_gates, phase_b_gates,
)
from training.train_jepa import build_arg_parser, run_training


def log(m: str) -> None:
    print(m, flush=True)


def up(arr: Any) -> np.ndarray:
    a = np.asarray(arr, np.float32)
    if a.size == 0:
        return a
    o = a.copy()
    o[..., 1], o[..., 2] = -a[..., 2].copy(), a[..., 1].copy()
    return o


def _write(p: Path, payload: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _move(b: Dict[str, Any], dev) -> Dict[str, Any]:
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


# --------------------------------------------------------------- model loading
def _build_and_load(cp: Path, dev, want_text: bool, use_ptv3: Optional[bool] = None
                    ) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Construct the right class from checkpoint hparams, then load weights in place.
    Does NOT call eval.build_model, so it is immune to signature drift."""
    ck = torch.load(str(cp), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or ck.get("format") != "jepa_v2":
        raise ValueError(f"{cp} is not a jepa_v2 checkpoint. Retrain with --phase a.")
    hp = dict(ck["hparams"])
    if use_ptv3 is not None:
        hp["use_ptv3"] = bool(use_ptv3)
    cls = SurfaceGroundedTrajectoryJEPAWithText if want_text else SurfaceGroundedTrajectoryJEPA
    allowed = {p for p in inspect.signature(cls.__init__).parameters if p != "self"}
    kw = {k: v for k, v in hp.items() if k in allowed}
    dropped = sorted(set(hp) - set(kw) - {"embedder_model", "target_hz", "spatial_sigma_mm"})
    if dropped:
        log(f"[build] {cls.__name__} ignores hparams {dropped}")
    model = cls(**kw).to(dev)
    load_weights_into(model, cp)
    if want_text and hasattr(model, "set_phase"):
        model.set_phase(str(ck.get("phase", "a")))
    return model.eval(), ck


# ------------------------------------------------------------------- mesh / GT
def _mesh_arrays(npz_path: str) -> Dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        return {"pts": d["points_mm"].astype(np.float32),
                "center": d["bbox_center"].astype(np.float32),
                "radius": float(d["vessel_radius_mm"]),
                "source": str(d["source_mesh_path"]) if "source_mesh_path" in d else ""}


def _viewer_mesh(src: str, max_faces: int = 8000) -> Dict[str, Any]:
    if not src or not Path(src).is_file():
        return {"verts": [], "faces": [], "vertex_colors": []}
    from processing.geometry_align import load_triangle_mesh_o3d
    mesh = load_triangle_mesh_o3d(Path(src))
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_faces,
                                                boundary_weight=10.0)
        mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices, np.float32)
    vc = []
    if mesh.has_vertex_colors() and len(v):
        rgb = np.clip(np.asarray(mesh.vertex_colors) * 255, 0, 255).astype(np.uint8)
        vc = [f"rgb({r},{g},{b})" for r, g, b in rgb]
    return {"verts": np.round(up(v), 2).tolist(),
            "faces": np.asarray(mesh.triangles, np.int32).tolist(), "vertex_colors": vc}


def _gt_span(sess: Dict[str, Any], start: int, n: int) -> Dict[str, Any]:
    idx = np.clip(start + np.arange(n), 0, sess["n"] - 1)
    r, c = float(sess["vessel_radius_mm"]), sess["bbox_center"]
    return {"pos_mm": sess["pos_mm"][idx],
            "head_mm": sess["kin_full"][idx, 18:21] * r + c,
            "fix": sess["is_fixation"][idx, 0],
            "ts": sess["timestamp"][idx],
            "truncated": bool(start + n > sess["n"])}


def _snapshots(surf, ctx, pred, gt, head, eye, ts, pf, onset, hz) -> List[Dict[str, Any]]:
    n = len(pred)
    pc = surf[np.linspace(0, len(surf) - 1, min(512, len(surf)), dtype=int)]
    snaps = []
    for b, rel in enumerate(np.arange(0.0, n / hz + 1e-6, 5.0)):
        i = int(np.clip(round(rel * hz), 0, n - 1))
        snaps.append({"bucket_index": b, "elapsed_sec": round(float(rel), 2),
                      "timestamp_sec": round(float(ts[i]), 3), "step": i + 1,
                      "point_cloud_mm": np.round(pc, 2).tolist(),
                      "context_input_mm": np.round(ctx, 2).tolist(),
                      "gazes_mm": {"active_pred_gaze_mm": np.round(pred[i], 2).tolist(),
                                   "active_gt_gaze_mm": np.round(gt[i], 2).tolist(),
                                   "pred_head_mm": np.round(head[i], 2).tolist(),
                                   "pred_eye_origin_mm": np.round(eye[i], 2).tolist(),
                                   "pred_fix_prob": round(float(pf[i]), 4),
                                   "pred_onset_prob": round(float(onset[i]), 4)},
                      "trajectory_lines_mm": {"pred_line_mm": np.round(pred[:i + 1], 2).tolist(),
                                              "gt_line_mm": np.round(gt[:i + 1], 2).tolist(),
                                              "pred_head_line_mm": np.round(head[:i + 1], 2).tolist()},
                      "instant_pos_err_mm": round(float(np.linalg.norm(pred[i] - gt[i])), 3)})
    return snaps


def _payload(model, ck, meta, batch, ds, di, mesh_info, viewer_mesh, hz, rollout_sec,
             mode, n_flow_steps, text_source, text_trigger, seed, generate_text) -> Dict[str, Any]:
    dev = next(model.parameters()).device
    b = _move(strip_speech_conditioning(batch), dev)
    si, s = ds.window_index[di][0], ds.window_index[di][1]
    sess = ds.sessions[si]
    start = s + ds.ctx_len
    n = max(1, int(round(rollout_sec * hz)))
    has_text = hasattr(model, "text_head")
    with torch.no_grad():
        if has_text:
            out = model.rollout_autoregressive(
                b, steps=n, dt=1.0 / hz, generate_text=bool(generate_text),
                n_flow_steps=n_flow_steps, seed=seed,
                feedback=(mode == "autoregressive_rollout"),
                text_source=text_source, text_trigger=text_trigger, save_both_texts=False)
        else:
            out = model.rollout_autoregressive(
                b, steps=n, dt=1.0 / hz, n_flow_steps=n_flow_steps, seed=seed,
                feedback=(mode == "autoregressive_rollout"))
            out.setdefault("text_source", "none")
            out.setdefault("text_trigger", "none")
            out.setdefault("generated_texts_with_ts", [])
    R, C = mesh_info["radius"], mesh_info["center"]
    hit = out["gaze_hit_norm"][0].detach().cpu().numpy()
    head = out["head_pos_norm"][0].detach().cpu().numpy()
    hf = out["head_fwd"][0].detach().cpu().numpy()
    pf = torch.sigmoid(out["fix_logits"])[0].detach().cpu().numpy()
    onset = out["onset_probs"][0].detach().cpu().numpy()
    pred_mm, head_mm = hit * R + C, head * R + C
    ck0 = b["ctx_kin"][0].detach().cpu().numpy()
    offset = ck0[-1, 12:15] - ck0[-1, 18:21]
    eye_mm = (head + offset) * R + C
    g = _gt_span(sess, start, n)
    gt_mm, gt_head = g["pos_mm"], g["head_mm"]
    pred_up, gt_up, head_up, eye_up = up(pred_mm), up(gt_mm), up(head_mm), up(eye_mm)
    ctx_up = up(ck0[:, :3] * R + C)
    surf_up = up(mesh_info["pts"][::max(1, len(mesh_info["pts"]) // 2400)])

    metrics = compute_horizon_metrics(torch.from_numpy(pred_mm).unsqueeze(0),
                                      torch.from_numpy(gt_mm).unsqueeze(0),
                                      torch.from_numpy(pf).unsqueeze(0),
                                      torch.from_numpy(g["fix"]).unsqueeze(0), hz)
    metrics.update(compute_head_metrics(head_mm, gt_head, out["head_vel_norm"][0], R, hf))
    err_mm = torch.from_numpy(np.linalg.norm(pred_mm - gt_mm, axis=-1)).unsqueeze(0)
    metrics.update(chunk_drift(out["miss_prob"], err_mm, 15))
    metrics["miss_rate"] = round(float(out["miss_prob"].mean()), 4)
    metrics["gaze_path_mm"] = round(float(np.linalg.norm(np.diff(pred_mm, axis=0), axis=-1).sum()), 3)
    t0 = float(sess["timestamp"][start])
    texts = out.get("generated_texts_with_ts", [])
    tlist = [r["text"] for r in texts]
    metrics.update(compute_text_metrics(tlist))
    metrics["onset_trigger_count"] = int(out.get("onset_trigger_count", 0.0))
    metrics["gt_utterance_count"] = sum(1 for u in sess["utterances"]
                                        if t0 <= u["start"] <= t0 + rollout_sec)
    snaps = _snapshots(surf_up, ctx_up, pred_up, gt_up, head_up, eye_up, g["ts"], pf, onset, hz)
    steps = [{"step": i + 1, "t_offset_sec": round((i + 1) / hz, 4),
              "timestamp_sec": round(float(g["ts"][i]), 3),
              "pred_x_mm": round(float(pred_up[i, 0]), 3),
              "pred_y_mm": round(float(pred_up[i, 1]), 3),
              "pred_z_mm": round(float(pred_up[i, 2]), 3),
              "gt_x_mm": round(float(gt_up[i, 0]), 3),
              "gt_y_mm": round(float(gt_up[i, 1]), 3),
              "gt_z_mm": round(float(gt_up[i, 2]), 3),
              "head_x_mm": round(float(head_up[i, 0]), 3),
              "head_y_mm": round(float(head_up[i, 1]), 3),
              "head_z_mm": round(float(head_up[i, 2]), 3),
              "step_err_mm": round(float(np.linalg.norm(pred_up[i] - gt_up[i])), 3),
              "pred_fix_prob": round(float(pf[i]), 4),
              "pred_onset_prob": round(float(onset[i]), 4),
              "gt_fix": round(float(g["fix"][i]), 2)} for i in range(n)]
    return {
        **meta, "rollout_mode": mode, "rollout_backend": out["rollout_backend"],
        "text_source": out["text_source"], "text_trigger": out["text_trigger"],
        "conditioning": "unconditioned_rollout", "gt_truncated": g["truncated"],
        "rollout_sec": rollout_sec, "target_hz": hz,
        "session_key": b["session_key"][0], "vessel_id": sess["vessel_base_id"],
        "metrics": metrics,
        "model_details": {"model_class": type(model).__name__,
                          "model_kind": ck["model_kind"], "hparams": ck["hparams"]},
        "full_io_replay": {
            "inputs": {"ctx_pos_mm": np.round(ctx_up, 3).tolist(),
                       "ctx_feature_dim": int(b["ctx_x"].shape[-1]),
                       "surface_cloud_mm": np.round(surf_up, 2).tolist(),
                       "vessel_radius_mm": round(R, 3)},
            "outputs": {"pred_pos_mm": np.round(pred_up, 3).tolist(),
                        "gt_pos_mm": np.round(gt_up, 3).tolist(),
                        "pred_head_mm": np.round(head_up, 3).tolist(),
                        "pred_head_fwd": np.round(up(hf), 4).tolist(),
                        "pred_eye_orig_mm": np.round(eye_up, 3).tolist(),
                        "pred_fix_prob": np.round(pf, 4).tolist(),
                        "pred_onset_prob": np.round(onset, 4).tolist()}},
        "snapshots_5s": snaps,
        "text_head": {"predicted_text": tlist[0] if tlist else "",
                      "generated_texts": tlist, "generated_texts_with_ts": texts,
                      "onset_trace": out.get("onset_trace", []),
                      "text_branch_trained": str(ck.get("phase", "a")) in ("b", "c"),
                      "text_content_word_rate": round(content_word_rate(tlist), 4),
                      "text_banned_word_rate": round(banned_word_rate(tlist), 4)},
        "gt_utterances": [{"start": round(u["start"], 3), "end": round(u["end"], 3),
                           "text": u["text"]} for u in sess["utterances"]
                          if t0 - 8.0 <= u["start"] <= t0 + rollout_sec],
        "steps": steps,
        "replay_3d": {"upright_z_up": True, "source": "raycast_flow_matching_v2",
                      "object_surface_mm": np.round(surf_up, 2).tolist(),
                      "full_mesh": viewer_mesh,
                      "ctx_pos_mm": np.round(ctx_up, 2).tolist(),
                      "pred_pos_mm": np.round(pred_up, 3).tolist(),
                      "gt_pos_mm": np.round(gt_up, 3).tolist(),
                      "head_pos_mm": np.round(head_up, 3).tolist(),
                      "head_fwd": np.round(up(hf), 4).tolist(),
                      "gt_head_mm": np.round(up(gt_head), 3).tolist(),
                      "eye_orig_mm": np.round(eye_up, 3).tolist(),
                      "pred_fix_prob": np.round(pf, 4).tolist(),
                      "pred_onset_prob": np.round(onset, 4).tolist(),
                      "gt_fix": np.round(g["fix"], 2).tolist(),
                      "snapshots_5s": snaps},
    }


# ------------------------------------------------------------------- training
def _stage_dir(bundle: Path, phase: str, stage: int, drop_tag: str) -> Path:
    name = f"phase_{phase}{stage if phase == 'c' else ''}__{drop_tag}"
    return bundle / "runs" / name


def _run_stage(bundle: Path, phase: str, stage: int, drop: float, drop_tag: str,
               init_from: Optional[Path], opt) -> Dict[str, Any]:
    run_dir = _stage_dir(bundle, phase, stage, drop_tag)
    best = run_dir / "checkpoints" / "best.pt"
    if opt.resume_pipeline and best.is_file():
        log(f"[skip] {run_dir.name} already has best.pt")
        ck = torch.load(str(best), map_location="cpu", weights_only=False)
        return {"run_dir": str(run_dir), "best_ckpt": str(best), "gate_pass": None,
                "gates": ck.get("metrics", {}).get("gates", {}), "skipped": True,
                "phase": phase, "stage": stage, "dropout_mode": drop_tag}
    a = build_arg_parser().parse_args([])
    a.phase, a.stage, a.version = phase, stage, opt.version
    a.split_by, a.val_spoken_ratio = opt.split_by, opt.val_spoken_ratio
    a.speech_dropout = drop
    a.out = run_dir
    a.init_from = init_from
    a.embedder_model, a.spatial_sigma_mm = opt.embedder_model, opt.spatial_sigma_mm
    a.use_ptv3, a.slm = bool(opt.use_ptv3), (phase != "a")
    a.slm_model = opt.slm_model
    a.batch, a.micro_batch = opt.batch, opt.micro_batch
    a.stride_sec = opt.train_stride_sec
    a.val_stride_sec = opt.eval_stride_sec
    a.val_max_windows, a.val_batch = opt.val_max_windows, opt.batch_size
    a.gen_items = opt.gen_items if phase != "a" else 0
    a.gen_rollout_sec = min(opt.rollout_sec, 20.0)
    a.max_steps, a.num_workers, a.bf16 = opt.max_steps, opt.num_workers, bool(opt.bf16)
    a.horizons = str(getattr(opt, "horizons", "2,3,5,8"))
    a.yaw_prob = float(getattr(opt, "yaw_prob", 0.5))
    a.no_window_jitter = bool(getattr(opt, "no_window_jitter", False))
    a.feedback_noise = float(getattr(opt, "feedback_noise", 0.02))
    a.stop_on_gate = True
    a.k_sample_eval = opt.n_flow_steps
    a.epochs = {"a": opt.epochs_a, "b": opt.epochs_b, "c": opt.epochs_c}[phase]
    a.context_range = opt.context_range
    a.val_context_sec = opt.val_context_sec
    if phase == "a":
        a.lr = opt.lr_a
    log(f"[train] {run_dir.name} init_from={init_from}")
    t0 = time.perf_counter()
    res = run_training(a)
    res.update({"phase": phase, "stage": stage, "dropout_mode": drop_tag,
                "train_sec": round(time.perf_counter() - t0, 1), "skipped": False})
    log(f"[train] {run_dir.name} gate={res.get('gate_pass')} "
        f"monitor={res.get('best_monitor')} ({res['train_sec']}s)")
    return res


def _train_pipeline(bundle: Path, opt) -> Tuple[List[Path], List[Dict[str, Any]]]:
    plan = {"a": ["a"], "ab": ["a", "b"], "abc": ["a", "b", "c"]}[opt.pipeline]
    drops = [("with_dropout", 0.5), ("no_dropout", 0.0)]
    drops = [d for d in drops if d[0] in opt.dropout_modes]
    log(f"[pipeline] phases={plan} c_stages={list(opt.c_stages)} "
        f"dropout={[d[0] for d in drops]} gate_policy={opt.gate_policy}")
    ckpts: List[Path] = []
    records: List[Dict[str, Any]] = []
    for drop_tag, drop in drops:
        init: Optional[Path] = None
        halted = False
        for phase in plan:
            stages = list(opt.c_stages) if phase == "c" else [1]
            for stage in stages:
                if halted:
                    records.append({"phase": phase, "stage": stage, "dropout_mode": drop_tag,
                                    "status": "skipped_upstream_gate"})
                    continue
                res = _run_stage(bundle, phase, stage, drop, drop_tag, init, opt)
                cp = res.get("best_ckpt")
                if not cp or not Path(cp).is_file():
                    res["status"] = "no_checkpoint"
                    records.append(res)
                    halted = True
                    continue
                ckpts.append(Path(cp))
                init = Path(cp)
                gp = res.get("gate_pass")
                res["status"] = "ok" if gp is not False else "gate_failed"
                records.append(res)
                if gp is False and not res.get("skipped"):
                    if opt.gate_policy == "fail":
                        _write(bundle / "pipeline.json", records)
                        raise RuntimeError(f"Gate failed at phase {phase} stage {stage} "
                                           f"({drop_tag}); see {bundle}/pipeline.json")
                    if opt.gate_policy == "halt":
                        log(f"[gate] HALT downstream stages for {drop_tag} at {phase}{stage}")
                        halted = True
    _write(bundle / "pipeline.json", records)
    return ckpts, records


# --------------------------------------------------------------------- export
def run_export(bundle_dir: Path, version: Optional[str] = None,
               checkpoints: Optional[List[Path]] = None, train_if_missing: bool = True,
               pipeline: str = "abc", c_stages: Sequence[int] = (1, 2, 3, 4, 5, 6),
               dropout_modes: Sequence[str] = ("with_dropout", "no_dropout"),
               epochs_a: int = 16, epochs_b: int = 10, epochs_c: int = 0,
               lr_a: float = 3e-4, train_stride_sec: float = 1.0,
               batch: int = 8, micro_batch: int = 8, max_steps: int = 0, bf16: bool = False,
               gate_policy: str = "halt", resume_pipeline: bool = False,
               export_phases: str = "final", rollout_sec: float = 30.0,
               num_eval_items: int = 8, batch_size: int = 4, split_by: str = "utterance",
               val_spoken_ratio: float = 0.15, eval_stride_sec: float = 2.0,
               spatial_sigma_mm: float = 8.0, n_flow_steps: int = 16,
               text_source: str = "resampler", text_trigger: str = "onset",
               embedder_model: str = "intfloat/multilingual-e5-large",
               slm_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
               use_ptv3: bool = False, slm: bool = True, no_text: bool = False,
                       num_workers: int = 0, max_instances: int = 0, val_max_windows: int = 256,
                       gen_items: int = 8, report_object_split: bool = False,
                       dedupe_mesh: bool = False, fresh: bool = False,
                       horizons: str = "2,3,5,8", yaw_prob: float = 0.5,
                       no_window_jitter: bool = False,
                       feedback_noise: float = 0.02, context_range: str = "1.0,3.0", val_context_sec: float = 2.0,) -> Dict[str, Any]:
    t_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    np.random.seed(42)
    if fresh and bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    cfg = KinematicsConfig() if version is None else KinematicsConfig(dataset_version=version)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = build_dataset_splits(cfg, split_by, val_spoken_ratio, None, None, 0.25, 42, True)
    test_records = splits["test"] or splits["val_spoken"]
    if not test_records:
        raise RuntimeError("No held-out records to export")
    if max_instances > 0:
        test_records = test_records[:max_instances]
    emb = UtteranceEmbedder(embedder_model, cfg.processed_root / "utterance_emb_cache")
    hz = float(cfg.target_hz)
    eval_ds = make_dataset(test_records, emb, cfg, "trajectory", 5.0, eval_stride_sec,
                           False, 0.0, 42, spatial_sigma_mm, context_sec=val_context_sec)
    log(f"[data] version={cfg.dataset_version} test_records={len(test_records)} "
        f"windows={len(eval_ds)} cloud={GLOBAL_PTS}+{FOVEAL_PTS}")

    opt = argparse.Namespace(**{k: v for k, v in locals().items()
                                if k in {"version", "split_by", "val_spoken_ratio", "embedder_model",
                                         "spatial_sigma_mm", "use_ptv3", "slm_model", "batch",
                                         "micro_batch", "train_stride_sec", "eval_stride_sec",
                                         "val_max_windows", "batch_size", "gen_items", "rollout_sec",
                                      "max_steps", "num_workers", "bf16", "n_flow_steps",
                                      "epochs_a", "epochs_b", "epochs_c", "lr_a", "pipeline",
                                      "c_stages", "dropout_modes", "gate_policy",
                                      "resume_pipeline", "horizons", "yaw_prob",
                                      "no_window_jitter", "feedback_noise", "context_range", "val_context_sec"}})
    ckpts: List[Path] = [Path(p) for p in (checkpoints or [])]
    pipeline_records: List[Dict[str, Any]] = []
    if not ckpts:
        if not train_if_missing:
            raise ValueError("No --checkpoints given and --no_train set")
        ckpts, pipeline_records = _train_pipeline(bundle_dir, opt)
    if not ckpts:
        raise RuntimeError("Pipeline produced no checkpoints")

    if export_phases == "final":
        last: Dict[str, Path] = {}
        for p in ckpts:
            last[p.parent.parent.name.split("__")[-1]] = p
        export_ckpts = list(last.values())
    elif export_phases == "all":
        export_ckpts = ckpts
    else:
        export_ckpts = [p for p in ckpts
                        if f"phase_{export_phases}" in p.parent.parent.name]
    if not export_ckpts:
        export_ckpts = ckpts[-1:]
    log(f"[export] {len(export_ckpts)} checkpoints x {num_eval_items} items x 2 rollout modes")

    mesh_cache: Dict[str, Dict[str, Any]] = {}
    viewer_cache: Dict[str, Any] = {}
    summary: List[Dict[str, Any]] = []
    for cp in export_ckpts:
        model, ck = _build_and_load(cp, dev, want_text=bool(slm), use_ptv3=use_ptv3)
        hp = ck["hparams"]
        tag = f"{cp.parent.parent.name}__{cp.stem}"
        phase, stage = str(ck.get("phase", "a")), int(ck.get("stage", 1))
        held = evaluate_trajectory(model, eval_ds, dev, batch_size, val_max_windows,
                                   "none", hz, 15, num_workers)
        gates = phase_a_gates(held["metrics"])
        ev: Dict[str, Any] = {"checkpoint": str(cp), "phase": phase, "stage": stage,
                              "metrics": held["metrics"], "gates": gates,
                              "gate_pass": all(gates.values()),
                              "chunk_drift": held["chunk_drift"],
                              "per_object": held["per_object"].to_dict(orient="records")}
        if slm and not no_text and gen_items > 0 and phase in ("b", "c"):
            gen = evaluate_generation(model, eval_ds, dev, gen_items,
                                      min(rollout_sec, 20.0), hz, n_flow_steps,
                                      text_source=text_source, text_trigger=text_trigger)
            ev["generation"] = gen
            ev["text_gates"] = phase_b_gates(held["metrics"], gen["metrics"])
        if report_object_split:
            osplit = build_dataset_splits(cfg, "object", val_spoken_ratio, None, None, 0.25, 42, False)
            oreс = osplit["val_spoken"]
            if oreс:
                ods = make_dataset(oreс, emb, cfg, "trajectory", 5.0, eval_stride_sec,
                                   False, 0.0, 42, spatial_sigma_mm)
                ores = evaluate_trajectory(model, ods, dev, batch_size, val_max_windows,
                                           "none", hz, 15, 0)
                ev["object_split_heldout"] = {"metrics": ores["metrics"],
                                              "gates": phase_a_gates(ores["metrics"])}
        _write(bundle_dir / "eval" / f"{tag}.json", ev)
        held["per_object"].to_csv(bundle_dir / "eval" / f"{tag}_per_object.csv", index=False)
        log(f"[eval] {tag} miss={held['metrics']['miss_rate']:.3f} "
            f"fde0.5={held['metrics']['fde_0.50s_mm']:.2f} gate={ev['gate_pass']}")

        seen, idxs = set(), []
        for i, entry in enumerate(eval_ds.window_index):
            v = eval_ds.sessions[entry[0]]["vessel_base_id"]
            if v not in seen:
                seen.add(v)
                idxs.append(i)
            if len(idxs) >= num_eval_items:
                break
        if not idxs:
            raise RuntimeError("No eval windows for export")
        log(f"[{tag}] exporting {len(idxs)} distinct objects")
        for k, di in enumerate(idxs):
            sess = eval_ds.sessions[eval_ds.window_index[di][0]]
            base = sess["vessel_base_id"]
            if base not in mesh_cache:
                rec = next(r for r in test_records if r["vessel_base_id"] == base)
                mesh_cache[base] = _mesh_arrays(rec["mesh_npz_path"])
                viewer_cache[base] = _viewer_mesh(mesh_cache[base]["source"])
                if dedupe_mesh:
                    _write(bundle_dir / "meshes" / f"{base}.json", viewer_cache[base])
            vm = ({"ref": f"meshes/{base}.json"} if dedupe_mesh else viewer_cache[base])
            batch = collate_gaze_windows([eval_ds[di]])
            modes = (["horizon_rollout", "autoregressive_rollout"] if rollout_sec <= 5.0
                    else ["autoregressive_rollout"])
            for mode in modes:
                meta = {"model": "jepa_v2", "checkpoint": str(cp), "phase": phase, "stage": stage,
                        "model_kind": ck["model_kind"], "best_epoch": ck.get("epoch"),
                        "monitor": ck.get("monitor"),
                        "dropout_mode": "with_dropout" if "with_dropout" in tag else "no_dropout",
                        "split_by": split_by, "ptv3": bool(hp.get("use_ptv3")),
                        "slm_model": hp.get("slm_model_name")}
                pay = _payload(model, ck, meta, batch, eval_ds, di, mesh_cache[base], vm,
                               hz, rollout_sec, mode, n_flow_steps, text_source, text_trigger,
                               seed=0, generate_text=(slm and not no_text))
                combo = f"{tag}__{mode}"
                item_id = f"{combo}__item_{k:02d}"
                _write(bundle_dir / "replays" / f"{item_id}.json",
                       {"combo_id": item_id, "item_index": k, **pay})
                if k == 0:
                    _write(bundle_dir / "replays" / f"{combo}.json", {"combo_id": combo, **pay})
                summary.append({"combo_id": item_id, "item_index": k,
                                "session_key": pay["session_key"], "vessel_id": pay["vessel_id"],
                                "phase": phase, "stage": stage, "model_kind": ck["model_kind"],
                                "dropout_mode": meta["dropout_mode"], "rollout_mode": mode,
                                "text_trigger": text_trigger, "best_epoch": ck.get("epoch"),
                                "text_branch_trained": pay["text_head"]["text_branch_trained"],
                                "predicted_text": pay["text_head"]["predicted_text"],
                                **pay["metrics"]})
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    _write(bundle_dir / "summary_table.json", summary)
    meta = {"created_at": datetime.now().isoformat(timespec="seconds"),
            "version": cfg.dataset_version, "format": "jepa_v2",
            "conditioning": "unconditioned_rollout", "pipeline": pipeline,
            "c_stages": list(c_stages), "gate_policy": gate_policy,
            "export_phases": export_phases, "split_by": split_by,
            "rollout_sec": rollout_sec, "num_eval_items": num_eval_items,
            "num_combinations": len(summary), "num_checkpoints_trained": len(ckpts),
            "embedder_model": embedder_model, "global_pts": GLOBAL_PTS, "foveal_pts": FOVEAL_PTS,
            "text_source": text_source, "text_trigger": text_trigger,
            "dedupe_mesh": bool(dedupe_mesh),
            "pipeline_stages": [{"phase": r.get("phase"), "stage": r.get("stage"),
                                 "dropout_mode": r.get("dropout_mode"),
                                 "status": r.get("status"), "gate_pass": r.get("gate_pass")}
                                for r in pipeline_records],
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "bundle_dir": str(bundle_dir)}
    _write(bundle_dir / "manifest.json", meta)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="JEPA v2: train A->B->C, evaluate, export replays.")
    ap.add_argument("--version", default="v1", choices=["raw", "v1", "v2"])
    ap.add_argument("--checkpoints", nargs="*", type=Path, default=None)
    ap.add_argument("--no_train", action="store_true")
    # pipeline
    ap.add_argument("--pipeline", default="abc", choices=["a", "ab", "abc"])
    ap.add_argument("--c_stages", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--dropout_modes", nargs="*", default=["with_dropout", "no_dropout"],
                    choices=["with_dropout", "no_dropout"])
    ap.add_argument("--epochs_a", type=int, default=16)
    ap.add_argument("--epochs_b", type=int, default=10)
    ap.add_argument("--epochs_c", type=int, default=0, help="0 = per-stage default")
    ap.add_argument("--lr_a", type=float, default=3e-4)
    ap.add_argument("--train_stride_sec", type=float, default=1.0)
    ap.add_argument("--horizons", default="2,3,5,8")
    ap.add_argument("--yaw_prob", type=float, default=0.5)
    ap.add_argument("--no_window_jitter", action="store_true")
    ap.add_argument("--feedback_noise", type=float, default=0.02)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=0, help="cap optimizer steps per stage")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--gate_policy", default="halt", choices=["halt", "continue", "fail"])
    ap.add_argument("--resume_pipeline", action="store_true")
    # eval / export
    ap.add_argument("--export_phases", default="final", choices=["final", "all", "a", "b", "c"])
    ap.add_argument("--rollout_sec", type=float, default=30.0)
    ap.add_argument("--num_eval_items", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--split_by", default="object", choices=["utterance", "object"])
    ap.add_argument("--val_spoken_ratio", type=float, default=0.15)
    ap.add_argument("--eval_stride_sec", type=float, default=2.0)
    ap.add_argument("--val_max_windows", type=int, default=256)
    ap.add_argument("--gen_items", type=int, default=8)
    ap.add_argument("--report_object_split", action="store_true")
    ap.add_argument("--spatial_sigma_mm", type=float, default=8.0)
    ap.add_argument("--n_flow_steps", type=int, default=16)
    ap.add_argument("--text_source", default="resampler", choices=["resampler", "flow"])
    ap.add_argument("--text_trigger", default="onset", choices=["onset", "interval"])
    ap.add_argument("--embedder_model", default="intfloat/multilingual-e5-large")
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--use_ptv3", action="store_true")
    ap.add_argument("--no_slm", action="store_true")
    ap.add_argument("--no_text", action="store_true")
    ap.add_argument("--dedupe_mesh", action="store_true")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--max_instances", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="delete the bundle dir first")
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument("--context_range", default="1.0,3.0")
    ap.add_argument("--val_context_sec", type=float, default=2.0)
    a = ap.parse_args()
    if a.pipeline != "a" and a.no_slm:
        raise ValueError("--pipeline ab/abc needs the text head; drop --no_slm")
    out = a.out_dir or (ROOT / "replay_bundles" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    kw = {k: v for k, v in vars(a).items() if k not in ("out_dir", "no_train", "no_slm")}
    log(json.dumps(run_export(out, train_if_missing=not a.no_train, slm=not a.no_slm, **kw),
                   ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()