import argparse
import json
import os
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
warnings.filterwarnings("ignore", message=".*LeafSpec.*")
warnings.filterwarnings("ignore", message=".*Passing `repetition_penalty` with `inputs_embeds`.*")
warnings.filterwarnings("ignore", message=".*Passing `no_repeat_ngram_size` with `inputs_embeds`.*")

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import KinematicsConfig
from models.sequence_dataset import (
    JomonGazeSequenceDataset, UtteranceEmbedder, build_dataset_splits,
    collate_gaze_windows, strip_speech_conditioning,
)
from processing.geometry_align import (
    build_and_save_mesh_cache, load_triangle_mesh_o3d, project_trajectory_onto_mesh,
)
from processing.ingest_gaze import compute_kinematics, load_and_clean_gaze_tsv
from training.eval_horizons import compute_horizon_metrics, evaluate_model_on_records
from training.train_jepa import GazeTrajectoryLightningModule, compute_model_losses


def log(m):
    print(m, flush=True)


def up(arr: Any) -> np.ndarray:
    a = np.asarray(arr, np.float32)
    if a.size == 0:
        return a
    o = a.copy()
    o[..., 1], o[..., 2] = -a[..., 2].copy(), a[..., 1].copy()
    return o


def _write(p: Path, payload):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _move(b, dev):
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}


def _discover_meshes(cfg) -> List[Path]:
    found: List[Path] = []
    seen: set = set()
    dirs: List[Path] = [Path(cfg.raw_mesh_dir), Path(cfg.active_raw_dir), ROOT_DIR / "models"]
    if cfg.manifest_path.exists():
        mdf = pd.read_parquet(cfg.manifest_path)
        if "mesh_path" in mdf.columns:
            for mp in mdf["mesh_path"].astype(str):
                mp = mp.strip()
                if not mp:
                    continue
                p = Path(mp)
                if p.is_file():
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp); found.append(p)
                elif p.parent.exists():
                    dirs.append(p.parent)
    for d in dict.fromkeys(dirs):
        if not d.exists():
            continue
        for pat in ("*.obj", "*.ply", "*.stl", "*.glb", "*.OBJ", "*.PLY", "*.STL", "*.GLB"):
            for p in sorted(d.rglob(pat)):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp); found.append(p)
    log(f"[mesh-discovery] {len(found)} mesh files (manifest + dirs)")
    return found


def _resolve_mesh(meta: Dict[str, Any], meshes: List[Path]) -> Path:
    rec = str(meta.get("mesh_path", "")).strip()
    if rec and Path(rec).is_file():
        return Path(rec)
    for n in (str(meta.get("vessel_id", "")).strip(), str(meta.get("vessel_base_id", "")).strip()):
        n_low = n.lower()
        if n_low and n_low != "unknown":
            for m in meshes:
                if n_low in m.stem.lower():
                    return m
    raise FileNotFoundError(
        f"No mesh for vessel={meta.get('vessel_id')!r}; recorded={rec!r}; candidates={len(meshes)}."
    )


def _upright_mesh(p: Path, max_faces=8000) -> Dict[str, Any]:
    mesh = load_triangle_mesh_o3d(p)
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_faces, boundary_weight=10.0)
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices, np.float32)
    vc = []
    if mesh.has_vertex_colors() and len(v):
        rgb = np.clip(np.asarray(mesh.vertex_colors) * 255, 0, 255).astype(np.uint8)
        vc = [f"rgb({r},{g},{b})" for r, g, b in rgb]
    return {"verts": np.round(up(v), 2).tolist(),
            "faces": np.asarray(mesh.triangles, np.int32).tolist(), "vertex_colors": vc}


def _sync_transcript(base_cfg, proc_cfg, sk, gaze_path: Path) -> Dict[str, Any]:
    dirs = [base_cfg.processed_transcript_dir,
            ROOT_DIR / "data" / "processed" / base_cfg.dataset_version / "transcripts"]
    cands = [d / f"{sk}_transcript.json" for d in dirs] + [gaze_path.parent / "transcript.json"]
    for cp in cands:
        if cp.is_file():
            data = json.loads(cp.read_text(encoding="utf-8"))
            _write(proc_cfg.processed_transcript_dir / f"{sk}_transcript.json",
                   {"session_key": sk, "utterances": data.get("utterances", [])})
            return data
    raise FileNotFoundError(f"[{sk}] no transcript JSON found in {cands}")


def _mesh_center_radius(rec) -> Tuple[np.ndarray, float]:
    with np.load(rec["mesh_npz_path"]) as d:
        return d["bbox_center"].astype(np.float32), float(d["vessel_radius_mm"])


def _gt_rollout(df: pd.DataFrame, t0: float, n: int, hz: float):
    xc = "proj_x" if "proj_x" in df.columns else "x_smooth"
    yc = "proj_y" if "proj_y" in df.columns else "y_smooth"
    zc = "proj_z" if "proj_z" in df.columns else "z_smooth"
    pts = df[[xc, yc, zc]].to_numpy(np.float32)
    ts = df["timestamp"].to_numpy(np.float32)
    fix = df["is_fixation"].to_numpy(np.float32) if "is_fixation" in df.columns else np.zeros(len(df), np.float32)
    hcols = ["localHeadX", "localHeadY", "localHeadZ"]
    head = (df[hcols].to_numpy(np.float32) if set(hcols).issubset(df.columns)
            else np.tile([0.0, -450.0, 220.0], (len(df), 1)))
    s = int(np.argmin(np.abs(ts - t0)))
    grid = ts[s] + np.arange(0, n, dtype=np.float32) / hz   # first GT sample == first prediction
    idx = np.clip(np.searchsorted(ts, grid), 0, len(pts) - 1)
    return pts[idx], fix[idx], grid, head[idx]


def _rollout(lit, batch, hz, rollout_sec, mode, n_flow_steps, text_source):
    dev = next(lit.parameters()).device
    cur = _move(batch, dev)
    n = max(1, int(round(rollout_sec * hz)))
    with torch.no_grad():
        fwd = lit(cur)
        lt, lm = compute_model_losses(
            lit.model_name, fwd, cur,
            pos_weight=lit.pos_weight, dir_weight=lit.dir_weight, fix_weight=lit.fix_weight,
            jepa_weight=lit.jepa_weight, speech_weight=lit.speech_weight,
            text_weight=lit.text_weight, flow_weight=lit.flow_weight,
            head_pos_weight=lit.head_pos_weight,
        )
        out = lit.model.rollout_autoregressive(
            cur, steps=n, dt=1.0 / hz, generate_text=True, n_flow_steps=n_flow_steps,
            chunk_sec=5.0, max_new_tokens=64, seed=0,
            feedback=(mode == "autoregressive_rollout"), text_source=text_source,
        )
    return out, round(float(lt.item()), 5), {k: round(float(v.item()), 5) for k, v in lm.items()}


def _prog_segments(surf, gaze, ts, k=90, stride=5):
    out = []
    for s in range(0, len(gaze), stride):
        nn = np.argsort(np.linalg.norm(surf - gaze[s], axis=-1))[:k]
        out.append({"step": s + 1, "timestamp_sec": round(float(ts[s]), 3),
                    "gaze_pos_mm": np.round(gaze[s], 2).tolist(),
                    "segment_points_mm": np.round(surf[nn], 2).tolist(),
                    "related_utterances": []})
    return out


def _snapshots(surf, ctx, pred, gt, head, eye, ts, pf, gf, loss, comp, hz):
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
                                   "gt_fix": round(float(gf[i]), 2)},
                      "trajectory_lines_mm": {"pred_line_mm": np.round(pred[:i + 1], 2).tolist(),
                                              "gt_line_mm": np.round(gt[:i + 1], 2).tolist(),
                                              "pred_head_line_mm": np.round(head[:i + 1], 2).tolist()},
                      "loss_details": {"total_loss": loss, "components": comp,
                                       "instant_pos_err_mm": round(float(np.linalg.norm(pred[i] - gt[i])), 3)},
                      "utterances": []})
    return snaps


def _payload(lit, drop_flag, mode, batch, rec, traj_map, mesh_map, hz, rollout_sec,
             epochs, best_epoch, monitor, best_score, heldout, ptv3, slm, split_by,
             n_flow_steps, t0: float, text_source: str):
    dev = next(lit.parameters()).device
    g = _move(batch, dev)
    sk = g["session_key"][0]
    center, radius = _mesh_center_radius(rec)
    out, loss, comp = _rollout(lit, g, hz, rollout_sec, mode, n_flow_steps, text_source)
    n = out["snapped_pos_norm"].shape[1]

    pred_mm = out["snapped_pos_norm"][0].detach().cpu().numpy() * radius + center
    head_mm = out["head_pos_norm"][0].detach().cpu().numpy() * radius + center
    hf = out["head_fwd"][0].detach().cpu().numpy()
    pf = torch.sigmoid(out["fix_logits"])[0].detach().cpu().numpy()

    # predicted eye origin = predicted head + anatomical offset carried in the context
    ck0 = g["ctx_kin"][0].detach().cpu().numpy()
    offset = ck0[-1, 12:15] - ck0[-1, 18:21]
    eye_mm = (out["head_pos_norm"][0].detach().cpu().numpy() + offset) * radius + center

    gt_raw, gf, ts, gt_head_raw = _gt_rollout(traj_map[sk], t0, n, hz)
    pred_up, gt_up, head_up, eye_up = up(pred_mm), up(gt_raw), up(head_mm), up(eye_mm)
    gt_head_up = up(gt_head_raw)
    hf_up = up(hf)
    ctx_up = up(ck0[:, :3] * radius + center)

    with np.load(rec["mesh_npz_path"]) as d:
        pm = d["points_mm"].astype(np.float32)
        surf_up = up(pm[:: max(1, len(pm) // 2400)])

    metrics = compute_horizon_metrics(torch.from_numpy(pred_mm).unsqueeze(0),
                                      torch.from_numpy(gt_raw).unsqueeze(0),
                                      torch.from_numpy(pf).unsqueeze(0),
                                      torch.from_numpy(gf).unsqueeze(0), hz)
    metrics["head_ade_mm"] = round(float(np.linalg.norm(head_mm - gt_head_raw, axis=-1).mean()), 4)
    metrics["head_path_mm"] = round(float(np.linalg.norm(np.diff(head_mm, axis=0), axis=-1).sum()), 4)
    metrics["head_max_angle_deg"] = round(float(np.degrees(np.arccos(np.clip(hf @ hf[0], -1, 1))).max()), 2)

    texts = out["generated_texts_with_ts"]
    snaps = _snapshots(surf_up, ctx_up, pred_up, gt_up, head_up, eye_up, ts, pf, gf, loss, comp, hz)
    steps = [{"step": i + 1, "t_offset_sec": round((i + 1) / hz, 4),
              "timestamp_sec": round(float(ts[i]), 3),
              "pred_x_mm": round(float(pred_up[i, 0]), 3), "pred_y_mm": round(float(pred_up[i, 1]), 3),
              "pred_z_mm": round(float(pred_up[i, 2]), 3), "gt_x_mm": round(float(gt_up[i, 0]), 3),
              "gt_y_mm": round(float(gt_up[i, 1]), 3), "gt_z_mm": round(float(gt_up[i, 2]), 3),
              "head_x_mm": round(float(head_up[i, 0]), 3), "head_y_mm": round(float(head_up[i, 1]), 3),
              "head_z_mm": round(float(head_up[i, 2]), 3),
              "step_err_mm": round(float(np.linalg.norm(pred_up[i] - gt_up[i])), 3),
              "pred_fix_prob": round(float(pf[i]), 4), "gt_fix": round(float(gf[i]), 2),
              "preceding_or_coinciding_utterances": ""} for i in range(n)]

    return {
        "model": lit.model_name, "ptv3_backbone": ptv3, "slm_model": slm,
        "conditioning": "unconditioned_rollout", "dropout_mode": drop_flag, "rollout_mode": mode,
        "rollout_backend": out["rollout_backend"], "text_source": out["text_source"],
        "split_by": split_by, "epochs": epochs, "best_epoch": best_epoch,
        "val_monitor_metric": monitor, "val_source": "val_spoken",
        "best_val_score": best_score, "best_val_fde_0.50s_mm": best_score,
        "weights_source": f"best_{monitor}", "silent_test_eval": heldout, "heldout_test_eval": heldout,
        "rollout_sec": rollout_sec, "target_hz": hz, "session_key": sk,
        "vessel_id": rec.get("vessel_id", ""), "artifact_type": rec.get("artifact_type", ""),
        "loss": loss, "loss_components": comp, "metrics": metrics,
        "model_details": {"model_class": type(lit.model).__name__, "ptv3_backbone": ptv3,
                          "slm_model": slm, "hparams": dict(lit.hparams)},
        "full_io_replay": {
            "inputs": {"ctx_pos_mm": np.round(ctx_up, 3).tolist(),
                       "ctx_feature_dim": int(g["ctx_x"].shape[-1]),
                       "surface_cloud_mm": np.round(surf_up, 2).tolist(),
                       "vessel_radius_mm": round(radius, 3)},
            "outputs": {"pred_pos_mm": np.round(pred_up, 3).tolist(),
                        "gt_pos_mm": np.round(gt_up, 3).tolist(),
                        "pred_head_mm": np.round(head_up, 3).tolist(),
                        "pred_head_fwd": np.round(hf_up, 4).tolist(),
                        "pred_eye_orig_mm": np.round(eye_up, 3).tolist(),
                        "pred_fix_prob": np.round(pf, 4).tolist()}},
        "snapshots_5s": snaps,
        "text_head": {
            "predicted_text": texts[0]["text"] if texts else "",
            "generated_texts": [t["text"] for t in texts],
            "generated_texts_with_ts": texts,
            "generated_texts_resampler": out.get("generated_texts_resampler", []),
            "generated_texts_flow": out.get("generated_texts_flow", []),
            "texts_resampler": [t["text"] for t in out.get("generated_texts_resampler", [])],
            "texts_flow": [t["text"] for t in out.get("generated_texts_flow", [])],
            "text_source": out.get("text_source", "resampler"),
            "cosine_similarity": None, "top_candidates": [],
        },
        "utterances": [],
        "steps": steps,
        "replay_3d": {"upright_z_up": True, "source": "flow_matching_model",
                      "object_surface_mm": np.round(surf_up, 2).tolist(),
                      "full_mesh": mesh_map.get(sk, {"verts": [], "faces": [], "vertex_colors": []}),
                      "ctx_pos_mm": np.round(ctx_up, 2).tolist(),
                      "pred_pos_mm": np.round(pred_up, 3).tolist(),
                      "gt_pos_mm": np.round(gt_up, 3).tolist(),
                      "head_pos_mm": np.round(head_up, 3).tolist(),
                      "head_fwd": np.round(hf_up, 4).tolist(),
                      "gt_head_mm": np.round(gt_head_up, 3).tolist(),
                      "eye_orig_mm": np.round(eye_up, 3).tolist(),
                      "pred_fix_prob": np.round(pf, 4).tolist(),
                      "gt_fix": np.round(gf, 2).tolist(),
                      "progressive_segments": _prog_segments(surf_up, pred_up, ts),
                      "snapshots_5s": snaps},
    }


def run_train_eval_replay(
    bundle_dir: Path, version="v1", epochs=12, rollout_sec=30.0, max_instances=0, batch_size=8,
    val_spoken_ratio=0.15, split_by="utterance", val_object_ids=None, test_object_ids=None,
    val_object_ratio=0.25, stride_sec=0.5, num_workers=0, models=None,
    ptv3_backbone="ptv3_sonata", slm_model="Qwen/Qwen2.5-1.5B-Instruct", num_eval_items=8,
    n_flow_steps=16, embedder_model="intfloat/multilingual-e5-large",
    text_source="resampler", mesh_dir: Optional[Path] = None,
):
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    pl.seed_everything(42, workers=True)
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    base_cfg = KinematicsConfig(dataset_version=version,
                                processed_root=(ROOT_DIR / "data" / "processed").resolve())
    if mesh_dir is not None:
        base_cfg.raw_mesh_dir = Path(mesh_dir)
    work = bundle_dir / "_work"
    proc = KinematicsConfig(dataset_version=version, dataset_roots=dict(base_cfg.dataset_roots),
                            raw_mesh_dir=base_cfg.raw_mesh_dir, processed_root=work / "processed",
                            target_hz=base_cfg.target_hz,
                            ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm,
                            hololens_2_spatial_error_mm=base_cfg.hololens_2_spatial_error_mm,
                            mesh_cache_num_points=base_cfg.mesh_cache_num_points,
                            asr_language=base_cfg.asr_language, asr_model_id=base_cfg.asr_model_id)
    if not base_cfg.manifest_path.exists():
        raise FileNotFoundError(f"Manifest missing: {base_cfg.manifest_path}")
    mdf = pd.read_parquet(base_cfg.manifest_path)
    if max_instances > 0:
        mdf = mdf.iloc[:max_instances]
    meshes = _discover_meshes(base_cfg)

    rows, traj_map, mesh_map, utt_map = [], {}, {}, {}
    for _, row in mdf.iterrows():
        sk = str(row["session_key"])
        meta = {"session_key": sk, "session_folder": str(row.get("session_folder", "")),
                "artifact_type": str(row.get("artifact_type", "pottery")),
                "vessel_id": str(row.get("vessel_id", "")),
                "vessel_base_id": str(row.get("vessel_base_id", "")),
                "mesh_path": str(row.get("mesh_path", ""))}
        mp = _resolve_mesh(meta, meshes)
        gp = Path(str(row.get("raw_gaze_path", "")))
        pq = Path(str(row.get("traj_parquet_path", "")))
        df = pd.read_parquet(pq) if pq.exists() else project_trajectory_onto_mesh(
            compute_kinematics(load_and_clean_gaze_tsv(gp)), load_triangle_mesh_o3d(mp),
            ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm)
        traj_map[sk] = df
        out_pq = proc.processed_traj_dir / f"{sk}.parquet"
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_pq, index=False)
        mesh_map[sk] = _upright_mesh(mp)
        src_npz = base_cfg.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
        dst_npz = proc.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
        dst_npz.parent.mkdir(parents=True, exist_ok=True)
        if src_npz.exists():
            shutil.copy2(src_npz, dst_npz)
        else:
            build_and_save_mesh_cache(load_triangle_mesh_o3d(mp), dst_npz, base_cfg.mesh_cache_num_points)
        tp = _sync_transcript(base_cfg, proc, sk, gp if gp.exists() else pq)
        utt_map[sk] = tp.get("utterances", [])
        rows.append({**meta, "mesh_path": str(mp), "raw_gaze_path": str(gp), "raw_audio_path": "",
                     "traj_parquet_path": str(out_pq), "utterance_count": len(utt_map[sk])})
    proc.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(proc.manifest_path, index=False)
    log(f"[transcript-sync] {sum(1 for v in utt_map.values() if v)}/{len(rows)} sessions spoken")

    splits = build_dataset_splits(proc, split_by, val_spoken_ratio, val_object_ids,
                                  test_object_ids, val_object_ratio, 42, True)
    train, val, test = splits["train"], splits["val_spoken"] or splits["test"], splits["test"]
    if not train or not val or not test:
        raise RuntimeError(f"Empty split: train={len(train)} val={len(val)} test={len(test)}")

    embedder = UtteranceEmbedder(embedder_model, work / "emb")
    hz = float(base_cfg.target_hz)
    common = dict(target_hz=hz, context_sec=1.0, horizon_sec=0.5, stride_sec=stride_sec,
                  global_pts=128, foveal_pts=128,
                  spatial_sigma_mm=base_cfg.hololens_2_spatial_error_mm, seed=42)
    ds_drop = JomonGazeSequenceDataset(train, embedder, speech_dropout_prob=0.5, is_train=True, **common)
    ds_nodrop = JomonGazeSequenceDataset(train, embedder, speech_dropout_prob=0.0, is_train=True, **common)
    val_ds = JomonGazeSequenceDataset(val, embedder, speech_dropout_prob=0.0, is_train=False, **common)
    eval_ds = JomonGazeSequenceDataset(test, embedder, speech_dropout_prob=0.0, is_train=False, **common)
    lk = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              collate_fn=collate_gaze_windows, persistent_workers=num_workers > 0)
    loaders = {"with_dropout": DataLoader(ds_drop, shuffle=True, **lk),
               "no_dropout": DataLoader(ds_nodrop, shuffle=True, **lk)}
    val_loader = DataLoader(val_ds, shuffle=False, **lk)
    ctx_dim = int(ds_drop[0]["ctx_x"].shape[-1])
    monitor = "val/fde_0.50s_mm"
    log(f"[STATS] train_windows={len(ds_drop)} val={len(val_ds)} eval={len(eval_ds)} "
        f"ctx_dim={ctx_dim} speech_dim={ds_drop.speech_dim}")

    summary = []
    for m in (models or ["jepa_text"]):
        for drop in ("with_dropout", "no_dropout"):
            lit = GazeTrajectoryLightningModule(
                model_name=m, ctx_input_dim=ctx_dim, speech_dim=ds_drop.speech_dim,
                context_len=ds_drop.ctx_len, horizon_len=ds_drop.fut_len, target_hz=hz,
                ptv3_backbone=ptv3_backbone, use_ptv3=True, n_flow_steps=n_flow_steps,
                slm_model_name=slm_model, slm_use_lora=False, embedder_model=embedder_model,
            )
            ckpt_path = bundle_dir / "checkpoints" / f"{m}__{drop}_best.pt"
            tmp = ckpt_path.parent / f"{ckpt_path.stem}_tmp"
            cb = ModelCheckpoint(dirpath=str(tmp), filename="{epoch:02d}",
                                 monitor=monitor, mode="min", save_top_k=3)
            trainer = pl.Trainer(
                max_epochs=epochs, accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
                precision="bf16-mixed" if torch.cuda.is_available() else "32-true", logger=False,
                callbacks=[cb], enable_model_summary=False, default_root_dir=str(work / "pl"),
                gradient_clip_val=1.0, num_sanity_val_steps=0, log_every_n_steps=50)
            trainer.fit(lit, loaders[drop], val_loader)
            best_epoch, best_score = epochs, float("inf")
            if cb.best_model_path:
                ck = torch.load(cb.best_model_path, map_location="cpu", weights_only=False)
                lit.load_state_dict(ck["state_dict"], strict=True)
                best_epoch = int(ck.get("epoch", epochs - 1)) + 1
                best_score = float(cb.best_model_score.item()) if cb.best_model_score is not None else float("inf")
            lit.eval()
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": {k: v.cpu() for k, v in lit.state_dict().items()},
                        "hyper_parameters": dict(lit.hparams), "best_epoch": best_epoch,
                        "best_val_score": best_score}, str(ckpt_path))
            shutil.rmtree(tmp, ignore_errors=True)

            heldout = evaluate_model_on_records(lit, test, embedder, hz, 1.0, 0.5,
                                                base_cfg.hololens_2_spatial_error_mm, batch_size, 0)
            seen, idxs = set(), []
            for i, (si, _) in enumerate(eval_ds.window_index):
                v = eval_ds.sessions[si]["vessel_base_id"]
                if v not in seen:
                    seen.add(v); idxs.append(i)
                if len(idxs) >= num_eval_items:
                    break
            if not idxs:
                raise RuntimeError("No eval windows")
            if len(idxs) < num_eval_items:
                log(f"[warn] test split holds {len(idxs)} objects; requested {num_eval_items}. "
                    f"Use --split_by utterance for 8-object coverage.")
            rec_by_sk = {r["session_key"]: r for r in test}
            log(f"[{m}/{drop}] exporting {len(idxs)} distinct objects")

            for k, di in enumerate(idxs):
                b = strip_speech_conditioning(collate_gaze_windows([eval_ds[di]]))
                si, sf = eval_ds.window_index[di]
                t_start = float(eval_ds.sessions[si]["timestamp"][sf + eval_ds.ctx_len])
                sk = b["session_key"][0]
                rec = rec_by_sk[sk]
                for mode in ("horizon_rollout", "autoregressive_rollout"):
                    pay = _payload(lit, drop, mode, b, rec, traj_map, mesh_map, hz, rollout_sec,
                                   epochs, best_epoch, monitor, round(best_score, 4), heldout,
                                   ptv3_backbone, slm_model, split_by, n_flow_steps, t_start, text_source)
                    combo = f"{m}__{drop}__{mode}"
                    item_id = f"{combo}__item_{k:02d}"
                    _write(bundle_dir / "replays" / f"{item_id}.json",
                           {"combo_id": item_id, "item_index": k, **pay})
                    if k == 0:
                        _write(bundle_dir / "replays" / f"{combo}.json", {"combo_id": combo, **pay})
                    summary.append({"combo_id": item_id, "item_index": k, "session_key": sk,
                                    "vessel_id": rec.get("vessel_id", ""), "model": m,
                                    "dropout_mode": drop, "rollout_mode": mode,
                                    "best_epoch": best_epoch, "best_val_fde_0.50s_mm": best_score,
                                    "predicted_text": pay["text_head"]["predicted_text"], **pay["metrics"]})
    _write(bundle_dir / "summary_table.json", summary)
    shutil.rmtree(work, ignore_errors=True)
    meta = {"created_at": datetime.now().isoformat(timespec="seconds"), "version": version,
            "conditioning": "unconditioned_rollout", "flow_matching": True, "lora": False,
            "head_pose_generated": True, "split_by": split_by, "epochs": epochs,
            "rollout_sec": rollout_sec, "num_eval_items": num_eval_items,
            "num_combinations": len(summary), "embedder_model": embedder_model,
            "speech_dim": ds_drop.speech_dim, "text_source": text_source,
            "elapsed_sec": round(time.perf_counter() - t0, 2), "bundle_dir": str(bundle_dir)}
    _write(bundle_dir / "manifest.json", meta)
    return meta


def main():
    cfg = KinematicsConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    ap.add_argument("--split_by", default="utterance", choices=["utterance", "object"])
    ap.add_argument("--val_object_ids", nargs="*", default=None)
    ap.add_argument("--test_object_ids", nargs="*", default=None)
    ap.add_argument("--val_object_ratio", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--rollout_sec", type=float, default=30.0)
    ap.add_argument("--max_instances", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--val_spoken_ratio", type=float, default=0.15)
    ap.add_argument("--stride_sec", type=float, default=0.5)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["jepa_text"])
    ap.add_argument("--ptv3_backbone", default="ptv3_sonata",
                    choices=["ptv3_sonata", "ptv3_concerto", "ptv3_utonia"])
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--num_eval_items", type=int, default=8)
    ap.add_argument("--n_flow_steps", type=int, default=16)
    ap.add_argument("--embedder_model", default="intfloat/multilingual-e5-large")
    ap.add_argument("--text_source", default="resampler", choices=["resampler", "flow"])
    ap.add_argument("--mesh_dir", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, default=None)
    args = ap.parse_args()
    out = args.out_dir or (ROOT_DIR / "replay_bundles" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    log(json.dumps(run_train_eval_replay(out, **{k: v for k, v in vars(args).items() if k != "out_dir"}),
                   ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()