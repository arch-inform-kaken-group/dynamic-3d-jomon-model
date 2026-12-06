"""Generate a dashboard-compatible replay bundle for ALL pottery objects (8 by default).

Layout produced:
  <bundle>/
    manifest.json
    summary_table.json
    replays/                      <- flat JSONs the Streamlit dashboard scans
      jepa_text__no_dropout__autoregressive_rollout.json
      jepa_text__no_dropout__autoregressive_rollout__item_00.json ... __item_07.json
    items/                        <- per-object folders (one per pottery)
      index.json
      SK0035/replay.json  metrics.json  texts.json  steps.csv
      UD0411/...
GT for the FULL rollout is resampled from the session trajectory parquet at 30 Hz so
per-step telemetry aligns with the generated trajectory.
"""
import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", message=r".*Passing `repetition_penalty` with `inputs_embeds`.*",
                        category=UserWarning)
warnings.filterwarnings("ignore", message=r".*Passing `no_repeat_ngram_size` with `inputs_embeds`.*",
                        category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import KinematicsConfig
from models.sequence_dataset import (
    JomonGazeSequenceDataset, build_dataset_splits, collate_gaze_windows, strip_speech_conditioning,
)
try:
    from models.sequence_dataset import GLOBAL_PTS, FOVEAL_PTS
except ImportError:                                   # older dataset module
    GLOBAL_PTS, FOVEAL_PTS = 128, 896
from models.trajectory_jepa_text import compute_jepa_text_losses
from training.eval_horizons import (
    compute_horizon_metrics, load_checkpoint_strict, load_speech_embedder,
)


# --------------------------------------------------------------------------- utils
def up(arr: Any) -> np.ndarray:
    """(x, -z, y) upright transform for the dashboard."""
    a = np.asarray(arr, np.float32)
    if a.size == 0:
        return a
    o = a.copy()
    o[..., 1], o[..., 2] = -a[..., 2].copy(), a[..., 1].copy()
    return o


def _write(p: Path, payload: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _gt_rollout(df: pd.DataFrame, t0: float, n: int, hz: float):
    """Resample the REAL session trajectory to n steps starting at horizon start t0."""
    xc = "proj_x" if "proj_x" in df.columns else "x_smooth"
    yc = "proj_y" if "proj_y" in df.columns else "y_smooth"
    zc = "proj_z" if "proj_z" in df.columns else "z_smooth"
    pts = df[[xc, yc, zc]].to_numpy(np.float32)
    ts = df["timestamp"].to_numpy(np.float32)
    fix = (df["is_fixation"].to_numpy(np.float32) if "is_fixation" in df.columns
           else np.zeros(len(df), np.float32))
    hcols = ["localHeadX", "localHeadY", "localHeadZ"]
    head = (df[hcols].to_numpy(np.float32) if set(hcols).issubset(df.columns)
            else np.tile([0.0, -450.0, 220.0], (len(df), 1)))
    s = int(np.argmin(np.abs(ts - t0)))
    grid = ts[s] + np.arange(0, n, dtype=np.float32) / hz
    idx = np.clip(np.searchsorted(ts, grid), 0, len(pts) - 1)
    return pts[idx], fix[idx], grid, head[idx]


def _real_batch(cfg, record, device, embedder) -> Tuple[Dict[str, Any], float]:
    ds = JomonGazeSequenceDataset(
        [record], embedder, target_hz=cfg.target_hz, context_sec=1.0, horizon_sec=0.5,
        stride_sec=0.5, global_pts=GLOBAL_PTS, foveal_pts=FOVEAL_PTS,
        spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
        speech_dropout_prob=0.0, is_train=False,
    )
    idx = len(ds) // 2
    si, s = ds.window_index[idx]
    t0 = float(ds.sessions[si]["timestamp"][s + ds.ctx_len])
    batch = strip_speech_conditioning(collate_gaze_windows([ds[idx]]))
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    return batch, t0


def _texts_strict(outputs: Dict[str, Any]) -> List[Dict[str, Any]]:
    ts = outputs.get("generated_texts_with_ts")
    if not isinstance(ts, list) or not ts:
        raise RuntimeError("Rollout returned no generated_texts_with_ts")
    out = []
    for e in ts:
        if not isinstance(e, dict) or not str(e.get("text", "")).strip():
            raise RuntimeError(f"Malformed timestamped utterance: {e}")
        out.append({"text": str(e["text"]).strip(),
                    "text_resampler": str(e.get("text_resampler", "")).strip(),
                    "text_flow": str(e.get("text_flow", "")).strip(),
                    "timestamp_sec": float(e["timestamp_sec"]),
                    "end_sec": float(e["end_sec"]), "step": int(e["step"])})
    return out


def _to_mm(t: torch.Tensor, batch) -> np.ndarray:
    r = float(batch["vessel_radius_mm"][0].item())
    c = batch["bbox_center"][0].detach().cpu().numpy()
    return t[0].detach().float().cpu().numpy() * r + c


def _motion(arr: np.ndarray, min_disp: float) -> Dict[str, Any]:
    d = np.linalg.norm(np.diff(arr, axis=0), axis=-1)
    uniq = int(np.unique(np.round(arr, 4), axis=0).shape[0])
    return {"is_moving": bool(d.sum() > min_disp and uniq > 1), "num_steps": len(arr),
            "unique_points": uniq,
            "total_displacement_mm": round(float(np.linalg.norm(arr[-1] - arr[0])), 4),
            "path_length_mm": round(float(d.sum()), 4),
            "max_step_mm": round(float(d.max()), 4),
            "moving_step_count": int((d > 1e-6).sum())}


def _off_surface_mm(hit_norm: torch.Tensor, mesh_norm: torch.Tensor) -> float:
    h = hit_norm[0].detach().float().cpu()
    m = mesh_norm[0].detach().float().cpu()[::8]
    return float(torch.cdist(h, m).min(dim=1).values.max())


# ------------------------------------------------------------------- payload build
def build_payload(rec, batch, out, loss_val, comp, hz, rollout_sec, gt_raw, gf, ts, gt_head_raw):
    r = float(batch["vessel_radius_mm"][0].item())
    c = batch["bbox_center"][0].detach().cpu().numpy()

    pred_mm = out["snapped_pos_norm"][0].detach().cpu().numpy() * r + c
    head_mm = out["head_pos_norm"][0].detach().cpu().numpy() * r + c
    hf = out["head_fwd"][0].detach().cpu().numpy()
    pf = torch.sigmoid(out["fix_logits"])[0].detach().cpu().numpy()
    miss = float(out["miss_prob"].float().mean())

    ck0 = batch["ctx_kin"][0].detach().cpu().numpy()
    offset = ck0[-1, 12:15] - ck0[-1, 18:21]
    eye_mm = (out["head_pos_norm"][0].detach().cpu().numpy() + offset) * r + c

    n = len(pred_mm)
    gt_raw = np.asarray(gt_raw, np.float32)[:n]
    gf = np.asarray(gf, np.float32)[:n]
    ts = np.asarray(ts, np.float32)[:n]
    gt_head_raw = np.asarray(gt_head_raw, np.float32)[:n]

    pred_up, gt_up = up(pred_mm), up(gt_raw)
    head_up, eye_up, gt_head_up, hf_up = up(head_mm), up(eye_mm), up(gt_head_raw), up(hf)
    ctx_up = up(ck0[:, :3] * r + c)

    with np.load(rec["mesh_npz_path"]) as d:
        pm = d["points_mm"].astype(np.float32)
        surf_up = up(pm[:: max(1, len(pm) // 2400)])

    metrics = compute_horizon_metrics(
        torch.from_numpy(pred_mm).unsqueeze(0), torch.from_numpy(gt_raw).unsqueeze(0),
        torch.from_numpy(pf).unsqueeze(0), torch.from_numpy(gf).unsqueeze(0), hz)
    metrics["miss_rate"] = round(miss, 4)
    metrics["off_surface_max_mm"] = round(_off_surface_mm(out["gaze_hit_norm"],
                                                          batch["mesh_points_norm"]) * r, 3)
    metrics["head_ade_mm"] = round(float(np.linalg.norm(head_mm - gt_head_raw, axis=-1).mean()), 4)
    metrics["head_path_mm"] = round(float(np.linalg.norm(np.diff(head_mm, axis=0), axis=-1).sum()), 4)
    metrics["head_max_angle_deg"] = round(
        float(np.degrees(np.arccos(np.clip(hf @ hf[0], -1.0, 1.0))).max()), 2)
    metrics["gaze_path_mm"] = round(float(np.linalg.norm(np.diff(pred_mm, axis=0), axis=-1).sum()), 4)

    texts = out.get("generated_texts_with_ts", [])
    pc = surf_up[np.linspace(0, len(surf_up) - 1, min(512, len(surf_up)), dtype=int)]

    snaps = []
    for b, rel in enumerate(np.arange(0.0, n / hz + 1e-6, 5.0)):
        i = int(np.clip(round(rel * hz), 0, n - 1))
        snaps.append({"bucket_index": b, "elapsed_sec": round(float(rel), 2),
                      "timestamp_sec": round(float(ts[i]), 3), "step": i + 1,
                      "point_cloud_mm": np.round(pc, 2).tolist(),
                      "context_input_mm": np.round(ctx_up, 2).tolist(),
                      "gazes_mm": {"active_pred_gaze_mm": np.round(pred_up[i], 2).tolist(),
                                   "active_gt_gaze_mm": np.round(gt_up[i], 2).tolist(),
                                   "pred_head_mm": np.round(head_up[i], 2).tolist(),
                                   "pred_eye_origin_mm": np.round(eye_up[i], 2).tolist(),
                                   "pred_fix_prob": round(float(pf[i]), 4),
                                   "gt_fix": round(float(gf[i]), 2)},
                      "trajectory_lines_mm": {"pred_line_mm": np.round(pred_up[:i + 1], 2).tolist(),
                                              "gt_line_mm": np.round(gt_up[:i + 1], 2).tolist(),
                                              "pred_head_line_mm": np.round(head_up[:i + 1], 2).tolist()},
                      "loss_details": {"total_loss": loss_val, "components": comp,
                                       "instant_pos_err_mm": round(
                                           float(np.linalg.norm(pred_up[i] - gt_up[i])), 3)},
                      "utterances": []})

    prog_segs = []
    for s in range(0, n, 5):
        nn = np.argsort(np.linalg.norm(surf_up - pred_up[s], axis=-1))[:90]
        prog_segs.append({"step": s + 1, "timestamp_sec": round(float(ts[s]), 3),
                          "gaze_pos_mm": np.round(pred_up[s], 2).tolist(),
                          "segment_points_mm": np.round(surf_up[nn], 2).tolist(),
                          "related_utterances": []})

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
        "model": "jepa_text", "conditioning": "unconditioned_rollout",
        "dropout_mode": "no_dropout", "rollout_mode": "autoregressive_rollout",
        "rollout_backend": out.get("rollout_backend", "raycast_flow_matching"),
        "text_source": out.get("text_source", "resampler"), "split_by": "object",
        "epochs": 0, "best_epoch": 0, "val_monitor_metric": "val/fde_0.50s_mm",
        "val_source": "manual_verify", "best_val_score": 0.0,
        "best_val_fde_0.50s_mm": metrics.get("fde_0.50s_mm", 0.0),
        "weights_source": "manual_checkpoint", "silent_test_eval": {}, "heldout_test_eval": {},
        "rollout_sec": rollout_sec, "target_hz": hz, "session_key": rec["session_key"],
        "vessel_id": rec.get("vessel_id", ""), "vessel_base_id": rec.get("vessel_base_id", ""),
        "artifact_type": rec.get("artifact_type", ""),
        "loss": loss_val, "loss_components": comp, "metrics": metrics,
        "model_details": {"model_class": "SurfaceGroundedTrajectoryJEPAWithText",
                          "global_pts": GLOBAL_PTS, "foveal_pts": FOVEAL_PTS},
        "full_io_replay": {
            "inputs": {"ctx_pos_mm": np.round(ctx_up, 3).tolist(),
                       "ctx_feature_dim": int(batch["ctx_x"].shape[-1]),
                       "surface_cloud_mm": np.round(surf_up, 2).tolist(),
                       "vessel_radius_mm": round(r, 3)},
            "outputs": {"pred_pos_mm": np.round(pred_up, 3).tolist(),
                        "gt_pos_mm": np.round(gt_up, 3).tolist(),
                        "pred_head_mm": np.round(head_up, 3).tolist(),
                        "pred_head_fwd": np.round(hf_up, 4).tolist(),
                        "pred_eye_orig_mm": np.round(eye_up, 3).tolist(),
                        "pred_fix_prob": np.round(pf, 4).tolist()}},
        "snapshots_5s": snaps,
        "text_head": {"predicted_text": texts[0]["text"] if texts else "",
                      "generated_texts": [t["text"] for t in texts],
                      "generated_texts_with_ts": texts,
                      "generated_texts_resampler": out.get("generated_texts_resampler", []),
                      "generated_texts_flow": out.get("generated_texts_flow", []),
                      "texts_resampler": [t["text"] for t in out.get("generated_texts_resampler", [])],
                      "texts_flow": [t["text"] for t in out.get("generated_texts_flow", [])],
                      "text_source": out.get("text_source", "resampler"),
                      "cosine_similarity": None, "top_candidates": []},
        "utterances": [],
        "steps": steps,
        "replay_3d": {"upright_z_up": True, "source": "raycast_flow_matching_model",
                      "object_surface_mm": np.round(surf_up, 2).tolist(),
                      "full_mesh": {"verts": [], "faces": [], "vertex_colors": []},
                      "ctx_pos_mm": np.round(ctx_up, 2).tolist(),
                      "pred_pos_mm": np.round(pred_up, 3).tolist(),
                      "gt_pos_mm": np.round(gt_up, 3).tolist(),
                      "head_pos_mm": np.round(head_up, 3).tolist(),
                      "head_fwd": np.round(hf_up, 4).tolist(),
                      "gt_head_mm": np.round(gt_head_up, 3).tolist(),
                      "eye_orig_mm": np.round(eye_up, 3).tolist(),
                      "pred_fix_prob": np.round(pf, 4).tolist(),
                      "gt_fix": np.round(gf, 2).tolist(),
                      "progressive_segments": prog_segs,
                      "snapshots_5s": snaps},
    }


# ---------------------------------------------------------------------------- main
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Generate a dashboard replay bundle for ALL pottery objects.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--num_pottery", type=int, default=8)
    ap.add_argument("--version", default="v1", choices=["raw", "v1", "v2"])
    ap.add_argument("--split_by", default="object", choices=["utterance", "object"])
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--n_flow_steps", type=int, default=16)
    ap.add_argument("--min_disp_mm", type=float, default=1e-3)
    ap.add_argument("--max_miss_rate", type=float, default=0.30)
    ap.add_argument("--text_source", default="resampler", choices=["resampler", "flow"])
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument("--strict", action="store_true", help="raise instead of warn on static gaze/head")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lit = load_checkpoint_strict(args.checkpoint)
    model = lit.model.to(device).eval()
    cfg = KinematicsConfig(dataset_version=args.version)
    hz = float(cfg.target_hz)
    emb = load_speech_embedder(dict(lit.hparams), cfg.processed_root / "utterance_emb_cache")

    splits = build_dataset_splits(cfg, args.split_by, verbose=False)
    pool = splits["test"] + splits["val_spoken"] + splits["train"]
    by_obj: Dict[str, Any] = {}
    for r in pool:                                   # prefer a spoken record per object
        k = r["vessel_base_id"]
        if k not in by_obj or (r["has_utterances"] and not by_obj[k]["has_utterances"]):
            by_obj[k] = r
    chosen = list(by_obj.values())[: args.num_pottery]
    if not chosen:
        raise RuntimeError("No real records available")
    print(f"[bundle] objects ({len(chosen)}): {[r['vessel_base_id'] for r in chosen]}", flush=True)

    out_base = args.out_dir or (REPO_ROOT / "replay_bundles" / f"verify_{datetime.now():%Y%m%d_%H%M%S}")
    replays_dir = out_base / "replays"
    items_dir = out_base / "items"
    replays_dir.mkdir(parents=True, exist_ok=True)
    items_dir.mkdir(parents=True, exist_ok=True)

    rollout_sec = args.steps / hz
    combo_base = "jepa_text__no_dropout__autoregressive_rollout"
    summary, index = [], []
    print(f"[bundle] writing to {out_base}", flush=True)

    for i, rec in enumerate(chosen):
        obj = rec["vessel_base_id"]
        print(f"\n[{i+1}/{len(chosen)}] {obj} ...", flush=True)
        batch, t0 = _real_batch(cfg, rec, device, emb)

        fwd = model(batch)
        lt, lm = compute_jepa_text_losses(fwd, batch)
        loss_val = round(float(lt.item()), 5)
        comp = {k: round(float(v.item()), 5) for k, v in lm.items()}

        out = model.rollout_autoregressive(
            batch, steps=args.steps, dt=1.0 / hz, generate_text=True,
            n_flow_steps=args.n_flow_steps, chunk_sec=5.0, max_new_tokens=24,
            seed=42 + i, text_source=args.text_source,
        )
        n = out["snapped_pos_norm"].shape[1]
        df = pd.read_parquet(rec["traj_parquet_path"])
        gt_raw, gf, ts, gt_head = _gt_rollout(df, t0, n, hz)
        payload = build_payload(rec, batch, out, loss_val, comp, hz, rollout_sec,
                                gt_raw, gf, ts, gt_head)

        texts = _texts_strict(out)
        gaze = _motion(_to_mm(out["gaze_hit_norm"], batch), args.min_disp_mm)
        head = _motion(_to_mm(out["head_pos_norm"], batch), args.min_disp_mm)
        miss = float(out["miss_prob"].float().mean())
        chars = [len(t["text"]) for t in texts]

        # --- flat JSON for the dashboard ---
        item_id = f"{combo_base}__item_{i:02d}"
        _write(replays_dir / f"{item_id}.json", {"combo_id": item_id, "item_index": i, **payload})
        if i == 0:
            _write(replays_dir / f"{combo_base}.json", {"combo_id": combo_base, **payload})

        # --- per-object folder ---
        obj_dir = items_dir / obj
        _write(obj_dir / "replay.json", {"combo_id": item_id, "item_index": i, **payload})
        _write(obj_dir / "metrics.json", {"vessel_base_id": obj, "session_key": rec["session_key"],
                                          "loss": loss_val, "loss_components": comp,
                                          "metrics": payload["metrics"],
                                          "gaze_motion": gaze, "head_motion": head})
        _write(obj_dir / "texts.json", {"vessel_base_id": obj, "text_source": args.text_source,
                                        "generated_texts_with_ts": texts})
        pd.DataFrame(payload["steps"]).to_csv(obj_dir / "steps.csv", index=False)

        summary.append({"combo_id": item_id, "item_index": i, "session_key": rec["session_key"],
                        "vessel_id": rec.get("vessel_id", ""), "vessel_base_id": obj,
                        "model": "jepa_text", "dropout_mode": "no_dropout",
                        "rollout_mode": "autoregressive_rollout", "best_epoch": 0,
                        "best_val_fde_0.50s_mm": payload["metrics"].get("fde_0.50s_mm", 0.0),
                        "predicted_text": payload["text_head"]["predicted_text"], **payload["metrics"]})
        index.append({"item_index": i, "vessel_base_id": obj, "folder": str(obj_dir.relative_to(out_base)),
                      "replay_json": f"replays/{item_id}.json", "metrics": payload["metrics"]})

        sep = "-" * 72
        print(sep)
        for j, e in enumerate(texts, 1):
            print(f"   Text[{j}] [{e['timestamp_sec']:.1f}-{e['end_sec']:.1f}s] "
                  f"({len(e['text'])}ch) {e['text']}", flush=True)
        print(f"   GAZE : moving={gaze['is_moving']} uniq={gaze['unique_points']} "
              f"path={gaze['path_length_mm']}mm off_surface={payload['metrics']['off_surface_max_mm']}mm "
              f"miss={miss:.2f}", flush=True)
        print(f"   HEAD : moving={head['is_moving']} uniq={head['unique_points']} "
              f"path={head['path_length_mm']}mm", flush=True)
        print(f"   TEXT : n={len(texts)} mean_chars={np.mean(chars):.0f} max={np.max(chars)}", flush=True)
        print(f"   -> {item_id}.json  +  items/{obj}/", flush=True)
        print(sep, flush=True)

        problems = []
        if not gaze["is_moving"]:
            problems.append("static GAZE")
        if not head["is_moving"]:
            problems.append("static HEAD")
        if miss > args.max_miss_rate:
            problems.append(f"miss_rate {miss:.2f} > {args.max_miss_rate}")
        if problems:
            msg = f"{obj}: " + "; ".join(problems)
            if args.strict:
                raise RuntimeError(msg)
            print(f"[warn] {msg}", flush=True)

    _write(out_base / "summary_table.json", summary)
    _write(items_dir / "index.json", index)
    _write(out_base / "manifest.json", {
        "created_at": datetime.now().isoformat(timespec="seconds"), "version": args.version,
        "conditioning": "unconditioned_rollout", "flow_matching": True, "lora": False,
        "raycast_gaze": True, "head_pose_generated": True, "split_by": args.split_by,
        "epochs": 0, "rollout_sec": rollout_sec, "num_eval_items": len(chosen),
        "num_combinations": len(summary), "objects": [r["vessel_base_id"] for r in chosen],
        "embedder_model": dict(lit.hparams).get("embedder_model", "intfloat/multilingual-e5-large"),
        "speech_dim": int(lit.hparams.get("speech_dim", 1024)), "text_source": args.text_source,
        "global_pts": GLOBAL_PTS, "foveal_pts": FOVEAL_PTS,
        "checkpoint": str(args.checkpoint), "bundle_dir": str(out_base)})

    print(f"\n[done] {len(chosen)} objects -> {out_base}", flush=True)
    print("  dashboard : select this bundle in 'Full Replay & Eval'", flush=True)
    print("  per-object: items/<vessel_base_id>/{replay.json,metrics.json,texts.json,steps.csv}", flush=True)


if __name__ == "__main__":
    main()