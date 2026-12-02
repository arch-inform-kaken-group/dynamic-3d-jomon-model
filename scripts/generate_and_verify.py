"""Strict flow-matching verification on REAL cached meshes/windows. Also verifies HEAD motion."""

import warnings

warnings.filterwarnings("ignore", message=r".*Passing `repetition_penalty` with `inputs_embeds`.*",
                        category=UserWarning)
warnings.filterwarnings("ignore", message=r".*Passing `no_repeat_ngram_size` with `inputs_embeds`.*",
                        category=UserWarning)

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import KinematicsConfig
from models.sequence_dataset import (
    JomonGazeSequenceDataset, build_dataset_splits, collate_gaze_windows, strip_speech_conditioning,
)
from training.eval_horizons import load_checkpoint_strict, load_speech_embedder


def _real_batch(cfg, record, device, embedder):
    ds = JomonGazeSequenceDataset(
        [record], embedder, target_hz=cfg.target_hz, context_sec=1.0, horizon_sec=0.5,
        stride_sec=0.5, global_pts=128, foveal_pts=128,
        spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
        speech_dropout_prob=0.0, is_train=False,
    )
    batch = strip_speech_conditioning(collate_gaze_windows([ds[len(ds) // 2]]))
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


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
            "path_length_mm": round(float(d.sum()), 4), "max_step_mm": round(float(d.max()), 4),
            "moving_step_count": int((d > 1e-6).sum())}


def _diag(outputs):
    for k, v in outputs.items():
        if isinstance(v, torch.Tensor) and v.numel() > 0:
            f = v.detach().float()
            line = f"  [diag] {k}: shape={tuple(v.shape)} min={f.min():.6g} max={f.max():.6g}"
            if f.dim() >= 2 and f.shape[-2] > 1:
                line += (f" | temporal_std={f.std(dim=-2).mean():.6g}"
                         f" | unique_t={torch.unique(f.reshape(f.shape[-2], -1), dim=0).shape[0]}")
            print(line, flush=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Strict flow-matching verification on real data.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--num_pottery", type=int, default=8)
    ap.add_argument("--version", default="v1", choices=["raw", "v1", "v2"])
    ap.add_argument("--split_by", default="object", choices=["utterance", "object"])
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--n_flow_steps", type=int, default=16)
    ap.add_argument("--min_disp_mm", type=float, default=1e-3)
    ap.add_argument("--text_source", default="resampler", choices=["resampler", "flow"])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lit = load_checkpoint_strict(args.checkpoint)
    model = lit.model.to(device).eval()
    cfg = KinematicsConfig(dataset_version=args.version)
    emb = load_speech_embedder(dict(lit.hparams), cfg.processed_root / "utterance_emb_cache")

    splits = build_dataset_splits(cfg, args.split_by, verbose=False)
    pool = splits["test"] + splits["val_spoken"] + splits["train"]
    by_obj: Dict[str, Any] = {}
    for r in pool:
        by_obj.setdefault(r["vessel_base_id"], r)
    chosen = list(by_obj.values())[: args.num_pottery]
    if not chosen:
        raise RuntimeError("No real records available for verification")
    if len(chosen) < args.num_pottery:
        print(f"[warn] only {len(chosen)} distinct objects exist (requested {args.num_pottery})", flush=True)

    sep = "-" * 72
    for i, rec in enumerate(chosen):
        batch = _real_batch(cfg, rec, device, emb)
        out = model.rollout_autoregressive(
            batch, steps=args.steps, dt=1.0 / cfg.target_hz, generate_text=True,
            n_flow_steps=args.n_flow_steps, chunk_sec=5.0, max_new_tokens=64,
            seed=42 + i, text_source=args.text_source,
        )
        texts = _texts_strict(out)
        gaze = _motion(_to_mm(out["snapped_pos_norm"], batch), args.min_disp_mm)
        head = _motion(_to_mm(out["head_pos_norm"], batch), args.min_disp_mm)
        hf = out["head_fwd"][0].float().cpu().numpy()
        head_ang = float(np.degrees(np.arccos(np.clip(hf @ hf[0], -1.0, 1.0))).max())

        print(f"\n{sep}\n[{i+1}/{len(chosen)}] {rec['vessel_base_id']}  "
              f"backend={out['rollout_backend']} text_source={out['text_source']}", flush=True)
        for j, e in enumerate(texts, 1):
            ts = f"[{e['timestamp_sec']:.1f}-{e['end_sec']:.1f}s]"
            print(f"   Text[{j}] {ts} {e['text']}", flush=True)
            if e.get("text_resampler"):
                print(f"        ├─ resampler: {e['text_resampler']}", flush=True)
            if e.get("text_flow"):
                print(f"        └─ flow     : {e['text_flow']}", flush=True)
        print(f"   GAZE : moving={gaze['is_moving']} uniq={gaze['unique_points']} "
              f"path={gaze['path_length_mm']}mm steps={gaze['moving_step_count']}/{gaze['num_steps']}", flush=True)
        print(f"   HEAD : moving={head['is_moving']} uniq={head['unique_points']} "
              f"path={head['path_length_mm']}mm max_angle={head_ang:.1f}deg", flush=True)
        print(sep, flush=True)
        if not gaze["is_moving"]:
            _diag(out)
            raise RuntimeError(f"Static GAZE for {rec['vessel_base_id']}")
        if not head["is_moving"]:
            _diag(out)
            raise RuntimeError(f"Static HEAD for {rec['vessel_base_id']} — head pose not being generated")


if __name__ == "__main__":
    main()