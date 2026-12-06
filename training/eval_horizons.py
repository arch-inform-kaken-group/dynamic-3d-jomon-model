import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import KinematicsConfig
from models.sequence_dataset import (
    FOVEAL_PTS, GLOBAL_PTS, JomonGazeSequenceDataset, UtteranceEmbedder,
    build_dataset_splits, collate_gaze_windows, load_embedder_for_checkpoint,
    strip_speech_conditioning,
)
from training.train_jepa import GazeTrajectoryLightningModule
from utils.crash_logger import setup_crash_logger


def load_speech_embedder(hparams: Dict[str, Any], cache_dir: Path) -> UtteranceEmbedder:
    """Real e5 embedder recorded in the checkpoint. No fallback, no zero substitute."""
    return load_embedder_for_checkpoint(hparams, cache_dir)


def _binary_f1(p: np.ndarray, g: np.ndarray) -> float:
    tp = float(((p == 1) & (g == 1)).sum())
    fp = float(((p == 1) & (g == 0)).sum())
    fn = float(((p == 0) & (g == 1)).sum())
    d = 2 * tp + fp + fn
    if d <= 0:
        return 1.0 if g.sum() == 0 and p.sum() == 0 else 0.0
    return 2 * tp / d


def compute_horizon_metrics(pred_pos_mm: torch.Tensor, gt_pos_mm: torch.Tensor,
                            pred_fix_prob: torch.Tensor, gt_fix: torch.Tensor,
                            target_hz: float = 30.0,
                            horizons_sec: Sequence[float] = (0.25, 0.50, 1.00),
                            fix_thresh: float = 0.5) -> Dict[str, float]:
    p = pred_pos_mm.detach().float().cpu()
    g = gt_pos_mm.detach().float().cpu()
    if p.shape != g.shape:
        raise ValueError(f"metric shape mismatch {tuple(p.shape)} vs {tuple(g.shape)}")
    err = torch.norm(p - g, dim=-1).numpy()
    if not np.isfinite(err).all():
        raise FloatingPointError("Non-finite metric errors")
    pf = (pred_fix_prob.detach().float().cpu().numpy() >= fix_thresh).astype(np.int32)
    gf = (gt_fix.detach().float().cpu().numpy() >= 0.5).astype(np.int32)
    total = err.shape[1]
    out: Dict[str, float] = {}
    for h in horizons_sec:
        k = int(min(total, max(1, round(h * target_hz))))
        tag = f"{h:.2f}s"
        out[f"ade_{tag}_mm"] = round(float(err[:, :k].mean()), 4)
        out[f"fde_{tag}_mm"] = round(float(err[:, k - 1].mean()), 4)
        out[f"fix_f1_{tag}"] = round(_binary_f1(pf[:, :k], gf[:, :k]), 4)
    return out


@torch.no_grad()
def evaluate_model_on_records(lit_module: Any, records: List[Dict[str, Any]],
                              embedder: UtteranceEmbedder, target_hz: float = 30.0,
                              context_sec: float = 1.0, horizon_sec: float = 0.5,
                              spatial_sigma_mm: float = 1.5, batch_size: int = 32,
                              num_workers: int = 0, device: Optional[torch.device] = None,
                              max_replay_windows: int = 8) -> Dict[str, Any]:
    if not records:
        return {"num_records": 0, "num_windows": 0, "conditioning": "none",
                "metrics": {}, "io_replay_samples": []}
                
    ds = JomonGazeSequenceDataset(
        records, embedder, target_hz=target_hz, context_sec=context_sec, horizon_sec=horizon_sec,
        stride_sec=0.5, global_pts=GLOBAL_PTS, foveal_pts=FOVEAL_PTS,
        spatial_sigma_mm=spatial_sigma_mm, speech_dropout_prob=0.0, is_train=False,
    )
    
    exp = int(lit_module.hparams.ctx_input_dim)
    act = int(ds[0]["ctx_x"].shape[-1])
    if exp != act:
        raise ValueError(f"ctx_input_dim mismatch: ckpt={exp}, dataset={act} (speech_dim={ds.speech_dim})")
        
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=collate_gaze_windows)
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    lit_module = lit_module.to(dev).eval()
    
    P, G, PF, GF, HP, HG, MISS, samples = [], [], [], [], [], [], [], []
    for batch in loader:
        b = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
             for k, v in strip_speech_conditioning(batch).items()}
        out = lit_module(b)
        r = b["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
        c = b["bbox_center"].unsqueeze(1)
        
        pred_mm = out["snapped_pos_norm"] * r + c
        P.append(pred_mm.cpu()); G.append(b["fut_pos_mm"].cpu())
        PF.append(torch.sigmoid(out["fix_logits"]).cpu()); GF.append(b["fut_fixation"].cpu())
        HP.append((out["head_pos_norm"] * r + c).cpu())
        HG.append((b["fut_kin"][..., 18:21] * r + c).cpu())
        
        # Safely collect miss_prob if the checkpoint supports raycasting
        if "miss_prob" in out:
            MISS.append(out["miss_prob"].cpu())
            
        for i in range(pred_mm.size(0)):
            if len(samples) >= max_replay_windows:
                break
            samples.append({
                "window_index": len(samples), "session_key": b["session_key"][i], "conditioning": "none",
                "output_pred_pos_mm": np.round(pred_mm[i].cpu().numpy(), 3).tolist(),
                "target_gt_pos_mm": np.round(b["fut_pos_mm"][i].cpu().numpy(), 3).tolist(),
            })
            
    metrics = compute_horizon_metrics(torch.cat(P), torch.cat(G), torch.cat(PF), torch.cat(GF), target_hz)
    metrics["head_ade_0.50s_mm"] = round(float(torch.norm(torch.cat(HP) - torch.cat(HG), dim=-1).mean()), 4)
    
    if MISS:
        metrics["miss_rate"] = round(float(torch.cat(MISS).mean()), 4)
    else:
        metrics["miss_rate"] = 0.0
        
    return {"num_records": len(records), "num_windows": len(ds), "conditioning": "none",
            "metrics": metrics, "io_replay_samples": samples}


def load_checkpoint_strict(path: Path) -> GazeTrajectoryLightningModule:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "hyper_parameters" not in ckpt or "state_dict" not in ckpt:
        raise ValueError(f"Checkpoint {path} lacks hyper_parameters/state_dict")
        
    lit = GazeTrajectoryLightningModule(**dict(ckpt["hyper_parameters"]))
    
    # Allow new architectural additions so older checkpoints can still be evaluated.
    missing, unexpected = lit.load_state_dict(ckpt["state_dict"], strict=False)
    allowed_missing = {
        "model.backbone.slot_emb", 
        "model.text_slot_emb",
        "model.backbone.desc_proj.0.weight", "model.backbone.desc_proj.0.bias",
        "model.backbone.desc_proj.2.weight", "model.backbone.desc_proj.2.bias",
    }
    
    missing_set = set(missing)
    if unexpected or (missing_set - allowed_missing):
        raise RuntimeError(f"checkpoint incompatible: missing={missing} unexpected={unexpected}")
        
    if missing:
        with torch.no_grad():
            if "model.backbone.slot_emb" in missing:
                lit.model.backbone.slot_emb.zero_()
            if "model.text_slot_emb" in missing:
                lit.model.text_slot_emb.zero_()
        print("[ckpt] legacy: zero-initialized missing slot embeddings for eval.", flush=True)
        
    return lit


def main() -> None:
    setup_crash_logger(run_name="eval_horizons")
    cfg = KinematicsConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--version", default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    ap.add_argument("--split_by", default="utterance", choices=["utterance", "object"])
    ap.add_argument("--val_object_ids", nargs="*", default=None)
    ap.add_argument("--test_object_ids", nargs="*", default=None)
    ap.add_argument("--val_object_ratio", type=float, default=0.25)
    ap.add_argument("--val_spoken_ratio", type=float, default=0.15)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()
    
    cfg = KinematicsConfig(dataset_version=args.version)
    splits = build_dataset_splits(cfg, args.split_by, args.val_spoken_ratio, args.val_object_ids,
                                  args.test_object_ids, args.val_object_ratio, args.seed, True)
                                  
    lit = load_checkpoint_strict(args.checkpoint)
    hp = dict(lit.hparams)
    emb = load_speech_embedder(hp, cfg.processed_root / "utterance_emb_cache")
    
    kw = dict(target_hz=cfg.target_hz, context_sec=float(hp["context_len"]) / cfg.target_hz,
              horizon_sec=float(hp["horizon_len"]) / cfg.target_hz,
              spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
              batch_size=args.batch_size, num_workers=args.num_workers)
              
    report = {"checkpoint": str(args.checkpoint), "version": args.version,
              "conditioning": "none", "embedder_model": hp.get("embedder_model"),
              "silent_test": evaluate_model_on_records(lit, splits["test"], emb, **kw),
              "spoken_val": evaluate_model_on_records(lit, splits["val_spoken"], emb, **kw)}
              
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()