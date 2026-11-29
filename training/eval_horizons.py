
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import KinematicsConfig
from models.sequence_dataset import (
    JomonGazeSequenceDataset,
    UtteranceEmbedder,
    build_utterance_presence_splits,
    collate_gaze_windows,
)
from utils.crash_logger import setup_crash_logger


def _binary_f1_score(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    tp = float(np.sum((pred_bin == 1) & (gt_bin == 1)))
    fp = float(np.sum((pred_bin == 1) & (gt_bin == 0)))
    fn = float(np.sum((pred_bin == 0) & (gt_bin == 1)))
    denom = 2.0 * tp + fp + fn
    if denom <= 0.0:
        return 1.0 if np.sum(gt_bin) == 0 and np.sum(pred_bin) == 0 else 0.0
    return (2.0 * tp) / denom


def compute_horizon_metrics(
    pred_pos_mm: torch.Tensor,
    gt_pos_mm: torch.Tensor,
    pred_fix_prob: torch.Tensor,
    gt_fix: torch.Tensor,
    target_hz: float = 30.0,
    horizons_sec: Sequence[float] = (0.25, 0.50, 1.00),
    fix_thresh: float = 0.5,
) -> Dict[str, float]:
    """
    Computes 3D Surface Average Displacement Error (ADE in mm), Final Displacement Error
    (FDE in mm), and Fixation F1 at 0.25s, 0.50s, and 1.00s horizons.
    """
    err_mm = torch.norm(pred_pos_mm - gt_pos_mm, dim=-1).cpu().numpy()
    pred_fix_np = (pred_fix_prob.cpu().numpy() >= fix_thresh).astype(np.int32)
    gt_fix_np = (gt_fix.cpu().numpy() >= 0.5).astype(np.int32)

    total_steps = err_mm.shape[1]
    metrics: Dict[str, float] = {}

    for h_sec in horizons_sec:
        k_steps = int(min(total_steps, max(1, round(h_sec * target_hz))))
        tag = f"{h_sec:.2f}s"
        ade = float(np.mean(err_mm[:, :k_steps]))
        fde = float(np.mean(err_mm[:, k_steps - 1]))
        f1 = _binary_f1_score(pred_fix_np[:, :k_steps], gt_fix_np[:, :k_steps])
        metrics[f"ade_{tag}_mm"] = round(ade, 4)
        metrics[f"fde_{tag}_mm"] = round(fde, 4)
        metrics[f"fix_f1_{tag}"] = round(f1, 4)

    return metrics


@torch.no_grad()
def evaluate_model_on_records(
    lit_module: Any,
    records: List[Dict[str, Any]],
    embedder: Optional[UtteranceEmbedder],
    target_hz: float = 30.0,
    context_sec: float = 2.0,
    horizon_sec: float = 1.0,
    spatial_sigma_mm: float = 1.5,
    batch_size: int = 32,
    num_workers: int = 0,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    if not records:
        return {"num_records": 0, "num_windows": 0, "metrics": {}}

    ds = JomonGazeSequenceDataset(
        records=records,
        embedder=embedder,
        target_hz=target_hz,
        context_sec=context_sec,
        horizon_sec=horizon_sec,
        stride_sec=0.5,
        spatial_sigma_mm=spatial_sigma_mm,
        speech_dropout_prob=0.0,
        is_train=False,
    )
    if len(ds) == 0:
        return {"num_records": len(records), "num_windows": 0, "metrics": {}}

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_gaze_windows,
    )

    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    lit_module = lit_module.to(dev).eval()

    pred_pos_list: List[torch.Tensor] = []
    gt_pos_list: List[torch.Tensor] = []
    pred_fix_list: List[torch.Tensor] = []
    gt_fix_list: List[torch.Tensor] = []

    for batch in loader:
        gpu_batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        outputs = lit_module(gpu_batch)
        radius = gpu_batch["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
        pred_pos_mm = outputs["snapped_pos_norm"] * radius
        pred_pos_list.append(pred_pos_mm.cpu())
        gt_pos_list.append(batch["fut_pos_mm"].cpu())
        pred_fix_list.append(torch.sigmoid(outputs["fix_logits"]).cpu())
        gt_fix_list.append(batch["fut_fixation"].cpu())

    metrics = compute_horizon_metrics(
        pred_pos_mm=torch.cat(pred_pos_list, dim=0),
        gt_pos_mm=torch.cat(gt_pos_list, dim=0),
        pred_fix_prob=torch.cat(pred_fix_list, dim=0),
        gt_fix=torch.cat(gt_fix_list, dim=0),
        target_hz=target_hz,
    )
    return {
        "num_records": len(records),
        "num_windows": len(ds),
        "metrics": metrics,
    }


def main() -> None:
    setup_crash_logger(run_name="eval_horizons")
    cfg = KinematicsConfig()

    parser = argparse.ArgumentParser(description="Evaluate 3D gaze trajectory horizons on silent test & spoken val splits.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--embedder_model", type=str, default="intfloat/multilingual-e5-large")
    parser.add_argument("--context_sec", type=float, default=2.0)
    parser.add_argument("--horizon_sec", type=float, default=1.0)
    parser.add_argument("--val_spoken_ratio", type=float, default=0.15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=Path, default=None)
    args = parser.parse_args()

    cfg = KinematicsConfig(dataset_version=args.version)
    splits = build_utterance_presence_splits(
        cfg=cfg,
        val_spoken_ratio=args.val_spoken_ratio,
        seed=args.seed,
        verbose=True,
    )

    embedder = UtteranceEmbedder(
        model_name=args.embedder_model,
        cache_dir=cfg.processed_root / "utterance_emb_cache",
    )
    from training.train_jepa import GazeTrajectoryLightningModule

    lit_module = GazeTrajectoryLightningModule.load_from_checkpoint(str(args.checkpoint))

    silent_test_res = evaluate_model_on_records(
        lit_module=lit_module,
        records=splits["test"],
        embedder=embedder,
        target_hz=cfg.target_hz,
        context_sec=args.context_sec,
        horizon_sec=args.horizon_sec,
        spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    spoken_val_res = evaluate_model_on_records(
        lit_module=lit_module,
        records=splits["val_spoken"],
        embedder=embedder,
        target_hz=cfg.target_hz,
        context_sec=args.context_sec,
        horizon_sec=args.horizon_sec,
        spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    report = {
        "checkpoint": str(args.checkpoint),
        "version": args.version,
        "active_raw_dir": str(cfg.active_raw_dir),
        "raw_mesh_dir": str(cfg.raw_mesh_dir),
        "silent_test": silent_test_res,
        "spoken_val": spoken_val_res,
    }
    print("\n=== Horizon Evaluation Report (0.25s, 0.50s, 1.00s) ===")
    print(json.dumps(report, indent=2))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[Saved] {args.out_json}")


if __name__ == "__main__":
    main()
