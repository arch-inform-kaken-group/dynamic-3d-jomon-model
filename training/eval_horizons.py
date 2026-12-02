# import argparse
# import hashlib
# import json
# from pathlib import Path
# from typing import Any, Dict, List, Optional, Sequence

# import numpy as np
# import torch
# from torch.utils.data import DataLoader

# from config import KinematicsConfig
# from models.sequence_dataset import (
#     JomonGazeSequenceDataset,
#     UtteranceEmbedder,
#     build_dataset_splits,
#     collate_gaze_windows,
# )
# from training.train_jepa import GazeTrajectoryLightningModule
# from utils.crash_logger import setup_crash_logger


# class _CheckpointSpeechEmbedder(UtteranceEmbedder):
#     """Deterministic fallback embedder matching a fixed checkpoint speech_dim when offline or dim-matched."""

#     def __init__(self, embed_dim: int, cache_dir: Path) -> None:
#         super().__init__(
#             model_name="intfloat/multilingual-e5-small",
#             cache_dir=cache_dir,
#             device="cpu",
#             fallback_dim=embed_dim,
#         )
#         self.embed_dim = embed_dim

#     def encode_texts(self, texts: List[str]) -> Dict[str, np.ndarray]:
#         out: Dict[str, np.ndarray] = {}
#         for t in sorted({x.strip() for x in texts if x and x.strip()}):
#             seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest()[:8], 16)
#             vec = np.random.default_rng(seed).standard_normal(self.embed_dim).astype(np.float32)
#             vec /= np.linalg.norm(vec) + 1e-8
#             out[t] = vec
#         return out


# def _binary_f1_score(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
#     tp = float(np.sum((pred_bin == 1) & (gt_bin == 1)))
#     fp = float(np.sum((pred_bin == 1) & (gt_bin == 0)))
#     fn = float(np.sum((pred_bin == 0) & (gt_bin == 1)))
#     denom = 2.0 * tp + fp + fn
#     if denom <= 0.0:
#         return 1.0 if np.sum(gt_bin) == 0 and np.sum(pred_bin) == 0 else 0.0
#     return (2.0 * tp) / denom


# def compute_horizon_metrics(
#     pred_pos_mm: torch.Tensor,
#     gt_pos_mm: torch.Tensor,
#     pred_fix_prob: torch.Tensor,
#     gt_fix: torch.Tensor,
#     target_hz: float = 30.0,
#     horizons_sec: Sequence[float] = (0.25, 0.50, 1.00),
#     fix_thresh: float = 0.5,
# ) -> Dict[str, float]:
#     pred_pos_mm = pred_pos_mm.detach().to(torch.float32).cpu()
#     gt_pos_mm = gt_pos_mm.detach().to(torch.float32).cpu()
#     pred_fix_prob = pred_fix_prob.detach().to(torch.float32).cpu()
#     gt_fix = gt_fix.detach().to(torch.float32).cpu()

#     err_mm = torch.norm(pred_pos_mm - gt_pos_mm, dim=-1).numpy()
#     pred_fix_np = (pred_fix_prob.numpy() >= fix_thresh).astype(np.int32)
#     gt_fix_np = (gt_fix.numpy() >= 0.5).astype(np.int32)

#     total_steps = err_mm.shape[1]
#     metrics: Dict[str, float] = {}

#     for h_sec in horizons_sec:
#         k_steps = int(min(total_steps, max(1, round(h_sec * target_hz))))
#         tag = f"{h_sec:.2f}s"
#         ade = float(np.mean(err_mm[:, :k_steps]))
#         fde = float(np.mean(err_mm[:, k_steps - 1]))
#         f1 = _binary_f1_score(pred_fix_np[:, :k_steps], gt_fix_np[:, :k_steps])
#         metrics[f"ade_{tag}_mm"] = round(ade, 4)
#         metrics[f"fde_{tag}_mm"] = round(fde, 4)
#         metrics[f"fix_f1_{tag}"] = round(f1, 4)

#     return metrics


# @torch.no_grad()
# def evaluate_model_on_records(
#     lit_module: Any,
#     records: List[Dict[str, Any]],
#     embedder: Optional[UtteranceEmbedder],
#     target_hz: float = 30.0,
#     context_sec: float = 1.0,
#     horizon_sec: float = 0.5,
#     spatial_sigma_mm: float = 1.5,
#     batch_size: int = 32,
#     num_workers: int = 0,
#     device: Optional[torch.device] = None,
#     sample_texts: int = 5,
# ) -> Dict[str, Any]:
#     if not records:
#         return {"num_records": 0, "num_windows": 0, "metrics": {}, "sample_generated_texts": []}

#     ds = JomonGazeSequenceDataset(
#         records=records,
#         embedder=embedder,
#         target_hz=target_hz,
#         context_sec=context_sec,
#         horizon_sec=horizon_sec,
#         stride_sec=0.5,
#         global_pts=128,
#         foveal_pts=128,
#         spatial_sigma_mm=spatial_sigma_mm,
#         speech_dropout_prob=0.0,
#         is_train=False,
#     )
#     if len(ds) == 0:
#         return {"num_records": len(records), "num_windows": 0, "metrics": {}, "sample_generated_texts": []}

#     expected_ctx_dim = getattr(lit_module.hparams, "ctx_input_dim", None)
#     actual_ctx_dim = int(ds[0]["ctx_x"].shape[-1])
#     if expected_ctx_dim is not None and int(expected_ctx_dim) != actual_ctx_dim:
#         raise ValueError(
#             f"Feature dimension mismatch: checkpoint expects ctx_input_dim={expected_ctx_dim}, "
#             f"but dataset produced {actual_ctx_dim} (speech_dim={ds.speech_dim}). "
#             "Ensure the utterance embedder dimension matches the checkpoint."
#         )

#     loader = DataLoader(
#         ds,
#         batch_size=batch_size,
#         shuffle=False,
#         num_workers=num_workers,
#         collate_fn=collate_gaze_windows,
#     )

#     dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
#     lit_module = lit_module.to(dev).eval()

#     pred_pos_list: List[torch.Tensor] = []
#     gt_pos_list: List[torch.Tensor] = []
#     pred_fix_list: List[torch.Tensor] = []
#     gt_fix_list: List[torch.Tensor] = []
#     generated_samples: List[str] = []

#     for batch in loader:
#         gpu_batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
#         outputs = lit_module(gpu_batch)
#         radius = gpu_batch["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
#         pred_pos_mm = outputs["snapped_pos_norm"] * radius
#         pred_pos_list.append(pred_pos_mm.cpu())
#         gt_pos_list.append(batch["fut_pos_mm"].cpu())
#         pred_fix_list.append(torch.sigmoid(outputs["fix_logits"]).cpu())
#         gt_fix_list.append(batch["fut_fixation"].cpu())

#         if len(generated_samples) < sample_texts and hasattr(lit_module.model, "generate_predictions"):
#             preds = lit_module.model.generate_predictions(gpu_batch, max_new_tokens=48)
#             for txt in preds:
#                 if len(generated_samples) < sample_texts:
#                     generated_samples.append(txt)

#     metrics = compute_horizon_metrics(
#         pred_pos_mm=torch.cat(pred_pos_list, dim=0),
#         gt_pos_mm=torch.cat(gt_pos_list, dim=0),
#         pred_fix_prob=torch.cat(pred_fix_list, dim=0),
#         gt_fix=torch.cat(gt_fix_list, dim=0),
#         target_hz=target_hz,
#     )
#     return {
#         "num_records": len(records),
#         "num_windows": len(ds),
#         "metrics": metrics,
#         "sample_generated_texts": generated_samples,
#     }


# def _build_eval_embedder(ckpt_speech_dim: Optional[int], model_name: str, cache_dir: Path) -> UtteranceEmbedder:
#     if ckpt_speech_dim is not None and int(ckpt_speech_dim) == 64:
#         return _CheckpointSpeechEmbedder(embed_dim=64, cache_dir=cache_dir)
#     emb = UtteranceEmbedder(model_name=model_name, cache_dir=cache_dir)
#     if ckpt_speech_dim is not None and emb.speech_dim != int(ckpt_speech_dim):
#         return _CheckpointSpeechEmbedder(embed_dim=int(ckpt_speech_dim), cache_dir=cache_dir)
#     return emb


# def main() -> None:
#     setup_crash_logger(run_name="eval_horizons")
#     cfg = KinematicsConfig()

#     parser = argparse.ArgumentParser(description="Evaluate 3D gaze & text horizons.")
#     parser.add_argument("--checkpoint", type=Path, required=True)
#     parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
#     parser.add_argument(
#         "--split_by",
#         type=str,
#         default="utterance",
#         choices=["utterance", "object"],
#         help="Split dataset by 'utterance' presence or by 'object' ID (vessel_id).",
#     )
#     parser.add_argument(
#         "--val_object_ids",
#         nargs="*",
#         default=None,
#         help="Object IDs held out for validation when --split_by object (defaults to cfg.val_vessel_ids).",
#     )
#     parser.add_argument(
#         "--test_object_ids",
#         nargs="*",
#         default=None,
#         help="Object IDs held out for test when --split_by object (defaults to val_object_ids if omitted).",
#     )
#     parser.add_argument("--val_object_ratio", type=float, default=0.25)
#     parser.add_argument("--embedder_model", type=str, default="intfloat/multilingual-e5-large")
#     parser.add_argument("--context_sec", type=float, default=None)
#     parser.add_argument("--horizon_sec", type=float, default=None)
#     parser.add_argument("--val_spoken_ratio", type=float, default=0.15)
#     parser.add_argument("--batch_size", type=int, default=4)
#     parser.add_argument("--num_workers", type=int, default=0)
#     parser.add_argument("--seed", type=int, default=42)
#     parser.add_argument("--out_json", type=Path, default=None)
#     args = parser.parse_args()

#     cfg = KinematicsConfig(dataset_version=args.version)
#     splits = build_dataset_splits(
#         cfg=cfg,
#         split_by=args.split_by,
#         val_spoken_ratio=args.val_spoken_ratio,
#         val_object_ids=args.val_object_ids,
#         test_object_ids=args.test_object_ids,
#         val_object_ratio=args.val_object_ratio,
#         seed=args.seed,
#         verbose=True,
#     )

#     ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
#     hparams = ckpt.get("hyper_parameters", {}) if isinstance(ckpt, dict) else {}
#     ckpt_speech_dim = hparams.get("speech_dim")

#     context_sec = (
#         float(args.context_sec)
#         if args.context_sec is not None
#         else float(hparams.get("context_len", int(round(1.0 * cfg.target_hz)))) / float(cfg.target_hz)
#     )
#     horizon_sec = (
#         float(args.horizon_sec)
#         if args.horizon_sec is not None
#         else float(hparams.get("horizon_len", int(round(0.5 * cfg.target_hz)))) / float(cfg.target_hz)
#     )

#     embedder = _build_eval_embedder(
#         ckpt_speech_dim=ckpt_speech_dim,
#         model_name=args.embedder_model,
#         cache_dir=cfg.processed_root / "utterance_emb_cache",
#     )

#     if "hyper_parameters" in ckpt and "state_dict" in ckpt:
#         lit_module = GazeTrajectoryLightningModule(**ckpt["hyper_parameters"])
#         lit_module.load_state_dict(ckpt["state_dict"], strict=False)
#     else:
#         lit_module = GazeTrajectoryLightningModule.load_from_checkpoint(str(args.checkpoint))

#     test_eval_res = evaluate_model_on_records(
#         lit_module=lit_module,
#         records=splits["test"],
#         embedder=embedder,
#         target_hz=cfg.target_hz,
#         context_sec=context_sec,
#         horizon_sec=horizon_sec,
#         spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
#         batch_size=args.batch_size,
#         num_workers=args.num_workers,
#     )
#     val_eval_res = evaluate_model_on_records(
#         lit_module=lit_module,
#         records=splits["val_spoken"],
#         embedder=embedder,
#         target_hz=cfg.target_hz,
#         context_sec=context_sec,
#         horizon_sec=horizon_sec,
#         spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
#         batch_size=args.batch_size,
#         num_workers=args.num_workers,
#     )

#     report = {
#         "checkpoint": str(args.checkpoint),
#         "version": args.version,
#         "split_by": args.split_by,
#         "context_sec": context_sec,
#         "horizon_sec": horizon_sec,
#         "ckpt_speech_dim": ckpt_speech_dim,
#         "silent_test": test_eval_res,
#         "heldout_test": test_eval_res,
#         "spoken_val": val_eval_res,
#     }
#     print(json.dumps(report, ensure_ascii=False, indent=2))

#     if args.out_json is not None:
#         args.out_json.parent.mkdir(parents=True, exist_ok=True)
#         with open(args.out_json, "w", encoding="utf-8") as f:
#             json.dump(report, f, ensure_ascii=False, indent=2)


# if __name__ == "__main__":
#     main()


import argparse
import hashlib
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
    build_dataset_splits,
    collate_gaze_windows,
)
from training.train_jepa import GazeTrajectoryLightningModule
from utils.crash_logger import setup_crash_logger


class _UnconditionedSpeechEmbedder(UtteranceEmbedder):
    """Zero-conditioning embedder that returns zero vectors so no speech/text conditioning is injected."""

    def __init__(self, embed_dim: int, cache_dir: Path) -> None:
        super().__init__(
            model_name="intfloat/multilingual-e5-small",
            cache_dir=cache_dir,
            device="cpu",
            fallback_dim=embed_dim,
        )
        self.embed_dim = max(1, int(embed_dim))

    def encode_texts(self, texts: List[str]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for t in sorted({x.strip() for x in texts if x and x.strip()}):
            out[t] = np.zeros(self.embed_dim, dtype=np.float32)
        return out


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
    pred_pos_mm = pred_pos_mm.detach().to(torch.float32).cpu()
    gt_pos_mm = gt_pos_mm.detach().to(torch.float32).cpu()
    pred_fix_prob = pred_fix_prob.detach().to(torch.float32).cpu()
    gt_fix = gt_fix.detach().to(torch.float32).cpu()

    err_mm = torch.norm(pred_pos_mm - gt_pos_mm, dim=-1).numpy()
    pred_fix_np = (pred_fix_prob.numpy() >= fix_thresh).astype(np.int32)
    gt_fix_np = (gt_fix.numpy() >= 0.5).astype(np.int32)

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


def _strip_conditioning_from_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
    """Zeroes speech/text conditioning features in ctx_x while keeping kinematic inputs intact."""
    out = dict(batch)
    if "ctx_x" in out and isinstance(out["ctx_x"], torch.Tensor) and out["ctx_x"].shape[-1] > 27:
        ctx = out["ctx_x"].clone()
        ctx[..., 27:] = 0.0
        out["ctx_x"] = ctx
    if "speech_emb" in out and isinstance(out["speech_emb"], torch.Tensor):
        out["speech_emb"] = torch.zeros_like(out["speech_emb"])
    return out


@torch.no_grad()
def evaluate_model_on_records(
    lit_module: Any,
    records: List[Dict[str, Any]],
    embedder: Optional[UtteranceEmbedder],
    target_hz: float = 30.0,
    context_sec: float = 1.0,
    horizon_sec: float = 0.5,
    spatial_sigma_mm: float = 1.5,
    batch_size: int = 32,
    num_workers: int = 0,
    device: Optional[torch.device] = None,
    sample_texts: int = 0,
    max_replay_windows: int = 8,
) -> Dict[str, Any]:
    if not records:
        return {
            "num_records": 0,
            "num_windows": 0,
            "metrics": {},
            "sample_generated_texts": [],
            "io_replay_samples": [],
        }

    ds = JomonGazeSequenceDataset(
        records=records,
        embedder=embedder,
        target_hz=target_hz,
        context_sec=context_sec,
        horizon_sec=horizon_sec,
        stride_sec=0.5,
        global_pts=128,
        foveal_pts=128,
        spatial_sigma_mm=spatial_sigma_mm,
        speech_dropout_prob=1.0,
        is_train=False,
    )
    if len(ds) == 0:
        return {
            "num_records": len(records),
            "num_windows": 0,
            "metrics": {},
            "sample_generated_texts": [],
            "io_replay_samples": [],
        }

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
    io_replay_samples: List[Dict[str, Any]] = []

    for batch in loader:
        clean_batch = _strip_conditioning_from_batch(batch)
        gpu_batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in clean_batch.items()}
        outputs = lit_module(gpu_batch)
        radius = (
            gpu_batch["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
            if "vessel_radius_mm" in gpu_batch
            else torch.full((gpu_batch["fut_pos_norm"].shape[0], 1, 1), 100.0, device=dev)
        )
        pred_pos_mm = outputs["snapped_pos_norm"] * radius
        gt_pos_mm = clean_batch.get("fut_pos_mm", clean_batch["fut_pos_norm"] * radius.cpu())
        pred_fix_prob = torch.sigmoid(outputs["fix_logits"])
        gt_fix = clean_batch.get("fut_fixation", torch.zeros(gt_pos_mm.shape[:2]))

        pred_pos_list.append(pred_pos_mm.cpu())
        gt_pos_list.append(gt_pos_mm.cpu())
        pred_fix_list.append(pred_fix_prob.cpu())
        gt_fix_list.append(gt_fix.cpu())

        b_size = pred_pos_mm.shape[0]
        for b_i in range(b_size):
            if len(io_replay_samples) >= max_replay_windows:
                break
            s_keys = clean_batch.get("session_key", [])
            s_key = s_keys[b_i] if isinstance(s_keys, list) and b_i < len(s_keys) else f"win_{len(io_replay_samples)}"
            ctx_kin_mm = (clean_batch["ctx_x"][b_i, :, :3].cpu().numpy() * float(radius[b_i].item())).tolist()
            pred_xyz_mm = pred_pos_mm[b_i].cpu().numpy().tolist()
            gt_xyz_mm = gt_pos_mm[b_i].cpu().numpy().tolist()
            io_replay_samples.append({
                "window_index": len(io_replay_samples),
                "session_key": s_key,
                "conditioning": "none",
                "input_ctx_pos_mm": np.round(np.asarray(ctx_kin_mm, dtype=np.float32), 3).tolist(),
                "input_ctx_feat_dim": int(clean_batch["ctx_x"].shape[-1]),
                "output_pred_pos_mm": np.round(np.asarray(pred_xyz_mm, dtype=np.float32), 3).tolist(),
                "output_pred_fix_prob": [round(float(x), 4) for x in pred_fix_prob[b_i].cpu().numpy()],
                "target_gt_pos_mm": np.round(np.asarray(gt_xyz_mm, dtype=np.float32), 3).tolist(),
                "target_gt_fix": [round(float(x), 2) for x in gt_fix[b_i].cpu().numpy()],
            })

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
        "conditioning": "none",
        "metrics": metrics,
        "sample_generated_texts": [],
        "io_replay_samples": io_replay_samples,
    }


def _build_eval_embedder(ckpt_speech_dim: Optional[int], model_name: str, cache_dir: Path) -> UtteranceEmbedder:
    dim = int(ckpt_speech_dim) if ckpt_speech_dim is not None and int(ckpt_speech_dim) > 0 else 64
    return _UnconditionedSpeechEmbedder(embed_dim=dim, cache_dir=cache_dir)


def main() -> None:
    setup_crash_logger(run_name="eval_horizons")
    cfg = KinematicsConfig()

    parser = argparse.ArgumentParser(description="Evaluate unconditioned 3D gaze horizons with full I/O replay.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--split_by", type=str, default="utterance", choices=["utterance", "object"])
    parser.add_argument("--val_object_ids", nargs="*", default=None)
    parser.add_argument("--test_object_ids", nargs="*", default=None)
    parser.add_argument("--val_object_ratio", type=float, default=0.25)
    parser.add_argument("--embedder_model", type=str, default="intfloat/multilingual-e5-large")
    parser.add_argument("--context_sec", type=float, default=None)
    parser.add_argument("--horizon_sec", type=float, default=None)
    parser.add_argument("--val_spoken_ratio", type=float, default=0.15)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=Path, default=None)
    args = parser.parse_args()

    cfg = KinematicsConfig(dataset_version=args.version)
    splits = build_dataset_splits(
        cfg=cfg,
        split_by=args.split_by,
        val_spoken_ratio=args.val_spoken_ratio,
        val_object_ids=args.val_object_ids,
        test_object_ids=args.test_object_ids,
        val_object_ratio=args.val_object_ratio,
        seed=args.seed,
        verbose=True,
    )

    ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters", {}) if isinstance(ckpt, dict) else {}
    ckpt_speech_dim = hparams.get("speech_dim", 0)

    context_sec = (
        float(args.context_sec)
        if args.context_sec is not None
        else float(hparams.get("context_len", int(round(1.0 * cfg.target_hz)))) / float(cfg.target_hz)
    )
    horizon_sec = (
        float(args.horizon_sec)
        if args.horizon_sec is not None
        else float(hparams.get("horizon_len", int(round(0.5 * cfg.target_hz)))) / float(cfg.target_hz)
    )

    embedder = _build_eval_embedder(
        ckpt_speech_dim=ckpt_speech_dim,
        model_name=args.embedder_model,
        cache_dir=cfg.processed_root / "utterance_emb_cache",
    )

    if "hyper_parameters" in ckpt and "state_dict" in ckpt:
        lit_module = GazeTrajectoryLightningModule(**ckpt["hyper_parameters"])
        lit_module.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        lit_module = GazeTrajectoryLightningModule.load_from_checkpoint(str(args.checkpoint))

    test_eval_res = evaluate_model_on_records(
        lit_module=lit_module,
        records=splits["test"],
        embedder=embedder,
        target_hz=cfg.target_hz,
        context_sec=context_sec,
        horizon_sec=horizon_sec,
        spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    val_eval_res = evaluate_model_on_records(
        lit_module=lit_module,
        records=splits["val_spoken"],
        embedder=embedder,
        target_hz=cfg.target_hz,
        context_sec=context_sec,
        horizon_sec=horizon_sec,
        spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    report = {
        "checkpoint": str(args.checkpoint),
        "version": args.version,
        "conditioning": "none",
        "split_by": args.split_by,
        "context_sec": context_sec,
        "horizon_sec": horizon_sec,
        "ckpt_speech_dim": ckpt_speech_dim,
        "silent_test": test_eval_res,
        "heldout_test": test_eval_res,
        "spoken_val": val_eval_res,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()