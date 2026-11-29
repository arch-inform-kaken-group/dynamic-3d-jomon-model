import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
import torch
from torch.utils.data import DataLoader

from config import KinematicsConfig
from models.baselines import GRUSeq2SeqBaseline, ScanpathFormer3DBaseline
from models.sequence_dataset import (
    JomonGazeSequenceDataset,
    UtteranceEmbedder,
    build_utterance_presence_splits,
    collate_gaze_windows,
)
from models.trajectory_jepa import SurfaceGroundedTrajectoryJEPA, compute_trajectory_losses
from training.eval_horizons import compute_horizon_metrics
from utils.crash_logger import setup_crash_logger


def build_model_from_name(
    model_name: str,
    ctx_input_dim: int,
    speech_dim: int,
    context_len: int = 60,
    horizon_len: int = 30,
    d_model: int = 256,
    n_heads: int = 8,
    dropout: float = 0.1,
    ema_decay: float = 0.996,
):
    name = model_name.lower()
    if name in ("jepa", "trajectory_jepa"):
        return SurfaceGroundedTrajectoryJEPA(
            ctx_input_dim=ctx_input_dim,
            kin_dim=27,
            speech_dim=speech_dim,
            horizon_len=horizon_len,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            ema_decay=ema_decay,
        )
    if name in ("gru", "gru_seq2seq"):
        return GRUSeq2SeqBaseline(
            input_dim=ctx_input_dim,
            horizon_len=horizon_len,
            d_model=d_model,
            dropout=dropout,
        )
    if name in ("scanpathformer", "3d_scanpathformer"):
        return ScanpathFormer3DBaseline(
            input_dim=ctx_input_dim,
            context_len=context_len,
            horizon_len=horizon_len,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )
    raise ValueError(f"Unknown model_name={model_name!r}. Choose from: jepa, gru, scanpathformer.")


class GazeTrajectoryLightningModule(pl.LightningModule):
    def __init__(
        self,
        model_name: str,
        ctx_input_dim: int,
        speech_dim: int,
        context_len: int = 60,
        horizon_len: int = 30,
        target_hz: float = 30.0,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1,
        ema_decay: float = 0.996,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        pos_weight: float = 10.0,
        dir_weight: float = 1.0,
        fix_weight: float = 0.5,
        jepa_weight: float = 1.0,
        speech_weight: float = 0.2,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model_name = model_name.lower()
        self.target_hz = target_hz
        self.lr = lr
        self.weight_decay = weight_decay
        self.pos_weight = pos_weight
        self.dir_weight = dir_weight
        self.fix_weight = fix_weight
        self.jepa_weight = jepa_weight
        self.speech_weight = speech_weight

        self.model = build_model_from_name(
            model_name=model_name,
            ctx_input_dim=ctx_input_dim,
            speech_dim=speech_dim,
            context_len=context_len,
            horizon_len=horizon_len,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            ema_decay=ema_decay,
        )
        self._val_step_outputs: list[Dict[str, torch.Tensor]] = []

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return self.model(batch)

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        outputs = self.model(batch)
        loss, metrics = compute_trajectory_losses(
            model_name=self.model_name,
            outputs=outputs,
            batch=batch,
            pos_weight=self.pos_weight,
            dir_weight=self.dir_weight,
            fix_weight=self.fix_weight,
            jepa_weight=self.jepa_weight,
            speech_weight=self.speech_weight,
        )
        for k, v in metrics.items():
            self.log(
                f"train/{k}",
                v,
                on_step=False,
                on_epoch=True,
                prog_bar=(k == "loss"),
                batch_size=batch["ctx_x"].size(0),
            )
        return loss

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        if hasattr(self.model, "update_ema_target"):
            self.model.update_ema_target()

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> None:
        outputs = self.model(batch)
        loss, metrics = compute_trajectory_losses(
            model_name=self.model_name,
            outputs=outputs,
            batch=batch,
            pos_weight=self.pos_weight,
            dir_weight=self.dir_weight,
            fix_weight=self.fix_weight,
            jepa_weight=self.jepa_weight,
            speech_weight=self.speech_weight,
        )
        for k, v in metrics.items():
            self.log(
                f"val/{k}",
                v,
                on_step=False,
                on_epoch=True,
                prog_bar=(k == "loss"),
                batch_size=batch["ctx_x"].size(0),
            )

        radius = batch["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
        pred_pos_mm = outputs["snapped_pos_norm"] * radius
        gt_pos_mm = batch["fut_pos_mm"]
        pred_fix_prob = torch.sigmoid(outputs["fix_logits"])
        gt_fix = batch["fut_fixation"]

        self._val_step_outputs.append({
            "pred_pos_mm": pred_pos_mm.detach().cpu(),
            "gt_pos_mm": gt_pos_mm.detach().cpu(),
            "pred_fix_prob": pred_fix_prob.detach().cpu(),
            "gt_fix": gt_fix.detach().cpu(),
        })

    def on_validation_epoch_end(self) -> None:
        if not self._val_step_outputs:
            return
        pred_pos = torch.cat([x["pred_pos_mm"] for x in self._val_step_outputs], dim=0)
        gt_pos = torch.cat([x["gt_pos_mm"] for x in self._val_step_outputs], dim=0)
        pred_fix = torch.cat([x["pred_fix_prob"] for x in self._val_step_outputs], dim=0)
        gt_fix = torch.cat([x["gt_fix"] for x in self._val_step_outputs], dim=0)
        self._val_step_outputs.clear()

        h_metrics = compute_horizon_metrics(
            pred_pos_mm=pred_pos,
            gt_pos_mm=gt_pos,
            pred_fix_prob=pred_fix,
            gt_fix=gt_fix,
            target_hz=self.target_hz,
        )
        for name, val in h_metrics.items():
            self.log(f"val/{name}", val, on_step=False, on_epoch=True, prog_bar=(name == "fde_1.00s_mm"))

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(self.trainer.max_epochs or 1)),
            eta_min=self.lr * 0.05,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


def main() -> None:
    setup_crash_logger(run_name="train_jepa")
    cfg = KinematicsConfig()

    parser = argparse.ArgumentParser(description="Train Stage 5 3D gaze trajectory models.")
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--model", type=str, default="jepa", choices=["jepa", "gru", "scanpathformer"])
    parser.add_argument("--embedder_model", type=str, default="intfloat/multilingual-e5-large")
    parser.add_argument("--context_sec", type=float, default=2.0)
    parser.add_argument("--horizon_sec", type=float, default=1.0)
    parser.add_argument("--stride_sec", type=float, default=0.5)
    parser.add_argument("--speech_dropout", type=float, default=0.4)
    parser.add_argument("--val_spoken_ratio", type=float, default=0.15)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ema_decay", type=float, default=0.996)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0, help="0 is safest on WSL2/CUDA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=Path, default=Path("runs/stage5_jepa"))
    args = parser.parse_args()

    pl.seed_everything(args.seed, workers=True)
    cfg = KinematicsConfig(dataset_version=args.version)

    splits = build_utterance_presence_splits(
        cfg=cfg,
        val_spoken_ratio=args.val_spoken_ratio,
        seed=args.seed,
        verbose=True,
    )
    if not splits["train"]:
        raise RuntimeError(
            f"No spoken training instances (len(utterances) > 0) found for version={args.version!r} "
            f"(manifest={cfg.manifest_path}, transcripts={cfg.processed_transcript_dir})."
        )

    embedder = UtteranceEmbedder(
        model_name=args.embedder_model,
        cache_dir=cfg.processed_root / "utterance_emb_cache",
    )

    train_ds = JomonGazeSequenceDataset(
        records=splits["train"],
        embedder=embedder,
        target_hz=cfg.target_hz,
        context_sec=args.context_sec,
        horizon_sec=args.horizon_sec,
        stride_sec=args.stride_sec,
        spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
        speech_dropout_prob=args.speech_dropout,
        is_train=True,
        seed=args.seed,
    )
    if len(train_ds) == 0:
        raise RuntimeError(f"Training dataset has 0 sequence windows for version={args.version!r}.")

    val_records = splits["val_spoken"] if splits["val_spoken"] else splits["test"]
    val_ds = JomonGazeSequenceDataset(
        records=val_records,
        embedder=embedder,
        target_hz=cfg.target_hz,
        context_sec=args.context_sec,
        horizon_sec=args.horizon_sec,
        stride_sec=args.stride_sec,
        spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
        speech_dropout_prob=0.0,
        is_train=False,
        seed=args.seed,
    )

    print(f"[Dataset] train windows={len(train_ds)} | val windows={len(val_ds)} | ctx_dim={train_ds[0]['ctx_x'].shape[-1]}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_gaze_windows,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_gaze_windows,
    ) if len(val_ds) > 0 else None

    ctx_len = int(round(args.context_sec * cfg.target_hz))
    hor_len = int(round(args.horizon_sec * cfg.target_hz))
    lit_model = GazeTrajectoryLightningModule(
        model_name=args.model,
        ctx_input_dim=int(train_ds[0]["ctx_x"].shape[-1]),
        speech_dim=train_ds.speech_dim,
        context_len=ctx_len,
        horizon_len=hor_len,
        target_hz=cfg.target_hz,
        d_model=args.d_model,
        n_heads=args.n_heads,
        dropout=args.dropout,
        ema_decay=args.ema_decay,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    run_dir = args.save_dir / f"{args.version}_{args.model}"
    run_dir.mkdir(parents=True, exist_ok=True)

    monitor_metric = "val/fde_1.00s_mm" if val_loader is not None else "train/loss"
    ckpt_cb = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="{epoch:02d}-{" + monitor_metric.replace("/", "_") + ":.2f}",
        monitor=monitor_metric,
        mode="min",
        save_top_k=2,
        save_last=True,
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")

    precision = "bf16-mixed" if torch.cuda.is_available() else "32-true"
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=precision,
        callbacks=[ckpt_cb, lr_cb],
        default_root_dir=str(run_dir),
        gradient_clip_val=1.0,
        log_every_n_steps=10,
    )
    trainer.fit(lit_model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    summary = {
        "model": args.model,
        "version": args.version,
        "active_raw_dir": str(cfg.active_raw_dir),
        "raw_mesh_dir": str(cfg.raw_mesh_dir),
        "best_checkpoint": ckpt_cb.best_model_path,
        "last_checkpoint": ckpt_cb.last_model_path,
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
    }
    with open(run_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Done] Saved training summary to {run_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
