import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils.data import DataLoader

from config import KinematicsConfig
from models.sequence_dataset import (
    FOVEAL_PTS, GLOBAL_PTS, JomonGazeSequenceDataset, UtteranceEmbedder,
    build_dataset_splits, collate_gaze_windows,
)
from models.trajectory_jepa_text import SurfaceGroundedTrajectoryJEPAWithText, compute_jepa_text_losses
from utils.crash_logger import setup_crash_logger


def build_model_from_name(model_name, ctx_input_dim, speech_dim=1024, context_len=30, horizon_len=15,
                          d_model=64, n_heads=4, dropout=0.1, ema_decay=0.996,
                          ptv3_backbone="ptv3_sonata", use_ptv3=True, n_flow_steps=16,
                          slm_model_name="Qwen/Qwen2.5-1.5B-Instruct", slm_use_lora=False):
    if model_name.lower() not in ("jepa_text", "trajectory_jepa_text", "ptv3_jepa_qwen"):
        raise ValueError(f"Only 'jepa_text' is supported, got {model_name!r}")
    if slm_use_lora:
        raise ValueError("LoRA removed; use slm_use_lora=False")
    return SurfaceGroundedTrajectoryJEPAWithText(
        ctx_input_dim=ctx_input_dim, kin_dim=27, speech_dim=speech_dim, horizon_len=horizon_len,
        context_len=context_len, d_model=d_model, n_heads=n_heads, dropout=dropout, ema_decay=ema_decay,
        ptv3_backbone=ptv3_backbone, use_ptv3=use_ptv3, n_flow_steps=n_flow_steps,
        slm_model_name=slm_model_name, slm_use_lora=False)


def compute_model_losses(model_name, outputs, batch, pos_weight=2.0, dir_weight=2.0, fix_weight=0.5,
                         jepa_weight=0.3, speech_weight=0.2, text_weight=1.0, flow_weight=5.0,
                         head_pos_weight=2.0, miss_weight=3.0):
    return compute_jepa_text_losses(outputs, batch, pos_weight, dir_weight, fix_weight, jepa_weight,
                                    speech_weight, text_weight, flow_weight, head_pos_weight, miss_weight)


class GazeTrajectoryLightningModule(pl.LightningModule):
    def __init__(self, model_name="jepa_text", ctx_input_dim=1053, speech_dim=1024, context_len=30,
                 horizon_len=15, target_hz=30.0, d_model=64, n_heads=4, dropout=0.1, ema_decay=0.996,
                 ptv3_backbone="ptv3_sonata", use_ptv3=True, unfreeze_ptv3=False, n_flow_steps=16,
                 slm_model_name="Qwen/Qwen2.5-1.5B-Instruct", slm_use_lora=False, lr=3e-4,
                 weight_decay=1e-4, pos_weight=2.0, dir_weight=2.0, fix_weight=0.5, jepa_weight=0.3,
                 speech_weight=0.2, text_weight=1.0, flow_weight=5.0, head_pos_weight=2.0,
                 miss_weight=3.0, embedder_model="intfloat/multilingual-e5-large",
                 probe_every_n_steps=250, probe_rollout_steps=90, probe_flow_steps=16,
                 probe_text_items=2, probe_text=True) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model_name = model_name.lower()
        self.target_hz = target_hz
        self.lr, self.weight_decay = lr, weight_decay
        self.pos_weight, self.dir_weight, self.fix_weight = pos_weight, dir_weight, fix_weight
        self.jepa_weight, self.speech_weight = jepa_weight, speech_weight
        self.text_weight, self.flow_weight = text_weight, flow_weight
        self.head_pos_weight, self.miss_weight = head_pos_weight, miss_weight
        self.model = build_model_from_name(model_name, ctx_input_dim, speech_dim, context_len,
                                           horizon_len, d_model, n_heads, dropout, ema_decay,
                                           ptv3_backbone, use_ptv3, n_flow_steps, slm_model_name,
                                           slm_use_lora)
        self.model.set_ptv3_trainable(bool(unfreeze_ptv3))
        self._val: list = []
        self.probe_every_n_steps = int(probe_every_n_steps)
        self.probe_rollout_steps = int(probe_rollout_steps)
        self.probe_flow_steps = int(probe_flow_steps)
        self.probe_text_items = int(probe_text_items)
        self.probe_text = bool(probe_text)
        self._probe_val_batch = None

    def forward(self, batch):
        return self.model(batch)

    def _losses(self, outputs, batch):
        return compute_model_losses(self.model_name, outputs, batch, self.pos_weight, self.dir_weight,
                                    self.fix_weight, self.jepa_weight, self.speech_weight,
                                    self.text_weight, self.flow_weight, self.head_pos_weight,
                                    self.miss_weight)

    @torch.no_grad()
    def _probe_collapse(self, batch: Dict[str, Any], tag: str) -> None:
        if self.trainer is not None and getattr(self.trainer, "sanity_checking", False):
            return
        dev = next(self.parameters()).device
        b = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        was_training = self.model.training
        self.model.eval()
        try:
            self._probe_impl(b, tag)
        finally:
            if was_training:
                self.model.train()

    @torch.no_grad()
    def _probe_impl(self, b: Dict[str, Any], tag: str) -> None:
        model = self.model
        bb = getattr(model, "backbone", model)
        R = b["vessel_radius_mm"].view(-1, 1, 1).float()
        C = b["bbox_center"].unsqueeze(1).float()
        bsz = b["ctx_x"].size(0)
        out = model(b)
        _, mets = self._losses(out, b)
        lat = out["pred_latents"].float()
        dim_std = lat.reshape(-1, lat.size(-1)).std(0)
        lat_std, D, live = float(dim_std.mean()), lat.size(-1), int((dim_std > 0.1).sum())

        surf, _ = bb.surface_enc(b["cloud_feats"], b["log_gaze_bias"])
        
        mesh_pts = b["mesh_points_norm"]
        mesh_nrms = b["mesh_normals"]
        hit_a = bb._chunk(b["ctx_x"], surf, b["log_gaze_bias"], mesh_pts, mesh_nrms, 1234)[0]
        hit_b = bb._chunk(b["ctx_x"], surf, b["log_gaze_bias"], mesh_pts, mesh_nrms, 9999)[0]

        noise_gap = float(((hit_a - hit_b).norm(dim=-1) * R.squeeze(-1)).mean())

        roll = model.rollout_autoregressive(
            b, steps=self.probe_rollout_steps, dt=1.0 / self.target_hz,
            generate_text=False, n_flow_steps=self.probe_flow_steps, seed=7,
        )
        
        snap_mm = (roll["snapped_pos_norm"].float() * R + C).cpu().numpy()
        head_mm = (roll["head_pos_norm"].float() * R + C).cpu().numpy()
        miss = float(roll["miss_prob"].float().mean())
        hf = roll["head_fwd"][0].float().cpu().numpy()
        p, hp = snap_mm[0], head_mm[0]
        d = np.linalg.norm(np.diff(p, axis=0), axis=-1)
        uniq, path, moving = int(np.unique(np.round(p, 3), axis=0).shape[0]), float(d.sum()), int((d > 1e-6).sum())
        head_path = float(np.linalg.norm(np.diff(hp, axis=0), axis=-1).sum())
        head_uniq = int(np.unique(np.round(hp, 2), axis=0).shape[0])
        head_ang = float(np.degrees(np.arccos(np.clip(hf @ hf[0], -1.0, 1.0))).max())
        batch_div = (float(np.linalg.norm(snap_mm.reshape(bsz, -1)[:, None] - snap_mm.reshape(bsz, -1)[None],
                                          axis=-1)[np.triu_indices(bsz, 1)].mean()) if bsz > 1 else float("nan"))

        texts, flow_texts, text_err = [], [], ""
        if self.probe_text and hasattr(model, "text_head"):
            n = min(self.probe_text_items, bsz)
            keep = torch.cat([lat[:n], out["surface_desc"][:n].expand(n, -1, -1)], 1)
            try:
                texts = model.text_head.generate_from_prefix(
                    model.text_head.resampler(keep).to(dtype=model.text_head.lm_dtype()), max_new_tokens=24)
                jc = lat[:n].mean(dim=1).unsqueeze(1) + model.text_slot_emb
                xf = solve_flow_probe(model, jc, self.probe_flow_steps, 555)
                flow_texts = model.text_head.generate_from_prefix(
                    (xf * model.text_head.emb_rms).to(dtype=model.text_head.lm_dtype()), max_new_tokens=24)
            except Exception as e:
                text_err = f"{type(e).__name__}: {e}"

        flags = []
        if uniq <= 2 or path < 1.0: flags.append("TRAJ_STATIC")
        if noise_gap < 1.0: flags.append("NOISE_IGNORED")
        if miss > 0.5: flags.append("RAY_MOSTLY_MISS")
        if lat_std < 0.25 or live < max(1, D // 2): flags.append("LATENT_COLLAPSE")
        if bsz > 1 and np.isfinite(batch_div) and batch_div < 1.0: flags.append("BATCH_IDENTICAL")
        if head_path < 1.0 or head_uniq <= 2: flags.append("HEAD_STATIC")
        if len(texts) >= 2 and len(set(texts)) == 1: flags.append("TEXT_REPEAT")
        if text_err: flags.append("TEXT_ERROR")

        keys = ("loss", "pos_loss", "ang_loss", "eye_ang_deg", "head_ang_deg", "head_pos_loss",
                "miss_loss", "miss_rate", "traj_flow_loss", "text_flow_loss", "text_loss",
                "jepa_loss", "vicreg_var", "text_active_count")
        self.print(f"\n[probe {tag}] " + "-" * 60)
        self.print("  " + " ".join(f"{k}={float(v):.3g}" for k, v in mets.items() if k in keys))
        self.print(f"  latent : std={lat_std:.3f} live={live}/{D} time_std={lat.std(dim=1).mean():.3f} "
                   f"batch_std={lat.mean(1).std(0).mean():.3f}")
        self.print(f"  gaze   : uniq={uniq}/{len(p)} path={path:.1f}mm moving={moving}/{len(d)} miss={miss:.2f}")
        self.print(f"  HEAD   : path={head_path:.1f}mm uniq={head_uniq}/{len(hp)} max_angle={head_ang:.1f}deg")
        self.print(f"  noise-sens={noise_gap:.2f}mm  batch-div={batch_div:.2f}mm")
        for i, t in enumerate(texts): self.print(f"  text[{i}] : {t}")
        for i, t in enumerate(flow_texts): self.print(f"  flow[{i}] : {t}")
        if text_err: self.print(f"  text ERR : {text_err}")
        self.print(f"  FLAGS  : {' '.join(flags) if flags else 'OK'}")
        self.print("-" * 72, flush=True)

    def on_validation_epoch_start(self):
        self._val.clear()

    def training_step(self, batch, batch_idx):
        loss, metrics = self._losses(self.model(batch), batch)
        for k, v in metrics.items():
            self.log(f"train/{k}", v, on_step=False, on_epoch=True, prog_bar=(k == "loss"),
                     batch_size=batch["ctx_x"].size(0))
        return loss

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        self.model.update_ema_target()
        if self.probe_every_n_steps > 0 and self.global_step % self.probe_every_n_steps == 0:
            self._probe_collapse(batch, tag=f"step={self.global_step} ep={self.current_epoch}")

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> None:
        if self._probe_val_batch is None:
            self._probe_val_batch = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                                     for k, v in batch.items()}
        out = self.model(batch)
        _, metrics = self._losses(out, batch)
        for k, v in metrics.items():
            self.log(f"val/{k}", v, on_step=False, on_epoch=True, prog_bar=(k == "loss"),
                     batch_size=batch["ctx_x"].size(0))
        r = batch["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
        c = batch["bbox_center"].unsqueeze(1)
        self._val.append({"p": (out["snapped_pos_norm"] * r + c).detach().float().cpu(),
                          "g": batch["fut_pos_mm"].float().cpu(),
                          "pf": torch.sigmoid(out["fix_logits"]).detach().float().cpu(),
                          "gf": batch["fut_fixation"].float().cpu(),
                          "hp": (out["head_pos_norm"] * r + c).detach().float().cpu(),
                          "hg": (batch["fut_kin"][..., 18:21] * r + c).float().cpu(),
                          "miss": out["miss_prob"].detach().float().cpu()})

    def on_validation_epoch_end(self):
        if not self._val:
            return
        from training.eval_horizons import compute_horizon_metrics
        m = compute_horizon_metrics(torch.cat([x["p"] for x in self._val]),
                                    torch.cat([x["g"] for x in self._val]),
                                    torch.cat([x["pf"] for x in self._val]),
                                    torch.cat([x["gf"] for x in self._val]),
                                    target_hz=self.target_hz)
        hp_err = torch.norm(torch.cat([x["hp"] for x in self._val]) - torch.cat([x["hg"] for x in self._val]), dim=-1)
        m["head_ade_0.50s_mm"] = round(float(hp_err.mean()), 4)
        m["miss_rate"] = round(float(torch.cat([x["miss"] for x in self._val]).mean()), 4)
        self._val.clear()
        for name, v in m.items():
            self.log(f"val/{name}", v, on_step=False, on_epoch=True, prog_bar=(name == "fde_0.50s_mm"))
        if self._probe_val_batch is not None:
            self._probe_collapse(self._probe_val_batch, tag=f"VAL ep={self.current_epoch}")

    def configure_optimizers(self):
        opt = torch.optim.AdamW([p for p in self.parameters() if p.requires_grad],
                                lr=self.lr, weight_decay=self.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(self.trainer.max_epochs or 1)),
                                                         eta_min=self.lr * 0.05)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


def solve_flow_probe(model, jc, nfs, seed):
    from models.trajectory_jepa import solve_flow
    return solve_flow(model.text_flow, jc, model.text_head.lm_hidden, nfs, seed)


def main():
    setup_crash_logger(run_name="train_jepa")
    cfg = KinematicsConfig()
    ap = argparse.ArgumentParser(description="Train raycast flow-matching JEPA + frozen Qwen.")
    ap.add_argument("--version", default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    ap.add_argument("--model", default="jepa_text")
    ap.add_argument("--ptv3_backbone", default="ptv3_sonata",
                    choices=["ptv3_sonata", "ptv3_concerto", "ptv3_utonia"])
    ap.add_argument("--no_ptv3", action="store_true")
    ap.add_argument("--unfreeze_ptv3", action="store_true")
    ap.add_argument("--split_by", default="utterance", choices=["utterance", "object"])
    ap.add_argument("--val_object_ids", nargs="*", default=None)
    ap.add_argument("--test_object_ids", nargs="*", default=None)
    ap.add_argument("--val_object_ratio", type=float, default=0.25)
    ap.add_argument("--embedder_model", default="intfloat/multilingual-e5-large")
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--context_sec", type=float, default=1.0)
    ap.add_argument("--horizon_sec", type=float, default=0.5)
    ap.add_argument("--stride_sec", type=float, default=0.5)
    ap.add_argument("--speech_dropout", type=float, default=0.5)
    ap.add_argument("--text_weight", type=float, default=1.0)
    ap.add_argument("--flow_weight", type=float, default=5.0)
    ap.add_argument("--pos_weight", type=float, default=2.0)
    ap.add_argument("--dir_weight", type=float, default=2.0)
    ap.add_argument("--jepa_weight", type=float, default=0.3)
    ap.add_argument("--head_pos_weight", type=float, default=2.0)
    ap.add_argument("--miss_weight", type=float, default=3.0)
    ap.add_argument("--n_flow_steps", type=int, default=16)
    ap.add_argument("--val_spoken_ratio", type=float, default=0.15)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ema_decay", type=float, default=0.996)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_dir", type=Path, default=Path("runs/stage6_raycast_jepa"))
    ap.add_argument("--probe_every", type=int, default=250)
    ap.add_argument("--probe_steps", type=int, default=90)
    ap.add_argument("--no_probe_text", action="store_true")
    args = ap.parse_args()

    pl.seed_everything(args.seed, workers=True)
    cfg = KinematicsConfig(dataset_version=args.version)
    splits = build_dataset_splits(cfg, args.split_by, args.val_spoken_ratio, args.val_object_ids,
                                  args.test_object_ids, args.val_object_ratio, args.seed, True)
    if not splits["train"]:
        raise RuntimeError("No training records")
    embedder = UtteranceEmbedder(args.embedder_model, cfg.processed_root / "utterance_emb_cache")
    common = dict(target_hz=cfg.target_hz, context_sec=args.context_sec, horizon_sec=args.horizon_sec,
                  stride_sec=args.stride_sec, global_pts=GLOBAL_PTS, foveal_pts=FOVEAL_PTS,
                  spatial_sigma_mm=cfg.hololens_2_spatial_error_mm, seed=args.seed)
    train_ds = JomonGazeSequenceDataset(splits["train"], embedder,
                                        speech_dropout_prob=args.speech_dropout, is_train=True, **common)
    val_rec = splits["val_spoken"] or splits["test"]
    if not val_rec:
        raise RuntimeError("No validation records")
    val_ds = JomonGazeSequenceDataset(val_rec, embedder, speech_dropout_prob=0.0, is_train=False, **common)
    lk = dict(batch_size=args.batch_size, num_workers=args.num_workers,
              pin_memory=torch.cuda.is_available(), collate_fn=collate_gaze_windows)
    train_loader = DataLoader(train_ds, shuffle=True, **lk)
    val_loader = DataLoader(val_ds, shuffle=False, **lk)

    lit = GazeTrajectoryLightningModule(
        model_name=args.model, ctx_input_dim=int(train_ds[0]["ctx_x"].shape[-1]),
        speech_dim=train_ds.speech_dim, context_len=train_ds.ctx_len, horizon_len=train_ds.fut_len,
        target_hz=cfg.target_hz, d_model=args.d_model, n_heads=args.n_heads, dropout=args.dropout,
        ema_decay=args.ema_decay, ptv3_backbone=args.ptv3_backbone, use_ptv3=not args.no_ptv3,
        unfreeze_ptv3=args.unfreeze_ptv3, n_flow_steps=args.n_flow_steps,
        slm_model_name=args.slm_model, slm_use_lora=False, lr=args.lr, weight_decay=args.weight_decay,
        pos_weight=args.pos_weight, dir_weight=args.dir_weight, jepa_weight=args.jepa_weight,
        text_weight=args.text_weight, flow_weight=args.flow_weight,
        head_pos_weight=args.head_pos_weight, miss_weight=args.miss_weight,
        embedder_model=args.embedder_model, probe_every_n_steps=args.probe_every,
        probe_rollout_steps=args.probe_steps, probe_text=not args.no_probe_text)
    run_dir = args.save_dir / f"{args.version}_{args.model}_{args.ptv3_backbone}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ModelCheckpoint(
        dirpath=run_dir / "checkpoints", 
        filename="{epoch:02d}-{val_fde_0.50s_mm:.2f}",
        monitor="val/fde_0.50s_mm", 
        mode="min", 
        save_top_k=3,
        save_last=True
    )
    trainer = pl.Trainer(max_epochs=args.max_epochs,
                         accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
                         precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
                         callbacks=[ckpt, LearningRateMonitor(logging_interval="epoch")],
                         default_root_dir=str(run_dir), gradient_clip_val=1.0, log_every_n_steps=10)
    trainer.fit(lit, train_loader, val_loader)
    (run_dir / "training_summary.json").write_text(json.dumps({
        "model": args.model, "version": args.version, "split_by": args.split_by,
        "best_checkpoint": ckpt.best_model_path, "train_windows": len(train_ds),
        "val_windows": len(val_ds), "dropout_skipped_windows": train_ds.num_dropout_skipped,
        "speech_dim": train_ds.speech_dim, "embedder_model": args.embedder_model,
        "foveal_pts": FOVEAL_PTS, "global_pts": GLOBAL_PTS,
        "flow_matching": True, "lora": False, "raycast_gaze": True, "head_pose_generated": True,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()