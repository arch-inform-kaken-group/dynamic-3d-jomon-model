"""Phase-aware JEPA v2.2 trainer (plain PyTorch) — VERBOSE LOGGING BUILD."""
import argparse
from functools import partial
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import KinematicsConfig
from models.sequence_dataset import (
    GLOBAL_PTS, FOVEAL_PTS, UtteranceEmbedder, build_dataset_splits, collate_gaze_windows,
    collate_variable_horizon,
)
from models.trajectory_jepa import SurfaceGroundedTrajectoryJEPA
from models.trajectory_jepa_text import (
    SurfaceGroundedTrajectoryJEPAWithText, compute_jepa_text_losses,
)
from training.eval_horizons import (
    evaluate_generation, evaluate_trajectory, evaluate_utterance, load_model_from_checkpoint,
    make_dataset, phase_a_gates, phase_b_gates, load_weights_into,
)

A_WEIGHTS = dict(pos_weight=2.0, dir_weight=3.0, fix_weight=0.5, jepa_weight=0.3,
                 speech_weight=0.0, text_weight=0.0, flow_weight=5.0, head_vel_weight=2.0,
                 head_pos_weight=1.5, head_env_weight=1.0, miss_weight=2.0, fovea_weight=1.0,
                 onset_weight=0.3, onset_pos_weight=8.0, text_flow_weight=0.0,
                 view_weight=2.0, radial_weight=1.0, shell_weight=2.0,
                 speed_weight=2.0, head_disp_weight=2.0, head_speed_weight=1.0,
                 hug_weight=2.0, hug_min_mm=150.0)

B_WEIGHTS = dict(pos_weight=0.0, dir_weight=0.0, fix_weight=0.0, jepa_weight=0.0,
                 speech_weight=0.0, text_weight=1.0, flow_weight=0.0, head_vel_weight=0.0,
                 head_pos_weight=0.0, head_env_weight=0.0, miss_weight=0.0, fovea_weight=0.0,
                 onset_weight=0.5, onset_pos_weight=8.0, text_flow_weight=0.0,
                 view_weight=0.0, radial_weight=0.0, shell_weight=0.0,
                 speed_weight=0.0, head_disp_weight=0.0, head_speed_weight=0.0,
                 hug_weight=0.0, hug_min_mm=150.0)

C_STAGES = [
    dict(stage=1, window=5.0,  stride=2.0, detach=2, lr_traj=1e-5, lr_text=3e-5, lr_onset=1e-4, epochs=4),
    dict(stage=2, window=10.0, stride=4.0, detach=2, lr_traj=1e-5, lr_text=3e-5, lr_onset=1e-4, epochs=4),
    dict(stage=3, window=20.0, stride=8.0, detach=4, lr_traj=5e-6, lr_text=2e-5, lr_onset=5e-5, epochs=4),
    dict(stage=4, window=30.0, stride=6.0, detach=4, lr_traj=5e-6, lr_text=2e-5, lr_onset=5e-5, epochs=3),
    dict(stage=5, window=45.0, stride=3.0, detach=8, lr_traj=2e-5, lr_text=4e-5, lr_onset=1.5e-4, epochs=3),
    dict(stage=6, window=50.0, stride=1.0, detach=8, lr_traj=1e-5, lr_text=3e-5, lr_onset=1e-4, epochs=2),
]

HUG_MIN_VIEW_MM = 150.0
RIG_ERR_MAX_MM = 120.0

STEP_METRIC_KEYS = (
    "pos_loss", "ang_loss", "miss_loss", "miss_rate", "traj_flow_loss",
    "head_vel_loss", "head_pos_loss", "head_env_loss", "view_loss", "radial_loss",
    "shell_loss", "fovea_loss", "fovea_nll", "fovea_sigma", "fovea_cover",
    "fix_loss", "jepa_loss", "onset_loss", "onset_precision", "onset_recall",
    "text_loss", "text_flow_loss", "text_active_count",
    "eye_ang_deg", "head_ang_deg", "view_dist_err_mm", "head_radial_err_mm",
    "min_view_dist_mm", "tanh_saturation_frac", "head_speed_p95_mm",
    "sample_teacher_gap_mm", "onset_f1", "head_disp_loss", "head_speed_loss",
    "speed_loss", "hug_loss"
)

def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"

def _move(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}

def _floats(d):
    return {k: (float(v.detach()) if torch.is_tensor(v) else float(v))
            for k, v in d.items() if isinstance(v, (int, float)) or torch.is_tensor(v)}

def _console(fh, msg: str) -> None:
    print(msg, flush=True)
    if fh is not None:
        fh.write(msg + "\n")
        fh.flush()

def _fmt_metrics(m: Dict[str, Any], per_line: int = 6) -> List[str]:
    keys = [k for k in sorted(m.keys()) if isinstance(m[k], (int, float))]
    out = []
    for i in range(0, len(keys), per_line):
        out.append("    " + "  ".join(
            f"{k}={m[k]:.4f}" if abs(m[k]) < 1e4 else f"{k}={m[k]:.3e}" for k in keys[i:i + per_line]))
    return out

def micro_batch_for(window_sec: float, requested: int, effective: int) -> Tuple[int, int]:
    if window_sec <= 10.0:
        mb = requested
    elif window_sec <= 20.0:
        mb = min(requested, 4)
    elif window_sec <= 40.0:
        mb = min(requested, 2)
    else:
        mb = 1
    mb = max(1, mb)
    return mb, max(1, int(round(effective / mb)))

def group_of(name: str) -> str:
    if "aux_head.onset_head" in name:
        return "onset"
    if "text_head.resampler" in name:
        return "text"
    if "pre_adapter" in name:
        return "adapter"
    if "desc_proj" in name:
        return "desc"
    if "text_flow" in name or "text_slot_emb" in name:
        return "text_flow"
    return "traj"

def build_param_groups(model, lrs: Dict[str, float]) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[torch.nn.Parameter]] = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            buckets.setdefault(group_of(n), []).append(p)
    out = []
    for g, ps in buckets.items():
        if ps:
            out.append({"params": ps, "lr": float(lrs.get(g, lrs["traj"])), "name": g})
    if not out:
        raise RuntimeError("No trainable parameters after phase freezing")
    return out

def save_checkpoint(path: Path, model, kind: str, phase: str, stage: int, epoch: int,
                    hp: Dict[str, Any], monitor: Dict[str, float],
                    metrics: Dict[str, Any], opt=None) -> None:
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
          if not k.startswith("text_head.lm.")}
    payload = {"format": "jepa_v2", "model_kind": kind, "phase": phase, "stage": stage,
               "epoch": epoch, "model": sd, "hparams": hp, "monitor": monitor,
               "metrics": metrics, "git_sha": git_sha()}
    if opt is not None:
        payload["optimizer"] = opt.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))

@torch.no_grad()
def _dump_sample(a, model, kind: str, phase: str, probe: Dict[str, Any], dev, hz: float,
                 opt_step: int, epoch: int, samp_fh, log_fh) -> None:
    if probe is None:
        return
    was = model.training
    model.eval()
    try:
        want_text = (kind == "with_text" and phase in ("b", "c"))
        if hasattr(model, "text_head"):
            out = model.rollout_autoregressive(
                probe, steps=int(round(5.0 * hz)), dt=1.0 / hz, generate_text=want_text,
                n_flow_steps=a.k_sample_eval, seed=1234, text_trigger="onset",
                save_both_texts=False)
        else:
            out = model.rollout_autoregressive(
                probe, steps=int(round(5.0 * hz)), dt=1.0 / hz,
                n_flow_steps=a.k_sample_eval, seed=1234)
        g = lambda k: float(out[k]) if k in out else None
        texts = [t["text"] for t in out.get("generated_texts_with_ts", [])][: a.sample_texts]
        rec = {"phase": phase, "stage": a.stage, "epoch": epoch, "opt_step": opt_step,
               "miss_rate": g("miss_prob_mean") if "miss_prob_mean" in out else float(out["miss_prob"].mean()),
               "gaze_path_mm": g("gaze_path_mm"), "head_speed_p95_mm": g("head_speed_p95_mm"),
               "head_drift_mm": g("head_drift_mm"), "tanh_sat": g("tanh_saturation_frac"),
               "view_mean_mm": (float(out["view_dist_mm"].mean()) if "view_dist_mm" in out else None),
               "view_min_mm": (float(out["min_view_dist_mm"]) if "min_view_dist_mm" in out else None),
               "onset_triggers": int(out.get("onset_trigger_count", 0.0)),
               "gt_text": next((s for s in probe.get("utterance_text", []) if s), ""),
               "texts": texts}
        samp_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        samp_fh.flush()
        head = (f"  [sample s{opt_step} ep{epoch}] miss={rec['miss_rate']:.2f} "
                f"path={rec['gaze_path_mm'] or 0:.0f}mm hp95={rec['head_speed_p95_mm'] or 0:.0f}mm/s "
                f"drift={rec['head_drift_mm'] or 0:.0f}mm sat={rec['tanh_sat'] or 0:.2f}")
        if rec["view_mean_mm"] is not None:
            head += f" view={rec['view_mean_mm']:.0f}/{rec['view_min_mm']:.0f}mm"
        lines = [head]
        for t in texts:
            lines.append(f"    gen: {t}")
        if rec["gt_text"]:
            lines.append(f"    gt : {rec['gt_text']}")
        _console(log_fh, "\n".join(lines))
    except Exception as e:
        _console(log_fh, f"  [sample s{opt_step} ep{epoch}] SKIPPED "
                         f"({type(e).__name__}: {str(e)[:160]})")
    finally:
        model.train(was)

@torch.no_grad()
def _mid_eval(a, model, phase: str, val_ds, dev, hz: float, opt_step: int, epoch: int,
              eval_fh, log_fh, weights: Dict[str, float]) -> None:
    was = model.training
    model.eval()
    try:
        if phase == "b":
            r = evaluate_utterance(model, val_ds, dev, a.val_batch, 96, 0)
            line = (f"  [mideval s{opt_step} ep{epoch}] text_ce={r['text_ce']:.3f} "
                    f"onset_f1={r['onset_f1']:.3f} prec={r['onset_precision']:.2f} "
                    f"rec={r['onset_recall']:.2f} pos_frac={r['onset_pos_frac']:.3f}")
            rec = {"scope": "mid", "phase": phase, "epoch": epoch, "opt_step": opt_step, "utterance": r}
        else:
            lw = {k: v for k, v in weights.items() if k != "text_weight"}
            r = evaluate_trajectory(model, val_ds, dev, a.val_batch, 96, "none", hz, 15, 0, loss_weights=lw)
            m = r["metrics"]
            line = (f"  [mideval s{opt_step} ep{epoch}] miss={m['miss_rate']:.3f} "
                    f"fde0.5={m['fde_0.50s_mm']:.1f} ade0.5={m['ade_0.50s_mm']:.1f} "
                    f"path={m.get('gaze_path_mm', 0):.0f}mm hp95={m.get('head_speed_p95_mm', 0):.0f} "
                    f"sat={m.get('tanh_saturation_frac', 0):.2f} "
                    f"gap={m.get('sample_teacher_gap_mm', 0):.1f}mm "
                    f"viewerr={m.get('view_dist_err_mm', 0):.1f}mm")
            rec = {"scope": "mid", "phase": phase, "epoch": epoch, "opt_step": opt_step, "metrics": m}
        eval_fh.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        eval_fh.flush()
        _console(log_fh, line)
    except Exception as e:
        _console(log_fh, f"  [mideval s{opt_step} ep{epoch}] SKIPPED "
                         f"({type(e).__name__}: {str(e)[:160]})")
    finally:
        model.train(was)

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train JEPA v2.2 (phase a/b/c, verbose logging).")
    ap.add_argument("--phase", default="a", choices=["a", "b", "c"])
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--version", default="v1", choices=["raw", "v1", "v2"])
    ap.add_argument("--split_by", default="object", choices=["utterance", "object"])
    ap.add_argument("--val_spoken_ratio", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=0, help="0 = phase/stage default")
    ap.add_argument("--batch", type=int, default=8, help="effective batch")
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--horizon_sec", type=float, default=5.0)
    ap.add_argument("--stride_sec", type=float, default=1.0)
    ap.add_argument("--horizons", default="2,3,5,8",
                    help="comma-sep batch horizons (s); each batch draws one (phase a/c)")
    ap.add_argument("--yaw_prob", type=float, default=0.5,
                    help="per-sample probability of discrete yaw-rotation augmentation")
    ap.add_argument("--no_window_jitter", action="store_true",
                    help="disable random window-start jitter in the trajectory index")
    ap.add_argument("--feedback_noise", type=float, default=0.01,
                    help="train-only noise scale injected into carried feedback context")
    ap.add_argument("--val_stride_sec", type=float, default=2.0)
    ap.add_argument("--spatial_sigma_mm", type=float, default=8.0)
    ap.add_argument("--speech_dropout", type=float, default=0.5)
    ap.add_argument("--k_sample", type=int, default=4)
    ap.add_argument("--k_sample_eval", type=int, default=16)
    ap.add_argument("--detach_every", type=int, default=2)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ema_decay", type=float, default=0.996)
    ap.add_argument("--ptv3_backbone", default="ptv3_sonata")
    ap.add_argument("--use_ptv3", action="store_true")
    ap.add_argument("--slm", action="store_true", help="build frozen Qwen (required for b/c)")
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--embedder_model", default="intfloat/multilingual-e5-large")
    ap.add_argument("--init_from", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--val_max_windows", type=int, default=256)
    ap.add_argument("--val_batch", type=int, default=4)
    ap.add_argument("--gen_items", type=int, default=8)
    ap.add_argument("--gen_rollout_sec", type=float, default=20.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=10, help="optimizer steps between step logs")
    ap.add_argument("--sample_every", type=int, default=50,
                    help="optimizer steps between free-running sample dumps (0=off)")
    ap.add_argument("--mid_eval_steps", type=int, default=300,
                    help="optimizer steps between mid-epoch evals (0=off)")
    ap.add_argument("--sample_texts", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--stop_on_gate", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/phase_a"))
    ap.add_argument("--clip", type=float, default=5.0, help="grad-norm clip")
    ap.add_argument("--warmup_steps", type=int, default=300)
    ap.add_argument("--context_range", default="1.0,3.0",
                    help="min,max context seconds; batches draw one length in between")
    ap.add_argument("--val_context_sec", type=float, default=2.0,
                    help="FIXED context for val/gen so epoch-to-epoch gates stay comparable")
    ap.add_argument("--ctx_jitter", type=float, default=0.002,
                    help="train-only context jitter; differenced 30x into vel, 900x into acc")
    return ap

def run_training(a) -> Dict[str, Any]:
    if a.phase in ("b", "c") and not a.slm:
        raise ValueError("Phase b/c require --slm (the frozen Qwen text head)")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    cfg = KinematicsConfig(dataset_version=a.version)
    a.out.mkdir(parents=True, exist_ok=True)
    log_fh = (a.out / "train_log.txt").open("a", encoding="utf-8")
    samp_fh = (a.out / "samples.jsonl").open("a", encoding="utf-8")
    eval_fh = (a.out / "eval_log.jsonl").open("a", encoding="utf-8")

    stage_cfg = C_STAGES[max(0, min(5, a.stage - 1))] if a.phase == "c" else None
    if stage_cfg is not None:
        a.horizon_sec = float(stage_cfg["window"])
        a.stride_sec = float(stage_cfg["stride"])
        a.detach_every = int(stage_cfg["detach"])
    epochs = a.epochs or (stage_cfg["epochs"] if stage_cfg else (10 if a.phase == "b" else 16))
    mode = "utterance" if a.phase == "b" else "trajectory"

    splits = build_dataset_splits(cfg, a.split_by, a.val_spoken_ratio, None, None, 0.25, a.seed, True)
    emb = UtteranceEmbedder(a.embedder_model, cfg.processed_root / "utterance_emb_cache")

    if mode == "trajectory":
        if a.phase == "c" and stage_cfg is not None:
            hz_list = tuple(sorted({round(stage_cfg["window"] * f, 2) for f in (0.4, 0.7, 1.0)}))
        else:
            hz_list = tuple(float(x) for x in str(a.horizons).split(",") if x.strip())
        max_h = max(hz_list)
    else:
        hz_list, max_h = None, 0.0

    # sized from the REAL indexed window (max_h), not the nominal horizon_sec
    mb, accum = micro_batch_for((max_h or a.horizon_sec) if mode == "trajectory" else 0.5,
                                a.micro_batch, a.batch)

    ctx_lo, ctx_hi = (float(x) for x in str(a.context_range).split(",")) if a.context_range else (0.0, 0.0)
    
    train_ds = make_dataset(splits["train"], emb, cfg, mode, max_h or a.horizon_sec, a.stride_sec,
                            True, a.speech_dropout, a.seed, a.spatial_sigma_mm,
                            context_sec=ctx_hi, context_sec_range=(ctx_lo, ctx_hi),
                            max_horizon_sec=max_h, yaw_prob=a.yaw_prob,
                            window_jitter=not a.no_window_jitter)
    val_records = splits["val_spoken"] or splits["test"]
    val_ds = make_dataset(val_records, emb, cfg, mode, a.horizon_sec, a.val_stride_sec,
                          False, 0.0, a.seed, a.spatial_sigma_mm,
                          context_sec=a.val_context_sec)
    gen_ds = (make_dataset(val_records, emb, cfg, "trajectory", 5.0, 4.0, False, 0.0,
                           a.seed, a.spatial_sigma_mm, context_sec=a.val_context_sec) 
              if a.phase == "b" else val_ds)

    C = int(train_ds[0]["ctx_x"].shape[-1])
    hz_i = int(round(cfg.target_hz))
    ctx_choices = tuple(int(round(s * hz_i)) for s in (1.0, 1.5, 2.0, 2.5, 3.0))
    train_collate = (partial(collate_variable_horizon, horizons=hz_list, hz=cfg.target_hz,
                             ctx_choices=ctx_choices, ctx_min_frames=train_ds.ctx_min_frames)
                     if hz_list else collate_gaze_windows)
    dl = DataLoader(train_ds, batch_size=mb, shuffle=True, drop_last=True,
                    num_workers=a.num_workers, collate_fn=train_collate,
                    persistent_workers=a.num_workers > 0,
                    pin_memory=(dev.type == "cuda"))
    iters_per_epoch = len(dl)

    kind = "backbone" if (a.phase == "a" and not a.slm) else "with_text"
    hp = dict(ctx_input_dim=C, kin_dim=27, speech_dim=train_ds.speech_dim,
              horizon_len=15, context_len=train_ds.ctx_len, d_model=a.d_model,
              n_heads=a.n_heads, dropout=a.dropout, ema_decay=a.ema_decay,
              ptv3_backbone=a.ptv3_backbone, use_ptv3=bool(a.use_ptv3), n_flow_steps=a.k_sample_eval,
              dt=1.0 / cfg.target_hz, k_sample_train=a.k_sample, k_sample_eval=a.k_sample_eval,
              grad_checkpoint=True, head_drag=0.85, head_v_max_mm_s=250.0,
              detach_every_chunks=a.detach_every, log_teacher_gap=True,
              global_pts=GLOBAL_PTS, foveal_pts=FOVEAL_PTS, use_text_flow=False,
              slm_model_name=a.slm_model, max_text_len=256, num_text_latents=16,
              embedder_model=a.embedder_model, target_hz=cfg.target_hz,
              spatial_sigma_mm=a.spatial_sigma_mm, feedback_noise=a.feedback_noise,
              ctx_jitter=a.ctx_jitter)

    if kind == "backbone":
        model = SurfaceGroundedTrajectoryJEPA(**{k: hp[k] for k in (
            "ctx_input_dim", "kin_dim", "speech_dim", "horizon_len", "context_len", "d_model",
            "n_heads", "dropout", "ema_decay", "ptv3_backbone", "use_ptv3", "n_flow_steps", "dt",
            "k_sample_train", "k_sample_eval", "grad_checkpoint", "head_drag", "head_v_max_mm_s",
            "detach_every_chunks", "log_teacher_gap", "global_pts", "foveal_pts",
            "feedback_noise", "ctx_jitter")}).to(dev)
    else:
        model = SurfaceGroundedTrajectoryJEPAWithText(
            **{k: hp[k] for k in (
                "ctx_input_dim", "kin_dim", "speech_dim", "horizon_len", "context_len", "d_model",
                "n_heads", "dropout", "ema_decay", "ptv3_backbone", "use_ptv3", "n_flow_steps",
                "slm_model_name", "max_text_len", "num_text_latents", "dt", "k_sample_train",
                "k_sample_eval", "grad_checkpoint", "detach_every_chunks", "use_text_flow",
                "global_pts", "foveal_pts", "feedback_noise")}).to(dev)
        model.set_phase(a.phase)

    start_epoch = 1
    src = a.resume or a.init_from
    if src is not None:
        ck = load_weights_into(model, src)
        _console(log_fh, f"[init] loaded {src} (phase={ck.get('phase')}, epoch={ck.get('epoch')})")

    model.train()
    if a.phase == "a":
        lrs = {"traj": a.lr, "onset": a.lr}
        weights = dict(A_WEIGHTS)
    elif a.phase == "b":
        lrs = {"traj": 3e-5, "text": 5e-5, "adapter": 3e-5, "onset": 1e-4, "desc": 3e-5}
        weights = dict(B_WEIGHTS)
    else:
        lrs = {"traj": stage_cfg["lr_traj"], "text": stage_cfg["lr_text"],
               "adapter": stage_cfg["lr_text"], "onset": stage_cfg["lr_onset"],
               "desc": stage_cfg["lr_traj"]}
        weights = dict(A_WEIGHTS)
        weights.update(speech_weight=0.2,
                       text_weight={1: 0.3, 2: 0.6, 3: 1.0}.get(a.stage, 1.0))

    groups = build_param_groups(model, lrs)
    trainable = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    if a.resume is not None:
        ck = torch.load(str(a.resume), map_location="cpu", weights_only=False)
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
            start_epoch = int(ck.get("epoch", 0)) + 1

    total_opt = max(1, math.ceil(iters_per_epoch / accum) * epochs)
    warm = min(a.warmup_steps, max(20, total_opt // 5))
    def _lr_lambda(s: int) -> float:
        if warm > 0 and s < warm:
            return float(s + 1) / float(warm)
        p = (s - warm) / max(1, total_opt - warm)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    _console(log_fh, "=" * 100)
    _console(log_fh, f"[run] phase={a.phase} stage={a.stage} kind={kind} mode={mode} "
                     f"window={a.horizon_sec}s stride={a.stride_sec}s ctx={train_ds.ctx_len}f")
    _console(log_fh, f"[data] train_windows={len(train_ds)} val_windows={len(val_ds)} "
                     f"cloud={GLOBAL_PTS}+{FOVEAL_PTS} ctx_dim={C}")
    _console(log_fh, f"[sched] micro_batch={mb} accum={accum} effective={a.batch} "
                     f"iters/epoch={iters_per_epoch} total_opt_steps={total_opt} epochs={epochs}")
    _console(log_fh, f"[log] log_every={a.log_every} sample_every={a.sample_every} "
                     f"mid_eval_steps={a.mid_eval_steps}")
    for g in groups:
        _console(log_fh, f"[params] {g['name']:>8}: {sum(p.numel() for p in g['params']):>9,} lr={g['lr']:.2e}")
    _console(log_fh, f"[weights] {weights}")
    _eff_yaw = a.yaw_prob if mode == "trajectory" else 0.0
    _eff_jit = (not a.no_window_jitter) if mode == "trajectory" else "onset-anchored 0/5/10f"
    _eff_fb = a.feedback_noise if mode == "trajectory" else 0.0
    _eff_hor = list(hz_list) if hz_list else [round(train_ds.fut_len / cfg.target_hz, 2)]
    _console(log_fh, f"[diversity] mode={mode} horizons={_eff_hor} "
                     f"context={ctx_lo}-{ctx_hi}s choices={list(ctx_choices)} "
                     f"yaw_prob={_eff_yaw} window_jitter={_eff_jit} "
                     f"feedback_noise={_eff_fb} ctx_jitter={a.ctx_jitter} "
                     f"train_windows={len(train_ds)}")
    _console(log_fh, "=" * 100)

    (a.out / "config.json").write_text(json.dumps(
        {**vars(a), "epochs": epochs, "micro_batch": mb, "accum": accum, "lrs": lrs,
         "weights": weights, "hparams": hp, "model_kind": kind, "git_sha": git_sha(),
         "train_windows": len(train_ds), "val_windows": len(val_ds),
         "iters_per_epoch": iters_per_epoch, "total_opt_steps": total_opt},
        indent=2, default=str), encoding="utf-8")

    step_log = open(a.out / "metrics_step.jsonl", "a", encoding="utf-8")
    epoch_metrics: Dict[str, Any] = {}
    top: List[Tuple[Tuple[float, float], int, Dict[str, float]]] = []
    entry_fde: Optional[float] = None
    best_path, best_monitor = None, None
    opt_step, gnorm = 0, 0.0
    gates: Dict[str, bool] = {}
    gate_pass = False
    probe_b: Optional[Dict[str, Any]] = None
    tag = f"{a.phase}/{a.stage}"

    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.perf_counter()
        run_loss, run_n = 0.0, 0
        recent: List[float] = []
        model.train()
        
        # Origin teacher curriculum
        bb = getattr(model, "backbone", model)
        if a.phase == "a":
            bb.origin_teacher_prob = max(0.0, 1.0 - (epoch - 1) / max(1, epochs - 1))
        else:
            bb.origin_teacher_prob = 0.0
        _console(log_fh, f"-- [ep{epoch}] start ({iters_per_epoch} iters, ~{iters_per_epoch // max(accum,1)} opt steps) origin_teacher_prob={bb.origin_teacher_prob:.2f}")
        
        for it, batch in enumerate(dl):
            t0 = time.perf_counter()
            b = _move(batch, dev)
            if probe_b is None:
                probe_b = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16 and dev.type == "cuda"):
                out = model(b)
            out = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                   for k, v in out.items()}
            if kind == "backbone":
                z = torch.zeros((), device=dev)
                out.update(text_loss=z, text_flow_loss=z.clone(), phase="a")
            loss, mets = compute_jepa_text_losses(out, b, dt=1.0 / cfg.target_hz, **weights)
            (loss / accum).backward()
            lv = float(loss.detach())
            run_loss += lv
            run_n += 1
            recent.append(lv)
            recent = recent[-200:]
            if (it + 1) % accum == 0:
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, a.clip))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                model.update_ema_target()
                opt_step += 1
                lr0 = sched.get_last_lr()[0]
                ms = (time.perf_counter() - t0) * 1000.0
                gpu = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else 0.0
                if opt_step % a.log_every == 0:
                    fm = _floats(mets)
                    comp = " ".join(f"{k}={fm[k]:.3f}" for k in STEP_METRIC_KEYS
                                    if k in fm and abs(fm[k]) > 1e-8)
                    _console(log_fh,
                             f"[{tag} ep{epoch} {it + 1}/{iters_per_epoch} s{opt_step}/{total_opt}] "
                             f"loss={lv:.3f} ma={sum(recent) / len(recent):.3f} {comp} "
                             f"| gn={gnorm:.2f} lr={lr0:.2e} | {ms:.0f}ms gpu={gpu:.0f}MB")
                    step_log.write(json.dumps({
                        "phase": a.phase, "stage": a.stage, "epoch": epoch, "iter": it,
                        "opt_step": opt_step, "lr": lr0, "grad_norm": gnorm,
                        "step_ms": ms, "gpu_mem_mb": gpu, "loss": lv, **fm}) + "\n")
                    step_log.flush()
                if a.sample_every and opt_step % a.sample_every == 0:
                    _dump_sample(a, model, kind, a.phase, probe_b, dev, cfg.target_hz,
                                 opt_step, epoch, samp_fh, log_fh)
                if a.mid_eval_steps and opt_step % a.mid_eval_steps == 0:
                    _mid_eval(a, model, a.phase, val_ds, dev, cfg.target_hz,
                              opt_step, epoch, eval_fh, log_fh, weights)
                if a.max_steps and opt_step >= a.max_steps:
                    _console(log_fh, f"[stop] max_steps={a.max_steps} reached at ep{epoch}")
                    break
        if a.max_steps and opt_step >= a.max_steps:
            pass

        val: Dict[str, Any] = {}
        _console(log_fh, f"-- [ep{epoch}] train_loss={run_loss / max(run_n, 1):.4f} "
                         f"({time.perf_counter() - t_ep:.0f}s) · running validation …")
        if a.phase == "b":
            val["utterance"] = evaluate_utterance(model, val_ds, dev, a.val_batch, a.val_max_windows)
            val["generation"] = evaluate_generation(
                model, gen_ds, dev, a.gen_items, a.gen_rollout_sec, cfg.target_hz, a.k_sample_eval)
            gates = phase_b_gates(val["utterance"], val["generation"]["metrics"])
            monitor = {"monitor": -val["utterance"]["onset_f1"], "fde": 0.0}
            _console(log_fh, f"  [val utterance] {val['utterance']}")
            for ln in _fmt_metrics(val["generation"]["metrics"]):
                _console(log_fh, f"  [val gen]{ln}")
            for itm in val["generation"]["items"][: a.sample_texts]:
                tx = itm["texts"][0] if itm["texts"] else ""
                _console(log_fh, f"    [{itm['vessel']}] trig={itm['onset_trigger_count']}/"
                                 f"{itm['gt_utterance_count']} miss={itm['miss_rate']:.2f} :: {tx}")
        else:
            lw = {k: v for k, v in weights.items() if k != "text_weight"}
            traj = evaluate_trajectory(model, val_ds, dev, a.val_batch, a.val_max_windows,
                                       "none", cfg.target_hz, 15, 0, loss_weights=lw)
            val["trajectory"] = {k: v for k, v in traj.items() if k != "per_object"}
            traj["per_object"].to_csv(a.out / "per_object.csv", index=False)
            m = traj["metrics"]
            gates = dict(phase_a_gates(m))
            gates["view_dist_err<120mm"] = bool(m.get("view_dist_err_mm", 0.0) < RIG_ERR_MAX_MM)
            gates["head_radial_err<120mm"] = bool(m.get("head_radial_err_mm", 0.0) < RIG_ERR_MAX_MM)
            gates["no_surface_hug>150mm"] = bool(m.get("min_view_dist_mm", 0.0) > HUG_MIN_VIEW_MM)
            _console(log_fh, f"  [val trajectory] miss={m['miss_rate']:.3f} "
                             f"fde0.5={m['fde_0.50s_mm']:.2f} ade0.5={m['ade_0.50s_mm']:.2f} "
                             f"fde1.0={m['fde_1.00s_mm']:.2f} path={m.get('gaze_path_mm', 0):.0f}mm")
            for ln in _fmt_metrics(m):
                _console(log_fh, ln)
            po = traj["per_object"]
            if "miss_rate" in po.columns:
                worst = po.sort_values("miss_rate", ascending=False).head(3)
                _console(log_fh, "  worst-by-miss: " + ", ".join(
                    f"{row['vessel']}={row['miss_rate']:.2f}" for _, row in worst.iterrows()))
            if "fde_0.50s_mm" in po.columns:
                besto = po.sort_values("fde_0.50s_mm").head(3)
                _console(log_fh, "  best-by-fde0.5: " + ", ".join(
                    f"{row['vessel']}={row['fde_0.50s_mm']:.1f}mm" for _, row in besto.iterrows()))
            cd = traj["chunk_drift"]
            _console(log_fh, f"  chunk miss: {cd['per_chunk_miss']} "
                             f"err_mm: {cd['per_chunk_pos_err_mm']} "
                             f"monotonic_rise={cd['chunk_miss_monotonic_rise']}")
            if a.phase == "c":
                gen = evaluate_generation(model, gen_ds, dev, a.gen_items,
                                          min(a.gen_rollout_sec, a.horizon_sec),
                                          cfg.target_hz, a.k_sample_eval)
                val["generation"] = gen
                gates.update(phase_b_gates(traj["metrics"], gen["metrics"]))
                if entry_fde is None:
                    entry_fde = m["fde_0.50s_mm"]
                gates["fde_not_regressed_15pct"] = bool(m["fde_0.50s_mm"] <= entry_fde * 1.15)
                for ln in _fmt_metrics(gen["metrics"]):
                    _console(log_fh, f"  [val gen]{ln}")
                for itm in gen["items"][: a.sample_texts]:
                    tx = itm["texts"][0] if itm["texts"] else ""
                    _console(log_fh, f"    [{itm['vessel']}] trig={itm['onset_trigger_count']}/"
                                     f"{itm['gt_utterance_count']} :: {tx}")
            monitor = {"monitor": m["miss_rate"], "fde": m["fde_0.50s_mm"]}
        _dump_sample(a, model, kind, a.phase, probe_b, dev, cfg.target_hz,
                     opt_step, epoch, samp_fh, log_fh)
        gate_pass = all(bool(v) for v in gates.values())
        _console(log_fh, "  gates: " + "  ".join(
            f"{'PASS' if v else 'FAIL'}:{k}" for k, v in gates.items())
            + f"  => {'PASS' if gate_pass else 'FAIL'}")
        epoch_metrics[str(epoch)] = {
            "train_loss": run_loss / max(run_n, 1), "epoch_sec": time.perf_counter() - t_ep,
            "opt_steps": opt_step, "val": val, "gates": gates, "gate_pass": gate_pass}
        (a.out / "metrics_epoch.json").write_text(json.dumps(epoch_metrics, indent=2, default=float),
                                                  encoding="utf-8")
        (a.out / "val_report.json").write_text(json.dumps(
            {"epoch": epoch, "phase": a.phase, "stage": a.stage, **val}, indent=2, default=float),
            encoding="utf-8")
        (a.out / "gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
        eval_fh.write(json.dumps({"scope": "epoch", "phase": a.phase, "stage": a.stage,
                                  "epoch": epoch, "opt_step": opt_step,
                                  "train_loss": epoch_metrics[str(epoch)]["train_loss"],
                                  "val": val, "gates": gates},
                                 ensure_ascii=False, default=float) + "\n")
        eval_fh.flush()
        save_checkpoint(a.out / "checkpoints" / "last.pt", model, kind, a.phase, a.stage,
                        epoch, hp, monitor, epoch_metrics[str(epoch)], opt)
        key = (monitor["monitor"], monitor["fde"])
        top.append((key, epoch, monitor))
        top = sorted(top, key=lambda x: x[0])[:3]
        if best_monitor is None or key < best_monitor:
            best_monitor = key
            best_path = a.out / "checkpoints" / "best.pt"
            save_checkpoint(best_path, model, kind, a.phase, a.stage, epoch, hp, monitor,
                            epoch_metrics[str(epoch)], opt)
            _console(log_fh, f"  [ckpt] new best -> {best_path.name} monitor={key[0]:.4f} fde={key[1]:.2f}")
        save_checkpoint(a.out / "checkpoints" / f"ep{epoch:02d}_m{key[0]:.4f}.pt",
                        model, kind, a.phase, a.stage, epoch, hp, monitor, epoch_metrics[str(epoch)])
        keep = {f"ep{e:02d}_m{k[0]:.4f}.pt" for k, e, _ in top} | {"best.pt", "last.pt"}
        for p in (a.out / "checkpoints").glob("ep*_m*.pt"):
            if p.name not in keep:
                _console(log_fh, f"  [ckpt] prune {p.name}")
                p.unlink(missing_ok=True)
        _console(log_fh, f"-- [ep{epoch}] done loss={run_loss / max(run_n, 1):.3f} "
                         f"monitor={key[0]:.4f} fde={key[1]:.2f} gate={gate_pass} "
                         f"({time.perf_counter() - t_ep:.0f}s)")
        if a.stop_on_gate and gate_pass:
            _console(log_fh, "[gate] passed; stopping.")
            break
        if a.max_steps and opt_step >= a.max_steps:
            _console(log_fh, "[stop] max_steps reached; ending run.")
            break

    step_log.close()
    samp_fh.close()
    eval_fh.close()
    log_fh.close()
    return {"run_dir": str(a.out), "best_ckpt": str(best_path), "best_monitor": best_monitor,
            "epochs_run": len(epoch_metrics), "model_kind": kind, "phase": a.phase,
            "stage": a.stage, "gates": gates, "gate_pass": gate_pass}

def main() -> None:
    a = build_arg_parser().parse_args()
    print(json.dumps(run_training(a), indent=2, default=str))

if __name__ == "__main__":
    main()