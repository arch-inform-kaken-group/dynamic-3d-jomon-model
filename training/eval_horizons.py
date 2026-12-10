"""Phase-aware evaluation for JEPA v2."""
import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from config import KinematicsConfig
from models.sequence_dataset import (
    GLOBAL_PTS, FOVEAL_PTS, JomonGazeSequenceDataset, UtteranceEmbedder,
    build_dataset_splits, collate_gaze_windows, load_embedder_for_checkpoint,
    strip_speech_conditioning,
)
from models.text_heads import banned_word_rate, content_word_rate
from models.trajectory_jepa import SurfaceGroundedTrajectoryJEPA
from models.trajectory_jepa_text import (
    SurfaceGroundedTrajectoryJEPAWithText, compute_jepa_text_losses,
)

HORIZONS: Tuple[float, ...] = (0.25, 0.50, 1.00, 2.00, 5.00)
BACKBONE_HP = ("ctx_input_dim", "kin_dim", "speech_dim", "horizon_len", "context_len",
               "d_model", "n_heads", "dropout", "ema_decay", "ptv3_backbone", "use_ptv3",
               "n_flow_steps", "dt", "k_sample_train", "k_sample_eval", "grad_checkpoint",
               "head_drag", "head_v_max_mm_s", "detach_every_chunks", "log_teacher_gap",
               "global_pts", "foveal_pts", "ctx_jitter", "feedback_noise")
TEXT_HP = ("slm_model_name", "max_text_len", "num_text_latents", "use_text_flow", "feedback_noise")

def _f1(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    if d <= 0:
        return 1.0 if (tp + fp + fn) == 0 else 0.0
    return float(2 * tp / d)

def compute_horizon_metrics(pred_pos_mm: torch.Tensor, gt_pos_mm: torch.Tensor,
                            pred_fix_prob: torch.Tensor, gt_fix: torch.Tensor,
                            target_hz: float = 30.0, horizons_sec: Sequence[float] = HORIZONS,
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
        tp = float(((pf[:, :k] == 1) & (gf[:, :k] == 1)).sum())
        fp = float(((pf[:, :k] == 1) & (gf[:, :k] == 0)).sum())
        fn = float(((pf[:, :k] == 0) & (gf[:, :k] == 1)).sum())
        out[f"fix_f1_{tag}"] = round(_f1(tp, fp, fn), 4)
    return out

def compute_head_metrics(head_pos_mm: np.ndarray, gt_head_mm: np.ndarray,
                         head_vel_norm: torch.Tensor, radius_mm: float,
                         head_fwd: np.ndarray) -> Dict[str, float]:
    speed = head_vel_norm.detach().float().cpu().numpy() * radius_mm
    drift = np.linalg.norm(head_pos_mm - gt_head_mm[0], axis=-1)
    hf = head_fwd / (np.linalg.norm(head_fwd, axis=-1, keepdims=True) + 1e-8)
    cos = np.clip(hf @ hf[0], -1.0, 1.0)
    return {
        "head_ade_mm": round(float(np.linalg.norm(head_pos_mm - gt_head_mm, axis=-1).mean()), 4),
        "head_path_mm": round(float(np.linalg.norm(np.diff(head_pos_mm, axis=0), axis=-1).sum()), 4),
        "head_speed_p95_mm": round(float(np.quantile(np.linalg.norm(speed, axis=-1), 0.95)), 3),
        "head_speed_max_mm": round(float(np.linalg.norm(speed, axis=-1).max()), 3),
        "head_drift_mm": round(float(drift.max()), 3),
        "head_max_angle_deg": round(float(np.degrees(np.arccos(cos)).max()), 2),
    }

def compute_onset_metrics(logits: torch.Tensor, labels: torch.Tensor,
                          thresh: float = 0.5) -> Dict[str, float]:
    p = (torch.sigmoid(logits.detach().float()) > thresh)
    g = (labels.detach().float() > 0.5)
    tp = float((p & g).sum()); fp = float((p & ~g).sum()); fn = float((~p & g).sum())
    prec = tp / max(tp + fp, 1.0)
    rec = tp / max(tp + fn, 1.0)
    return {"onset_precision": round(prec, 4), "onset_recall": round(rec, 4),
            "onset_f1": round(_f1(tp, fp, fn), 4),
            "onset_pos_frac": round(float(g.float().mean()), 4),
            "onset_tp": tp, "onset_fp": fp, "onset_fn": fn}

def compute_text_metrics(texts: List[str]) -> Dict[str, float]:
    texts = [t for t in texts if t is not None]
    if not texts:
        return {"text_count": 0, "text_mean_chars": 0.0, "text_content_word_rate": 0.0,
                "text_banned_word_rate": 0.0, "text_repeat_rate": 0.0, "text_non_japanese_frac": 0.0}
    lens = [len(t) for t in texts]
    uniq = len(set(texts))
    nj = sum(0 if any(("\u3040" <= c <= "\u30ff") or ("\u4e00" <= c <= "\u9fff") for c in t) else 1
             for t in texts)
    return {"text_count": len(texts),
            "text_mean_chars": round(float(np.mean(lens)), 2),
            "text_min_chars": int(min(lens)), "text_max_chars": int(max(lens)),
            "text_content_word_rate": round(content_word_rate(texts), 4),
            "text_banned_word_rate": round(banned_word_rate(texts), 4),
            "text_repeat_rate": round(1.0 - uniq / len(texts), 4),
            "text_non_japanese_frac": round(nj / len(texts), 4)}

def chunk_drift(miss_prob: torch.Tensor, err_mm: torch.Tensor, chunk_len: int
                ) -> Dict[str, List[float]]:
    t = miss_prob.size(1)
    n = (t + chunk_len - 1) // chunk_len
    cm, ce = [], []
    for c in range(n):
        sl = slice(c * chunk_len, min((c + 1) * chunk_len, t))
        cm.append(round(float(miss_prob[:, sl].mean()), 4))
        ce.append(round(float(err_mm[:, sl].mean()), 3))
    rise = (len(cm) > 2 and cm[-1] - cm[0] > 0.10
            and all(b >= a - 1e-6 for a, b in zip(cm[:-1], cm[1:])))
    return {"per_chunk_miss": cm, "per_chunk_pos_err_mm": ce,
            "chunk_miss_monotonic_rise": bool(rise)}

def load_weights_into(model: torch.nn.Module, path: Path) -> Dict[str, Any]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != "jepa_v2":
        raise ValueError(f"{path} is not a jepa_v2 checkpoint; retrain with --phase a.")
    dst = "with_text" if hasattr(model, "text_head") else "backbone"
    sd = _remap(ckpt["model"], ckpt["model_kind"], dst)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed = ["text_head.lm."]
    if dst == "with_text" and str(ckpt.get("phase", "a")) == "a":
        allowed += ["text_head.", "text_flow.", "text_slot_emb", "pre_adapter."]
    bad_m = [k for k in missing if not any(k.startswith(p) for p in allowed)]
    bad_u = [k for k in unexpected if not k.startswith("text_head.lm.")]
    if bad_m or bad_u:
        raise RuntimeError(f"checkpoint incompatible: missing={bad_m[:8]} unexpected={bad_u[:8]}")
    return ckpt

def _filter_kwargs(cls, kw: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {p for p in inspect.signature(cls.__init__).parameters if p != "self"}
    out = {k: v for k, v in kw.items() if k in allowed}
    dropped = sorted(set(kw) - set(out))
    if dropped:
        print(f"[build_model] {cls.__name__} ignores hparams {dropped}", flush=True)
    return out

def build_model(hp: Dict[str, Any], kind: str, use_ptv3: Optional[bool] = None,
                slm_model_name: Optional[str] = None) -> torch.nn.Module:
    kw = {k: hp[k] for k in BACKBONE_HP if k in hp}
    if use_ptv3 is not None:
        kw["use_ptv3"] = bool(use_ptv3)
    if kind == "backbone":
        return SurfaceGroundedTrajectoryJEPA(**_filter_kwargs(SurfaceGroundedTrajectoryJEPA, kw))
    tkw = {k: hp[k] for k in TEXT_HP if k in hp}
    if slm_model_name:
        tkw["slm_model_name"] = slm_model_name
    return SurfaceGroundedTrajectoryJEPAWithText(
        **_filter_kwargs(SurfaceGroundedTrajectoryJEPAWithText, {**kw, **tkw}))

def _remap(sd: Dict[str, torch.Tensor], src: str, dst: str) -> Dict[str, torch.Tensor]:
    if src == dst:
        return dict(sd)
    if src == "backbone" and dst == "with_text":
        return {f"backbone.{k}": v for k, v in sd.items()}
    return {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}

def load_model_from_checkpoint(path: Path, device: Optional[torch.device] = None,
                               force_kind: Optional[str] = None,
                               phase: Optional[str] = None,
                               use_ptv3: Optional[bool] = None,
                               slm_model_name: Optional[str] = None
                               ) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != "jepa_v2":
        raise ValueError(f"{path} is not a jepa_v2 checkpoint.")
    hp = dict(ckpt["hparams"])
    src_kind = ckpt["model_kind"]
    kind = force_kind or src_kind
    model = build_model(hp, kind, use_ptv3, slm_model_name)
    sd = _remap(ckpt["model"], src_kind, kind)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed = ["text_head.lm."]
    ck_phase = str(ckpt.get("phase", "a"))
    if kind == "with_text" and ck_phase == "a":
        allowed += ["text_head.", "text_flow.", "text_slot_emb", "pre_adapter."]
    if use_ptv3 is not None and bool(use_ptv3) != bool(hp.get("use_ptv3", True)):
        allowed += ["surface_enc.ptv3_encoder.", "backbone.surface_enc.ptv3_encoder.",
                    "surface_enc.fuse_global.", "surface_enc.fuse_foveal.",
                    "backbone.surface_enc.fuse_global.", "backbone.surface_enc.fuse_foveal."]
    bad_missing = [k for k in missing if not any(k.startswith(p) for p in allowed)]
    bad_unexpected = [k for k in unexpected if not k.startswith("text_head.lm.")]
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"checkpoint incompatible: missing={bad_missing[:8]} "
                           f"unexpected={bad_unexpected[:8]}")
    if phase is not None and hasattr(model, "set_phase"):
        model.set_phase(phase)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(dev).eval(), ckpt

def _move(b: Dict[str, Any], dev) -> Dict[str, Any]:
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}

def _subset(ds, max_windows: int, seed: int = 0):
    idxs = list(range(len(ds)))
    if max_windows > 0 and len(idxs) > max_windows:
        idxs = sorted(np.random.default_rng(seed).choice(idxs, max_windows, replace=False).tolist())
    return Subset(ds, idxs)

@torch.no_grad()
def evaluate_trajectory(model, ds, device, batch_size: int = 4, max_windows: int = 256,
                        conditioning: str = "none", target_hz: float = 30.0,
                        chunk_len: int = 15, num_workers: int = 0,
                        loss_weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    bb = getattr(model, "backbone", model)
    bb.eval()
    dl = DataLoader(_subset(ds, max_windows), batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, collate_fn=collate_gaze_windows)
    recs: List[Dict[str, Any]] = []
    cm_sum: Dict[int, float] = {}
    ce_sum: Dict[int, float] = {}
    cn: Dict[int, int] = {}
    extra_sum: Dict[str, float] = {}
    n_seen = 0
    lw = dict(loss_weights or {})
    lw.pop("text_weight", None)          # text is always zero-weighted in trajectory eval
    for batch in dl:
        b = _move(strip_speech_conditioning(batch) if conditioning == "none" else batch, device)
        out = bb(b)
        z = torch.zeros((), device=device)
        out.update(text_loss=z, text_flow_loss=z.clone(), phase="a")
        _, mets = compute_jepa_text_losses(out, b, dt=1.0 / target_hz, text_weight=0.0, **lw)
        B, T, _ = out["gaze_hit_norm"].shape
        R = b["vessel_radius_mm"].reshape(-1)
        C = b["bbox_center"].unsqueeze(1)
        hit_mm = out["gaze_hit_norm"] * R[:, None, None] + C
        gt_mm = b["fut_pos_mm"]
        err = (hit_mm - gt_mm).norm(dim=-1)
        hp_mm = out["head_pos_norm"] * R[:, None, None] + C
        hg_mm = b["fut_kin"][..., 18:21] * R[:, None, None] + C
        nch = (T + chunk_len - 1) // chunk_len
        for c in range(nch):
            sl = slice(c * chunk_len, min((c + 1) * chunk_len, T))
            cm_sum[c] = cm_sum.get(c, 0.0) + float(out["miss_prob"][:, sl].sum())
            ce_sum[c] = ce_sum.get(c, 0.0) + float(err[:, sl].sum())
            cn[c] = cn.get(c, 0) + int(err[:, sl].numel())
        for k in ("tanh_saturation_frac", "head_cmd_clip_frac", "sample_teacher_gap_mm",
                  "sample_pos_err_mm", "teacher_pos_err_mm"):
            if k in out:
                extra_sum[k] = extra_sum.get(k, 0.0) + float(out[k]) * B
        n_seen += B
        for i in range(B):
            r = float(R[i])
            rec = {"vessel": b["vessel_base_id"][i], "session_key": b["session_key"][i]}
            rec.update(compute_horizon_metrics(hit_mm[i:i + 1], gt_mm[i:i + 1],
                                               torch.sigmoid(out["fix_logits"][i:i + 1]),
                                               b["fut_fixation"][i:i + 1], target_hz))
            rec.update(compute_head_metrics(hp_mm[i].cpu().numpy(), hg_mm[i].cpu().numpy(),
                                            out["head_vel_norm"][i], r,
                                            out["head_fwd"][i].cpu().numpy()))
            rec["miss_rate"] = round(float(out["miss_prob"][i].mean()), 4)
            p = hit_mm[i].cpu().numpy()
            rec["gaze_path_mm"] = round(float(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum()), 3)
            
            # Gaze path hit only
            keep = (out["miss_prob"][i, :, 0] <= 0.5).cpu().numpy()
            ph = p[keep]
            rec["gaze_path_hit_only_mm"] = round(
                float(np.linalg.norm(np.diff(ph, axis=0), axis=-1).sum()) if len(ph) > 1 else 0.0, 3)
            gg = gt_mm[i].cpu().numpy()
            rec["gt_gaze_path_mm"] = round(
                float(np.linalg.norm(np.diff(gg, axis=0), axis=-1).sum()), 3)
            
            # Head travel ratio
            gt_head_path = float(np.linalg.norm(np.diff(hg_mm[i].cpu().numpy(), axis=0), axis=-1).sum())
            rec["gt_head_path_mm"] = round(gt_head_path, 3)
            rec["head_travel_ratio"] = round(rec["head_path_mm"] / max(gt_head_path, 1.0), 4)

            eo = out.get("eye_orig_norm")
            if eo is not None:
                fk_i = b["fut_kin"][i]
                vp = (eo[i] - out["gaze_hit_norm"][i]).norm(dim=-1)
                vg = (fk_i[..., 12:15] - b["fut_pos_norm"][i]).norm(dim=-1)
                rec["view_dist_err_mm"] = round(float((vp - vg).abs().mean() * r), 3)
                rec["min_view_dist_mm"] = round(float(vp.min() * r), 3)
                rec["mean_view_dist_mm"] = round(float(vp.mean() * r), 3)
                rec["head_radial_err_mm"] = round(float(
                    (out["head_pos_norm"][i].norm(dim=-1) - fk_i[..., 18:21].norm(dim=-1)).abs().mean() * r), 3)
            rec.update(compute_onset_metrics(out["onset_logits"][i:i + 1], b["onset_labels"][i:i + 1]))
            rec["loss"] = float(mets["loss"])
            recs.append(rec)
    if not recs:
        raise RuntimeError("evaluate_trajectory produced no records")
    df = pd.DataFrame(recs)
    num = [c for c in df.columns if c not in ("vessel", "session_key")]
    overall = {c: round(float(df[c].mean()), 4) for c in num}
    tp, fp, fn = df.onset_tp.sum(), df.onset_fp.sum(), df.onset_fn.sum()
    prec, rec_ = tp / max(tp + fp, 1.0), tp / max(tp + fn, 1.0)
    overall.update({"onset_precision": round(float(prec), 4),
                    "onset_recall": round(float(rec_), 4),
                    "onset_f1": round(_f1(tp, fp, fn), 4)})
    for k, v in extra_sum.items():
        overall[k] = round(v / max(n_seen, 1), 4)
    drift = {"per_chunk_miss": [round(cm_sum[c] / max(cn[c], 1), 4) for c in sorted(cn)],
             "per_chunk_pos_err_mm": [round(ce_sum[c] / max(cn[c], 1), 3) for c in sorted(cn)]}
    cm = drift["per_chunk_miss"]
    drift["chunk_miss_monotonic_rise"] = bool(
        len(cm) > 2 and cm[-1] - cm[0] > 0.10 and all(b >= a - 1e-6 for a, b in zip(cm[:-1], cm[1:])))
    per_obj = df.groupby("vessel")[num].mean().round(4).reset_index()
    return {"num_windows": len(df), "conditioning": conditioning, "metrics": overall,
            "chunk_drift": drift, "per_object": per_obj}

@torch.no_grad()
def evaluate_utterance(model, ds, device, batch_size: int = 4, max_windows: int = 256,
                       num_workers: int = 0) -> Dict[str, Any]:
    if not hasattr(model, "text_head"):
        raise ValueError("evaluate_utterance requires the with_text model")
    model.eval()
    dl = DataLoader(_subset(ds, max_windows), batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, collate_fn=collate_gaze_windows)
    ce_sum, act, n = 0.0, 0.0, 0
    tp = fp = fn = 0.0
    pos_frac = 0.0
    for batch in dl:
        b = _move(batch, device)
        out = model(b)
        ce_sum += float(out["text_loss"]) * b["ctx_x"].size(0)
        act += float(out.get("text_active_count", 0.0))
        n += b["ctx_x"].size(0)
        if "onset_logits" in out:
            m = compute_onset_metrics(out["onset_logits"], b["onset_labels"])
            tp += m["onset_tp"]; fp += m["onset_fp"]; fn += m["onset_fn"]
            pos_frac += m["onset_pos_frac"] * b["ctx_x"].size(0)
    prec, rec_ = tp / max(tp + fp, 1.0), tp / max(tp + fn, 1.0)
    return {"num_windows": n, "text_ce": round(ce_sum / max(n, 1), 4),
            "text_active_count": act,
            "onset_precision": round(float(prec), 4), "onset_recall": round(float(rec_), 4),
            "onset_f1": round(_f1(tp, fp, fn), 4),
            "onset_pos_frac": round(pos_frac / max(n, 1), 4)}

@torch.no_grad()
def evaluate_generation(model, ds, device, n_items: int = 8, rollout_sec: float = 30.0,
                        target_hz: float = 30.0, n_flow_steps: int = 16,
                        text_source: str = "resampler", text_trigger: str = "onset",
                        onset_threshold: float = 0.60, conditioning: str = "none",
                        seed: int = 0) -> Dict[str, Any]:
    if not hasattr(model, "text_head"):
        raise ValueError("evaluate_generation requires the with_text model")
    model.eval()
    seen, idxs = set(), []
    for i, entry in enumerate(ds.window_index):
        v = ds.sessions[entry[0]]["vessel_base_id"]
        if v not in seen:
            seen.add(v); idxs.append(i)
        if len(idxs) >= n_items:
            break
    if not idxs:
        raise RuntimeError("evaluate_generation found no windows")
    texts: List[str] = []
    items: List[Dict[str, Any]] = []
    trig_total, gt_total = 0, 0
    for i in idxs:
        b = _move(strip_speech_conditioning(collate_gaze_windows([ds[i]]))
                  if conditioning == "none" else collate_gaze_windows([ds[i]]), device)
        si, s = ds.window_index[i][0], ds.window_index[i][1]
        sess = ds.sessions[si]
        t0 = float(sess["timestamp"][s + ds.ctx_len])
        out = model.rollout_autoregressive(
            b, steps=int(round(rollout_sec * target_hz)), dt=1.0 / target_hz,
            generate_text=True, n_flow_steps=n_flow_steps, seed=seed,
            text_source=text_source, text_trigger=text_trigger,
            onset_threshold=onset_threshold, save_both_texts=False)
        ts = [r["text"] for r in out["generated_texts_with_ts"]]
        texts.extend(ts)
        ntrig = int(out.get("onset_trigger_count", 0.0))
        ngt = sum(1 for u in sess["utterances"] if t0 <= u["start"] <= t0 + rollout_sec)
        trig_total += ntrig; gt_total += ngt
        R = float(b["vessel_radius_mm"][0])
        hit = out["gaze_hit_norm"][0].cpu().numpy() * R
        items.append({"session_key": b["session_key"][0],
                      "vessel": sess["vessel_base_id"],
                      "onset_trigger_count": ntrig, "gt_utterance_count": ngt,
                      "miss_rate": round(float(out["miss_prob"].mean()), 4),
                      "gaze_path_mm": round(float(np.linalg.norm(np.diff(hit, axis=0), axis=-1).sum()), 2),
                      "texts": ts,
                      "triggers": [{"t": r["timestamp_sec"], "trigger": r["trigger"]}
                                   for r in out["generated_texts_with_ts"]]})
    m = compute_text_metrics(texts)
    m.update({"onset_trigger_count": trig_total, "gt_utterance_count": gt_total,
              "trigger_rate_ratio": round(trig_total / max(gt_total, 1), 3)})
    return {"num_items": len(idxs), "metrics": m, "items": items}

def phase_a_gates(m: Dict[str, float]) -> Dict[str, bool]:
    ratio = (m.get("gaze_path_hit_only_mm", 0.0) / max(m.get("gt_gaze_path_mm", 1.0), 1.0))
    return {
        "miss_rate<0.25": m["miss_rate"] < 0.25,
        "head_speed_p95<300": m["head_speed_p95_mm"] < 300.0,
        "head_drift<500": m["head_drift_mm"] < 500.0,
        "tanh_sat<0.2": m.get("tanh_saturation_frac", 0.0) < 0.2,
        "abs_teacher_gap<15": abs(m.get("sample_teacher_gap_mm", 0.0)) < 15.0,
        "fde_0.50s<60": m["fde_0.50s_mm"] < 60.0,
        "path_ratio_0.5_2.0": 0.5 <= ratio <= 2.0
    }

def phase_b_gates(onset: Dict[str, float], text: Dict[str, float]) -> Dict[str, bool]:
    return {"onset_f1>0.55": onset["onset_f1"] > 0.55,
            "onset_precision>0.5": onset["onset_precision"] > 0.5,
            "onset_recall>0.5": onset["onset_recall"] > 0.5,
            "chars_15_40": 15.0 <= text["text_mean_chars"] <= 40.0,
            "content_word_rate>0.6": text["text_content_word_rate"] > 0.6,
            "repeat_rate<0.2": text["text_repeat_rate"] < 0.2,
            "no_non_japanese": text["text_non_japanese_frac"] == 0.0}

def make_dataset(records, emb, cfg, mode: str, horizon_sec: float, stride_sec: float,
                 is_train: bool, speech_dropout: float = 0.0, seed: int = 42,
                 spatial_sigma_mm: float = 8.0, context_sec: float = 1.0,
                 context_sec_range: Tuple[float, float] = (0.0, 0.0),
                 max_horizon_sec: float = 0.0, yaw_prob: float = 0.0,
                 window_jitter: bool = False):
    return JomonGazeSequenceDataset(
        records, emb, target_hz=cfg.target_hz, mode=mode, context_sec=context_sec,
        horizon_sec=horizon_sec, stride_sec=stride_sec, global_pts=GLOBAL_PTS,
        foveal_pts=FOVEAL_PTS, spatial_sigma_mm=spatial_sigma_mm,
        speech_dropout_prob=speech_dropout, is_train=is_train, seed=seed,
        context_sec_range=context_sec_range, max_horizon_sec=max_horizon_sec,
        yaw_prob=yaw_prob, window_jitter=window_jitter)

def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a jepa_v2 checkpoint.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--version", default="v1", choices=["raw", "v1", "v2"])
    ap.add_argument("--split_by", default="object", choices=["utterance", "object"])
    ap.add_argument("--val_object_ids", nargs="*", default=None)
    ap.add_argument("--test_object_ids", nargs="*", default=None)
    ap.add_argument("--val_object_ratio", type=float, default=0.25)
    ap.add_argument("--val_spoken_ratio", type=float, default=0.15)
    ap.add_argument("--horizon_sec", type=float, default=5.0)
    ap.add_argument("--stride_sec", type=float, default=2.0)
    ap.add_argument("--spatial_sigma_mm", type=float, default=8.0)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_windows", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--conditioning", default="none", choices=["none", "speech"])
    ap.add_argument("--generation_items", type=int, default=0)
    ap.add_argument("--rollout_sec", type=float, default=30.0)
    ap.add_argument("--text_trigger", default="onset", choices=["onset", "interval"])
    ap.add_argument("--report_object_split", action="store_true")
    ap.add_argument("--no_ptv3", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", type=Path, default=None)
    a = ap.parse_args()
    cfg = KinematicsConfig(dataset_version=a.version)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(
        a.checkpoint, dev, use_ptv3=(False if a.no_ptv3 else None))
    hp = ckpt["hparams"]
    emb = load_embedder_for_checkpoint(hp, cfg.processed_root / "utterance_emb_cache")
    splits = build_dataset_splits(cfg, a.split_by, a.val_spoken_ratio, a.val_object_ids,
                                  a.test_object_ids, a.val_object_ratio, a.seed, True)
    def run(records, tag):
        if not records:
            return {"num_records": 0}
        ds = make_dataset(records, emb, cfg, "trajectory", a.horizon_sec, a.stride_sec,
                          False, spatial_sigma_mm=a.spatial_sigma_mm, seed=a.seed)
        res = evaluate_trajectory(model, ds, dev, a.batch_size, a.max_windows,
                                  a.conditioning, cfg.target_hz, int(hp.get("horizon_len", 15)),
                                  a.num_workers)
        res["num_records"] = len(records)
        res["gates"] = phase_a_gates(res["metrics"])
        res["gate_pass"] = all(res["gates"].values())
        if a.generation_items > 0 and hasattr(model, "text_head"):
            res["generation"] = evaluate_generation(
                model, ds, dev, a.generation_items, a.rollout_sec, cfg.target_hz,
                int(hp.get("k_sample_eval", 16)), text_trigger=a.text_trigger,
                conditioning=a.conditioning)
        res["per_object"] = res["per_object"].to_dict(orient="records")
        print(f"[{tag}] miss={res['metrics']['miss_rate']:.3f} "
              f"fde0.5={res['metrics']['fde_0.50s_mm']:.2f} gate={res['gate_pass']}", flush=True)
        return res

    report = {"checkpoint": str(a.checkpoint), "format": ckpt["format"],
              "phase": ckpt.get("phase"), "stage": ckpt.get("stage"),
              "model_kind": ckpt["model_kind"], "epoch": ckpt.get("epoch"),
              "embedder_model": hp.get("embedder_model"),
              "spoken_val": run(splits["val_spoken"], "spoken_val"),
              "silent_test": run(splits["test"], "silent_test")}
    if a.report_object_split:
        osplits = build_dataset_splits(cfg, "object", a.val_spoken_ratio, a.val_object_ids,
                                       a.test_object_ids, a.val_object_ratio, a.seed, True)
        report["object_split_heldout"] = run(osplits["val_spoken"], "object_heldout")
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items()
                      if k in ("phase", "stage", "model_kind", "epoch")}, indent=2))

if __name__ == "__main__":
    main()