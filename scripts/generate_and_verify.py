"""Generate a dashboard-compatible replay bundle for ALL artifacts (v2.2/v2.3 model API).

EXPORT
  One free-running rollout per object -> replays/*.json + items/<vessel>/*

HELD-OUT EVALUATION  (--eval_test_objects, default ON)
  Every participant session of cfg.val_vessel_ids (UD0411(83), SK0035(91)) is
  evaluated on ALL its windows, then aggregated:
      window -> session mean -> object mean -> MACRO mean over the test objects
  Session-level weighting: one participant = one vote, regardless of window count.

  Metrics per frame-aligned prediction:
    gaze vector cosine / angular error (deg)      sight dir AND eye->hit ray
    gaze 3D RMSE / MAE / median / p95 / per-axis  mm
    head 3D RMSE / MAE / p95 / drift              mm
    head-forward cosine / angular error           deg
    eye-origin 3D RMSE                            mm
    viewing-distance RMSE                         mm
    speed RMSE + Pearson correlation              mm/s
    path-length ratio, fixation F1/P/R, miss rate
    ADE / FDE @ 0.25 / 0.50 / 1.00 / 2.00 / 5.00 s
  Plus a long free-running rollout scope (30 s) for drift.

TEXT CONTRACT (export-time, no retraining)
  slash-joined candidates COMBINED with 、; Japanese-only whitelist;
  label preambles stripped; one sentence; <= --max_chars; top-K by onset prob.

Layout:
<bundle>/manifest.json  summary_table.json  verification.json
         replays/<combo>.json  replays/<combo>__item_NN.json
         items/<vessel>/{replay.json,metrics.json,texts.json,steps.csv}
         test_eval/{per_window.csv,per_session.csv,per_object.csv,rollouts.csv,summary.json}
"""
import argparse
import json
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", message=r".*repetition_penalty.*inputs_embeds.*")
warnings.filterwarnings("ignore", message=r".*no_repeat_ngram_size.*inputs_embeds.*")
warnings.filterwarnings("ignore", message=r".*torch_dtype.*")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import KinematicsConfig
from models.sequence_dataset import (
    GLOBAL_PTS, FOVEAL_PTS, build_dataset_splits, collate_gaze_windows,
    strip_speech_conditioning,
)
from models.text_heads import banned_word_rate, content_word_rate
from models.trajectory_jepa_text import compute_jepa_text_losses
from training.eval_horizons import (
    compute_head_metrics, compute_horizon_metrics, load_embedder_for_checkpoint,
    load_model_from_checkpoint, make_dataset,
)
from training.train_jepa import A_WEIGHTS

EVAL_WEIGHTS = {k: v for k, v in A_WEIGHTS.items() if k != "text_weight"}
EPS = 1e-8


# ============================================================ TEXT CONTRACT
_JA_ALLOWED = (
    "\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBF"
    "\u3005\u3006\u3002\u3001"
)
_NON_JA = re.compile(rf"[^{_JA_ALLOWED}]+")
_SLASH_SPLIT = re.compile(r"\s*[/／｜|]\s*")
_LABEL = re.compile(r"^\s*(文|回答|出力|答え|コメント|感想|説明)\s*[:：]\s*")
_WS = re.compile(r"\s+")


def clean_commentary(raw: str, max_chars: int = 96) -> Tuple[str, Dict[str, Any]]:
    src = "" if raw is None else str(raw)
    rep: Dict[str, Any] = {
        "raw_chars": len(src), "n_segments": 0, "slash_joined": False,
        "foreign_removed": 0, "label_stripped": False,
        "capped": False, "segments_dropped_by_cap": 0, "dropped": False,
    }
    if not src.strip():
        rep["dropped"] = True
        return "", rep
    first_line = src.strip().splitlines()[0]
    segments = _SLASH_SPLIT.split(first_line)
    rep["n_segments"] = len(segments)
    rep["slash_joined"] = len(segments) > 1
    parts: List[str] = []
    for seg in segments:
        s = seg.strip()
        if not s:
            continue
        if _LABEL.match(s):
            s = _LABEL.sub("", s)
            rep["label_stripped"] = True
        before = len(s)
        s = _NON_JA.sub("", s)
        rep["foreign_removed"] += before - len(s)
        s = _WS.sub("", s).rstrip("。").strip("、")
        if s:
            parts.append(s)
    if not parts:
        rep["dropped"] = True
        return "", rep
    keep: List[str] = []
    used = 0
    for p in parts:
        add = len(p) + (1 if keep else 0)
        if used + add + 1 > max_chars:
            break
        keep.append(p)
        used += add
    if not keep:
        keep = [parts[0][: max(1, max_chars - 1)]]
        rep["capped"] = True
    if len(keep) < len(parts):
        rep["capped"] = True
        rep["segments_dropped_by_cap"] = len(parts) - len(keep)
    return "、".join(keep) + "。", rep


def clean_text_records(records, max_chars, enabled=True):
    out, stats = [], {"emitted_raw": len(records), "emitted_clean": 0, "dropped_empty": 0,
                      "slash_joined": 0, "foreign_stripped": 0, "label_stripped": 0,
                      "capped": 0, "segments_dropped_by_cap": 0}
    for rec in records:
        r = dict(rec)
        raw = str(rec.get("text", ""))
        if not enabled:
            r["text_raw"] = raw
            r["text_clean"] = {"enabled": False}
            out.append(r)
            continue
        cleaned, rep = clean_commentary(raw, max_chars)
        r["text_raw"] = raw
        r["text_clean"] = rep
        if not cleaned:
            stats["dropped_empty"] += 1
            continue
        r["text"] = cleaned
        for k in ("text_resampler", "text_flow"):
            if r.get(k):
                ck, _ = clean_commentary(str(r[k]), max_chars)
                r[f"{k}_raw"] = str(r[k])
                r[k] = ck
        stats["emitted_clean"] += 1
        stats["slash_joined"] += int(rep["slash_joined"])
        stats["foreign_stripped"] += int(rep["foreign_removed"] > 0)
        stats["label_stripped"] += int(rep["label_stripped"])
        stats["capped"] += int(rep["capped"])
        stats["segments_dropped_by_cap"] += int(rep["segments_dropped_by_cap"])
        out.append(r)
    return out, stats


def _prob_of(rec, onset_probs, hz):
    v = rec.get("onset_prob")
    if v is not None:
        try:
            return float(v)
        except (TypeError, ValueError):
            pass
    st = rec.get("step")
    if st is None:
        st = int(round(float(rec.get("timestamp_sec", 0.0)) * hz))
    try:
        st = int(st)
    except (TypeError, ValueError):
        st = 0
    if onset_probs is not None and len(onset_probs) > 0:
        return float(onset_probs[min(max(st, 0), len(onset_probs) - 1)])
    return 0.0


def select_topk_by_prob(records, onset_probs, k, hz):
    for r in records:
        r["onset_prob"] = round(_prob_of(r, onset_probs, hz), 6)
    stats = {"top_k": int(k), "before_topk": len(records), "kept": len(records),
             "dropped_by_topk": 0, "prob_min_kept": None, "prob_max_kept": None,
             "prob_cut": None}
    if k <= 0 or len(records) <= k:
        if records:
            ps = [r["onset_prob"] for r in records]
            stats["prob_min_kept"] = round(float(min(ps)), 6)
            stats["prob_max_kept"] = round(float(max(ps)), 6)
        return records, stats
    scored = [(r["onset_prob"], float(r.get("timestamp_sec", 0.0)), i, r)
              for i, r in enumerate(records)]
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    keep = scored[:k]
    stats["dropped_by_topk"] = len(records) - k
    stats["kept"] = k
    stats["prob_cut"] = round(float(keep[-1][0]), 6)
    ps = [t[0] for t in keep]
    stats["prob_min_kept"] = round(float(min(ps)), 6)
    stats["prob_max_kept"] = round(float(max(ps)), 6)
    kept = sorted([t[3] for t in keep], key=lambda r: float(r.get("timestamp_sec", 0.0)))
    for rank, (_, _, _, r) in enumerate(keep, 1):
        r["prob_rank"] = rank
    return kept, stats


# ==================================================================== utils
def log(m: str) -> None:
    print(m, flush=True)


def up(a: Any) -> np.ndarray:
    x = np.asarray(a, np.float32)
    if x.size == 0:
        return x
    o = x.copy()
    o[..., 1], o[..., 2] = -x[..., 2].copy(), x[..., 1].copy()
    return o


def _write(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _move(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def gt_span(sess, start: int, n: int) -> Dict[str, Any]:
    idx = np.clip(start + np.arange(n), 0, sess["n"] - 1)
    r, c = float(sess["vessel_radius_mm"]), sess["bbox_center"]
    return {"pos_mm": sess["pos_mm"][idx],
            "head_mm": sess["kin_full"][idx, 18:21] * r + c,
            "eye_mm": sess["kin_full"][idx, 12:15] * r + c,
            "eye_dir": sess["eye_dir"][idx],
            "head_fwd": sess["head_fwd"][idx],
            "fix": sess["is_fixation"][idx, 0],
            "ts": sess["timestamp"][idx],
            "truncated": bool(start + n > sess["n"])}


def off_surface_mm(hit_norm: torch.Tensor, proxy_norm: torch.Tensor) -> float:
    h = hit_norm[0].detach().float().cpu()
    m = proxy_norm[0].detach().float().cpu()[::4]
    return float(torch.cdist(h, m).min(dim=1).values.max())


# ======================================================= METRIC PRIMITIVES
def _unit(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + EPS)


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip((_unit(a) * _unit(b)).sum(-1), -1.0, 1.0)


def _ang_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(_cos(a, b)))


def _l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(np.sqrt(np.mean(np.sum(d * d, axis=-1))))


def _axis_rmse(a: np.ndarray, b: np.ndarray) -> List[float]:
    d = a - b
    return [round(float(np.sqrt(np.mean(d[:, k] ** 2))), 4) for k in range(3)]


def _speed(pos_mm: np.ndarray, hz: float) -> np.ndarray:
    return np.linalg.norm(np.diff(pos_mm, axis=0, prepend=pos_mm[:1]), axis=-1) * hz


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.size < 3 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1.0, 1.0))


def _path(pos_mm: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pos_mm, axis=0), axis=-1).sum()) if len(pos_mm) > 1 else 0.0


def _f1(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    return float(2 * tp / d) if d > 0 else 1.0


def metric_block(pred_mm, gt_mm, pred_dir, gt_dir, pred_hf, gt_hf,
                 head_mm, gt_head_mm, eye_mm, gt_eye_mm,
                 fix_prob, gt_fix, miss, hz: float,
                 horizons=(0.25, 0.50, 1.00, 2.00, 5.00)) -> Dict[str, float]:
    """One aligned prediction vs GT. All positions in mm, directions unit-ish."""
    n = len(pred_mm)
    if n == 0:
        return {}
    e = _l2(pred_mm, gt_mm)
    he = _l2(head_mm, gt_head_mm)
    ee = _l2(eye_mm, gt_eye_mm)

    # gaze ray = eye origin -> surface hit (the actual 3D gaze vector)
    ray_p, ray_g = pred_mm - eye_mm, gt_mm - gt_eye_mm
    cos_ray = _cos(ray_p, ray_g)
    ang_ray = np.degrees(np.arccos(cos_ray))
    cos_dir = _cos(pred_dir, gt_dir)
    ang_dir = np.degrees(np.arccos(cos_dir))
    cos_hf = _cos(pred_hf, gt_hf)
    ang_hf = np.degrees(np.arccos(cos_hf))

    sp_p, sp_g = _speed(pred_mm, hz), _speed(gt_mm, hz)
    hs_p, hs_g = _speed(head_mm, hz), _speed(gt_head_mm, hz)
    view_p, view_g = _l2(eye_mm, pred_mm), _l2(gt_eye_mm, gt_mm)

    pf = (np.asarray(fix_prob) >= 0.5)
    gf = (np.asarray(gt_fix) >= 0.5)
    tp = float((pf & gf).sum()); fp = float((pf & ~gf).sum()); fn = float((~pf & gf).sum())

    out: Dict[str, float] = {
        "n_frames": int(n),
        # ---- gaze 3D position ----
        "gaze_rmse_mm": round(_rmse(pred_mm, gt_mm), 4),
        "gaze_mae_mm": round(float(e.mean()), 4),
        "gaze_median_mm": round(float(np.median(e)), 4),
        "gaze_p95_mm": round(float(np.percentile(e, 95)), 4),
        "gaze_max_mm": round(float(e.max()), 4),
        # ---- gaze vector direction ----
        "gaze_ray_cos_mean": round(float(cos_ray.mean()), 6),
        "gaze_ray_cos_p05": round(float(np.percentile(cos_ray, 5)), 6),
        "gaze_ray_ang_deg_mean": round(float(ang_ray.mean()), 4),
        "gaze_ray_ang_deg_median": round(float(np.median(ang_ray)), 4),
        "gaze_ray_ang_deg_p95": round(float(np.percentile(ang_ray, 95)), 4),
        "eye_dir_cos_mean": round(float(cos_dir.mean()), 6),
        "eye_dir_ang_deg_mean": round(float(ang_dir.mean()), 4),
        "eye_dir_ang_deg_p95": round(float(np.percentile(ang_dir, 95)), 4),
        # ---- head 3D ----
        "head_rmse_mm": round(_rmse(head_mm, gt_head_mm), 4),
        "head_mae_mm": round(float(he.mean()), 4),
        "head_p95_mm": round(float(np.percentile(he, 95)), 4),
        "head_max_mm": round(float(he.max()), 4),
        "head_drift_mm": round(float(np.linalg.norm(head_mm - gt_head_mm[0], axis=-1).max()), 4),
        "head_fwd_cos_mean": round(float(cos_hf.mean()), 6),
        "head_fwd_ang_deg_mean": round(float(ang_hf.mean()), 4),
        "head_fwd_ang_deg_p95": round(float(np.percentile(ang_hf, 95)), 4),
        # ---- eye origin / vantage ----
        "eye_orig_rmse_mm": round(_rmse(eye_mm, gt_eye_mm), 4),
        "eye_orig_mae_mm": round(float(ee.mean()), 4),
        "view_dist_rmse_mm": round(float(np.sqrt(np.mean((view_p - view_g) ** 2))), 4),
        "view_dist_mae_mm": round(float(np.abs(view_p - view_g).mean()), 4),
        "view_dist_min_mm": round(float(view_p.min()), 4),
        "view_dist_mean_mm": round(float(view_p.mean()), 4),
        "gt_view_dist_mean_mm": round(float(view_g.mean()), 4),
        # ---- dynamics ----
        "gaze_speed_rmse_mm_s": round(float(np.sqrt(np.mean((sp_p - sp_g) ** 2))), 4),
        "gaze_speed_corr": round(_corr(sp_p, sp_g), 6),
        "gaze_speed_pred_mean": round(float(sp_p.mean()), 4),
        "gaze_speed_gt_mean": round(float(sp_g.mean()), 4),
        "head_speed_rmse_mm_s": round(float(np.sqrt(np.mean((hs_p - hs_g) ** 2))), 4),
        "head_speed_corr": round(_corr(hs_p, hs_g), 6),
        "head_speed_pred_mean": round(float(hs_p.mean()), 4),
        "head_speed_gt_mean": round(float(hs_g.mean()), 4),
        "head_speed_p95_mm_s": round(float(np.percentile(hs_p, 95)), 4),
        # ---- path ----
        "gaze_path_mm": round(_path(pred_mm), 4),
        "gt_gaze_path_mm": round(_path(gt_mm), 4),
        "gaze_path_ratio": round(_path(pred_mm) / max(_path(gt_mm), 1.0), 6),
        "head_path_mm": round(_path(head_mm), 4),
        "gt_head_path_mm": round(_path(gt_head_mm), 4),
        "head_travel_ratio": round(_path(head_mm) / max(_path(gt_head_mm), 1.0), 6),
        # ---- classification ----
        "fix_f1": round(_f1(tp, fp, fn), 6),
        "fix_precision": round(tp / max(tp + fp, 1.0), 6),
        "fix_recall": round(tp / max(tp + fn, 1.0), 6),
        "fix_accuracy": round(float((pf == gf).mean()), 6),
        "fix_pred_frac": round(float(pf.mean()), 6),
        "fix_gt_frac": round(float(gf.mean()), 6),
        "miss_rate": round(float(np.mean(miss)), 6),
    }
    ax = _axis_rmse(pred_mm, gt_mm)
    out["gaze_rmse_x_mm"], out["gaze_rmse_y_mm"], out["gaze_rmse_z_mm"] = ax
    hax = _axis_rmse(head_mm, gt_head_mm)
    out["head_rmse_x_mm"], out["head_rmse_y_mm"], out["head_rmse_z_mm"] = hax
    for h in horizons:
        k = int(min(n, max(1, round(h * hz))))
        tag = f"{h:.2f}s"
        out[f"ade_{tag}_mm"] = round(float(e[:k].mean()), 4)
        out[f"fde_{tag}_mm"] = round(float(e[k - 1]), 4)
        out[f"head_ade_{tag}_mm"] = round(float(he[:k].mean()), 4)
        out[f"gaze_ang_{tag}_deg"] = round(float(ang_ray[:k].mean()), 4)
    return out


# ==================================================== HELD-OUT TEST EVALUATION
@torch.no_grad()
def evaluate_test_objects(model, bb, emb, cfg, hz, dev, args, out_base: Path,
                          test_ids: List[str]) -> Dict[str, Any]:
    """Every session of every test object -> window/session/object/macro means."""
    splits = build_dataset_splits(cfg, "object", verbose=False)
    pool = splits["test"] + splits["val_spoken"] + splits["train"]

    def _norm(s: str) -> str:
        return re.sub(r"\(\d+\)$", "", str(s).strip()).upper()

    want = {_norm(t) for t in test_ids}
    by_object: Dict[str, List[Dict[str, Any]]] = {}
    for r in pool:
        for key in (r.get("vessel_base_id", ""), r.get("vessel_id", "")):
            if key and _norm(key) in want:
                by_object.setdefault(str(r["vessel_base_id"]), []).append(r)
                break
    if not by_object:
        log(f"[test-eval] no sessions found for {test_ids} — skipping")
        return {}

    win_rows: List[Dict[str, Any]] = []
    sess_rows: List[Dict[str, Any]] = []
    roll_rows: List[Dict[str, Any]] = []
    obj_summ: Dict[str, Any] = {}
    te_dir = out_base / "test_eval"
    te_dir.mkdir(parents=True, exist_ok=True)

    for obj, recs in sorted(by_object.items()):
        recs = sorted(recs, key=lambda r: r["session_key"])
        log(f"\n[test-eval] {obj}: {len(recs)} participant sessions")
        obj_sess: List[Dict[str, Any]] = []
        n_roll_done = 0
        for rec in recs:
            sk = rec["session_key"]
            try:
                ds = make_dataset([rec], emb, cfg, "trajectory",
                                  args.eval_horizon_sec, args.eval_stride_sec, False,
                                  0.0, 42, cfg.hololens_2_spatial_error_mm,
                                  context_sec=args.eval_context_sec,
                                  yaw_prob=0.0, window_jitter=False)
            except Exception as e:
                log(f"   [skip] {sk}: {type(e).__name__}: {str(e)[:110]}")
                continue
            n_win = len(ds)
            if n_win == 0:
                continue
            idxs = np.linspace(0, n_win - 1,
                               min(args.eval_max_windows_per_session, n_win)).astype(int)
            idxs = sorted(set(int(i) for i in idxs))
            sess_metrics: List[Dict[str, float]] = []
            for s in range(0, len(idxs), args.eval_batch):
                chunk = idxs[s:s + args.eval_batch]
                batch = _move(strip_speech_conditioning(
                    collate_gaze_windows([ds[i] for i in chunk])), dev)
                out = bb(batch)
                B, T, _ = out["gaze_hit_norm"].shape
                R = batch["vessel_radius_mm"].reshape(-1).detach().cpu().numpy()
                C = batch["bbox_center"].detach().cpu().numpy()
                to_mm = lambda t, i: t[i].detach().float().cpu().numpy() * R[i] + C[i]
                pred = to_mm(out["gaze_hit_norm"], 0) if B == 1 else None
                fk = batch["fut_kin"]
                for bi, wi in enumerate(chunk):
                    p_mm = to_mm(out["gaze_hit_norm"], bi)
                    g_mm = batch["fut_pos_mm"][bi].detach().float().cpu().numpy()
                    h_mm = to_mm(out["head_pos_norm"], bi)
                    gh_mm = fk[bi, :, 18:21].detach().float().cpu().numpy() * R[bi] + C[bi]
                    e_mm = (to_mm(out["eye_orig_norm"], bi) if "eye_orig_norm" in out
                            else h_mm + (to_mm(fk[:, :, 12:15], bi)[0] - gh_mm[0]))
                    ge_mm = fk[bi, :, 12:15].detach().float().cpu().numpy() * R[bi] + C[bi]
                    m = metric_block(
                        p_mm, g_mm,
                        out["eye_dir"][bi].detach().float().cpu().numpy(),
                        batch["fut_eye_dir"][bi].detach().float().cpu().numpy(),
                        out["head_fwd"][bi].detach().float().cpu().numpy(),
                        batch["fut_head_fwd"][bi].detach().float().cpu().numpy(),
                        h_mm, gh_mm, e_mm, ge_mm,
                        torch.sigmoid(out["fix_logits"])[bi].detach().float().cpu().numpy(),
                        batch["fut_fixation"][bi].detach().float().cpu().numpy(),
                        out["miss_prob"][bi, :, 0].detach().float().cpu().numpy(),
                        hz)
                    m.update({"object": obj, "session_key": sk, "window": int(wi)})
                    win_rows.append(m)
                    sess_metrics.append(m)

            if not sess_metrics:
                continue
            sm = {"object": obj, "session_key": sk, "n_windows": len(sess_metrics),
                  "session_duration_sec": round(float(ds.sessions[0]["n"] / hz), 2)}
            for k in sess_metrics[0]:
                if isinstance(sess_metrics[0][k], (int, float)):
                    sm[k] = float(np.mean([r[k] for r in sess_metrics]))
            sess_rows.append(sm)
            obj_sess.append(sm)

            # ---- long free-running rollout on the first N sessions ----
            if n_roll_done < args.eval_rollout_sessions:
                wi = len(ds) // 2
                si, s0 = ds.window_index[wi]
                sess = ds.sessions[si]
                b1 = _move(strip_speech_conditioning(collate_gaze_windows([ds[wi]])), dev)
                nsteps = int(round(args.eval_rollout_sec * hz))
                if hasattr(model, "text_head"):
                    roll = model.rollout_autoregressive(
                        b1, steps=nsteps, dt=1.0 / hz, generate_text=False,
                        n_flow_steps=args.n_flow_steps, seed=1234, feedback=True)
                else:
                    roll = bb.rollout_autoregressive(
                        b1, steps=nsteps, dt=1.0 / hz,
                        n_flow_steps=args.n_flow_steps, seed=1234, feedback=True)
                g = gt_span(sess, s0 + ds.ctx_len, nsteps)
                rr = float(b1["vessel_radius_mm"][0].item())
                cc = b1["bbox_center"][0].detach().cpu().numpy()
                tm = lambda t: t[0].detach().float().cpu().numpy() * rr + cc
                ck0 = b1["ctx_kin"][0].detach().cpu().numpy()
                eye_r = (tm(roll["eye_orig_norm"]) if "eye_orig_norm" in roll
                         else (roll["head_pos_norm"][0].detach().float().cpu().numpy()
                               + (ck0[-1, 12:15] - ck0[-1, 18:21])) * rr + cc)
                rm = metric_block(
                    tm(roll["gaze_hit_norm"]), g["pos_mm"],
                    roll["eye_dir"][0].detach().float().cpu().numpy(), g["eye_dir"],
                    roll["head_fwd"][0].detach().float().cpu().numpy(), g["head_fwd"],
                    tm(roll["head_pos_norm"]), g["head_mm"], eye_r, g["eye_mm"],
                    torch.sigmoid(roll["fix_logits"])[0].detach().float().cpu().numpy(),
                    g["fix"], roll["miss_prob"][0, :, 0].detach().float().cpu().numpy(), hz)
                rm.update({"object": obj, "session_key": sk,
                           "rollout_sec": args.eval_rollout_sec,
                           "gt_truncated": bool(g["truncated"])})
                roll_rows.append(rm)
                n_roll_done += 1

        if not obj_sess:
            continue
        keys = [k for k in obj_sess[0] if isinstance(obj_sess[0][k], (int, float))
                and k not in ("n_windows", "session_duration_sec")]
        agg = {"object": obj, "n_sessions": len(obj_sess),
               "n_windows_total": int(sum(s["n_windows"] for s in obj_sess))}
        for k in keys:
            vals = np.array([s[k] for s in obj_sess], np.float64)
            agg[k] = round(float(vals.mean()), 6)
            agg[k + "__std"] = round(float(vals.std()), 6)
        obj_summ[obj] = agg
        log(f"   sessions={len(obj_sess)}  windows={agg['n_windows_total']}  "
            f"gazeRMSE={agg['gaze_rmse_mm']:.1f}mm  cos={agg['gaze_ray_cos_mean']:.4f}  "
            f"ang={agg['gaze_ray_ang_deg_mean']:.2f}°  headRMSE={agg['head_rmse_mm']:.1f}mm")

    if not obj_summ:
        log("[test-eval] no usable sessions")
        return {}

    keys = [k for k in next(iter(obj_summ.values()))
            if isinstance(next(iter(obj_summ.values()))[k], (int, float))
            and not k.endswith("__std") and k not in ("n_sessions", "n_windows_total")]
    macro = {"n_objects": len(obj_summ),
             "n_sessions_total": int(sum(o["n_sessions"] for o in obj_summ.values())),
             "n_windows_total": int(sum(o["n_windows_total"] for o in obj_summ.values())),
             "objects": sorted(obj_summ)}
    for k in keys:
        vals = np.array([o[k] for o in obj_summ.values()], np.float64)
        macro[k] = round(float(vals.mean()), 6)
        macro[k + "__between_object_std"] = round(float(vals.std()), 6)

    roll_macro: Dict[str, Any] = {}
    if roll_rows:
        rdf = pd.DataFrame(roll_rows)
        for obj, gdf in rdf.groupby("object"):
            roll_macro[obj] = {c: round(float(gdf[c].mean()), 6)
                               for c in gdf.columns if gdf[c].dtype.kind in "if"}
        num = [c for c in rdf.columns if rdf[c].dtype.kind in "if"]
        roll_macro["MACRO"] = {c: round(float(np.mean([roll_macro[o][c] for o in roll_macro])), 6)
                               for c in num}

    if win_rows:
        pd.DataFrame(win_rows).to_csv(te_dir / "per_window.csv", index=False)
    if sess_rows:
        pd.DataFrame(sess_rows).to_csv(te_dir / "per_session.csv", index=False)
    pd.DataFrame(list(obj_summ.values())).to_csv(te_dir / "per_object.csv", index=False)
    if roll_rows:
        pd.DataFrame(roll_rows).to_csv(te_dir / "rollouts.csv", index=False)

    summary = {"test_object_ids": test_ids,
               "eval_horizon_sec": args.eval_horizon_sec,
               "eval_context_sec": args.eval_context_sec,
               "eval_stride_sec": args.eval_stride_sec,
               "eval_max_windows_per_session": args.eval_max_windows_per_session,
               "eval_rollout_sec": args.eval_rollout_sec,
               "aggregation": "window -> session mean -> object mean -> macro mean",
               "per_object": obj_summ, "macro_average": macro,
               "rollout_per_object": roll_macro}
    _write(te_dir / "summary.json", summary)

    log("\n" + "=" * 96)
    log("HELD-OUT TEST OBJECTS · macro average over " + ", ".join(sorted(obj_summ)))
    log("=" * 96)
    rows = [
        ("gaze RMSE (mm)", "gaze_rmse_mm"), ("gaze MAE (mm)", "gaze_mae_mm"),
        ("gaze p95 (mm)", "gaze_p95_mm"),
        ("gaze ray cosine", "gaze_ray_cos_mean"),
        ("gaze ray angle (deg)", "gaze_ray_ang_deg_mean"),
        ("eye-dir cosine", "eye_dir_cos_mean"),
        ("head RMSE (mm)", "head_rmse_mm"), ("head p95 (mm)", "head_p95_mm"),
        ("head-fwd angle (deg)", "head_fwd_ang_deg_mean"),
        ("eye-origin RMSE (mm)", "eye_orig_rmse_mm"),
        ("view-dist RMSE (mm)", "view_dist_rmse_mm"),
        ("gaze speed RMSE", "gaze_speed_rmse_mm_s"),
        ("gaze speed corr", "gaze_speed_corr"),
        ("head speed corr", "head_speed_corr"),
        ("gaze path ratio", "gaze_path_ratio"),
        ("head travel ratio", "head_travel_ratio"),
        ("fixation F1", "fix_f1"), ("miss rate", "miss_rate"),
        ("ADE 0.50s (mm)", "ade_0.50s_mm"), ("FDE 0.50s (mm)", "fde_0.50s_mm"),
        ("FDE 1.00s (mm)", "fde_1.00s_mm"), ("FDE 5.00s (mm)", "fde_5.00s_mm"),
    ]
    hdr = f"{'metric':<24}" + "".join(f"{o:>16}" for o in sorted(obj_summ)) + f"{'MACRO':>16}"
    log(hdr)
    log("-" * len(hdr))
    for label, key in rows:
        if key not in macro:
            continue
        line = f"{label:<24}"
        for o in sorted(obj_summ):
            line += f"{obj_summ[o].get(key, float('nan')):>16.4f}"
        line += f"{macro[key]:>16.4f}"
        log(line)
    log("=" * 96)
    return summary


# ------------------------------------------------------------------ payload
def build_payload(rec, sess, batch, out, roll, loss_total, comp, hz, rollout_sec, g,
                  mesh_pts_mm, meta, max_chars, clean_text, top_k) -> Dict[str, Any]:
    r = float(batch["vessel_radius_mm"][0].item())
    c = batch["bbox_center"][0].detach().cpu().numpy()
    to_mm = lambda t: t[0].detach().float().cpu().numpy() * r + c

    pred = to_mm(roll["gaze_hit_norm"])
    head = to_mm(roll["head_pos_norm"])
    hf = roll["head_fwd"][0].detach().float().cpu().numpy()
    pf = torch.sigmoid(roll["fix_logits"])[0].detach().float().cpu().numpy()
    onset = roll["onset_probs"][0].detach().float().cpu().numpy()
    miss = roll["miss_prob"][0, :, 0].detach().float().cpu().numpy()
    n = len(pred)

    ck0 = batch["ctx_kin"][0].detach().cpu().numpy()
    eye = (to_mm(roll["eye_orig_norm"]) if "eye_orig_norm" in roll
           else (roll["head_pos_norm"][0].detach().float().cpu().numpy()
                 + (ck0[-1, 12:15] - ck0[-1, 18:21])) * r + c)
    ctx = ck0[:, :3] * r + c
    gt_pos, gt_head = g["pos_mm"][:n], g["head_mm"][:n]
    view = np.linalg.norm(eye - pred, axis=-1)
    gt_view = np.linalg.norm(g["eye_mm"][:n] - gt_pos, axis=-1)
    head_speed = np.linalg.norm(np.diff(head, axis=0, prepend=head[:1]), axis=-1) * hz

    metrics = compute_horizon_metrics(
        torch.from_numpy(pred).unsqueeze(0), torch.from_numpy(gt_pos).unsqueeze(0),
        torch.from_numpy(pf).unsqueeze(0), torch.from_numpy(g["fix"][:n]).unsqueeze(0), hz)
    metrics.update(compute_head_metrics(head, gt_head, roll["head_vel_norm"][0], r, hf))
    metrics.update(metric_block(
        pred, gt_pos,
        roll["eye_dir"][0].detach().float().cpu().numpy(), g["eye_dir"][:n],
        hf, g["head_fwd"][:n], head, gt_head, eye, g["eye_mm"][:n],
        pf, g["fix"][:n], miss, hz))
    metrics["off_surface_max_mm"] = round(off_surface_mm(roll["gaze_hit_norm"],
                                                         batch["mesh_points_norm"]) * r, 3)

    raw_texts = roll.get("generated_texts_with_ts", []) or []
    cleaned, tstats = clean_text_records(raw_texts, max_chars, enabled=clean_text)
    texts, kstats = select_topk_by_prob(cleaned, onset, top_k, hz)
    tlist = [t["text"] for t in texts]
    metrics["text_count"] = len(tlist)
    metrics["text_mean_chars"] = round(float(np.mean([len(t) for t in tlist])), 2) if tlist else 0.0
    metrics["text_min_chars"] = int(min(len(t) for t in tlist)) if tlist else 0
    metrics["text_max_chars"] = int(max(len(t) for t in tlist)) if tlist else 0
    metrics["text_content_word_rate"] = round(content_word_rate(tlist), 4)
    metrics["text_banned_word_rate"] = round(banned_word_rate(tlist), 4)
    metrics["text_repeat_rate"] = round(1.0 - len(set(tlist)) / len(tlist), 4) if tlist else 0.0
    metrics["text_non_japanese_frac"] = 0.0 if not tlist else round(
        sum(0 if any(("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff") for ch in t) else 1
            for t in tlist) / len(tlist), 4)
    metrics["text_has_slash"] = int(any(("/" in t or "／" in t) for t in tlist))
    metrics["text_multi_sentence"] = int(sum(t.count("。") > 1 for t in tlist))
    metrics.update({f"text_{k}": v for k, v in tstats.items()})
    metrics.update({f"text_{k}": v for k, v in kstats.items()})

    trace = roll.get("onset_trace", []) or []
    pmax_all = [float(x.get("p_max", 0.0)) for x in trace]
    thr = float(meta.get("_onset_threshold", 0.5))
    metrics["onset_p_max"] = round(max(pmax_all), 4) if pmax_all else 0.0
    metrics["onset_p_min"] = round(min(pmax_all), 4) if pmax_all else 0.0
    metrics["onset_p_mean"] = round(float(onset.mean()), 4) if n else 0.0
    metrics["onset_fired_frac"] = round(float(np.mean([p > thr for p in pmax_all])), 4) if pmax_all else 0.0
    metrics["onset_trigger_count"] = sum(1 for t in texts if t.get("trigger") == "onset")
    metrics["interval_emissions"] = sum(1 for t in texts if t.get("trigger") == "interval")
    metrics["fallback_emissions"] = sum(1 for t in texts if t.get("trigger") == "fallback_end")
    metrics["onset_crossings"] = int(roll.get("onset_crossing_count", 0.0))
    metrics["onset_empty_decodes"] = int(roll.get("onset_empty_decodes", 0.0))
    stamps = [float(t["timestamp_sec"]) for t in texts]
    gaps = [round(b - a, 3) for a, b in zip(stamps[:-1], stamps[1:])]
    metrics["emit_gaps_sec"] = gaps
    metrics["emit_cadence_is_timer"] = int(len(gaps) >= 3 and metrics["onset_fired_frac"] > 0.9
                                           and (max(gaps) - min(gaps)) < 0.05)
    t0 = float(g["ts"][0])
    metrics["gt_utterance_count"] = sum(1 for u in sess["utterances"] if t0 <= u["start"] <= t0 + rollout_sec)

    P, G, H, E, Cx = up(pred), up(gt_pos), up(head), up(eye), up(ctx)
    surf = up(mesh_pts_mm[:: max(1, len(mesh_pts_mm) // 2400)])
    pc = surf[np.linspace(0, len(surf) - 1, min(512, len(surf)), dtype=int)]

    snaps = []
    for b, rel in enumerate(np.arange(0.0, n / hz + 1e-6, 5.0)):
        i = int(np.clip(round(rel * hz), 0, n - 1))
        snaps.append({
            "bucket_index": b, "elapsed_sec": round(float(rel), 2), "step": i + 1,
            "timestamp_sec": round(float(g["ts"][i]), 3),
            "point_cloud_mm": np.round(pc, 2).tolist(),
            "context_input_mm": np.round(Cx, 2).tolist(),
            "gazes_mm": {"active_pred_gaze_mm": np.round(P[i], 2).tolist(),
                         "active_gt_gaze_mm": np.round(G[i], 2).tolist(),
                         "pred_head_mm": np.round(H[i], 2).tolist(),
                         "pred_eye_origin_mm": np.round(E[i], 2).tolist(),
                         "pred_fix_prob": round(float(pf[i]), 4),
                         "pred_onset_prob": round(float(onset[i]), 4),
                         "miss": round(float(miss[i]), 4)},
            "trajectory_lines_mm": {"pred_line_mm": np.round(P[:i + 1], 2).tolist(),
                                    "gt_line_mm": np.round(G[:i + 1], 2).tolist(),
                                    "pred_head_line_mm": np.round(H[:i + 1], 2).tolist()},
            "instant_pos_err_mm": round(float(np.linalg.norm(P[i] - G[i])), 3)})

    steps = [{"step": i + 1, "t_offset_sec": round((i + 1) / hz, 4),
              "timestamp_sec": round(float(g["ts"][i]), 3),
              "pred_x_mm": round(float(P[i, 0]), 3), "pred_y_mm": round(float(P[i, 1]), 3),
              "pred_z_mm": round(float(P[i, 2]), 3),
              "gt_x_mm": round(float(G[i, 0]), 3), "gt_y_mm": round(float(G[i, 1]), 3),
              "gt_z_mm": round(float(G[i, 2]), 3),
              "head_x_mm": round(float(H[i, 0]), 3), "head_y_mm": round(float(H[i, 1]), 3),
              "head_z_mm": round(float(H[i, 2]), 3),
              "step_err_mm": round(float(np.linalg.norm(P[i] - G[i])), 3),
              "miss": round(float(miss[i]), 4),
              "view_dist_mm": round(float(view[i]), 3),
              "head_speed_mm_s": round(float(head_speed[i]), 3),
              "pred_fix_prob": round(float(pf[i]), 4),
              "pred_onset_prob": round(float(onset[i]), 4),
              "gt_fix": round(float(g["fix"][i]), 2)} for i in range(n)]

    meta_clean = {k: v for k, v in meta.items() if not k.startswith("_")}
    return {
        **meta_clean, "rollout_backend": roll.get("rollout_backend", "raycast_flow_matching"),
        "conditioning": "unconditioned_rollout", "gt_truncated": g["truncated"],
        "rollout_sec": rollout_sec, "target_hz": hz,
        "session_key": rec["session_key"], "vessel_id": rec.get("vessel_id", ""),
        "vessel_base_id": rec["vessel_base_id"], "artifact_type": rec.get("artifact_type", ""),
        "loss": loss_total, "loss_components": comp, "metrics": metrics,
        "text_contract": {"enabled": bool(clean_text), "max_chars": int(max_chars),
                          "top_k": int(top_k),
                          "policy": "japanese-whitelist, slash->、 combined, one sentence, top-K",
                          "stats": tstats, "selection": kstats},
        "onset_config": {k: meta.get(f"_{k}") for k in
                         ("text_trigger", "onset_threshold", "onset_consecutive",
                          "min_gap_sec", "refractory_sec", "chunk_sec", "max_pre_sec")},
        "text_head": {"predicted_text": tlist[0] if tlist else "",
                      "generated_texts": tlist, "generated_texts_with_ts": texts,
                      "generated_texts_all": cleaned,
                      "generated_texts_raw": [str(t.get("text", "")) for t in raw_texts],
                      "onset_trace": trace,
                      "text_source": roll.get("text_source", "none"),
                      "text_trigger": roll.get("text_trigger", "none"),
                      "text_content_word_rate": metrics["text_content_word_rate"],
                      "text_banned_word_rate": metrics["text_banned_word_rate"]},
        "gt_utterances": [{"start": round(u["start"], 3), "end": round(u["end"], 3), "text": u["text"]}
                          for u in sess["utterances"]],
        "full_io_replay": {
            "inputs": {"ctx_pos_mm": np.round(Cx, 3).tolist(),
                       "ctx_feature_dim": int(batch["ctx_x"].shape[-1]),
                       "surface_cloud_mm": np.round(surf, 2).tolist(),
                       "vessel_radius_mm": round(r, 3)},
            "outputs": {"pred_pos_mm": np.round(P, 3).tolist(), "gt_pos_mm": np.round(G, 3).tolist(),
                        "pred_head_mm": np.round(H, 3).tolist(), "pred_head_fwd": np.round(up(hf), 4).tolist(),
                        "pred_eye_orig_mm": np.round(E, 3).tolist(),
                        "pred_fix_prob": np.round(pf, 4).tolist(),
                        "pred_onset_prob": np.round(onset, 4).tolist(),
                        "miss": np.round(miss, 4).tolist()}},
        "snapshots_5s": snaps, "steps": steps,
        "replay_3d": {"upright_z_up": True, "source": "raycast_flow_matching_v2",
                      "object_surface_mm": np.round(surf, 2).tolist(),
                      "full_mesh": {"verts": [], "faces": [], "vertex_colors": []},
                      "ctx_pos_mm": np.round(Cx, 2).tolist(),
                      "pred_pos_mm": np.round(P, 3).tolist(), "gt_pos_mm": np.round(G, 3).tolist(),
                      "head_pos_mm": np.round(H, 3).tolist(), "head_fwd": np.round(up(hf), 4).tolist(),
                      "gt_head_mm": np.round(up(gt_head), 3).tolist(),
                      "eye_orig_mm": np.round(E, 3).tolist(),
                      "pred_fix_prob": np.round(pf, 4).tolist(),
                      "pred_onset_prob": np.round(onset, 4).tolist(),
                      "miss": np.round(miss, 4).tolist(),
                      "gt_fix": np.round(g["fix"][:n], 2).tolist(),
                      "snapshots_5s": snaps},
    }


def verify(pay: Dict[str, Any], args) -> Dict[str, Any]:
    m = pay["metrics"]
    checks = {
        "gaze_moves": m.get("gaze_path_mm", 0.0) > args.min_path_mm,
        "head_moves": m.get("head_path_mm", 0.0) > args.min_path_mm,
        "head_travel>0.5": m.get("head_travel_ratio", 0.0) > 0.5,
        f"miss<{args.max_miss_rate}": m.get("miss_rate", 1.0) < args.max_miss_rate,
        f"off_surface<{args.max_off_surface_mm}mm": m.get("off_surface_max_mm", 999.0) < args.max_off_surface_mm,
        "no_surface_hug>150mm": m.get("min_view_dist_mm", 0.0) > 150.0,
        "path_ratio_0.5_2.0": 0.5 <= m.get("path_ratio", 0.0) <= 2.0,
        "head_speed_p95<300": m.get("head_speed_p95_mm", 0.0) < 300.0,
    }
    
    texts = pay.get("text_head", {}).get("generated_texts", [])
    if texts:
        checks[f"chars_10_{args.max_chars}"] = 10.0 <= m.get("text_mean_chars", 0.0) <= float(args.max_chars)
        checks["content_word_rate>0.6"] = m.get("text_content_word_rate", 0.0) > 0.6
        checks["banned_word_rate<0.2"] = m.get("text_banned_word_rate", 1.0) < 0.2
        checks["no_slash"] = m.get("text_has_slash", 0) == 0
        checks["one_sentence"] = m.get("text_multi_sentence", 0) == 0
        checks["japanese_only"] = m.get("text_non_japanese_frac", 1.0) == 0.0
        checks["no_cap_drops"] = m.get("text_segments_dropped_by_cap", 0) == 0
        
        if getattr(args, "text_trigger", "onset") == "onset":
            checks["onset_fired"] = m.get("onset_trigger_count", 0) > 0
            checks["not_a_timer"] = m.get("emit_cadence_is_timer", 0) == 0

    failed = [k for k, v in checks.items() if not v]
    return {"checks": checks, "failed": failed, "pass": not failed}


# ----------------------------------------------------------------------- main
@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Generate + verify a replay bundle, with held-out test-object evaluation.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--num_objects", type=int, default=8)
    ap.add_argument("--version", default="v1", choices=["raw", "v1", "v2"])
    ap.add_argument("--split_by", default="object", choices=["utterance", "object"])
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--n_flow_steps", type=int, default=16)
    ap.add_argument("--context_sec", type=float, default=2.0)
    ap.add_argument("--text_source", default="resampler", choices=["resampler", "flow"])
    ap.add_argument("--text_trigger", default="onset", choices=["onset", "interval"])
    ap.add_argument("--onset_threshold", type=float, default=0.50)
    ap.add_argument("--onset_consecutive", type=int, default=2)
    ap.add_argument("--min_gap_sec", type=float, default=0.0)
    ap.add_argument("--refractory_sec", type=float, default=0.0)
    ap.add_argument("--chunk_sec", type=float, default=5.0)
    ap.add_argument("--max_pre_sec", type=float, default=5.0)
    ap.add_argument("--interval_sec", type=float, default=5.0)
    ap.add_argument("--top_k_texts", type=int, default=7)
    ap.add_argument("--max_chars", type=int, default=96)
    ap.add_argument("--no_text_clean", action="store_true")
    ap.add_argument("--no_text", action="store_true")
    ap.add_argument("--no_ptv3", action="store_true")
    # ---- held-out test-object evaluation ----
    ap.add_argument("--eval_test_objects", dest="eval_test_objects", action="store_true", default=True)
    ap.add_argument("--no_eval_test_objects", dest="eval_test_objects", action="store_false")
    ap.add_argument("--test_object_ids", nargs="*", default=None,
                    help="default = cfg.val_vessel_ids (UD0411(83), SK0035(91))")
    ap.add_argument("--eval_horizon_sec", type=float, default=5.0)
    ap.add_argument("--eval_context_sec", type=float, default=2.0)
    ap.add_argument("--eval_stride_sec", type=float, default=2.0)
    ap.add_argument("--eval_max_windows_per_session", type=int, default=16)
    ap.add_argument("--eval_batch", type=int, default=4)
    ap.add_argument("--eval_rollout_sec", type=float, default=30.0)
    ap.add_argument("--eval_rollout_sessions", type=int, default=2)
    # ---- gates / io ----
    ap.add_argument("--min_path_mm", type=float, default=1.0)
    ap.add_argument("--max_miss_rate", type=float, default=0.30)
    ap.add_argument("--max_off_surface_mm", type=float, default=25.0)
    ap.add_argument("--min_gaze_cos", type=float, default=0.90)
    ap.add_argument("--max_gaze_rmse", type=float, default=80.0)
    ap.add_argument("--show_texts", type=int, default=3)
    ap.add_argument("--show_raw", action="store_true")
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model_from_checkpoint(a.checkpoint, dev,
                                           use_ptv3=(False if a.no_ptv3 else None))
    bb = getattr(model, "backbone", model)
    bb.origin_teacher_prob = 0.0
    has_text = hasattr(model, "text_head")
    hp = dict(ck["hparams"])
    cfg = KinematicsConfig(dataset_version=a.version)
    hz = float(cfg.target_hz)
    emb = load_embedder_for_checkpoint(hp, cfg.processed_root / "utterance_emb_cache")

    splits = build_dataset_splits(cfg, a.split_by, verbose=False)
    pool = splits["test"] + splits["val_spoken"] + splits["train"]
    by_obj: Dict[str, Any] = {}
    for r in pool:
        k = r["vessel_base_id"]
        if k not in by_obj or (r["has_utterances"] and not by_obj[k]["has_utterances"]):
            by_obj[k] = r
    chosen = list(by_obj.values())[: a.num_objects]
    if not chosen:
        raise RuntimeError("No records available")

    out_base = a.out_dir or (ROOT / "replay_bundles" / f"verify_{datetime.now():%Y%m%d_%H%M%S}")
    (out_base / "replays").mkdir(parents=True, exist_ok=True)
    (out_base / "items").mkdir(parents=True, exist_ok=True)
    rollout_sec = a.steps / hz
    combo = f"{ck.get('phase','a')}{ck.get('stage',1)}__{a.text_source}__autoregressive"
    test_ids = list(a.test_object_ids or cfg.val_vessel_ids)
    log(f"[bundle] {len(chosen)} export objects · phase={ck.get('phase')} "
        f"stage={ck.get('stage')} epoch={ck.get('epoch')}")
    log(f"[test]   held-out objects = {test_ids}")
    log(f"[bundle] -> {out_base}")

    summary, index, verifs = [], [], []
    for i, rec in enumerate(chosen):
        obj = rec["vessel_base_id"]
        log(f"\n[{i+1}/{len(chosen)}] {obj}")
        ds = make_dataset([rec], emb, cfg, "trajectory", 0.5, 0.5, False,
                          0.0, 42, cfg.hololens_2_spatial_error_mm,
                          context_sec=a.context_sec, yaw_prob=0.0, window_jitter=False)
        wi = len(ds) // 2
        si, s0 = ds.window_index[wi]
        sess = ds.sessions[si]
        batch = _move(strip_speech_conditioning(collate_gaze_windows([ds[wi]])), dev)

        fwd = bb(batch) if not has_text else model(batch)
        if "text_loss" not in fwd:
            z = torch.zeros((), device=dev)
            fwd.update(text_loss=z, text_flow_loss=z.clone())
        lt, lm = compute_jepa_text_losses(fwd, batch, dt=1.0 / hz, text_weight=0.0, **EVAL_WEIGHTS)
        loss_total = round(float(lt), 5)
        comp = {k: round(float(v), 5) for k, v in lm.items()}

        if has_text:
            roll = model.rollout_autoregressive(
                batch, steps=a.steps, dt=1.0 / hz, generate_text=not a.no_text,
                n_flow_steps=a.n_flow_steps, seed=42 + i, feedback=True,
                text_source=a.text_source, text_trigger=a.text_trigger,
                onset_threshold=a.onset_threshold, onset_consecutive=a.onset_consecutive,
                min_gap_sec=a.min_gap_sec, refractory_sec=a.refractory_sec,
                chunk_sec=a.chunk_sec, interval_sec=a.interval_sec,
                max_pre_sec=a.max_pre_sec, save_both_texts=False)
        else:
            roll = bb.rollout_autoregressive(batch, steps=a.steps, dt=1.0 / hz,
                                             n_flow_steps=a.n_flow_steps, seed=42 + i, feedback=True)
            roll.setdefault("generated_texts_with_ts", [])
            roll.setdefault("text_source", "none")
            roll.setdefault("text_trigger", "none")

        g = gt_span(sess, s0 + ds.ctx_len, a.steps)
        with np.load(rec["mesh_npz_path"]) as d:
            mesh_mm = d["points_mm"].astype(np.float32)
        meta = {"model": "jepa_v2", "checkpoint": str(a.checkpoint),
                "phase": ck.get("phase"), "stage": ck.get("stage"),
                "model_kind": ck["model_kind"], "best_epoch": ck.get("epoch"),
                "split_by": a.split_by, "dropout_mode": "no_dropout",
                "rollout_mode": "autoregressive_rollout",
                "ptv3": bool(hp.get("use_ptv3")), "slm_model": hp.get("slm_model_name"),
                "_text_trigger": a.text_trigger, "_onset_threshold": a.onset_threshold,
                "_onset_consecutive": a.onset_consecutive, "_min_gap_sec": a.min_gap_sec,
                "_refractory_sec": a.refractory_sec, "_chunk_sec": a.chunk_sec,
                "_max_pre_sec": a.max_pre_sec}
        pay = build_payload(rec, sess, batch, fwd, roll, loss_total, comp, hz,
                            rollout_sec, g, mesh_mm, meta, a.max_chars,
                            not a.no_text_clean, a.top_k_texts)
        vf = verify(pay, a)
        verifs.append({"vessel_base_id": obj, **vf})

        item_id = f"{combo}__item_{i:02d}"
        _write(out_base / "replays" / f"{item_id}.json", {"combo_id": item_id, "item_index": i, **pay})
        if i == 0:
            _write(out_base / "replays" / f"{combo}.json", {"combo_id": combo, **pay})
        od = out_base / "items" / obj
        _write(od / "replay.json", {"combo_id": item_id, "item_index": i, **pay})
        _write(od / "metrics.json", {"vessel_base_id": obj, "session_key": rec["session_key"],
                                     "loss": loss_total, "loss_components": comp,
                                     "metrics": pay["metrics"], "verification": vf,
                                     "text_contract": pay["text_contract"],
                                     "onset_config": pay["onset_config"]})
        _write(od / "texts.json", {"vessel_base_id": obj, "text_source": a.text_source,
                                   "text_trigger": a.text_trigger, "top_k": a.top_k_texts,
                                   "generated_texts_with_ts": pay["text_head"]["generated_texts_with_ts"]})
        pd.DataFrame(pay["steps"]).to_csv(od / "steps.csv", index=False)

        m = pay["metrics"]
        summary.append({"combo_id": item_id, "item_index": i, "session_key": rec["session_key"],
                        "vessel_id": rec.get("vessel_id", ""), "vessel_base_id": obj,
                        "phase": ck.get("phase"), "stage": ck.get("stage"),
                        "rollout_mode": "autoregressive_rollout", "best_epoch": ck.get("epoch"),
                        "predicted_text": pay["text_head"]["predicted_text"],
                        "gate_pass": vf["pass"], **{k: v for k, v in m.items()
                                                   if isinstance(v, (int, float, str, bool))}})
        index.append({"item_index": i, "vessel_base_id": obj, "folder": f"items/{obj}",
                      "replay_json": f"replays/{item_id}.json",
                      "metrics": {k: v for k, v in m.items() if isinstance(v, (int, float))}})

        log(f"   GAZE rmse={m['gaze_rmse_mm']:.1f}mm  cos={m['gaze_ray_cos_mean']:.4f}  "
            f"ang={m['gaze_ray_ang_deg_mean']:.2f}°  miss={m['miss_rate']:.2f}")
        log(f"   HEAD rmse={m['head_rmse_mm']:.1f}mm  travel={m['head_travel_ratio']:.2f}  "
            f"hp95={m['head_speed_p95_mm_s']:.0f}mm/s")
        log(f"   TEXT kept={m['text_count']}/{a.top_k_texts} chars={m['text_mean_chars']:.1f}")
        texts = pay["text_head"]["generated_texts_with_ts"]
        show = texts if a.show_texts <= 0 else texts[: a.show_texts]
        for j, t in enumerate(show, 1):
            log(f"   TEXT[{j}] {t['timestamp_sec']:.2f}s p={t.get('onset_prob',0):.4f} "
                f"[{t.get('trigger','?')}] {t['text']}")
            if a.show_raw and t.get("text_raw") and t["text_raw"] != t["text"]:
                log(f"            raw: {t['text_raw']}")
        log(f"   VERIFY {'PASS' if vf['pass'] else 'FAIL: ' + ', '.join(vf['failed'])}")
        if a.strict and not vf["pass"]:
            raise RuntimeError(f"{obj}: verification failed -> {vf['failed']}")

    test_summary: Dict[str, Any] = {}
    if a.eval_test_objects:
        test_summary = evaluate_test_objects(model, bb, emb, cfg, hz, dev, a, out_base, test_ids)

    _write(out_base / "summary_table.json", summary)
    _write(out_base / "items" / "index.json", index)
    _write(out_base / "verification.json", verifs)
    _write(out_base / "manifest.json", {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "version": cfg.dataset_version, "format": "jepa_v2", "model": "jepa_v2",
        "conditioning": "unconditioned_rollout", "checkpoint": str(a.checkpoint),
        "phase": ck.get("phase"), "stage": ck.get("stage"), "best_epoch": ck.get("epoch"),
        "split_by": a.split_by, "rollout_sec": rollout_sec, "target_hz": hz,
        "num_eval_items": len(chosen), "num_combinations": len(summary),
        "objects": [r["vessel_base_id"] for r in chosen],
        "embedder_model": hp.get("embedder_model"), "speech_dim": hp.get("speech_dim"),
        "global_pts": GLOBAL_PTS, "foveal_pts": FOVEAL_PTS,
        "text_source": a.text_source, "text_trigger": a.text_trigger,
        "onset_config": {"threshold": a.onset_threshold, "consecutive": a.onset_consecutive,
                         "min_gap_sec": a.min_gap_sec, "refractory_sec": a.refractory_sec,
                         "chunk_sec": a.chunk_sec, "max_pre_sec": a.max_pre_sec},
        "text_contract": {"enabled": not a.no_text_clean, "max_chars": a.max_chars,
                          "top_k": a.top_k_texts,
                          "policy": "japanese-whitelist, slash->、 combined, one sentence, top-K"},
        "test_eval": test_summary,
        "gate_pass": all(v["pass"] for v in verifs), "bundle_dir": str(out_base)})
    log(f"\n[done] {len(chosen)} export objects -> {out_base}")
    log(f"       verification: {sum(v['pass'] for v in verifs)}/{len(verifs)} pass")
    if test_summary.get("macro_average"):
        ma = test_summary["macro_average"]
        log(f"       TEST MACRO ({ma['n_objects']} objects, {ma['n_sessions_total']} sessions, "
            f"{ma['n_windows_total']} windows): "
            f"gazeRMSE={ma['gaze_rmse_mm']:.1f}mm cos={ma['gaze_ray_cos_mean']:.4f} "
            f"headRMSE={ma['head_rmse_mm']:.1f}mm")


if __name__ == "__main__":
    main()