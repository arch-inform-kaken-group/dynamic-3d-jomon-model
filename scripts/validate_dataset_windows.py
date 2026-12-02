"""Strict train/val dataset validation with 3D input/output rendering.

Pulls windows directly from JomonGazeSequenceDataset, verifies every tensor the
model consumes (shapes, channel layout, normalization, speech dropout semantics,
gaze-bias field, foveated cloud), and renders:
  * cached mesh + foveated cloud (global vs foveal, colored by log gaze bias)
  * context gaze trail (MODEL INPUT) and future gaze trail (MODEL TARGET/OUTPUT)
  * eye-origin ray and head-forward vector at the anchor step
  * kinematics (speed / fixation), speech channels (mask / onset / emb norm)
  * gaze-bias decay vs distance to the anchor gaze point
Writes one self-contained HTML report and prints a console audit.
Hard violations raise RuntimeError. Soft anomalies are WARN rows.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import KinematicsConfig
from models.sequence_dataset import (
    JomonGazeSequenceDataset,
    UtteranceEmbedder,
    build_dataset_splits,
    collate_gaze_windows,
)

# ctx_kin / fut_kin channel layout (27 dims)
CH = {
    "pos": slice(0, 3), "normals": slice(3, 6), "vel": slice(6, 9), "acc": slice(9, 12),
    "eye_orig": slice(12, 15), "eye_dir": slice(15, 18), "head_pos": slice(18, 21),
    "head_fwd": slice(21, 24), "ang_vel": slice(24, 25), "incidence": slice(25, 26),
    "fix": slice(26, 27),
}


class Audit:
    def __init__(self) -> None:
        self.rows: List[Dict[str, str]] = []

    def _add(self, scope: str, check: str, status: str, detail: str = "") -> None:
        self.rows.append({"scope": scope, "check": check, "status": status, "detail": detail})

    def ok(self, scope: str, check: str, detail: str = "") -> None:
        self._add(scope, check, "PASS", detail)

    def warn(self, scope: str, check: str, detail: str = "") -> None:
        self._add(scope, check, "WARN", detail)

    def fail(self, scope: str, check: str, detail: str = "") -> None:
        self._add(scope, check, "FAIL", detail)
        raise RuntimeError(f"[{scope}] CHECK FAILED: {check} :: {detail}")

    @property
    def n_fail(self) -> int:
        return sum(1 for r in self.rows if r["status"] == "FAIL")

    @property
    def n_warn(self) -> int:
        return sum(1 for r in self.rows if r["status"] == "WARN")

    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["scope", "check", "status", "detail"])


def _finite(name: str, t: torch.Tensor) -> None:
    if not torch.isfinite(t).all():
        raise ValueError(f"{name} contains NaN/Inf (shape={tuple(t.shape)})")


def _load_center_radius(rec: Dict[str, Any]) -> Tuple[np.ndarray, float]:
    with np.load(rec["mesh_npz_path"]) as d:
        if "bbox_center" not in d or "vessel_radius_mm" not in d:
            raise KeyError(f"mesh npz {rec['mesh_npz_path']} missing bbox_center/vessel_radius_mm")
        return d["bbox_center"].astype(np.float32), float(d["vessel_radius_mm"])


def validate_and_prepare(
    item: Dict[str, Any],
    ds: JomonGazeSequenceDataset,
    split: str,
    ds_idx: int,
    center: np.ndarray,
    radius: float,
    audit: Audit,
) -> Dict[str, Any]:
    scope = f"{split}#{ds_idx}:{item['session_key']}"
    D = int(ds.speech_dim)
    W, H = ds.ctx_len, ds.fut_len

    ctx_x, ctx_kin = item["ctx_x"], item["ctx_kin"]
    fut_kin, fut_pos_norm, fut_pos_mm = item["fut_kin"], item["fut_pos_norm"], item["fut_pos_mm"]
    cloud, bias, mesh = item["cloud_feats"], item["log_gaze_bias"], item["mesh_points_norm"]

    # ---- shapes ----
    if tuple(ctx_x.shape) != (W, 27 + D + 2):
        audit.fail(scope, "ctx_x shape", f"got {tuple(ctx_x.shape)}, want {(W, 27 + D + 2)}")
    if tuple(ctx_kin.shape) != (W, 27) or tuple(fut_kin.shape) != (H, 27):
        audit.fail(scope, "kin shape", f"ctx_kin={tuple(ctx_kin.shape)} fut_kin={tuple(fut_kin.shape)}")
    if tuple(fut_pos_norm.shape) != (H, 3) or tuple(fut_pos_mm.shape) != (H, 3):
        audit.fail(scope, "fut pos shape", f"{tuple(fut_pos_norm.shape)} / {tuple(fut_pos_mm.shape)}")
    if tuple(cloud.shape[1:]) != (10,) or cloud.shape[0] != ds.global_pts + ds.foveal_pts:
        audit.fail(scope, "cloud_feats shape", f"{tuple(cloud.shape)}")
    if bias.shape[0] != cloud.shape[0]:
        audit.fail(scope, "log_gaze_bias length", f"{bias.shape[0]} vs {cloud.shape[0]}")
    audit.ok(scope, "shapes", f"ctx={tuple(ctx_x.shape)} fut={tuple(fut_pos_norm.shape)} cloud={tuple(cloud.shape)}")

    # ---- finiteness ----
    for nm, t in [("ctx_x", ctx_x), ("ctx_kin", ctx_kin), ("fut_kin", fut_kin),
                  ("fut_pos_norm", fut_pos_norm), ("fut_pos_mm", fut_pos_mm),
                  ("cloud_feats", cloud), ("log_gaze_bias", bias), ("mesh_points_norm", mesh),
                  ("last_ctx_pos_norm", item["last_ctx_pos_norm"]), ("target_speech_emb", item["target_speech_emb"])]:
        try:
            _finite(nm, t)
        except ValueError as e:
            audit.fail(scope, "finiteness", str(e))
    audit.ok(scope, "finiteness", "all tensors finite")

    # ---- channel-layout consistency ----
    if not torch.allclose(ctx_x[:, :27], ctx_kin, atol=1e-5):
        audit.fail(scope, "ctx_x[:,:27] == ctx_kin", "mismatch")
    if not torch.allclose(item["last_ctx_pos_norm"], ctx_kin[-1, CH["pos"]], atol=1e-6):
        audit.fail(scope, "last_ctx_pos_norm == ctx_kin[-1,:3]", "mismatch")
    recon = fut_pos_norm * float(radius) + torch.from_numpy(center)
    if not torch.allclose(recon, fut_pos_mm, atol=1e-3):
        audit.fail(scope, "fut_pos_mm == fut_pos_norm*R + center", f"max err {(recon - fut_pos_mm).abs().max():.4g} mm")
    audit.ok(scope, "channel/normalization consistency", "ctx_x|ctx_kin, anchor, norm<->mm all agree")

    # ---- value ranges ----
    cn = ctx_kin.numpy()
    if np.abs(cn[:, CH["pos"]]).max() > 1.5 or np.abs(fut_pos_norm.numpy()).max() > 1.5:
        audit.fail(scope, "normalized position range", "exceeds +/-1.5")
    if not np.isin(cn[:, CH["fix"]], (0.0, 1.0)).all():
        audit.fail(scope, "fixation binary", f"vals={np.unique(cn[:, CH['fix']])[:5]}")
    nrm = np.linalg.norm(cn[:, CH["normals"]], axis=-1)
    if np.abs(nrm - 1.0).max() > 1e-3:
        audit.warn(scope, "ctx normals unit", f"max dev {np.abs(nrm - 1).max():.4g}")
    if mesh.numpy().__abs__().max() > 1.05:
        audit.warn(scope, "mesh norm range", f"max {mesh.abs().max():.4f}")
    speeds_mm_s = np.linalg.norm(cn[:, CH["vel"]], axis=-1) * radius
    if speeds_mm_s.max() > 5000.0:
        audit.warn(scope, "context speed plausibility", f"max {speeds_mm_s.max():.0f} mm/s")

    # ---- speech channels / dropout semantics ----
    emb = ctx_x[:, 27:27 + D].numpy()
    mask = ctx_x[:, 27 + D].numpy()
    onset = ctx_x[:, 27 + D + 1].numpy()
    if not np.isin(mask, (0.0, 1.0)).all():
        audit.fail(scope, "speaking mask binary", f"vals={np.unique(mask)[:5]}")
    if onset.min() < 0.0 or onset.max() > 1.0:
        audit.fail(scope, "onset range", f"[{onset.min()}, {onset.max()}]")
    if mask.sum() > 0:
        if not np.allclose(emb[mask == 0], 0.0, atol=1e-6):
            audit.fail(scope, "speech emb zero outside utterance", "nonzero rows where mask==0")
        n_on = np.linalg.norm(emb[mask == 1], axis=-1)
        if np.abs(n_on - 1.0).max() > 0.05:
            audit.warn(scope, "speech emb L2 (e5 normalized)", f"norm range [{n_on.min():.3f},{n_on.max():.3f}]")
        if onset[mask == 1].max() <= 0.0:
            audit.warn(scope, "onset active with mask", "onset all zero while speaking")
    else:
        if not np.allclose(emb, 0.0, atol=1e-6):
            audit.fail(scope, "dropped window speech emb", "nonzero emb with zero mask")
    hs = float(item["has_speech_target"])
    utt = str(item.get("utterance_text", "")).strip()
    if (hs > 0.5) != bool(utt):
        audit.fail(scope, "has_speech_target <-> utterance_text", f"hs={hs} utt={utt[:40]!r}")
    if hs > 0.5:
        tn = float(torch.norm(item["target_speech_emb"]))
        if abs(tn - 1.0) > 0.05:
            audit.warn(scope, "target_speech_emb L2", f"{tn:.3f}")
    else:
        if float(torch.norm(item["target_speech_emb"])) > 1e-6:
            audit.fail(scope, "silent window target emb", "nonzero target_speech_emb")
    audit.ok(scope, "speech channels", f"mask_sum={int(mask.sum())} has_speech={hs:.0f} utt={utt[:32]!r}")

    # ---- foveated cloud + gaze bias ----
    cf = cloud.numpy()
    if not np.isin(cf[:, 9], (0.0, 1.0)).all():
        audit.fail(scope, "is_foveal binary", f"{np.unique(cf[:, 9])}")
    n_fov = int(cf[:, 9].sum())
    if n_fov != ds.foveal_pts or cf.shape[0] - n_fov != ds.global_pts:
        audit.fail(scope, "foveal/global counts", f"fov={n_fov} glob={cf.shape[0] - n_fov}")
    if cf[:, 6:9].min() < -1e-6 or cf[:, 6:9].max() > 1.0 + 1e-6:
        audit.fail(scope, "cloud colors range", f"[{cf[:, 6:9].min()}, {cf[:, 6:9].max()}]")
    b = bias.numpy()
    if b.min() < -14.5:
        audit.fail(scope, "log_gaze_bias floor", f"min {b.min():.3f}")
    cloud_mm = cf[:, 0:3] * radius
    anchor = cn[-1, CH["pos"]] * radius
    d_top = float(np.linalg.norm(cloud_mm[int(np.argmax(b))] - anchor))
    if d_top > ds.foveal_radius_mm * 3.0:
        audit.warn(scope, "gaze bias locality", f"argmax bias point {d_top:.1f} mm from anchor")
    else:
        audit.ok(scope, "gaze bias locality", f"argmax bias {d_top:.1f} mm from anchor (foveal r={ds.foveal_radius_mm:.0f})")

    # ---- render payload (bbox-center-relative mm) ----
    ctx_mm = cn[:, CH["pos"]] * radius
    fut_mm = fut_pos_norm.numpy() * radius
    eye_o = cn[-1, CH["eye_orig"]] * radius
    eye_d = cn[-1, CH["eye_dir"]]
    head_p = cn[-1, CH["head_pos"]] * radius
    head_f = cn[-1, CH["head_fwd"]]
    dt = 1.0 / ds.target_hz
    fv = np.diff(fut_mm, axis=0, prepend=fut_mm[:1]) / dt
    return {
        "scope": scope, "split": split, "idx": ds_idx,
        "session_key": item["session_key"], "vessel": item["vessel_base_id"],
        "mesh_mm": mesh.numpy() * radius,
        "cloud_mm": cloud_mm, "cloud_fov": cf[:, 9], "cloud_bias": b,
        "ctx_mm": ctx_mm, "fut_mm": fut_mm,
        "ctx_speed": speeds_mm_s, "fut_speed": np.linalg.norm(fv, axis=-1),
        "ctx_fix": cn[:, CH["fix"]], "fut_fix": item["fut_fixation"].numpy(),
        "mask": mask, "onset": onset, "emb_norm": np.linalg.norm(emb, axis=-1),
        "eye_o": eye_o, "eye_d": eye_d, "head_p": head_p, "head_f": head_f,
        "anchor": anchor, "radius": radius,
        "utt": utt, "has_speech": hs, "W": W, "H": H, "D": D,
    }


def render_3d(rp: Dict[str, Any], max_mesh_pts: int = 4000) -> go.Figure:
    fig = go.Figure()
    m = rp["mesh_mm"]
    if len(m) > max_mesh_pts:
        m = m[np.linspace(0, len(m) - 1, max_mesh_pts).astype(int)]
    fig.add_trace(go.Scatter3d(x=m[:, 0], y=m[:, 1], z=m[:, 2], mode="markers",
                               marker=dict(size=1.4, color="#8a94a6", opacity=0.22),
                               name="Cached mesh (npz)", hoverinfo="skip"))
    g, f = rp["cloud_fov"] == 0, rp["cloud_fov"] == 1
    c = rp["cloud_mm"]
    fig.add_trace(go.Scatter3d(x=c[g, 0], y=c[g, 1], z=c[g, 2], mode="markers",
                               marker=dict(size=2.0, color="#38bdf8", opacity=0.5),
                               name="Cloud: global FPS", hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=c[f, 0], y=c[f, 1], z=c[f, 2], mode="markers",
                               marker=dict(size=3.0, color=rp["cloud_bias"][f], colorscale="YlOrRd",
                                           showscale=True, colorbar=dict(title="log bias", thickness=8, len=0.5)),
                               name="Cloud: foveal (gaze bias)"))
    k = rp["ctx_mm"]
    fig.add_trace(go.Scatter3d(x=k[:, 0], y=k[:, 1], z=k[:, 2], mode="lines+markers",
                               line=dict(color="#f59e0b", width=5),
                               marker=dict(size=4, color=np.arange(len(k)), colorscale="Turbo", showscale=False),
                               name="INPUT context gaze (1.0 s)"))
    fu = rp["fut_mm"]
    fig.add_trace(go.Scatter3d(x=fu[:, 0], y=fu[:, 1], z=fu[:, 2], mode="lines+markers",
                               line=dict(color="#22c55e", width=5),
                               marker=dict(size=4, color="#22c55e"),
                               name="TARGET future gaze (0.5 s)"))
    a = rp["anchor"]
    fig.add_trace(go.Scatter3d(x=[a[0]], y=[a[1]], z=[a[2]], mode="markers",
                               marker=dict(size=9, color="#facc15", line=dict(color="black", width=2)),
                               name="Anchor (last ctx step)"))
    e = rp["eye_o"]
    fig.add_trace(go.Scatter3d(x=[e[0], a[0]], y=[e[1], a[1]], z=[e[2], a[2]], mode="lines+markers",
                               line=dict(color="#00f5d4", width=3, dash="dash"),
                               marker=dict(size=4, color="#00f5d4"), name="Eye ray"))
    hp, hf = rp["head_p"], rp["head_f"] * (0.35 * rp["radius"])
    fig.add_trace(go.Scatter3d(x=[hp[0], hp[0] + hf[0]], y=[hp[1], hp[1] + hf[1]], z=[hp[2], hp[2] + hf[2]],
                               mode="lines+markers", line=dict(color="#e879f9", width=3),
                               marker=dict(size=3, color="#e879f9"), name="Head fwd"))
    fig.update_layout(
        title=dict(text=f"3D I/O — {rp['scope']} | R={rp['radius']:.0f} mm", font=dict(size=13)),
        template="plotly_dark", height=560, margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", y=0.99),
        scene=dict(aspectmode="data", bgcolor="#10131a"),
    )
    return fig


def render_2d(rp: Dict[str, Any]) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=False, vertical_spacing=0.09,
                        subplot_titles=("Gaze speed (mm/s) + fixation (input | target)",
                                        "Speech channels over context (emb L2 / mask / onset)",
                                        "Gaze-bias field vs distance to anchor (mm)"))
    W = rp["W"]
    t_ctx = np.arange(W) / 30.0
    t_fut = W / 30.0 + np.arange(rp["H"]) / 30.0
    fig.add_trace(go.Scatter(x=t_ctx, y=rp["ctx_speed"], mode="lines", name="ctx speed",
                             line=dict(color="#f59e0b", width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=t_fut, y=rp["fut_speed"], mode="lines", name="fut speed",
                             line=dict(color="#22c55e", width=2)), 1, 1)
    fx = np.where(rp["ctx_fix"] > 0.5)[0]
    if len(fx):
        fig.add_trace(go.Scatter(x=t_ctx[fx], y=rp["ctx_speed"][fx], mode="markers",
                                 marker=dict(size=6, color="#e74c3c", symbol="circle"),
                                 name="ctx fixation"), 1, 1)
    fig.add_vline(x=W / 30.0, line_dash="dash", line_color="#94a3b8", row=1, col=1)
    fig.add_trace(go.Scatter(x=t_ctx, y=rp["emb_norm"], mode="lines", name="speech emb L2",
                             line=dict(color="#38bdf8", width=2)), 2, 1)
    fig.add_trace(go.Scatter(x=t_ctx, y=rp["mask"], mode="lines", name="speaking mask",
                             line=dict(color="#22c55e", width=2)), 2, 1)
    fig.add_trace(go.Scatter(x=t_ctx, y=rp["onset"], mode="lines", name="onset",
                             line=dict(color="#f472b6", width=1, dash="dot")), 2, 1)
    d = np.linalg.norm(rp["cloud_mm"] - rp["anchor"], axis=-1)
    fig.add_trace(go.Scatter(x=d, y=rp["cloud_bias"], mode="markers",
                             marker=dict(size=3, color=rp["cloud_fov"], colorscale=["#38bdf8", "#f59e0b"],
                                         showscale=False), name="global/foveal"), 3, 1)
    fig.update_layout(template="plotly_dark", height=640, margin=dict(l=50, r=20, t=60, b=40),
                      legend=dict(orientation="h", y=1.06), paper_bgcolor="#10131a", plot_bgcolor="#141821")
    fig.update_xaxes(title_text="s", row=1, col=1)
    fig.update_xaxes(title_text="s", row=2, col=1)
    fig.update_xaxes(title_text="dist to anchor (mm)", row=3, col=1)
    return fig

def window_spoken_flags(ds: JomonGazeSequenceDataset) -> np.ndarray:
    """Cheap spoken/silent flag per window WITHOUT calling __getitem__ (no cloud rebuild)."""
    flags = []
    for si, start in ds.window_index:
        sess = ds.sessions[si]
        lo = float(sess["timestamp"][start + ds.ctx_len])
        hi = float(sess["timestamp"][start + ds.ctx_len + ds.fut_len - 1])
        flags.append(any(u["end"] >= lo and u["start"] <= hi for u in sess["utterances"]))
    return np.asarray(flags, dtype=bool)


def coverage_audit(ds: JomonGazeSequenceDataset, split: str) -> Dict[str, Any]:
    """Prove no utterance is dropped: every utterance must overlap >=1 kept window."""
    per_sess_windows: Dict[int, List[Tuple[float, float]]] = {}
    for si, start in ds.window_index:
        sess = ds.sessions[si]
        lo = float(sess["timestamp"][start + ds.ctx_len])
        hi = float(sess["timestamp"][start + ds.ctx_len + ds.fut_len - 1])
        per_sess_windows.setdefault(si, []).append((lo, hi))
    total = covered = 0
    uncovered: List[Dict[str, Any]] = []
    for si, sess in enumerate(ds.sessions):
        wins = per_sess_windows.get(si, [])
        for u in sess["utterances"]:
            total += 1
            hit = any(hi >= u["start"] and lo <= u["end"] for lo, hi in wins)
            covered += int(hit)
            if not hit:
                uncovered.append({"split": split, "session": sess["session_key"],
                                  "utt_id": u.get("id"), "start": u["start"], "end": u["end"],
                                  "text": u["text"][:60]})
    return {"split": split, "utterances_total": total, "utterances_covered": covered,
            "uncovered": uncovered}


def pick_samples(ds, flags: np.ndarray, n: int, mode: str, seed: int) -> List[int]:
    rng = np.random.default_rng(seed)
    spoken = np.where(flags)[0]
    silent = np.where(~flags)[0]
    if mode == "spoken":
        if len(spoken) == 0:
            raise RuntimeError("No spoken windows in this split")
        return rng.choice(spoken, size=min(n, len(spoken)), replace=False).tolist()
    if mode == "mixed":
        k = min(n // 2, len(spoken))
        a = rng.choice(spoken, size=k, replace=False).tolist() if k else []
        b = rng.choice(silent, size=min(n - len(a), len(silent)), replace=False).tolist()
        return sorted(a + b)
    return np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int).tolist()

def main() -> None:
    ap = argparse.ArgumentParser(description="Validate + render train/val dataset windows (3D I/O).")
    ap.add_argument("--version", default="v1", choices=["raw", "v1", "v2"])
    ap.add_argument("--split_by", default="utterance", choices=["utterance", "object"])
    ap.add_argument("--num_samples", type=int, default=6)
    ap.add_argument("--sample_mode", default="mixed", choices=["uniform", "spoken", "mixed"])
    ap.add_argument("--embedder_model", default="intfloat/multilingual-e5-large")
    ap.add_argument("--context_sec", type=float, default=1.0)
    ap.add_argument("--horizon_sec", type=float, default=0.5)
    ap.add_argument("--stride_sec", type=float, default=0.5)
    ap.add_argument("--speech_dropout", type=float, default=0.5)
    ap.add_argument("--batch_check", type=int, default=4)
    ap.add_argument("--max_mesh_pts", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = KinematicsConfig(dataset_version=args.version)
    splits = build_dataset_splits(cfg=cfg, split_by=args.split_by, seed=args.seed, verbose=True)
    train_recs = splits["train"]
    val_recs = splits["val_spoken"] or splits["test"]
    if not train_recs or not val_recs:
        raise RuntimeError(f"Empty split: train={len(train_recs)} val={len(val_recs)}")

    embedder = UtteranceEmbedder(model_name=args.embedder_model,
                                 cache_dir=cfg.processed_root / "utterance_emb_cache")
    common = dict(target_hz=cfg.target_hz, context_sec=args.context_sec, horizon_sec=args.horizon_sec,
                  stride_sec=args.stride_sec, global_pts=128, foveal_pts=128,
                  spatial_sigma_mm=cfg.hololens_2_spatial_error_mm, seed=args.seed)
    ds_train = JomonGazeSequenceDataset(train_recs, embedder, speech_dropout_prob=args.speech_dropout,
                                        is_train=True, **common)
    ds_val = JomonGazeSequenceDataset(val_recs, embedder, speech_dropout_prob=0.0, is_train=False, **common)
    if len(ds_train) == 0 or len(ds_val) == 0:
        raise RuntimeError(f"Zero windows: train={len(ds_train)} val={len(ds_val)}")

    cr = {}
    for recs in (train_recs, val_recs):
        for r in recs:
            if r["vessel_base_id"] not in cr:
                cr[r["vessel_base_id"]] = _load_center_radius(r)

    audit = Audit()
    b = collate_gaze_windows([ds_train[i] for i in range(min(args.batch_check, len(ds_train)))])
    if tuple(b["ctx_x"].shape)[:2] != (min(args.batch_check, len(ds_train)), ds_train.ctx_len):
        audit.fail("global", "collate ctx_x", f"{tuple(b['ctx_x'].shape)}")
    audit.ok("global", "collate_gaze_windows", f"batch={b['ctx_x'].shape[0]}")

    blocks: List[str] = []
    meta_rows: List[Dict[str, Any]] = []
    cov_rows: List[Dict[str, Any]] = []
    first_html = True
    for split, ds in (("train", ds_train), ("val", ds_val)):
        flags = window_spoken_flags(ds)
        cov = coverage_audit(ds, split)
        cov_rows.append({k: cov[k] for k in ("split", "utterances_total", "utterances_covered")})
        if cov["uncovered"]:
            audit.warn(f"{split}-coverage", "utterances with no overlapping window",
                       f"{len(cov['uncovered'])} (dropout-gap regions): {cov['uncovered'][:3]}")
        else:
            audit.ok(f"{split}-coverage", "all utterances covered",
                     f"{cov['utterances_covered']}/{cov['utterances_total']}")
        n_spoken = int(flags.sum())
        audit.ok(f"{split}-windows", "spoken/silent mix",
                 f"{n_spoken}/{len(ds)} spoken ({100*n_spoken/len(ds):.1f}%), "
                 f"{len(ds)-n_spoken} silent; val dropout is OFF so silent != dropped")
        idxs = pick_samples(ds, flags, args.num_samples, args.sample_mode, args.seed)
        for i in idxs:
            item = ds[int(i)]
            center, radius = cr[item["vessel_base_id"]]
            rp = validate_and_prepare(item, ds, split, int(i), center, radius, audit)
            if rp["has_speech"] > 0.5:
                lab = "spoken+input-dropout" if rp["mask"].sum() == 0 else "spoken"
            else:
                lab = "silent-window"
            f3, f2 = render_3d(rp, args.max_mesh_pts), render_2d(rp)
            for fig in (f3, f2):
                blocks.append(pio.to_html(fig, include_plotlyjs=("cdn" if first_html else False),
                                          full_html=False))
                first_html = False
            meta_rows.append({
                "split": split, "ds_idx": int(i), "session": rp["session_key"], "vessel": rp["vessel"],
                "W/H": f"{rp['W']}/{rp['H']}", "speech_state": lab,
                "utterance": (rp["utt"][:60] + "…") if len(rp["utt"]) > 60 else rp["utt"],
                "R_mm": round(rp["radius"], 1),
            })
            blocks.append(
                f"<div class='meta'><b>{rp['scope']}</b> · state={lab} · vessel={rp['vessel']} · "
                f"R={rp['radius']:.1f}mm · utterance: <i>{rp['utt'] or '(silent window)'}</i></div>"
            )

    df_meta = pd.DataFrame(meta_rows)
    df_cov = pd.DataFrame(cov_rows)
    df_audit = audit.dataframe()
    out = args.out or (REPO_ROOT / "reports" / f"dataset_validation_{datetime.now():%Y%m%d_%H%M%S}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"/>
<style>
body{{background:#0f1218;color:#e5e7eb;font-family:Inter,Segoe UI,sans-serif;margin:24px;}}
h1{{font-size:1.4rem}} h2{{font-size:1.1rem;color:#7cc4ff;margin-top:28px}}
.meta{{background:#161b26;border:1px solid #2b3242;border-radius:8px;padding:8px 12px;margin:6px 0;font-size:0.85rem}}
table{{border-collapse:collapse;font-size:0.78rem;margin:8px 0}}
td,th{{border:1px solid #33405a;padding:4px 8px}} th{{background:#1b2232}}
.WARN{{color:#fbbf24}} .FAIL{{color:#f87171}} .PASS{{color:#4ade80}}
</style></head><body>
<h1>Dataset Validation & 3D I/O — {args.version} / {args.split_by} / sample={args.sample_mode}</h1>
<h2>Utterance coverage (no utterance may be lost)</h2>{df_cov.to_html(index=False)}
<h2>Audit</h2>{df_audit.to_html(index=False, escape=False)}
<h2>Sampled windows</h2>{df_meta.to_html(index=False, escape=False)}
<h2>Renders</h2>{''.join(blocks)}
</body></html>"""
    out.write_text(html, encoding="utf-8")
    print(df_cov.to_string(index=False))
    print(df_meta.to_string(index=False))
    print(df_audit.to_string(index=False))
    print(f"\n[report] {out}")
    if audit.n_fail:
        raise RuntimeError(f"{audit.n_fail} hard checks failed")


if __name__ == "__main__":
    main()