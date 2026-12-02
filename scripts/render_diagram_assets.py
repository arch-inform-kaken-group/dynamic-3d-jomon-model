"""Render every input/encoder/latent/output block of the architecture diagram from REAL data + checkpoint.

Assets (PNG+SVG) -> --out_dir
  INPUT
    input_mesh_cache_pottery        32,768-pt canonical cloud, bbox_center c + radius R
    input_foveated_cloud_gaze       128 global + 128 foveal, log-gaze-bias colour, eye->gaze ray
    input_context_window_30hz       1.0 s / 30-frame path + 27-ch sensor grid + e5 speech strip
    input_transcript_ja             ground-truth Japanese utterances w/ timestamps
  ENCODERS
    encoder_surface_tokens          PTv3+foveated S [256,64], gaze-weighted pool, global shape s
    encoder_context_latents         Transformer Z_ctx [30,64] + horizon-query cross-attention [15,30]
  LATENT LEARNING
    latent_jepa_vicreg              Z_hat vs EMA Z_tgt per-dim std + covariance (collapse check)
  GENERATION / OUTPUT
    output_flow_interpolation_denoise   x_t interpolation & one-step x_hat_1 at t=0..1
    output_euler_curves_snapping        K Euler curves converging onto the surface
    output_surface_snapping_ste         raw x_hat_1 -> hard-NN snap residual links
    output_aux_kinematic_head           eye_dir / head_fwd arrows + fixation timeline
    output_text_flow_prefix             K-token unit-RMS text flow (PCA) + resampler/soft-prefix
    output_speech_align                 predicted e5 vs target e5 (cosine)
    output_chunked_rollout              chunk boundaries + fresh noise seeds + context feedback
    output_trajectory_upright           p_mm = p_norm*R + c, (x,-z,y)
    output_commentary_timestamped       frozen-SLM Japanese commentary w/ [start-end]
    contact_sheet                       all panels in one grid
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from config import KinematicsConfig
from models.sequence_dataset import (
    JomonGazeSequenceDataset, UtteranceEmbedder, build_dataset_splits, collate_gaze_windows,
)
from models.encoders import snap_to_surface_cloud
from models.trajectory_jepa import flow_x1_estimate

_avail = {f.name for f in font_manager.fontManager.ttflist}
if not ({"Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo"} & _avail):
    print("[warn] no CJK font -> Japanese panels render as boxes. "
          "Install: sudo apt install fonts-noto-cjk", flush=True)

plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "DejaVu Sans"],
    "axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 200,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 9,
})
UP = lambda a: np.stack([a[..., 0], -a[..., 2], a[..., 1]], axis=-1)   # (x,-z,y) upright
PANELS: list[str] = []


def save(fig, out: Path, name: str):
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    PANELS.append(name)
    print(f"  [asset] {name}.png/.svg", flush=True)


def ax3d(fig, rect=111):
    ax = fig.add_subplot(rect, projection="3d")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=16, azim=-62)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    return ax


def surf_ax(ax, pts_mm, n=2500):
    p = UP(pts_mm[:: max(1, len(pts_mm) // n)])
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=1.2, c="#9aa4b2", alpha=0.25, depthshade=False)


def load_lit(path: Path):
    from training.train_jepa import GazeTrajectoryLightningModule
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "hyper_parameters" not in ck or "state_dict" not in ck:
        raise ValueError(f"{path} lacks hyper_parameters/state_dict")
    hp = dict(ck["hyper_parameters"])
    lit = GazeTrajectoryLightningModule(**hp)
    lit.load_state_dict(ck["state_dict"], strict=True)
    return lit.eval(), hp


def pick_spoken_window(ds):
    for i, (si, s) in enumerate(ds.window_index):
        sess = ds.sessions[si]
        lo = sess["timestamp"][s + ds.ctx_len]
        hi = sess["timestamp"][s + ds.ctx_len + ds.fut_len - 1]
        if any(u["end"] >= lo and u["start"] <= hi for u in sess["utterances"]):
            return i
    raise RuntimeError("No spoken window found in this record")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--version", default="v1")
    ap.add_argument("--split_by", default="object")
    ap.add_argument("--out_dir", type=Path, default=REPO / "diagram_assets")
    ap.add_argument("--rollout_sec", type=float, default=6.0)
    ap.add_argument("--n_flow_steps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--text_source", default="resampler", choices=["resampler", "flow"])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    O = args.out_dir

    lit, hp = load_lit(args.checkpoint)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = lit.model.to(dev).eval()
    bb = model.backbone
    cfg = KinematicsConfig(dataset_version=args.version)
    hz = float(cfg.target_hz)
    splits = build_dataset_splits(cfg, args.split_by, verbose=False)
    pool = splits["val_spoken"] or splits["test"] or splits["train"]
    rec = next(r for r in pool if r["has_utterances"])

    emb_name = str(hp.get("embedder_model") or "intfloat/multilingual-e5-large")
    emb = UtteranceEmbedder(emb_name, cfg.processed_root / "utterance_emb_cache")
    ds = JomonGazeSequenceDataset([rec], emb, target_hz=hz, context_sec=1.0, horizon_sec=0.5,
                                  stride_sec=0.5, global_pts=128, foveal_pts=128,
                                  spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
                                  speech_dropout_prob=0.0, is_train=False)
    if ds.speech_dim != int(hp["speech_dim"]):
        raise ValueError(f"e5 dim {ds.speech_dim} != ckpt speech_dim {hp['speech_dim']}")
    batch = collate_gaze_windows([ds[pick_spoken_window(ds)]])
    batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    # authoritative canonical frame from the mesh cache (not the batch)
    with np.load(rec["mesh_npz_path"]) as d:
        mesh_mm = d["points_mm"].astype(np.float32)
        mesh_col = d["colors"].astype(np.float32) if "colors" in d else None
        C = d["bbox_center"].astype(np.float32)
        R = float(d["vessel_radius_mm"])
    if abs(R - float(batch["vessel_radius_mm"][0])) > 1e-3:
        raise ValueError("npz radius != batch radius (stale mesh cache)")
    mm = lambda norm: norm * R + C

    ck = batch["ctx_kin"][0].cpu().numpy()
    cx = batch["ctx_x"][0].cpu().numpy()
    D = ds.speech_dim
    cloud = batch["cloud_feats"][0].cpu().numpy()
    bias = batch["log_gaze_bias"][0].cpu().numpy()
    gt = batch["fut_pos_norm"][0].cpu().numpy()
    K = int(getattr(model, "num_text_tokens", model.text_head.resampler.latents.size(1)))
    emb_rms = getattr(model.text_head, "emb_rms", None)
    if emb_rms is None:
        w = model.text_head.lm.get_input_embeddings().weight.detach().float()
        emb_rms = float(w.pow(2).mean().sqrt().clamp(min=1e-6))

    # ---------------- forward + rollout ----------------
    with torch.no_grad():
        out = model(batch)
        roll = model.rollout_autoregressive(
            batch, steps=int(args.rollout_sec * hz), dt=1 / hz, generate_text=True,
            n_flow_steps=args.n_flow_steps, chunk_sec=5.0, max_new_tokens=64,
            seed=args.seed, text_source=args.text_source,
        )
        surf, _ = bb.surface_enc(batch["cloud_feats"], batch["log_gaze_bias"])
        gshape = bb.global_shape_proj(surf.mean(dim=1))
        ctx_lat = bb.context_encoder(batch["ctx_x"], surf, batch["log_gaze_bias"])
        q = bb.horizon_queries.expand(1, -1, -1)
        _, attn_w = bb.lat_attn(q, ctx_lat, ctx_lat, need_weights=True, average_attn_weights=True)
        cond = bb._condition(out["pred_latents"], surf)

        # trajectory flow: interpolation + one-step denoise
        noise = torch.randn_like(batch["fut_pos_norm"])
        interp, eul = {}, []
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            tt = torch.full((1, 1, 1), t, device=dev)
            x_t = (1 - tt) * noise + tt * batch["fut_pos_norm"]
            interp[t] = flow_x1_estimate(bb.traj_flow, x_t, tt, cond)[0].cpu().numpy()
        x = noise.clone(); h = 1.0 / args.n_flow_steps
        for i in range(args.n_flow_steps):
            v = bb.traj_flow(x, torch.full((1, 1, 1), i * h, device=dev), cond)
            x = x + v * h
            if i % max(1, args.n_flow_steps // 10) == 0 or i == args.n_flow_steps - 1:
                eul.append(x[0].cpu().numpy().copy())
        raw_final = x[0].cpu().numpy()
        snapped = snap_to_surface_cloud(x, batch["mesh_points_norm"])[0].cpu().numpy()

        # text flow: K real tokens, unit-RMS target (matches training exactly)
        act = [t for t in batch["utterance_text"] if t.strip()]
        if not act:
            raise RuntimeError("selected window has no utterance text")
        enc = model.text_head.tokenizer(act, padding="max_length", truncation=True, max_length=K,
                                        add_special_tokens=False, return_tensors="pt").to(dev)
        e = model.text_head.lm.get_input_embeddings()(enc["input_ids"]).float()
        tgt = e / emb_rms                                        # [A,K,H]
        jc = out["pred_latents"].mean(1)
        tcond = jc.unsqueeze(1).expand(-1, K, -1)
        xt = torch.randn_like(tgt)
        tpath = [xt[0, 0].cpu().numpy()]
        for i in range(args.n_flow_steps):
            v = model.text_flow(xt, torch.full((1, 1, 1), i * h, device=dev), tcond)
            xt = xt + v * h
            tpath.append(xt[0, 0].cpu().numpy())
        soft_prefix = (xt * emb_rms)[0].cpu().numpy()             # [K,H] as deployed
        res_prefix = model.text_head.resampler(out["pred_latents"])[0].cpu().numpy()

    S = surf[0].float().cpu().numpy()
    Zc = ctx_lat[0].float().cpu().numpy()
    Zh = out["pred_latents"][0].float().cpu().numpy()
    Zt = out["target_latents"][0].float().cpu().numpy() if "target_latents" in out else None
    AW = attn_w[0].float().cpu().numpy()
    roll_mm = UP(roll["snapped_pos_norm"][0].cpu().numpy() * R + C)
    eye = roll["eye_dir"][0].cpu().numpy(); head = roll["head_fwd"][0].cpu().numpy()
    fixp = torch.sigmoid(roll["fix_logits"])[0].cpu().numpy()
    texts = roll["generated_texts_with_ts"]

    # ================= INPUT =================
    fig = plt.figure(figsize=(5, 5)); ax = ax3d(fig)
    st = max(1, len(mesh_mm) // 8000)
    p = UP(mesh_mm[::st]); col = mesh_col[::st] if mesh_col is not None else None
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=1.5,
               c=col if col is not None else p[:, 2],
               cmap="copper" if col is None else None, alpha=0.8, depthshade=False)
    ax.scatter(*UP(C), marker="*", s=160, c="red")
    ax.set_title(f"Mesh cache {len(mesh_mm):,} pts\nc=({C[0]:.0f},{C[1]:.0f},{C[2]:.0f})  R={R:.0f} mm")
    save(fig, O, "input_mesh_cache_pottery")

    fig = plt.figure(figsize=(5.4, 5)); ax = ax3d(fig)
    surf_ax(ax, mesh_mm)
    cm = UP(mm(cloud[:, 0:3])); g = cloud[:, 9] == 0; f = ~g
    ax.scatter(cm[g, 0], cm[g, 1], cm[g, 2], s=6, c="#38bdf8", label=f"{g.sum()} global FPS")
    sc = ax.scatter(cm[f, 0], cm[f, 1], cm[f, 2], s=10, c=bias[f], cmap="hot",
                    label=f"{f.sum()} foveal (bias)")
    fig.colorbar(sc, ax=ax, shrink=0.5, label="log(I+ε)")
    eo = UP(mm(ck[-1, 12:15])); gp = UP(mm(ck[-1, 0:3]))
    ax.plot(*zip(eo, gp), c="#00f5d4", lw=2); ax.scatter(*gp, s=60, c="#facc15")
    ax.set_title("Foveated cloud [256,10] + eye→gaze ray"); ax.legend(loc="upper left", fontsize=7)
    save(fig, O, "input_foveated_cloud_gaze")

    fig = plt.figure(figsize=(9, 4.2)); ax = ax3d(fig, 121)
    cp = UP(mm(ck[:, 0:3]))
    ax.plot(cp[:, 0], cp[:, 1], cp[:, 2], c="#f59e0b", lw=2)
    ax.scatter(cp[:, 0], cp[:, 1], cp[:, 2], c=np.arange(len(cp)), cmap="turbo", s=14)
    ax.set_title(f"30 Hz · 1.0 s context [{len(cp)},{cx.shape[-1]}]")
    ax2 = fig.add_subplot(222)
    g27 = ck[:, :27]
    g27n = (g27 - g27.min(0)) / (np.ptp(g27, axis=0) + 1e-8)      # NumPy-2 safe
    ax2.imshow(g27n.T, aspect="auto", cmap="viridis")
    ax2.set_title("27-ch kinematic sensor grid"); ax2.set_xlabel("frame"); ax2.set_ylabel("channel")
    ax3 = fig.add_subplot(224)
    ax3.plot(np.linalg.norm(cx[:, 27:27 + D], axis=1), label="‖e5", c="#38bdf8")
    ax3.plot(cx[:, 27 + D], label="mask", c="#22c55e")
    ax3.plot(cx[:, 28 + D], label="onset", c="#f472b6")
    ax3.legend(fontsize=7); ax3.set_title(f"e5 conditioning ({D}-D)"); ax3.set_xlabel("frame")
    save(fig, O, "input_context_window_30hz")

    fig, ax = plt.subplots(figsize=(5, 2.4)); ax.axis("off")
    lines = [f"[{u['start']:.1f}–{u['end']:.1f}s] {u['text']}" for u in rec["utterances"][:5]]
    ax.text(0.02, 0.95, "日本語の書き起こし\n" + "\n".join(lines), va="top", fontsize=9,
            bbox=dict(fc="#fffbeb", ec="#f59e0b"))
    save(fig, O, "input_transcript_ja")

    # ================= ENCODERS =================
    fig = plt.figure(figsize=(9, 3.8))
    ax = fig.add_subplot(131)
    ax.imshow(S, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_title(f"surface tokens S [{S.shape[0]},{S.shape[1]}]"); ax.set_xlabel("d"); ax.set_ylabel("point")
    ax2 = fig.add_subplot(132)
    order = np.argsort(-bias)
    ax2.plot(bias[order], c="#ef4444", lw=1.2, label="log gaze bias (sorted)")
    ax2.axhline(0, ls=":", c="k"); ax2.legend(fontsize=6)
    ax2.set_title("attention bias b_i"); ax2.set_xlabel("point rank")
    ax3 = fig.add_subplot(133)
    ax3.bar(np.arange(gshape.numel()), gshape[0].float().cpu().numpy(), color="#8b5cf6")
    ax3.set_title(f"global shape s [{gshape.numel()}]"); ax3.set_xlabel("d")
    save(fig, O, "encoder_surface_tokens")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].imshow(Zc, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    axes[0].set_title(f"Z_ctx [{Zc.shape[0]},{Zc.shape[1]}] (Transformer, GRU-free)")
    axes[0].set_xlabel("d"); axes[0].set_ylabel("context frame")
    axes[1].imshow(AW, aspect="auto", cmap="magma")
    axes[1].set_title(f"horizon-query cross-attn [{AW.shape[0]},{AW.shape[1]}]")
    axes[1].set_xlabel("context frame"); axes[1].set_ylabel("horizon step")
    save(fig, O, "encoder_context_latents")

    # ================= JEPA / VICReg =================
    fig = plt.figure(figsize=(9, 3.6))
    ax = fig.add_subplot(131)
    ax.imshow(Zh, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_title(f"Z_hat [{Zh.shape[0]},{Zh.shape[1]}]"); ax.set_xlabel("d")
    ax2 = fig.add_subplot(132)
    sp = Zh.reshape(-1, Zh.shape[-1]).std(0)
    ax2.plot(sp, "-o", ms=2, c="#22c55e", label=f"pred std (mean {sp.mean():.2f})")
    if Zt is not None:
        stt = Zt.reshape(-1, Zt.shape[-1]).std(0)
        ax2.plot(stt, "-o", ms=2, c="#f59e0b", label=f"EMA tgt std (mean {stt.mean():.2f})")
    ax2.axhline(0.5, ls="--", c="#ef4444", label="VICReg hinge 0.5")
    ax2.legend(fontsize=6); ax2.set_title("per-dim std (collapse check)"); ax2.set_xlabel("d")
    ax3 = fig.add_subplot(133)
    zc = Zh.reshape(-1, Zh.shape[-1]); zc = zc - zc.mean(0)
    cov = (zc.T @ zc) / max(1, len(zc) - 1)
    off = cov - np.diag(np.diag(cov))
    ax3.imshow(off, cmap="bwr", vmin=-np.abs(off).max(), vmax=np.abs(off).max())
    ax3.set_title(f"off-diag cov  L={np.abs(off).sum()/off.shape[0]:.3f}")
    save(fig, O, "latent_jepa_vicreg")

    # ================= TRAJECTORY FLOW =================
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    g2 = UP(mm(gt)); ax.plot(g2[:, 0], g2[:, 2], "k--", lw=2, label="x₁ GT")
    n2 = UP(mm(noise[0].cpu().numpy())); ax.plot(n2[:, 0], n2[:, 2], ":", c="#94a3b8", label="x₀ noise")
    for t, c in zip((0.0, 0.25, 0.5, 0.75, 1.0), plt.cm.plasma(np.linspace(0, 1, 5))):
        qq = UP(mm(interp[t])); ax.plot(qq[:, 0], qq[:, 2], c=c, lw=1.4, label=f"x̂₁ @ t={t}")
    ax.legend(fontsize=7); ax.set_title("Rectified flow: x_t → denoised x̂₁")
    ax.set_xlabel("upright x (mm)"); ax.set_ylabel("upright z (mm)  [= raw y]")
    save(fig, O, "output_flow_interpolation_denoise")

    fig = plt.figure(figsize=(5.4, 5)); ax = ax3d(fig)
    surf_ax(ax, mesh_mm)
    for k, cu_ in enumerate(eul):
        qq = UP(mm(cu_))
        ax.plot(qq[:, 0], qq[:, 1], qq[:, 2], c=plt.cm.plasma(k / max(1, len(eul) - 1)), lw=1, alpha=0.85)
    qq = UP(mm(snapped)); ax.plot(qq[:, 0], qq[:, 1], qq[:, 2], c="#22c55e", lw=2.5, label="snapped x₁")
    ax.set_title(f"Euler K={args.n_flow_steps} integration curves"); ax.legend(fontsize=7)
    save(fig, O, "output_euler_curves_snapping")

    fig = plt.figure(figsize=(5.4, 5)); ax = ax3d(fig)
    surf_ax(ax, mesh_mm)
    r2 = UP(mm(raw_final)); s2 = UP(mm(snapped))
    ax.scatter(r2[:, 0], r2[:, 1], r2[:, 2], c="#ef4444", s=18, label="raw x̂₁")
    ax.scatter(s2[:, 0], s2[:, 1], s2[:, 2], c="#22c55e", s=18, label="hard-NN snap")
    for a, b in zip(r2, s2):
        ax.plot(*zip(a, b), c="#64748b", lw=0.7)
    ax.set_title("Hard-NN + soft-min STE snapping"); ax.legend(fontsize=7)
    save(fig, O, "output_surface_snapping_ste")

    # ================= AUX + SPEECH =================
    fig = plt.figure(figsize=(8, 4)); ax = ax3d(fig, 121)
    surf_ax(ax, mesh_mm, 1200)
    ax.plot(roll_mm[:, 0], roll_mm[:, 1], roll_mm[:, 2], c="#22c55e", lw=1.5)
    idx = np.arange(0, len(roll_mm), max(1, len(roll_mm) // 12))
    ax.quiver(roll_mm[idx, 0], roll_mm[idx, 1], roll_mm[idx, 2],
              eye[idx, 0], eye[idx, 1], eye[idx, 2], length=18, color="#00f5d4", arrow_length_ratio=0.3)
    ax.quiver(roll_mm[idx, 0], roll_mm[idx, 1], roll_mm[idx, 2],
              head[idx, 0], head[idx, 1], head[idx, 2], length=14, color="#e879f9", arrow_length_ratio=0.3)
    ax.set_title("eye_dir (cyan) / head_fwd (magenta)")
    ax2 = fig.add_subplot(122)
    ax2.plot(np.arange(len(fixp)) / hz, fixp, c="#f59e0b", label="sigmoid(fix_logits)")
    ax2.axhline(0.5, ls=":", c="k"); ax2.set_xlabel("t (s)")
    ax2.set_title("fixation probability"); ax2.legend(fontsize=7)
    save(fig, O, "output_aux_kinematic_head")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    pe = out["pred_speech_emb"][0].float().cpu().numpy()
    te = batch["target_speech_emb"][0].float().cpu().numpy()
    cos = float(pe @ te / (np.linalg.norm(pe) * np.linalg.norm(te) + 1e-8))
    axes[0].plot(pe[:64], label="pred e5", c="#38bdf8", lw=1)
    axes[0].plot(te[:64], label="target e5", c="#f59e0b", lw=1)
    axes[0].legend(fontsize=7); axes[0].set_title(f"speech_align_head  cos={cos:.3f}")
    axes[0].set_xlabel("e5 dim (first 64)")
    axes[1].bar(["cosine"], [cos], color="#22c55e" if cos > 0 else "#ef4444")
    axes[1].set_ylim(-1, 1); axes[1].axhline(0, c="k", lw=0.8)
    axes[1].set_title("alignment (loss = 1 − cos)")
    save(fig, O, "output_speech_align")

    # ================= TEXT =================
    P = np.stack(tpath + [tgt[0, 0].cpu().numpy()])
    Pc = P - P.mean(0)
    _, _, Vt = np.linalg.svd(Pc, full_matrices=False)
    P2 = Pc @ Vt[:2].T
    fig = plt.figure(figsize=(9.5, 3.6))
    ax = fig.add_subplot(131)
    ax.plot(P2[:, 0], P2[:, 1], "-o", ms=3, c=plt.cm.plasma(0.6), label="text-flow Euler")
    ax.plot(*zip(P2[0], P2[-1]), "k--", lw=1, label="noise→target")
    ax.scatter(*P2[0], c="#94a3b8", s=40); ax.scatter(*P2[-1], c="#22c55e", s=40)
    ax.legend(fontsize=6); ax.set_title(f"v_ψ in ℝ{soft_prefix.shape[1]} (PCA, token 0)")
    ax2 = fig.add_subplot(132)
    ax2.imshow(res_prefix[:, :64], aspect="auto", cmap="magma")
    ax2.set_title(f"resampler {res_prefix.shape[0]}×{res_prefix.shape[1]} (CE path)")
    ax3 = fig.add_subplot(133)
    ax3.imshow(soft_prefix[:, :64], aspect="auto", cmap="magma")
    ax3.set_title(f"flow prefix {soft_prefix.shape[0]}×{soft_prefix.shape[1]} (×emb_rms)")
    save(fig, O, "output_text_flow_prefix")

    # ================= ROLLOUT / OUTPUT =================
    H = int(bb.horizon_len)
    nchunk = int(np.ceil(len(roll_mm) / H))
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
    tt = np.arange(len(roll_mm)) / hz
    spd = np.linalg.norm(np.diff(roll_mm, axis=0, prepend=roll_mm[:1]), axis=-1) * hz
    axes[0].plot(tt, spd, c="#22c55e", lw=1)
    for c in range(1, nchunk):
        axes[0].axvline(c * H / hz, c="#ef4444", ls="--", lw=0.8)
    axes[0].set_ylabel("speed (mm/s)")
    axes[0].set_title(f"chunked rollout: {nchunk} chunks × H={H}, fresh noise seed per chunk")
    chunk_id = np.arange(len(roll_mm)) // H
    axes[1].scatter(tt, fixp, c=chunk_id, cmap="tab20", s=6)
    axes[1].set_ylabel("fix prob"); axes[1].set_xlabel("t (s)")
    save(fig, O, "output_chunked_rollout")

    fig = plt.figure(figsize=(5.4, 5)); ax = ax3d(fig)
    surf_ax(ax, mesh_mm)
    sc = ax.scatter(roll_mm[:, 0], roll_mm[:, 1], roll_mm[:, 2], c=tt, cmap="turbo", s=6)
    ax.plot(roll_mm[:, 0], roll_mm[:, 1], roll_mm[:, 2], c="#22c55e", lw=1, alpha=0.6)
    fig.colorbar(sc, ax=ax, shrink=0.5, label="t (s)")
    ax.set_title("p_mm = p_norm·R + c ; (x,−z,y) upright")
    save(fig, O, "output_trajectory_upright")

    fig, ax = plt.subplots(figsize=(5.6, 2.8)); ax.axis("off")
    body = "\n".join(f"[{e['timestamp_sec']:.1f}–{e['end_sec']:.1f}s] {e['text']}" for e in texts[:5])
    ax.text(0.02, 0.96, f"frozen Qwen2.5 · text_source={args.text_source}\n" + body,
            va="top", fontsize=8.5, bbox=dict(fc="#f5f3ff", ec="#8b5cf6"))
    save(fig, O, "output_commentary_timestamped")

    # ================= CONTACT SHEET =================
    n = len(PANELS); ncol = 4; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.1 * nrow))
    for a, name in zip(axes.ravel(), PANELS + [""] * (nrow * ncol - n)):
        a.axis("off")
        if name:
            a.imshow(plt.imread(O / f"{name}.png")); a.set_title(name, fontsize=7)
    save(fig, O, "contact_sheet")
    print(f"[done] {len(PANELS)} assets -> {O}", flush=True)


if __name__ == "__main__":
    main()