"""Render architecture diagram assets from REAL data + checkpoint.
v5: 1024-pt cloud, 6-D delta flow, raycast hits, bounded head, 24-token text."""
import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

def setup_ja_font() -> str:
    try:
        import japanize_matplotlib  # noqa: F401
        return "japanize-matplotlib"
    except Exception:
        pass
    from matplotlib import font_manager
    cands = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/IPAexGothic/ipaexg.ttf",
        str(Path.home() / ".fonts/NotoSansCJK-Regular.ttc"),
    ]
    for p in cands:
        if Path(p).exists():
            font_manager.fontManager.addfont(p)
            name = font_manager.FontProperties(fname=p).get_name()
            matplotlib.rcParams["font.family"] = name
            return name
    raise RuntimeError("No Japanese font. Run: uv pip install japanize-matplotlib")

JA_FONT = setup_ja_font()

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from config import KinematicsConfig
from models.sequence_dataset import (
    FOVEAL_PTS, GLOBAL_PTS, JomonGazeSequenceDataset, UtteranceEmbedder, 
    build_dataset_splits, collate_gaze_windows,
)

plt.rcParams.update({
    "axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 200,
    "axes.grid": False, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.titlesize": 10.5, "axes.titleweight": "bold",
})
UP = lambda a: np.stack([a[..., 0], -a[..., 2], a[..., 1]], axis=-1)
PANELS: list = []

def save(fig, out: Path, name: str):
    try: fig.tight_layout()
    except Exception: pass
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    PANELS.append(name)
    print(f"  [asset] {name}.png/.svg", flush=True)

def clean3d(ax, pts_up, margin=0.10):
    mn, mx = pts_up.min(0), pts_up.max(0)
    c, r = (mn + mx) / 2, np.maximum((mx - mn) / 2 * (1 + margin), 1e-3)
    ax.set_xlim(c[0] - r[0], c[0] + r[0]); ax.set_ylim(c[1] - r[1], c[1] + r[1]); ax.set_zlim(c[2] - r[2], c[2] + r[2])
    try: ax.set_proj_type("ortho")
    except Exception: pass
    ax.set_box_aspect(tuple(r))
    ax.grid(False)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False; pane.set_edgecolor("none")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(elev=12, azim=-60)

def clean2d(ax):
    ax.grid(False)
    ax.tick_params(labelsize=8)

def ghost(ax, MESH_UP, n=2200, s=0.7, alpha=0.28):
    q = MESH_UP[:: max(1, len(MESH_UP) // n)]
    ax.scatter(q[:, 0], q[:, 1], q[:, 2], s=s, c="#cccccc", alpha=alpha, depthshade=False)

def load_lit(path: Path):
    from training.train_jepa import GazeTrajectoryLightningModule
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    hp = dict(ck["hyper_parameters"])
    lit = GazeTrajectoryLightningModule(**hp)
    lit.load_state_dict(ck["state_dict"], strict=True)
    return lit.eval(), hp

def find_demo_window(ds):
    for i, (si, s) in enumerate(ds.window_index):
        sess = ds.sessions[si]
        cs = slice(s, s + ds.ctx_len); fs = slice(s + ds.ctx_len, s + ds.ctx_len + ds.fut_len)
        if sess["speaking_mask"][cs].sum() > 0 and sess["speaking_mask"][fs].sum() > 0:
            return i
    for i, (si, s) in enumerate(ds.window_index):
        sess = ds.sessions[si]
        fs = slice(s + ds.ctx_len, s + ds.ctx_len + ds.fut_len)
        if sess["speaking_mask"][fs].sum() > 0:
            return i
    raise RuntimeError("No spoken window in this record")

def contact_sheet_pil(names, O: Path, cols=4, cell=(760, 620)):
    from PIL import Image, ImageDraw, ImageFont
    fp = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    font = ImageFont.truetype(fp, 22)
    rows = math.ceil(len(names) / cols)
    canvas = Image.new("RGB", (cols * cell[0], rows * cell[1]), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    for i, name in enumerate(names):
        p = O / f"{name}.png"
        if not p.exists(): continue
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell[0] - 28, cell[1] - 70))
        x, y = (i % cols) * cell[0] + 14, (i // cols) * cell[1] + 46
        canvas.paste(im, (x, y))
        dr.text(((i % cols) * cell[0] + 14, (i // cols) * cell[1] + 12), name, fill=(35, 35, 35), font=font)
    canvas.save(O / "contact_sheet.png")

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
                                  stride_sec=0.5, global_pts=GLOBAL_PTS, foveal_pts=FOVEAL_PTS,
                                  spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
                                  speech_dropout_prob=0.0, is_train=False)
    batch = collate_gaze_windows([ds[find_demo_window(ds)]])
    batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    with np.load(rec["mesh_npz_path"]) as d:
        mesh_mm = d["points_mm"].astype(np.float32)
        C = d["bbox_center"].astype(np.float32)
        R = float(d["vessel_radius_mm"])
    mm = lambda norm: norm * R + C
    MESH_UP = UP(mesh_mm)
    
    ck = batch["ctx_kin"][0].cpu().numpy()
    cx = batch["ctx_x"][0].cpu().numpy()
    D = ds.speech_dim
    cloud = batch["cloud_feats"][0].cpu().numpy()
    bias = batch["log_gaze_bias"][0].cpu().numpy()
    
    with torch.no_grad():
        out = model(batch)
        roll = model.rollout_autoregressive(
            batch, steps=int(args.rollout_sec * hz), dt=1 / hz, generate_text=True,
            n_flow_steps=args.n_flow_steps, chunk_sec=5.0, max_new_tokens=24,
            seed=args.seed, text_source=args.text_source)
        surf, _ = bb.surface_enc(batch["cloud_feats"], batch["log_gaze_bias"])
        gshape = bb.global_shape_proj(surf.mean(dim=1))
        ctx_lat = bb.context_encoder(batch["ctx_x"], surf, batch["log_gaze_bias"])
        q = (bb.horizon_queries + bb.slot_emb).expand(1, -1, -1)
        _, attn_w = bb.lat_attn(q, ctx_lat, ctx_lat, need_weights=True, average_attn_weights=True)
        
    S = surf[0].float().cpu().numpy()
    Zc = ctx_lat[0].float().cpu().numpy()
    Zh = out["pred_latents"][0].float().cpu().numpy()
    AW = attn_w[0].float().cpu().numpy()
    
    roll_mm = UP(roll["gaze_hit_norm"][0].cpu().numpy() * R + C)
    head_mm = UP(roll["head_pos_norm"][0].cpu().numpy() * R + C)
    head = roll["head_fwd"][0].cpu().numpy()
    fixp = torch.sigmoid(roll["fix_logits"])[0].cpu().numpy()
    miss = roll["miss_prob"][0].cpu().numpy()
    texts = roll["generated_texts_with_ts"]

    # ================= INPUT =================
    fig = plt.figure(figsize=(5, 5)); ax = fig.add_subplot(111, projection="3d")
    st = max(1, len(mesh_mm) // 8000)
    p = MESH_UP[::st]
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=1.3, c=p[:, 2], cmap="copper", alpha=0.9, depthshade=False)
    clean3d(ax, MESH_UP)
    ax.scatter(*UP(C), marker="*", s=110, c="#d62728", depthshade=False)
    ax.set_title(f"Mesh cache {len(mesh_mm):,} pts\nc=({C[0]:.0f},{C[1]:.0f},{C[2]:.0f})  R={R:.0f} mm")
    save(fig, O, "input_mesh_cache_pottery")

    fig = plt.figure(figsize=(5.4, 5)); ax = fig.add_subplot(111, projection="3d")
    clean3d(ax, MESH_UP); ghost(ax, MESH_UP)
    cm = UP(mm(cloud[:, 0:3])); g = cloud[:, 9] == 0; f = ~g
    ax.scatter(cm[g, 0], cm[g, 1], cm[g, 2], s=6, c="#1f77b4", depthshade=False, label=f"{int(g.sum())} global FPS")
    sc = ax.scatter(cm[f, 0], cm[f, 1], cm[f, 2], s=10, c=bias[f], cmap="hot", vmin=-8, vmax=0,
                    depthshade=False, label=f"{int(f.sum())} foveal (bias)")
    fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.02, label="log(I+ε)")
    ax.set_title(f"Foveated cloud [{GLOBAL_PTS}+{FOVEAL_PTS}, 10] + gaze bias")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    save(fig, O, "input_foveated_cloud_gaze")

    fig = plt.figure(figsize=(8.8, 4.0))
    ax = fig.add_subplot(121, projection="3d")
    clean3d(ax, MESH_UP); ghost(ax, MESH_UP, 3000, 0.6, 0.22)
    cp = UP(mm(ck[:, 0:3]))
    ax.plot(cp[:, 0], cp[:, 1], cp[:, 2], c="#ff7f0e", lw=2.2)
    ax.scatter(cp[:, 0], cp[:, 1], cp[:, 2], c=np.arange(len(cp)), cmap="turbo", s=13, depthshade=False)
    ax.set_title(f"30 Hz · 1.0 s context [{len(cp)},{cx.shape[-1]}]")
    ax2 = fig.add_subplot(222)
    g27 = ck[:, :27]
    g27n = (g27 - g27.min(0)) / (np.ptp(g27, axis=0) + 1e-8)
    ax2.imshow(g27n.T, aspect="auto", cmap="viridis")
    ax2.set_title("27-ch kinematic sensor grid"); ax2.set_xlabel("frame"); ax2.set_ylabel("channel"); clean2d(ax2)
    ax3 = fig.add_subplot(224)
    ax3.plot(np.linalg.norm(cx[:, 27:27 + D], axis=1), label="‖e5‖", c="#1f77b4", lw=1.4)
    ax3.plot(cx[:, 27 + D], label="mask", c="#2ca02c", lw=1.2)
    ax3.plot(cx[:, 28 + D], label="onset", c="#e377c2", lw=1.0)
    ax3.legend(fontsize=7, frameon=False); ax3.set_title(f"e5 speech conditioning ({D}-D)"); ax3.set_xlabel("frame"); clean2d(ax3)
    save(fig, O, "input_context_window_30hz")

    fig, ax = plt.subplots(figsize=(5.4, 2.2)); ax.axis("off")
    lines = [f"[{u['start']:.1f}–{u['end']:.1f}s] {u['text']}" for u in rec["utterances"][:5]]
    ax.text(0.02, 0.95, "日本語の書き起こし (ground truth)\n" + "\n".join(lines), va="top", fontsize=9.5,
            bbox=dict(fc="#fff8e6", ec="#ffbb00", lw=1.2))
    save(fig, O, "input_transcript_ja")

    # ================= ENCODERS & LATENTS =================
    fig = plt.figure(figsize=(8.8, 3.2))
    ax = fig.add_subplot(131)
    ax.imshow(S, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_title(f"surface tokens S [{S.shape[0]},{S.shape[1]}]"); ax.set_xlabel("d"); ax.set_ylabel("point"); clean2d(ax)
    ax2 = fig.add_subplot(132)
    order = np.argsort(-bias)[:128]
    ax2.plot(np.arange(len(order)), bias[order], c="#d62728", lw=1.2)
    ax2.set_title("log gaze bias (top-128 ranks)"); ax2.set_xlabel("rank"); clean2d(ax2)
    ax3 = fig.add_subplot(133)
    ax3.bar(np.arange(gshape.numel()), gshape[0].float().cpu().numpy(), color="#9467bd", width=1.0)
    ax3.set_title(f"global shape s [{gshape.numel()}]"); ax3.set_xlabel("d"); clean2d(ax3)
    save(fig, O, "encoder_surface_tokens")

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1))
    axes[0].imshow(Zc, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    axes[0].set_title(f"Z_ctx [{Zc.shape[0]},{Zc.shape[1]}] (Transformer, GRU-free)")
    axes[0].set_xlabel("d"); axes[0].set_ylabel("context frame"); clean2d(axes[0])
    axes[1].imshow(AW, aspect="auto", cmap="magma")
    axes[1].set_title(f"horizon-query cross-attn [{AW.shape[0]},{AW.shape[1]}]")
    axes[1].set_xlabel("context frame"); axes[1].set_ylabel("horizon step"); clean2d(axes[1])
    save(fig, O, "encoder_context_latents")

    fig = plt.figure(figsize=(8.8, 3.1))
    ax = fig.add_subplot(121)
    ax.imshow(Zh, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_title(f"Ẑ [{Zh.shape[0]},{Zh.shape[1]}]"); ax.set_xlabel("d"); clean2d(ax)
    ax2 = fig.add_subplot(122)
    sp = Zh.reshape(-1, Zh.shape[-1]).std(0)
    ax2.plot(sp, "-o", ms=2, c="#2ca02c", label=f"pred std (mean {sp.mean():.2f})")
    ax2.axhline(0.5, ls="--", c="#d62728", lw=1, label="VICReg hinge 0.5")
    ax2.legend(fontsize=6, frameon=False); ax2.set_title("per-dim std (collapse check)"); ax2.set_xlabel("d"); clean2d(ax2)
    save(fig, O, "latent_jepa_vicreg")

    # ================= ROLLOUT / OUTPUT (Raycast & Bounded Head) =================
    H = int(bb.horizon_len)
    nchunk = int(np.ceil(len(roll_mm) / H))
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.0), sharex=True)
    tt = np.arange(len(roll_mm)) / hz
    
    spd = np.linalg.norm(np.diff(roll_mm, axis=0, prepend=roll_mm[:1]), axis=-1) * hz
    k = max(3, len(spd) // 60)
    spd_s = np.convolve(spd, np.ones(k) / k, mode="same")
    axes[0].plot(tt, spd_s, c="#2ca02c", lw=1.2)
    axes[0].set_ylim(0, np.percentile(spd_s, 97) * 1.2)
    for c in range(1, nchunk):
        axes[0].axvline(c * H / hz, c="#d62728", ls="--", lw=0.7, alpha=0.7)
    axes[0].set_ylabel("speed (mm/s)")
    axes[0].set_title(f"chunked rollout: {nchunk} chunks × H={H}, 6-D delta flow + raycast")
    clean2d(axes[0])
    
    axes[1].plot(tt, miss, c="#d62728", lw=1.2)
    axes[1].axhline(0.1, ls=":", c="k", lw=0.8)
    axes[1].set_ylabel("ray miss prob")
    axes[1].set_title("Differentiable raycast miss rate (penalized if > R_HIT)")
    clean2d(axes[1])

    chunk_id = np.arange(len(roll_mm)) // H
    axes[2].scatter(tt, fixp, c=chunk_id, cmap="tab20", s=6)
    axes[2].set_ylabel("fix prob"); axes[2].set_xlabel("t (s)"); clean2d(axes[2])
    save(fig, O, "output_chunked_rollout")

    fig = plt.figure(figsize=(5.4, 5)); ax = fig.add_subplot(111, projection="3d")
    clean3d(ax, MESH_UP); ghost(ax, MESH_UP)
    sc = ax.scatter(roll_mm[:, 0], roll_mm[:, 1], roll_mm[:, 2], c=tt, cmap="turbo", s=6)
    ax.plot(roll_mm[:, 0], roll_mm[:, 1], roll_mm[:, 2], c="#2ca02c", lw=1, alpha=0.6)
    fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.02, label="t (s)")
    ax.set_title("Raycast gaze hits (p_mm = p_norm·R + c)")
    save(fig, O, "output_trajectory_upright")

    fig = plt.figure(figsize=(8.4, 3.6))
    ax = fig.add_subplot(121, projection="3d")
    clean3d(ax, MESH_UP); ghost(ax, MESH_UP, 3000, 0.6, 0.22)
    ax.plot(head_mm[:, 0], head_mm[:, 1], head_mm[:, 2], c="#e377c2", lw=1.5, label="bounded head cumsum")
    idx = np.linspace(0, len(head_mm) - 1, 5).astype(int)
    ax.quiver(head_mm[idx, 0], head_mm[idx, 1], head_mm[idx, 2],
              head[idx, 0], head[idx, 1], head[idx, 2], length=14, color="#e377c2", arrow_length_ratio=0.25)
    ax.set_title("Head pose (bounded tanh-delta cumsum)")
    ax.legend(fontsize=7, frameon=False)
    save(fig, O, "output_aux_kinematic_head")

    fig, ax = plt.subplots(figsize=(6.2, 2.6)); ax.axis("off")
    body = "\n".join(f"[{e['timestamp_sec']:.1f}–{e['end_sec']:.1f}s] {e['text']}" for e in texts[:5])
    ax.text(0.02, 0.96, f"frozen Qwen2.5 (24 tok cap, trimmed at 。) · text_source={args.text_source}\n" + body,
            va="top", fontsize=9, bbox=dict(fc="#f5f0ff", ec="#9467bd", lw=1.2))
    save(fig, O, "output_commentary_timestamped")

    contact_sheet_pil(PANELS, O)
    print(f"[done] {len(PANELS)} assets -> {O}", flush=True)

if __name__ == "__main__":
    main()