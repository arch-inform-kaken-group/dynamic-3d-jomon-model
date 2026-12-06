"""Render architecture diagram assets for ALL pottery objects, each in its own folder.

Layout produced:
  <out_dir>/
    index.json
    all_objects_trajectories.png
    SK0035/  input_*.png/svg  encoder_*.png/svg  output_*.png/svg  contact_sheet.png
    UD0411/  ...
Matches the current model API: 6-D delta flow, incidence-gated raycast with normals,
bounded head cumsum, surface_desc token, 24-token commentary.
"""
import argparse
import json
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
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/IPAexGothic/ipaexg.ttf",
              str(Path.home() / ".fonts/NotoSansCJK-Regular.ttc")]:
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
from mpl_toolkits.mplot3d.art3d import Line3DCollection

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from config import KinematicsConfig
from models.sequence_dataset import (
    JomonGazeSequenceDataset, UtteranceEmbedder, build_dataset_splits, collate_gaze_windows,
)
try:
    from models.sequence_dataset import GLOBAL_PTS, FOVEAL_PTS
except ImportError:
    GLOBAL_PTS, FOVEAL_PTS = 128, 896
from training.eval_horizons import load_checkpoint_strict

plt.rcParams.update({
    "axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 200,
    "axes.grid": False, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.titlesize": 10.5, "axes.titleweight": "bold",
})
UP = lambda a: np.stack([a[..., 0], -a[..., 2], a[..., 1]], axis=-1)


# --------------------------------------------------------------------------- helpers
def save(fig, out: Path, name: str, names: list):
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    names.append(name)
    print(f"    [asset] {name}", flush=True)


def clean3d(ax, pts_up, margin=0.10):
    mn, mx = pts_up.min(0), pts_up.max(0)
    c, r = (mn + mx) / 2, np.maximum((mx - mn) / 2 * (1 + margin), 1e-3)
    ax.set_xlim(c[0] - r[0], c[0] + r[0])
    ax.set_ylim(c[1] - r[1], c[1] + r[1])
    ax.set_zlim(c[2] - r[2], c[2] + r[2])
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    ax.set_box_aspect(tuple(r))
    ax.grid(False)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("none")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(elev=12, azim=-60)


def clean2d(ax):
    ax.grid(False)
    ax.tick_params(labelsize=8)


def ghost(ax, MESH_UP, n=2200, s=0.7, alpha=0.28):
    q = MESH_UP[:: max(1, len(MESH_UP) // n)]
    ax.scatter(q[:, 0], q[:, 1], q[:, 2], s=s, c="#cccccc", alpha=alpha, depthshade=False)


def path3d(ax, pts, cmap="turbo", lw=1.6):
    if len(pts) < 2:
        return
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = Line3DCollection(segs, colors=plt.get_cmap(cmap)(np.linspace(0, 1, len(segs))), linewidths=lw)
    ax.add_collection3d(lc)


def pick_window(ds):
    for i, (si, s) in enumerate(ds.window_index):
        sess = ds.sessions[si]
        cs = slice(s, s + ds.ctx_len)
        fs = slice(s + ds.ctx_len, s + ds.ctx_len + ds.fut_len)
        if sess["speaking_mask"][cs].sum() > 0 and sess["speaking_mask"][fs].sum() > 0:
            return i, True
    for i, (si, s) in enumerate(ds.window_index):
        sess = ds.sessions[si]
        fs = slice(s + ds.ctx_len, s + ds.ctx_len + ds.fut_len)
        if sess["speaking_mask"][fs].sum() > 0:
            return i, True
    return len(ds) // 2, False


def contact_sheet_pil(names, O: Path, cols=4, cell=(760, 620), title="contact_sheet"):
    from PIL import Image, ImageDraw, ImageFont
    fp = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    font = ImageFont.truetype(fp, 22)
    rows = max(1, math.ceil(len(names) / cols))
    canvas = Image.new("RGB", (cols * cell[0], rows * cell[1]), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    for i, name in enumerate(names):
        p = O / f"{name}.png"
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell[0] - 28, cell[1] - 70))
        canvas.paste(im, ((i % cols) * cell[0] + 14, (i // cols) * cell[1] + 46))
        dr.text(((i % cols) * cell[0] + 14, (i // cols) * cell[1] + 12), name,
                fill=(35, 35, 35), font=font)
    canvas.save(O / f"{title}.png")


# --------------------------------------------------------------------- per-object render
def render_object(rec, ds, wi, model, bb, dev, cfg, hz, args, O: Path):
    O.mkdir(parents=True, exist_ok=True)
    names: list = []
    batch = collate_gaze_windows([ds[wi]])
    batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    with np.load(rec["mesh_npz_path"]) as d:
        mesh_mm = d["points_mm"].astype(np.float32)
        mesh_nrm = d["normals"].astype(np.float32)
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
        nrms = batch.get("mesh_normals")
        if nrms is None:
            nrms = torch.from_numpy(mesh_nrm).unsqueeze(0).to(dev)
        hit_a = bb._chunk(batch["ctx_x"], surf, batch["log_gaze_bias"],
                          batch["mesh_points_norm"], nrms, 1234)[0]
        hit_b = bb._chunk(batch["ctx_x"], surf, batch["log_gaze_bias"],
                          batch["mesh_points_norm"], nrms, 9999)[0]
        res_prefix = model.text_head.resampler(
            torch.cat([out["pred_latents"], out["surface_desc"]], dim=1))[0].float().cpu().numpy()

    S = surf[0].float().cpu().numpy()
    Zc = ctx_lat[0].float().cpu().numpy()
    Zh = out["pred_latents"][0].float().cpu().numpy()
    AW = attn_w[0].float().cpu().numpy()
    roll_mm = UP(roll["gaze_hit_norm"][0].cpu().numpy() * R + C)
    head_mm = UP(roll["head_pos_norm"][0].cpu().numpy() * R + C)
    hf = roll["head_fwd"][0].cpu().numpy()
    fixp = torch.sigmoid(roll["fix_logits"])[0].cpu().numpy()
    miss = roll["miss_prob"][0, :, 0].cpu().numpy()
    texts = roll["generated_texts_with_ts"]
    tt = np.arange(len(roll_mm)) / hz
    obj = rec["vessel_base_id"]

    # ---------------- INPUT ----------------
    fig = plt.figure(figsize=(5, 5)); ax = fig.add_subplot(111, projection="3d")
    p = MESH_UP[:: max(1, len(MESH_UP) // 8000)]
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=1.3, c=p[:, 2], cmap="copper", alpha=0.9, depthshade=False)
    clean3d(ax, MESH_UP)
    ax.scatter(*UP(C), marker="*", s=110, c="#d62728", depthshade=False)
    ax.set_title(f"{obj} · mesh {len(mesh_mm):,} pts\nc=({C[0]:.0f},{C[1]:.0f},{C[2]:.0f}) R={R:.0f}mm")
    save(fig, O, "input_mesh_cache_pottery", names)

    fig = plt.figure(figsize=(5.4, 5)); ax = fig.add_subplot(111, projection="3d")
    clean3d(ax, MESH_UP); ghost(ax, MESH_UP)
    cm = UP(mm(cloud[:, 0:3])); g = cloud[:, 9] == 0; f = ~g
    ax.scatter(cm[g, 0], cm[g, 1], cm[g, 2], s=6, c="#1f77b4", depthshade=False,
               label=f"{int(g.sum())} global FPS")
    sc = ax.scatter(cm[f, 0], cm[f, 1], cm[f, 2], s=8, c=bias[f], cmap="hot", vmin=-8, vmax=0,
                    depthshade=False, label=f"{int(f.sum())} foveal")
    fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.02, label="log(I+ε)")
    ax.set_title(f"{obj} · foveated cloud [{GLOBAL_PTS}+{FOVEAL_PTS},10]")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    save(fig, O, "input_foveated_cloud_gaze", names)

    fig = plt.figure(figsize=(8.8, 4.0))
    ax = fig.add_subplot(121, projection="3d")
    clean3d(ax, MESH_UP); ghost(ax, MESH_UP, 3000, 0.6, 0.22)
    cp = UP(mm(ck[:, 0:3]))
    path3d(ax, cp, lw=2.2)
    ax.scatter(cp[[0, -1], 0], cp[[0, -1], 1], cp[[0, -1], 2], s=26,
               c=["#444444", "#ffbb00"], depthshade=False)
    ax.set_title(f"context 1.0 s [{len(cp)},{cx.shape[-1]}]")
    ax2 = fig.add_subplot(222)
    g27 = ck[:, :27]
    ax2.imshow(((g27 - g27.min(0)) / (np.ptp(g27, axis=0) + 1e-8)).T, aspect="auto", cmap="viridis")
    ax2.set_title("27-ch kinematic grid"); ax2.set_xlabel("frame"); ax2.set_ylabel("channel"); clean2d(ax2)
    ax3 = fig.add_subplot(224)
    ax3.plot(np.linalg.norm(cx[:, 27:27 + D], axis=1), label="‖e5‖", c="#1f77b4", lw=1.4)
    ax3.plot(cx[:, 27 + D], label="mask", c="#2ca02c", lw=1.2)
    ax3.plot(cx[:, 28 + D], label="onset", c="#e377c2", lw=1.0)
    ax3.legend(fontsize=7, frameon=False); ax3.set_title(f"e5 conditioning ({D}-D)")
    ax3.set_xlabel("frame"); clean2d(ax3)
    save(fig, O, "input_context_window_30hz", names)

    fig, ax = plt.subplots(figsize=(5.4, 2.2)); ax.axis("off")
    lines = [f"[{u['start']:.1f}–{u['end']:.1f}s] {u['text']}" for u in rec["utterances"][:5]] or ["（無発話）"]
    ax.text(0.02, 0.95, f"{obj} 日本語の書き起こし\n" + "\n".join(lines), va="top", fontsize=9.5,
            bbox=dict(fc="#fff8e6", ec="#ffbb00", lw=1.2))
    save(fig, O, "input_transcript_ja", names)

    # ---------------- ENCODERS / LATENTS ----------------
    fig = plt.figure(figsize=(8.8, 3.2))
    ax = fig.add_subplot(131)
    ax.imshow(S, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_title(f"S [{S.shape[0]},{S.shape[1]}]"); ax.set_xlabel("d"); ax.set_ylabel("point"); clean2d(ax)
    ax2 = fig.add_subplot(132)
    order = np.argsort(-bias)[:128]
    ax2.plot(np.arange(len(order)), bias[order], c="#d62728", lw=1.2)
    ax2.set_title("gaze bias (top-128)"); ax2.set_xlabel("rank"); clean2d(ax2)
    ax3 = fig.add_subplot(133)
    ax3.bar(np.arange(gshape.numel()), gshape[0].float().cpu().numpy(), color="#9467bd", width=1.0)
    ax3.set_title(f"global shape s [{gshape.numel()}]"); ax3.set_xlabel("d"); clean2d(ax3)
    save(fig, O, "encoder_surface_tokens", names)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1))
    axes[0].imshow(Zc, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    axes[0].set_title(f"Z_ctx [{Zc.shape[0]},{Zc.shape[1]}]"); axes[0].set_xlabel("d")
    axes[0].set_ylabel("context frame"); clean2d(axes[0])
    axes[1].imshow(AW, aspect="auto", cmap="magma")
    axes[1].set_title(f"horizon cross-attn [{AW.shape[0]},{AW.shape[1]}]")
    axes[1].set_xlabel("context frame"); axes[1].set_ylabel("horizon step"); clean2d(axes[1])
    save(fig, O, "encoder_context_latents", names)

    fig = plt.figure(figsize=(8.8, 3.1))
    ax = fig.add_subplot(121)
    ax.imshow(Zh, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_title(f"Ẑ [{Zh.shape[0]},{Zh.shape[1]}]"); ax.set_xlabel("d"); clean2d(ax)
    ax2 = fig.add_subplot(122)
    sp = Zh.reshape(-1, Zh.shape[-1]).std(0)
    ax2.plot(sp, "-o", ms=2, c="#2ca02c", label=f"pred std ({sp.mean():.2f})")
    ax2.axhline(0.5, ls="--", c="#d62728", lw=1, label="VICReg hinge")
    ax2.legend(fontsize=6, frameon=False); ax2.set_title("per-dim std"); ax2.set_xlabel("d"); clean2d(ax2)
    save(fig, O, "latent_jepa_vicreg", names)

    # ---------------- FLOW: direction deltas + angular error ----------------
    ed = out["eye_dir"][0].float().cpu().numpy()
    hd = out["head_fwd"][0].float().cpu().numpy()
    ge = batch["fut_eye_dir"][0].float().cpu().numpy()
    gh = batch["fut_head_fwd"][0].float().cpu().numpy()
    ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2))
    axes[0].plot(ang(ed, ge), "-o", ms=3, c="#17becf", label="eye error")
    axes[0].plot(ang(hd, gh), "-o", ms=3, c="#e377c2", label="head error")
    axes[0].set_xlabel("horizon step"); axes[0].set_ylabel("deg")
    axes[0].set_title("6-D delta flow: angular error vs GT"); axes[0].legend(fontsize=7, frameon=False)
    clean2d(axes[0])
    if "raw_state" in out:
        st = out["raw_state"][0].float().cpu().numpy()
        axes[1].plot(np.linalg.norm(st[:, 0:3], axis=-1), "-o", ms=3, c="#17becf", label="‖Δeye‖")
        axes[1].plot(np.linalg.norm(st[:, 3:6], axis=-1), "-o", ms=3, c="#e377c2", label="‖Δhead‖")
        axes[1].set_xlabel("horizon step"); axes[1].set_title("sampled direction deltas (local)")
        axes[1].legend(fontsize=7, frameon=False); clean2d(axes[1])
    save(fig, O, "output_flow_direction_deltas", names)

    # ---------------- RAYCAST: two-seed hits + miss ----------------
    fig = plt.figure(figsize=(8.8, 4.0))
    ax = fig.add_subplot(121, projection="3d")
    clean3d(ax, MESH_UP); ghost(ax, MESH_UP)
    for hits, col, lab in ((hit_a, "#2ca02c", "seed 1234"), (hit_b, "#1f77b4", "seed 9999")):
        hp_ = UP(hits[0].cpu().numpy() * R + C)
        ax.scatter(hp_[:, 0], hp_[:, 1], hp_[:, 2], s=14, c=col, depthshade=False, label=lab)
    ax.set_title("raycast hits: two noise draws"); ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax2 = fig.add_subplot(122)
    ax2.plot(tt, miss, c="#d62728", lw=1.2)
    ax2.axhline(0.1, ls=":", c="k", lw=0.8)
    ax2.set_ylim(-0.02, 1.02); ax2.set_xlabel("t (s)"); ax2.set_ylabel("miss prob")
    ax2.set_title(f"incidence-gated miss (mean {miss.mean():.2f})"); clean2d(ax2)
    save(fig, O, "output_raycast_hits", names)

    # ---------------- FOVEA distribution (if head present) ----------------
    if "fovea_mu" in out and "fut_foveal_pos_norm" in batch:
        from matplotlib.patches import Circle
        mu = out["fovea_mu"][0].float().cpu().numpy() * R
        sg = out["fovea_logstd"][0].float().exp().cpu().numpy().reshape(-1) * R
        tgt = batch["fut_foveal_pos_norm"][0].float().cpu().numpy() * R
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        tu, muu = UP(tgt), UP(mu)
        ax.scatter(tu[:, 0], tu[:, 2], s=5, c="#bbbbbb", label="next foveal samples")
        for k in range(len(muu)):
            ax.add_patch(Circle((muu[k, 0], muu[k, 2]), sg[k], fill=False,
                                ec=plt.get_cmap("viridis")(k / max(1, len(muu) - 1)), lw=1.4))
            ax.scatter(muu[k, 0], muu[k, 2], s=22, marker="x",
                       c=plt.get_cmap("viridis")(k / max(1, len(muu) - 1)))
        ax.set_aspect("equal"); ax.set_xlabel("upright x (mm)"); ax.set_ylabel("upright z (mm)")
        ax.set_title("next-foveation Gaussian mixture (means ± σ)")
        ax.legend(fontsize=7, frameon=False); clean2d(ax)
        save(fig, O, "output_fovea_distribution", names)

    # ---------------- HEAD + FIXATION ----------------
    fig = plt.figure(figsize=(8.4, 3.6))
    ax = fig.add_subplot(121, projection="3d")
    clean3d(ax, MESH_UP); ghost(ax, MESH_UP, 3000, 0.6, 0.22)
    path3d(ax, head_mm, cmap="spring", lw=1.6)
    idx = np.linspace(0, len(head_mm) - 1, 5).astype(int)
    ax.quiver(head_mm[idx, 0], head_mm[idx, 1], head_mm[idx, 2],
              hf[idx, 0], hf[idx, 1], hf[idx, 2], length=14, color="#e377c2", arrow_length_ratio=0.25)
    ax.set_title("bounded head cumsum + head_fwd")
    ax2 = fig.add_subplot(122)
    ax2.plot(tt, fixp, c="#ff7f0e", lw=1.3)
    ax2.axhline(0.5, ls=":", c="k", lw=0.9)
    ax2.set_xlabel("t (s)"); ax2.set_title("fixation probability"); clean2d(ax2)
    save(fig, O, "output_aux_kinematic_head", names)

    # ---------------- SPEECH ALIGN ----------------
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9))
    pe = out["pred_speech_emb"][0].float().cpu().numpy()
    te = batch["target_speech_emb"][0].float().cpu().numpy()
    cos = float(pe @ te / (np.linalg.norm(pe) * np.linalg.norm(te) + 1e-8))
    axes[0].plot(pe[:64], label="pred e5", c="#1f77b4", lw=1.1)
    axes[0].plot(te[:64], label="target e5", c="#ff7f0e", lw=1.1)
    axes[0].legend(fontsize=7, frameon=False); axes[0].set_title(f"speech align cos={cos:.3f}")
    axes[0].set_xlabel("e5 dim"); clean2d(axes[0])
    axes[1].bar(["cosine"], [cos], color="#2ca02c" if cos > 0 else "#d62728")
    axes[1].set_ylim(-1, 1); axes[1].axhline(0, c="k", lw=0.8); clean2d(axes[1])
    save(fig, O, "output_speech_align", names)

    # ---------------- TEXT PREFIX ----------------
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.imshow(res_prefix[:, :64], aspect="auto", cmap="magma")
    ax.set_title(f"resampler prefix {res_prefix.shape[0]}×{res_prefix.shape[1]} (CE path)")
    ax.set_xlabel("hidden dim (first 64)"); ax.set_ylabel("prefix slot"); clean2d(ax)
    save(fig, O, "output_text_prefix", names)

    # ---------------- ROLLOUT telemetry ----------------
    H = int(bb.horizon_len)
    nchunk = int(np.ceil(len(roll_mm) / H))
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 4.2), sharex=True)
    spd = np.linalg.norm(np.diff(roll_mm, axis=0, prepend=roll_mm[:1]), axis=-1) * hz
    k = max(3, len(spd) // 60)
    spd_s = np.convolve(spd, np.ones(k) / k, mode="same")
    axes[0].plot(tt, spd_s, c="#2ca02c", lw=1.2)
    axes[0].set_ylim(0, np.percentile(spd_s, 97) * 1.2)
    for c in range(1, nchunk):
        axes[0].axvline(c * H / hz, c="#d62728", ls="--", lw=0.7, alpha=0.7)
    axes[0].set_ylabel("speed mm/s")
    axes[0].set_title(f"{obj} rollout: {nchunk} chunks × H={H}"); clean2d(axes[0])
    axes[1].scatter(tt, fixp, c=np.arange(len(roll_mm)) // H, cmap="tab20", s=6)
    axes[1].set_ylabel("fix prob"); axes[1].set_xlabel("t (s)"); clean2d(axes[1])
    save(fig, O, "output_chunked_rollout", names)

    fig = plt.figure(figsize=(5.4, 5)); ax = fig.add_subplot(111, projection="3d")
    clean3d(ax, MESH_UP); ghost(ax, MESH_UP)
    path3d(ax, roll_mm, lw=1.6)
    bnd = np.arange(0, len(roll_mm), H)
    ax.scatter(roll_mm[bnd, 0], roll_mm[bnd, 1], roll_mm[bnd, 2], s=18, c="#111111", depthshade=False)
    sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(0, len(roll_mm) / hz))
    fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.02, label="t (s)")
    ax.set_title(f"{obj} raycast gaze path (mm)")
    save(fig, O, "output_trajectory_upright", names)

    fig, ax = plt.subplots(figsize=(6.2, 2.6)); ax.axis("off")
    body = "\n".join(f"[{e['timestamp_sec']:.1f}–{e['end_sec']:.1f}s] {e['text']}" for e in texts[:5])
    ax.text(0.02, 0.96, f"{obj} · frozen Qwen (24 tok) · {args.text_source}\n" + body,
            va="top", fontsize=9, bbox=dict(fc="#f5f0ff", ec="#9467bd", lw=1.2))
    save(fig, O, "output_commentary_timestamped", names)

    contact_sheet_pil(names, O)
    return names


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Render diagram assets for ALL pottery objects.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--num_pottery", type=int, default=8)
    ap.add_argument("--version", default="v1")
    ap.add_argument("--split_by", default="object")
    ap.add_argument("--out_dir", type=Path, default=REPO / "diagram_assets")
    ap.add_argument("--rollout_sec", type=float, default=6.0)
    ap.add_argument("--n_flow_steps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--text_source", default="resampler", choices=["resampler", "flow"])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    lit = load_checkpoint_strict(args.checkpoint)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = lit.model.to(dev).eval()
    bb = model.backbone
    cfg = KinematicsConfig(dataset_version=args.version)
    hz = float(cfg.target_hz)
    hp = dict(lit.hparams)
    emb = UtteranceEmbedder(str(hp.get("embedder_model") or "intfloat/multilingual-e5-large"),
                            cfg.processed_root / "utterance_emb_cache")

    splits = build_dataset_splits(cfg, args.split_by, verbose=False)
    pool = splits["test"] + splits["val_spoken"] + splits["train"]
    by_obj = {}
    for r in pool:
        k = r["vessel_base_id"]
        if k not in by_obj or (r["has_utterances"] and not by_obj[k]["has_utterances"]):
            by_obj[k] = r
    chosen = list(by_obj.values())[: args.num_pottery]
    if not chosen:
        raise RuntimeError("No records available")
    print(f"[font] {JA_FONT} | objects ({len(chosen)}): {[r['vessel_base_id'] for r in chosen]}", flush=True)

    index, traj_pngs = [], []
    for i, rec in enumerate(chosen):
        obj = rec["vessel_base_id"]
        O = args.out_dir / obj
        print(f"\n[{i+1}/{len(chosen)}] rendering {obj} -> {O}", flush=True)
        ds = JomonGazeSequenceDataset([rec], emb, target_hz=hz, context_sec=1.0, horizon_sec=0.5,
                                      stride_sec=0.5, global_pts=GLOBAL_PTS, foveal_pts=FOVEAL_PTS,
                                      spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
                                      speech_dropout_prob=0.0, is_train=False)
        if ds.speech_dim != int(hp["speech_dim"]):
            raise ValueError(f"e5 dim {ds.speech_dim} != ckpt {hp['speech_dim']}")
        wi, spoken = pick_window(ds)
        if not spoken:
            print(f"    [note] {obj}: no spoken window; using middle window", flush=True)
        names = render_object(rec, ds, wi, model, bb, dev, cfg, hz, args, O)
        index.append({"item_index": i, "vessel_base_id": obj, "folder": obj,
                      "session_key": rec["session_key"], "spoken_window": spoken,
                      "panels": names, "contact_sheet": f"{obj}/contact_sheet.png"})
        tp = O / "output_trajectory_upright.png"
        if tp.exists():
            traj_pngs.append((obj, tp))

    # ---- cross-object trajectory grid ----
    if traj_pngs:
        from PIL import Image, ImageDraw, ImageFont
        fp = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
        font = ImageFont.truetype(fp, 26)
        cols = 4
        rows = math.ceil(len(traj_pngs) / cols)
        cw, ch = 620, 660
        canvas = Image.new("RGB", (cols * cw, rows * ch), (255, 255, 255))
        dr = ImageDraw.Draw(canvas)
        for i, (obj, p) in enumerate(traj_pngs):
            im = Image.open(p).convert("RGB")
            im.thumbnail((cw - 24, ch - 60))
            canvas.paste(im, ((i % cols) * cw + 12, (i // cols) * ch + 46))
            dr.text(((i % cols) * cw + 12, (i // cols) * ch + 10), obj, fill=(20, 20, 20), font=font)
        canvas.save(args.out_dir / "all_objects_trajectories.png")
        print("\n[asset] all_objects_trajectories.png", flush=True)

    (args.out_dir / "index.json").write_text(
        json.dumps({"checkpoint": str(args.checkpoint), "num_objects": len(chosen),
                    "global_pts": GLOBAL_PTS, "foveal_pts": FOVEAL_PTS,
                    "rollout_sec": args.rollout_sec, "text_source": args.text_source,
                    "objects": index}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {len(chosen)} object folders under {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()