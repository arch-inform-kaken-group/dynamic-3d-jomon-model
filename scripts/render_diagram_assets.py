"""Paper-ready diagram assets for the v2.3 model.

Saves per object (<out_dir>/<OBJ>/):
  - Individual HD images (.png + .svg) for every sub-plot and all 16 input/output view angles
  - Per-object big grids (4x4 for the 16 input views, 4x4 for the 16 output views, and a 2x2 overview grid)
"""
import argparse
import json
import math
import os
import re
import struct
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")


def setup_ja_font() -> str:
    try:
        import japanize_matplotlib  # noqa: F401
    except Exception:
        pass
    from matplotlib import font_manager
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJKJP-Regular.otf",
        "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
        "/usr/share/fonts/truetype/fonts-japanese-gothic/HaranoAjiGothic-Regular.otf",
        "/usr/share/fonts/IPAexGothic/ipaexg.ttf",
        str(Path.home() / ".fonts/NotoSansCJK-Regular.ttc"),
    ]
    for p in candidates:
        fp = Path(p)
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            name = font_manager.FontProperties(fname=str(fp)).get_name()
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["font.monospace"] = [name, "DejaVu Sans Mono"]
            return name
    for fe in font_manager.fontManager.ttflist:
        if any(k in fe.name.lower() for k in ("cjk", "noto sans jp", "ipag", "ipaex", "gothic", "mincho", "hiragino", "yu gothic")):
            matplotlib.rcParams["font.family"] = fe.name
            matplotlib.rcParams["font.sans-serif"] = [fe.name, "DejaVu Sans"]
            matplotlib.rcParams["font.monospace"] = [fe.name, "DejaVu Sans Mono"]
            return fe.name
    raise RuntimeError("No Japanese font. Run: uv pip install japanize-matplotlib")


JA_FONT = setup_ja_font()

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

try:
    from processing.metadata import format_vessel_id as _fmt_vessel_id, normalize_vessel_id as _norm_vessel_id
except Exception:
    def _fmt_vessel_id(v: str) -> str:
        return str(v or "")

    def _norm_vessel_id(v: str) -> str:
        return re.sub(r"[^A-Za-z0-9]", "", str(v or "")).upper()

from models.encoders import (FOVEAL_PTS, GLOBAL_PTS, GLOBAL_TOKENS, FOVEAL_TOKENS,
                             MIN_COS_INC, RAYCAST_PROXY_PTS)
from models.text_heads import MAX_CHARS, MAX_GEN_TOKENS
from models.trajectory_jepa import (DIR_NOISE_SCALE, FOVEA_SIGMA_MAX, FOVEA_SIGMA_MIN,
                                    HEAD_DRAG, HEAD_ENVELOPE_CANON, HEAD_V_MAX_MM_S,
                                    K_SAMPLE_EVAL, K_SAMPLE_TRAIN, R_HIT, STATE_DIM)
from training.train_jepa import A_WEIGHTS, B_WEIGHTS, C_STAGES

INSTR_JA = ("あなたは博物館で土器や土偶を眺めている見学者です。"
            "今目の前の実物を見て気付いたことを、日本語の話し言葉で一文だけ言ってください。"
            "色・模様・形・質感・傷・厚みなど、目に見える特徴を必ず一つ入れてください。"
            "質問や疑問形、前置き、言い訳、括弧、改行、見出し、記号、コード、日付、外国語は禁止。"
            "『土器・土偶』『観察』という語をそのまま使うことも禁止です。文は句点で終えてください。")

plt.rcParams.update({
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 350,
    "axes.grid": False,
    "font.size": 12.5,
    "font.family": JA_FONT,
    "font.sans-serif": [JA_FONT, "DejaVu Sans"],
    "font.monospace": [JA_FONT, "DejaVu Sans Mono"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4b5563",
    "axes.linewidth": 1.1,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "axes.titlesize": 14.0,
    "axes.titleweight": "bold",
})

CLAY, AMBER, JADE, VIOLET, GREY, GOLD = "#c98b5e", "#d97706", "#16a34a", "#7c3aed", "#6b7280", "#eab308"
MULTI_VIEWS: List[Tuple[str, float, float]] = [
    ("Front", 12.0, -90.0),
    ("Back", 12.0, 90.0),
    ("Top", 78.0, -90.0),
    ("Side", 12.0, 0.0),
]

VIEWS_16: List[Tuple[str, float, float]] = [
    (f"V{idx+1:02d} ({az:.0f}°,{el:.0f}°)", el, az)
    for idx, (az, el) in enumerate(
        [(az, el) for el in (-20.0, 5.0, 25.0, 55.0)
         for az in (-135.0, -45.0, 45.0, 135.0)]
    )
]


def save_fig(fig, out_dir: Path, stem: str, captions: Optional[Dict[str, str]] = None,
             caption_text: Optional[str] = None) -> Path:
    if caption_text and captions is not None:
        captions[stem] = caption_text
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", pad_inches=0.22, facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", pad_inches=0.22, facecolor="white")
    plt.close(fig)
    print(f"    [asset] {out_dir.name}/{stem}", flush=True)
    return out_dir / f"{stem}.png"


def make_object_grid(paths: List[Path], labels: List[str], out_path: Path,
                     cols: int = 4, cw: int = 960, ch: int = 920, title: str = "") -> None:
    """Combine standalone HD images of ONE object into a per-object grid."""
    valid = [(p, lbl) for p, lbl in zip(paths, labels) if p.exists()]
    if not valid:
        return
    from matplotlib import font_manager
    fp = font_manager.findfont(font_manager.FontProperties(family=JA_FONT))
    title_font = ImageFont.truetype(fp, 34)
    cell_font = ImageFont.truetype(fp, 24)

    rows = math.ceil(len(valid) / cols)
    top_banner = 64 if title else 12
    canvas = Image.new("RGB", (cols * cw, top_banner + rows * ch), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    if title:
        dr.text((20, 14), title, fill=(17, 24, 39), font=title_font)

    for i, (p, lbl) in enumerate(valid):
        x0 = (i % cols) * cw
        y0 = top_banner + (i // cols) * ch
        im = Image.open(p).convert("RGB")
        im.thumbnail((cw - 20, ch - 52))
        canvas.paste(im, (x0 + 10, y0 + 40))
        dr.text((x0 + 12, y0 + 6), lbl, fill=(31, 41, 55), font=cell_font)

    canvas.save(out_path)
    print(f"    [grid] {out_path.parent.name}/{out_path.name} ({len(valid)} -> {cols}x{rows})", flush=True)


# -------------------------------------------------- real mesh loading
def _load_mesh_file_basic(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    ext = path.suffix.lower()
    if ext == ".obj":
        verts: List[List[float]] = []
        cols: List[List[float]] = []
        faces: List[List[int]] = []
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("v "):
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                        if len(parts) >= 7:
                            cols.append([float(parts[4]), float(parts[5]), float(parts[6])])
                elif line.startswith("f "):
                    idx_list = []
                    for tok in line.strip().split()[1:]:
                        v_idx = int(tok.split("/")[0])
                        idx_list.append(v_idx - 1 if v_idx > 0 else len(verts) + v_idx)
                    for k in range(1, len(idx_list) - 1):
                        faces.append([idx_list[0], idx_list[k], idx_list[k + 1]])
        v_arr = np.asarray(verts, dtype=np.float32) if verts else np.empty((0, 3), np.float32)
        f_arr = np.asarray(faces, dtype=np.int32) if faces else np.empty((0, 3), np.int32)
        c_arr = np.asarray(cols, dtype=np.float32) if len(cols) == len(verts) and len(verts) > 0 else None
        return v_arr, f_arr, c_arr

    if ext == ".ply":
        with path.open("rb") as f:
            header_lines: List[str] = []
            while True:
                raw = f.readline()
                if not raw:
                    break
                line = raw.decode("latin1", errors="ignore").strip()
                header_lines.append(line)
                if line == "end_header":
                    break
            fmt = "ascii"
            n_verts = 0
            n_faces = 0
            vert_props: List[str] = []
            in_vert = False
            for hl in header_lines:
                toks = hl.split()
                if toks[:2] == ["format", "binary_little_endian"]:
                    fmt = "bin_le"
                elif toks[:2] == ["element", "vertex"]:
                    n_verts = int(toks[2])
                    in_vert = True
                elif toks[:2] == ["element", "face"]:
                    n_faces = int(toks[2])
                    in_vert = False
                elif toks[:1] == ["element"]:
                    in_vert = False
                elif toks[:1] == ["property"] and in_vert and len(toks) >= 3:
                    vert_props.append(toks[-1])

            if fmt == "ascii":
                v_list, c_list, f_list = [], [], []
                for _ in range(n_verts):
                    parts = f.readline().decode("latin1").strip().split()
                    if len(parts) >= 3:
                        v_list.append([float(parts[0]), float(parts[1]), float(parts[2])])
                        if len(parts) >= 6:
                            c_list.append([float(parts[3]), float(parts[4]), float(parts[5])])
                for _ in range(n_faces):
                    parts = [int(x) for x in f.readline().decode("latin1").strip().split()]
                    if len(parts) >= 4:
                        cnt = parts[0]
                        poly = parts[1:1 + cnt]
                        for k in range(1, len(poly) - 1):
                            f_list.append([poly[0], poly[k], poly[k + 1]])
                v_arr = np.asarray(v_list, dtype=np.float32) if v_list else np.empty((0, 3), np.float32)
                f_arr = np.asarray(f_list, dtype=np.int32) if f_list else np.empty((0, 3), np.int32)
                c_arr = np.asarray(c_list, dtype=np.float32) if len(c_list) == len(v_list) and len(v_list) > 0 else None
                return v_arr, f_arr, c_arr

            if fmt == "bin_le" and n_verts > 0:
                type_map = {"float": ("<f", 4), "float32": ("<f", 4), "double": ("<d", 8),
                            "uchar": ("<B", 1), "uint8": ("<B", 1), "int": ("<i", 4), "int32": ("<i", 4)}
                prop_types: List[str] = []
                in_v = False
                for hl in header_lines:
                    toks = hl.split()
                    if toks[:2] == ["element", "vertex"]:
                        in_v = True
                    elif toks[:1] == ["element"]:
                        in_v = False
                    elif toks[:2] == ["property"] and in_v and len(toks) >= 3:
                        prop_types.append(toks[1])
                if all(pt in type_map for pt in prop_types) and len(prop_types) >= 3:
                    stride = sum(type_map[pt][1] for pt in prop_types)
                    raw_v = f.read(n_verts * stride)
                    if len(raw_v) == n_verts * stride:
                        verts_np = np.zeros((n_verts, 3), dtype=np.float32)
                        cols_np = np.zeros((n_verts, 3), dtype=np.float32)
                        has_col = all(k in vert_props for k in ("red", "green", "blue"))
                        off = 0
                        for pname, ptype in zip(vert_props, prop_types):
                            tfmt, tsz = type_map[ptype]
                            vals = np.frombuffer(raw_v, dtype=np.dtype(tfmt), count=n_verts, offset=off)
                            if pname == "x":
                                verts_np[:, 0] = vals
                            elif pname == "y":
                                verts_np[:, 1] = vals
                            elif pname == "z":
                                verts_np[:, 2] = vals
                            elif pname == "red":
                                cols_np[:, 0] = vals
                            elif pname == "green":
                                cols_np[:, 1] = vals
                            elif pname == "blue":
                                cols_np[:, 2] = vals
                            off += tsz
                        faces_np: List[List[int]] = []
                        for _ in range(n_faces):
                            cnt_b = f.read(1)
                            if not cnt_b:
                                break
                            cnt = cnt_b[0]
                            idxs = struct.unpack(f"<{cnt}i", f.read(4 * cnt))
                            for k in range(1, len(idxs) - 1):
                                faces_np.append([idxs[0], idxs[k], idxs[k + 1]])
                        return (verts_np,
                                np.asarray(faces_np, dtype=np.int32) if faces_np else np.empty((0, 3), np.int32),
                                cols_np if has_col else None)

    return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32), None


def _load_trimesh_flattened(mesh_path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Load and transform scene/mesh triangles using trimesh (matching geometry_align.py)."""
    import trimesh  # type: ignore

    loaded = trimesh.load(str(mesh_path), force="scene", process=False)
    if isinstance(loaded, trimesh.Scene) and len(loaded.geometry) > 0:
        geoms = []
        for node_name in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph[node_name]
            geom = loaded.geometry.get(geom_name)
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                g = geom.copy()
                g.apply_transform(transform)
                geoms.append(g)
        mesh_tm = (
            trimesh.util.concatenate(geoms)
            if geoms
            else trimesh.util.concatenate(list(loaded.geometry.values()))
        )
    else:
        mesh_tm = trimesh.load(str(mesh_path), force="mesh", process=False)

    verts = np.asarray(mesh_tm.vertices, dtype=np.float32)
    faces = np.asarray(mesh_tm.faces, dtype=np.int32)
    vc: Optional[np.ndarray] = None
    vis = getattr(mesh_tm, "visual", None)
    if vis is not None:
        v_colors = getattr(vis, "vertex_colors", None)
        if v_colors is not None and len(v_colors) == len(verts):
            vc = np.asarray(v_colors[:, :3], dtype=np.float32)
        elif hasattr(vis, "to_color"):
            try:
                colored = vis.to_color()
                if getattr(colored, "vertex_colors", None) is not None and len(colored.vertex_colors) == len(verts):
                    vc = np.asarray(colored.vertex_colors[:, :3], dtype=np.float32)
            except Exception:
                pass
    return verts, faces, vc


def _resolve_mesh_candidates(pay: Dict[str, Any], bundle_dir: Path,
                           mesh_dir: Optional[Path]) -> List[Path]:
    r3 = pay.get("replay_3d") or {}
    fm = r3.get("full_mesh") or {}
    vessel_id = str(pay.get("vessel_id") or "")
    obj = str(pay.get("vessel_base_id") or vessel_id)
    obj_norm = _norm_vessel_id(obj)
    formatted = _fmt_vessel_id(vessel_id or obj)
    raw_gaze_path = str(pay.get("raw_gaze_path") or "")

    candidates: List[Path] = []
    if raw_gaze_path:
        parent_dir = Path(raw_gaze_path).parent
        for cand_name in ("model.glb", "model.obj", "model.ply", "model.stl"):
            candidates.append(parent_dir / cand_name)

    for key in ("mesh_path", "glb_path", "gltf_path", "ply_path", "obj_path",
                "vessel_mesh_path", "surface_mesh_path", "full_mesh_path"):
        for container in (r3, fm, pay):
            val = container.get(key) if isinstance(container, dict) else None
            if isinstance(val, str) and val.strip():
                p = Path(val.strip())
                candidates.append(p if p.is_absolute() else (bundle_dir / p))
                candidates.append(REPO / p)

    exts = {".glb", ".gltf", ".obj", ".ply", ".stl"}
    roots: List[Path] = []
    if mesh_dir is not None:
        roots.append(mesh_dir)
    roots.extend([bundle_dir, bundle_dir.parent, REPO, REPO / "data", REPO / "meshes", REPO / "models"])

    tokens = {t.lower() for t in (formatted, vessel_id, obj, obj.lower(), obj_norm.lower()) if t and t != "UNKNOWN"}
    norm_tokens = {re.sub(r"[^a-z0-9]", "", t) for t in tokens if t}

    for root in roots:
        if not root.exists():
            continue
        for tok in sorted(tokens):
            for ext in (".glb", ".gltf", ".obj", ".ply", ".stl"):
                candidates.append(root / f"{tok}{ext}")
                candidates.append(root / f"{tok.upper()}{ext}")
        for dirpath, _, filenames in os.walk(root, followlinks=True):
            dp = Path(dirpath)
            for fname in sorted(filenames):
                p = dp / fname
                if p.suffix.lower() not in exts:
                    continue
                low = fname.lower()
                stem_norm = re.sub(r"[^a-z0-9]", "", p.stem.lower())
                if any(tok in low for tok in tokens) or any(nt and nt in stem_norm for nt in norm_tokens):
                    candidates.append(p)

    return candidates


def load_artifact_mesh(pay: Dict[str, Any], bundle_dir: Path,
                       mesh_dir: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Load real triangle mesh (verts, faces, vertex_colors) from replay_3d or disk."""
    r3 = pay.get("replay_3d") or {}
    fm = r3.get("full_mesh") or {}
    verts = np.asarray(fm.get("verts") or [], dtype=np.float32)
    faces = np.asarray(fm.get("faces") or [], dtype=np.int32)
    vcols = fm.get("vertex_colors")
    c_arr = np.asarray(vcols, dtype=np.float32) if isinstance(vcols, list) and len(vcols) > 0 else None
    if verts.ndim == 2 and len(verts) > 0 and faces.ndim == 2 and len(faces) > 0:
        return verts, faces, c_arr

    obj = str(pay.get("vessel_base_id") or pay.get("vessel_id") or "")
    seen: set = set()
    for cand in _resolve_mesh_candidates(pay, bundle_dir, mesh_dir):
        rc = cand.resolve() if cand.exists() else None
        if rc is None or rc in seen:
            continue
        seen.add(rc)
        try:
            v_out, f_out, vc = _load_trimesh_flattened(rc)
            if len(v_out) > 0 and len(f_out) > 0:
                print(f"    [mesh-ok] {obj} <- {rc} (verts={len(v_out)}, faces={len(f_out)})", flush=True)
                return v_out, f_out, vc
        except Exception as exc:
            print(f"    [trimesh-err] {rc}: {exc}", flush=True)

        v_fb, f_fb, c_fb = _load_mesh_file_basic(rc)
        if len(v_fb) > 0 and len(f_fb) > 0:
            print(f"    [mesh-ok-fb] {obj} <- {rc} (verts={len(v_fb)}, faces={len(f_fb)})", flush=True)
            return v_fb, f_fb, c_fb

    print(f"    [mesh-miss] {obj}: no mesh triangles found across {len(seen)} existing files.", flush=True)
    return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32), None


def _compute_shaded_face_colors(tris: np.ndarray, base_rgb: np.ndarray, alpha: float) -> np.ndarray:
    e1 = tris[:, 1, :] - tris[:, 0, :]
    e2 = tris[:, 2, :] - tris[:, 0, :]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-8))
    light_dir = np.asarray([0.45, -0.55, 0.70], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    diff = np.abs(np.sum(normals * light_dir[None, :], axis=1))
    shade = 0.58 + 0.42 * diff
    rgb = np.clip(base_rgb * shade[:, None], 0.0, 1.0)
    out = np.empty((len(tris), 4), dtype=np.float32)
    out[:, :3] = rgb
    out[:, 3] = alpha
    return out

def _align_points_to_reference(src_pts: np.ndarray, ref_pts: np.ndarray) -> np.ndarray:
    """Align src_pts onto ref_pts (e.g., object_surface_mm -> .glb mesh) via multi-start + trimmed ICP."""
    if len(src_pts) == 0 or len(ref_pts) == 0:
        return src_pts
    return _align_mesh_to_surface(src_pts, ref_pts)


_ALIGNED_PAIR_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]] = {}


def get_aligned_pair(
    pay: Dict[str, Any],
    mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    cache_key = str(pay.get("vessel_base_id") or pay.get("vessel_id") or id(pay))
    if cache_key in _ALIGNED_PAIR_CACHE:
        return _ALIGNED_PAIR_CACHE[cache_key]

    verts, faces, vcols = mesh_data
    surf = np.asarray(pay["replay_3d"]["object_surface_mm"], dtype=np.float32)
    ctx = np.asarray(pay["replay_3d"].get("ctx_pos_mm") or [], dtype=np.float32)

    if len(verts) > 0 and len(surf) > 0:
        if len(ctx) > 0:
            c_sub = ctx[:: max(1, len(ctx) // 64)]
            v_sub = verts[:: max(1, len(verts) // 1500)]
            s_sub = surf[:: max(1, len(surf) // 1500)]
            d_ctx_mesh = float(np.min(np.linalg.norm(c_sub[:, None, :] - v_sub[None, :, :], axis=-1), axis=1).mean())
            d_ctx_surf = float(np.min(np.linalg.norm(c_sub[:, None, :] - s_sub[None, :, :], axis=-1), axis=1).mean())
            if d_ctx_mesh < d_ctx_surf:
                out = (verts, faces, vcols, _align_points_to_reference(surf, verts))
                _ALIGNED_PAIR_CACHE[cache_key] = out
                return out

        out = (_align_mesh_to_surface(verts, surf), faces, vcols, surf)
        _ALIGNED_PAIR_CACHE[cache_key] = out
        return out

    out = (verts, faces, vcols, surf)
    _ALIGNED_PAIR_CACHE[cache_key] = out
    return out

def draw_artifact_geometry(ax, verts: np.ndarray, faces: np.ndarray,
                           vcols: Optional[np.ndarray], fallback_pts: np.ndarray,
                           mode: str = "mesh", alpha: float = 0.52, max_tris: int = 6000,
                           neutral_tint: bool = False) -> np.ndarray:
    """Render actual shaded mesh triangles in 'mesh' mode, or point cloud in 'points' mode."""
    if mode == "mesh" and verts.ndim == 2 and len(verts) > 0 and faces.ndim == 2 and len(faces) > 0:
        valid = (faces >= 0).all(axis=1) & (faces.max(axis=1) < len(verts))
        faces = faces[valid]
        if len(faces) > max_tris:
            step = max(1, len(faces) // max_tris)
            faces = faces[::step]
        tris = verts[faces]
        if neutral_tint:
            base = np.tile(np.asarray([[0.70, 0.75, 0.82]], dtype=np.float32), (len(faces), 1))
        elif vcols is not None and len(vcols) == len(verts):
            c_norm = vcols.astype(np.float32)
            if c_norm.max() > 1.0:
                c_norm = c_norm / 255.0
            base = c_norm[faces].mean(axis=1)[:, :3]
        else:
            z = tris[:, :, 2].mean(axis=1)
            zn = (z - z.min()) / max(float(z.max() - z.min()), 1e-5)
            base = plt.get_cmap("copper")(zn)[:, :3]

        fcolors = _compute_shaded_face_colors(tris, base, alpha=alpha)
        poly = Poly3DCollection(
            tris,
            facecolors=fcolors,
            edgecolors=(0.20, 0.23, 0.28, min(0.18, alpha * 0.35)),
            linewidths=0.14,
            shade=False,
        )
        ax.add_collection3d(poly)
        return verts

    src_pts = fallback_pts if len(fallback_pts) > 0 else verts
    q = src_pts[:: max(1, len(src_pts) // 3200)]
    if neutral_tint:
        ax.scatter(q[:, 0], q[:, 1], q[:, 2], s=4.8, c="#475569", alpha=0.68, depthshade=False)
    else:
        ax.scatter(q[:, 0], q[:, 1], q[:, 2], s=5.2, c=q[:, 2], cmap="copper", alpha=0.82, depthshade=False)
    return src_pts


def clean3d(ax, pts, elev: float = 14.0, azim: float = -58.0, margin: float = 0.02):
    pts = np.asarray(pts, dtype=np.float32)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        pts = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    mn, mx = pts.min(0), pts.max(0)
    span = np.maximum(mx - mn, 1e-3)
    c = (mn + mx) / 2.0
    r = span / 2.0 * (1.0 + margin)
    ax.set_xlim(c[0] - r[0], c[0] + r[0])
    ax.set_ylim(c[1] - r[1], c[1] + r[1])
    ax.set_zlim(c[2] - r[2], c[2] + r[2])
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass
    ax.set_box_aspect(tuple(span))
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("none")
        axis.line.set_color((0.0, 0.0, 0.0, 0.0))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.view_init(elev=elev, azim=azim)


def path3d(ax, pts, lw: float = 2.2, cmap: str = "turbo", alpha: float = 0.45, zorder: int = 9):
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) < 2:
        return
    step = max(1, len(pts) // 220)
    sub = pts[::step]
    if len(sub) < 2:
        sub = pts
    segs = np.stack([sub[:-1], sub[1:]], axis=1)
    t_vals = np.linspace(0.10, 0.95, len(segs))
    cols = plt.get_cmap(cmap)(t_vals)
    cols[:, 3] = alpha
    coll = Line3DCollection(segs, colors=cols, linewidths=lw, linestyles="-", zorder=zorder)
    ax.add_collection3d(coll)


def draw_head_and_sightlines(ax, head: np.ndarray, gaze: np.ndarray,
                             head_lw: float = 2.4, head_alpha: float = 0.88,
                             ray_alpha: float = 0.30, n_rays: int = 14) -> None:
    if len(head) > 1:
        h_sub = head[:: max(1, len(head) // 180)]
        ax.plot(h_sub[:, 0], h_sub[:, 1], h_sub[:, 2], c=VIOLET, lw=head_lw,
                alpha=head_alpha, zorder=7, label="Head path")
        ax.scatter(*head[0], s=52, c=VIOLET, marker="^", edgecolors="#111827",
                   linewidths=0.7, alpha=0.95, depthshade=False, zorder=8)
        ax.scatter(*head[-1], s=72, c="#4c1d95", marker="s", edgecolors="#111827",
                   linewidths=0.7, alpha=0.95, depthshade=False, zorder=8)

    if len(head) > 0 and len(gaze) > 0:
        n_pairs = min(len(head), len(gaze))
        idx = np.linspace(0, n_pairs - 1, min(n_rays, n_pairs), dtype=int)
        ray_segs = np.stack([head[idx], gaze[idx]], axis=1)
        rays = Line3DCollection(ray_segs, colors=[(0.06, 0.65, 0.91, ray_alpha)],
                                linewidths=1.15, linestyles=":", zorder=6)
        ax.add_collection3d(rays)


def card(ax, x, y, w, h, title, lines: List[str], fc="#ffffff", ec="#333333",
         ts=11.5, bs=10.0, linespacing=1.30):
    pad = 0.004
    ax.add_patch(FancyBboxPatch(
        (x + pad, y + pad), w - 2 * pad, h - 2 * pad,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        transform=ax.transAxes, fc=fc, ec=ec, lw=1.45, zorder=2
    ))
    top_y = y + h - pad - 0.009
    ax.text(
        x + w / 2.0, top_y, title,
        ha="center", va="top", fontsize=ts, fontweight="bold",
        color="#111827", fontfamily=JA_FONT, transform=ax.transAxes, zorder=3
    )
    rule_y = top_y - 0.026
    ax.plot(
        [x + pad + 0.008, x + w - pad - 0.008], [rule_y, rule_y],
        color=ec, alpha=0.30, lw=0.9, transform=ax.transAxes, zorder=3
    )
    ax.text(
        x + w / 2.0, (y + pad + rule_y) / 2.0, "\n".join(lines),
        ha="center", va="center", fontsize=bs, color="#1f2937",
        fontfamily=JA_FONT, transform=ax.transAxes, linespacing=linespacing, zorder=3
    )


def arrow(ax, x0, y0, x1, y1, label=None, color="#374151", ls="-", rad=0.0,
          lbl_pos: Optional[Tuple[float, float]] = None, fontsize: float = 9.0):
    style = f"arc3,rad={rad}" if rad else "arc3,rad=0"
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>", lw=1.45, color=color,
            linestyle=ls, connectionstyle=style,
            shrinkA=1, shrinkB=1, mutation_scale=11
        ),
        transform=ax.transAxes, zorder=4
    )
    if label:
        lx, ly = lbl_pos if lbl_pos is not None else ((x0 + x1) / 2.0, (y0 + y1) / 2.0 + 0.012)
        ax.text(
            lx, ly, label,
            ha="center", va="center", fontsize=fontsize, fontweight="bold",
            color="#374151", fontfamily=JA_FONT, transform=ax.transAxes, zorder=5,
            bbox=dict(fc="white", ec="#d1d5db", lw=0.6, alpha=0.95, pad=2.0)
        )


# ------------------------------------------------------------- schematics
def draw_model_simple(ax, show_title: bool = True) -> None:
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if show_title:
        ax.text(0.5, 0.985, "Surface-Grounded Trajectory-JEPA v2.3 (Simple Architecture)",
                ha="center", va="top", fontsize=14.5, fontweight="bold",
                color="#111827", fontfamily=JA_FONT, transform=ax.transAxes)

    y1, h1 = 0.48, 0.35
    w = 0.172
    xs = [0.006, 0.210, 0.414, 0.618, 0.822]

    card(ax, xs[0], y1, w, h1, "1. INPUT",
         [f"2s ctx [60,1053]", f"cloud [{GLOBAL_PTS+FOVEAL_PTS},10]", "JA prompt (frozen)"],
         "#fffbeb", AMBER, ts=11.2, bs=9.8)
    card(ax, xs[1], y1, w, h1, "2. ENCODERS",
         [f"{GLOBAL_TOKENS}+{FOVEAL_TOKENS} surf tok", "drop 0.2 (train)", "Z_ctx [60,64]"],
         "#eff6ff", "#2563eb", ts=11.2, bs=9.8)
    card(ax, xs[2], y1, w, h1, "3. FLOW-JEPA",
         [f"{STATE_DIM}D σ={DIR_NOISE_SCALE}", f"K={K_SAMPLE_TRAIN}/{K_SAMPLE_EVAL} Euler", "Ẑ[15,64] + VICReg"],
         "#ecfdf5", "#059669", ts=11.2, bs=9.8)
    card(ax, xs[3], y1, w, h1, "4. GROUNDING",
         [f"ray r={R_HIT}", f"|cos|>{MIN_COS_INC}", f"v≤{HEAD_V_MAX_MM_S:.0f}, γ={HEAD_DRAG}"],
         "#f5f3ff", VIOLET, ts=11.2, bs=9.8)
    card(ax, xs[4], y1, w, h1, "5. OUTPUT @30Hz",
         ["mesh gaze path", "head 6-DoF + view", "onset JA speech"],
         "#fff1f2", "#e11d48", ts=11.2, bs=9.8)

    for i in range(4):
        arrow(ax, xs[i] + w, y1 + h1 / 2.0, xs[i + 1], y1 + h1 / 2.0, fontsize=9.0)

    y2, h2 = 0.05, 0.27
    card(ax, xs[2], y2, w, h2, "ONSET GATE",
         ["30 Hz p(onset)", "rising-edge trigger"],
         "#ecfeff", "#0891b2", ts=11.0, bs=9.5)
    card(ax, xs[3], y2, xs[4] + w - xs[3], h2, "COMMENTARY DECODER",
         [f"resampler 16 tok + surface desc = 151 prefix",
          f"frozen Qwen2.5-1.5B · ≤{MAX_GEN_TOKENS} tok · ≤{MAX_CHARS} chars"],
         "#faf5ff", VIOLET, ts=11.0, bs=9.5)

    arrow(ax, xs[2] + w / 2.0, y1, xs[2] + w / 2.0, y2 + h2, "latents",
          lbl_pos=(xs[2] + w / 2.0 + 0.065, (y1 + y2 + h2) / 2.0), fontsize=9.0)
    arrow(ax, xs[2] + w, y2 + h2 / 2.0, xs[3], y2 + h2 / 2.0, fontsize=9.0)
    arrow(ax, xs[4] + w * 0.35, y2 + h2, xs[4] + w * 0.35, y1, "utts",
          lbl_pos=(xs[4] + w * 0.35 + 0.055, (y1 + y2 + h2) / 2.0), fontsize=9.0)

    arrow(ax, xs[4] + w * 0.65, y1 + h1, xs[1] + w * 0.50, y1 + h1,
          "closed-loop rollout feedback (0.5 s chunks)", GREY, "--", rad=0.16,
          lbl_pos=(0.56, y1 + h1 + 0.072), fontsize=9.2)


def draw_model_full(ax, show_title: bool = True) -> None:
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if show_title:
        ax.text(0.5, 0.992, "Surface-Grounded Trajectory-JEPA v2.3 — Complete Module & Loss Map",
                ha="center", va="top", fontsize=14.5, fontweight="bold",
                color="#111827", fontfamily=JA_FONT, transform=ax.transAxes)

    L, M, Rr = 0.032, 0.362, 0.692
    W, H = 0.278, 0.114
    rows = [0.850, 0.710, 0.570, 0.430, 0.290, 0.150]

    card(ax, L, rows[0], W, H, "Gaze Stream (90→30 Hz)",
         ["SG(5,2) · I-VT ω<30°/s", "drop Δt>0.1s · proj→surf"], "#fffbeb", AMBER, ts=11.0, bs=9.8)
    card(ax, L, rows[1], W, H, "Foveated Surface Cloud",
         [f"{GLOBAL_PTS} glob + {FOVEAL_PTS} fov (≤60mm)", "10 feat · σ=8mm, τ=1s"], "#fffbeb", AMBER, ts=11.0, bs=9.8)
    card(ax, L, rows[2], W, H, "Context Tensor [B,L,1053]",
         ["27 kin + 1024 e5 + mask", "sp-drop p=0.5 · ctx 1–3s"], "#fffbeb", AMBER, ts=11.0, bs=9.8)
    card(ax, L, rows[3], W, H, "Visitor Instruction (JA)",
         ["1 spoken sentence, visual cue", "required; banned words out"], "#fffbeb", AMBER, ts=11.0, bs=9.8)
    card(ax, L, rows[4], W, H, "Supervision Targets",
         ["pos / eye / head_fwd / fix", "onset 0.4s · next-fov 256"], "#fffbeb", AMBER, ts=11.0, bs=9.8)

    card(ax, M, rows[0], W, H, "FoveatedSurfaceEncoder",
         [f"PTv3+MLP → {GLOBAL_TOKENS}+{FOVEAL_TOKENS} tok", "drop 0.2 · gaze-bias attn"], "#eff6ff", "#2563eb", ts=11.0, bs=9.8)
    card(ax, M, rows[1], W, H, "_StepContextEncoder",
         ["2× TF-Enc + gaze x-attn", "right pos · encode_long 8Hz"], "#eff6ff", "#2563eb", ts=11.0, bs=9.8)
    card(ax, M, rows[2], W, H, "Horizon Predictor + JEPA",
         ["15 queries → Ẑ [B,15,64]", "EMA τ=0.996 · VICReg"], "#ecfdf5", "#059669", ts=11.0, bs=9.8)
    card(ax, M, rows[3], W, H, "Conditional Rectified Flow",
         [f"cond=[Ẑ‖shape‖eye‖hf] {STATE_DIM}D", f"σ={DIR_NOISE_SCALE} · K={K_SAMPLE_TRAIN}/{K_SAMPLE_EVAL} · vel MSE"], "#ecfdf5", "#059669", ts=11.0, bs=9.4)
    card(ax, M, rows[4], W, H, "Auxiliary & Kinematic Heads",
         ["fix · onset(30Hz) · fov GMM", "sp-cos · head tanh→IIR"], "#ecfdf5", "#059669", ts=11.0, bs=9.8)

    card(ax, Rr, rows[0], W, H, "Incidence-Gated Raycast",
         [f"64 t∈[0.05,4] · {RAYCAST_PROXY_PTS} proxy", f"d<{R_HIT} ∧ |cos|>{MIN_COS_INC}"], "#f5f3ff", VIOLET, ts=11.0, bs=9.8)
    card(ax, Rr, rows[1], W, H, "Bounded Head Rig",
         [f"v≤{HEAD_V_MAX_MM_S:.0f}mm/s · γ={HEAD_DRAG}", f"env {HEAD_ENVELOPE_CANON}·R · [0.9,1.15]R_gt"], "#f5f3ff", VIOLET, ts=11.0, bs=9.4)
    card(ax, Rr, rows[2], W, H, "Vantage & Anti-Hug Priors",
         ["view L1 · radial L1", "hug≥150mm · eye=head+rel"], "#f5f3ff", VIOLET, ts=11.0, bs=9.8)
    card(ax, Rr, rows[3], W, H, "Onset-Triggered Emission",
         ["rising p>thr @ 30Hz frame", "no gap / ref / fallback"], "#ecfeff", "#0891b2", ts=11.0, bs=9.8)
    card(ax, Rr, rows[4], W, H, "Frozen Qwen2.5-1.5B Dec",
         [f"5s lat + desc = 151 tok", f"≤{MAX_GEN_TOKENS} tok · JA sanitiser"], "#faf5ff", VIOLET, ts=11.0, bs=9.8)
    card(ax, Rr, rows[5], W, H, "FINAL OUTPUT @ 30 Hz",
         ["gaze mm · head 6-DoF · view", "fix/miss/onset · JA utts"], "#fff1f2", "#e11d48", ts=11.0, bs=9.8)

    for r0, r1 in zip(rows[:-1], rows[1:]):
        arrow(ax, L + W / 2.0, r0, L + W / 2.0, r1 + H, fontsize=8.5)
        arrow(ax, M + W / 2.0, r0, M + W / 2.0, r1 + H, fontsize=8.5)
    for r in rows[:5]:
        arrow(ax, L + W, r + H / 2.0, M, r + H / 2.0, fontsize=8.5)
        arrow(ax, M + W, r + H / 2.0, Rr, r + H / 2.0, fontsize=8.5)
    arrow(ax, Rr + W / 2.0, rows[3], Rr + W / 2.0, rows[4] + H, fontsize=8.5)
    arrow(ax, Rr + W / 2.0, rows[4], Rr + W / 2.0, rows[5] + H, fontsize=8.5)

    ax.plot([Rr, 0.012, 0.012], [rows[5] + H / 2.0, rows[5] + H / 2.0, rows[2] + H / 2.0],
            color=GREY, ls="--", lw=1.4, transform=ax.transAxes, zorder=4)
    arrow(ax, 0.012, rows[2] + H / 2.0, L, rows[2] + H / 2.0,
          "0.5 s feedback", GREY, "--", rad=0.0,
          lbl_pos=(0.15, rows[5] + H / 2.0 - 0.020), fontsize=8.6)

    loss = ("L = " + " + ".join(f"{v:g}·{k.replace('_weight','')}" for k, v in A_WEIGHTS.items()
                               if v and k not in ("text_weight", "speech_weight", "hug_min_mm"))
            + f"  (+ {A_WEIGHTS['speech_weight']:g}·speech, {A_WEIGHTS['text_weight']:g}·text in C;"
              f" hug hinge {A_WEIGHTS['hug_min_mm']:g} mm)")
    ax.text(0.5, 0.045, "\n".join(textwrap.wrap(loss, 96)),
            ha="center", va="center", fontsize=10.2, fontfamily=JA_FONT,
            transform=ax.transAxes,
            bbox=dict(fc="#111827", ec="#374151", lw=0.9, pad=7, boxstyle="round,pad=0.35"),
            color="#f9fafb")


def draw_stage_cards(ax) -> None:
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    a = [f"horizons {2},{3},{5},{8} s · stride 1 s",
         "ctx 1–3 s · 16 ep · lr 3e-4",
         f"onset pos_w {A_WEIGHTS['onset_pos_weight']:g} · text frozen"]
    b = ["pre 3–8 s + post 0.5–2 s @8 Hz",
         "backbone frozen · 10 ep · lr 5e-5",
         f"text_w {B_WEIGHTS['text_weight']:g} · onset_w {B_WEIGHTS['onset_weight']:g}"]
    c = [f"C{s['stage']}: win {s['window']:g}s · str {s['stride']:g}s · det {s['detach']} · "
         f"lr {s['lr_traj']:g} · {s['epochs']}ep" for s in C_STAGES]
    cards = [
        (0.008, 0.312, "Stage A · Trajectory Only", a, "#eff6ff", "#2563eb"),
        (0.344, 0.312, "Stage B · Text Head Only", b, "#faf5ff", VIOLET),
        (0.680, 0.312, "Stage C1–6 · Joint Curriculum", c, "#ecfdf5", "#059669"),
    ]
    for x, w, title, lines, fc, ec in cards:
        card(ax, x, 0.04, w, 0.92, title, lines, fc=fc, ec=ec, ts=12.5, bs=10.5, linespacing=1.30)


# ------------------------------------------------------------ sub-plot drawers
def _extract_foveated_cloud(surf: np.ndarray, ctx: np.ndarray,
                            radius_mm: float = 60.0, max_fov_pts: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    if len(surf) == 0:
        return surf, surf
    g_step = max(1, len(surf) // max(1, GLOBAL_PTS))
    global_cloud = surf[::g_step]
    if len(ctx) == 0:
        return global_cloud, global_cloud[:min(len(global_cloud), max_fov_pts)]
    dists = np.linalg.norm(surf[:, None, :] - ctx[None, :, :], axis=-1).min(axis=1)
    fov_mask = dists <= radius_mm
    fov_pts = surf[fov_mask]
    if len(fov_pts) < 16:
        order = np.argsort(dists)
        fov_pts = surf[order[:min(len(surf), max_fov_pts)]]
    elif len(fov_pts) > max_fov_pts:
        fov_pts = fov_pts[::max(1, len(fov_pts) // max_fov_pts)]
    return global_cloud, fov_pts

def _compute_log_gaze_bias(
    pts: np.ndarray,
    ctx_hits: np.ndarray,
    ctx_times_sec: Optional[np.ndarray] = None,
    sigma_mm: float = 8.0,
    tau_sec: float = 1.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute b_i = log(sum_t exp(-||q_i - p_t||^2 / (2*sigma^2)) * exp(-(t_0 - t)/tau) + eps)."""
    pts_arr = np.asarray(pts, dtype=np.float32)
    if len(pts_arr) == 0:
        return np.zeros((0,), dtype=np.float32)

    hits_arr = np.asarray(ctx_hits, dtype=np.float32)
    if hits_arr.ndim != 2 or len(hits_arr) == 0:
        return np.full((len(pts_arr),), math.log(eps), dtype=np.float32)

    T = len(hits_arr)
    if ctx_times_sec is not None and len(ctx_times_sec) == T:
        t_arr = np.asarray(ctx_times_sec, dtype=np.float32)
    else:
        # Fallback if explicit timestamps aren't stored: assume ~30 Hz ending at t0 = 0
        t_arr = np.arange(T, dtype=np.float32) / 30.0
    t0 = float(t_arr[-1])
    age = np.maximum(t0 - t_arr, 0.0)

    # Spatial-weight matrix sw: [N_pts, T] and temporal-weight vector tw: [T]
    diff2 = np.sum((pts_arr[:, None, :] - hits_arr[None, :, :]) ** 2, axis=-1)
    sw = np.exp(-diff2 / max(2.0 * (sigma_mm ** 2), 1e-8))
    tw = np.exp(-age / max(tau_sec, 1e-8))

    dwell_mass = sw @ tw
    return np.log(np.maximum(dwell_mass + eps, eps)).astype(np.float32)

def render_selected_log_gaze_bias(
    ax3d,
    pay: Dict[str, Any],
    mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    selection: str = "foveated",
    sigma_mm: float = 8.0,
    tau_sec: float = 1.0,
    elev: float = 14.0,
    azim: float = -58.0,
    title_size: float = 13.5,
    cbar_label_size: float = 10.5,
    show_ctx: bool = True,
) -> None:
    """Plot ONLY selected points color-coded by fading log_gaze_bias (b_i)."""
    r3 = pay["replay_3d"]
    ctx = np.asarray(r3.get("ctx_pos_mm") or [], np.float32)
    ctx_t = r3.get("ctx_t_sec") or r3.get("ctx_times_sec") or r3.get("timestamps_sec")
    verts, faces, vcols, surf = get_aligned_pair(pay, mesh_data)

    global_cloud, fov_pts = _extract_foveated_cloud(surf, ctx, radius_mm=60.0, max_fov_pts=512)
    if selection == "foveated":
        sel_pts = fov_pts
        sel_name = "foveated (<=60mm)"
    elif selection == "cloud":
        sel_pts = global_cloud
        sel_name = "sampled cloud"
    else:
        sel_pts = np.vstack([p for p in (global_cloud, fov_pts) if len(p) > 0]) if (len(global_cloud) or len(fov_pts)) else surf
        sel_name = "cloud + foveated"

    bias = _compute_log_gaze_bias(sel_pts, ctx, ctx_times_sec=ctx_t, sigma_mm=sigma_mm, tau_sec=tau_sec)
    vmin = float(np.min(bias)) if len(bias) else math.log(1e-6)
    vmax = float(np.max(bias)) if len(bias) else 0.0
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 1.0

    sc = ax3d.scatter(
        sel_pts[:, 0], sel_pts[:, 1], sel_pts[:, 2],
        s=15.0 if selection == "foveated" else 9.0,
        c=bias, cmap="inferno", vmin=vmin, vmax=vmax,
        alpha=0.92, depthshade=False
    )
    if show_ctx and len(ctx) > 0:
        ax3d.plot(ctx[:, 0], ctx[:, 1], ctx[:, 2], c="#0284c7", lw=2.2, alpha=0.80, zorder=8, label="ctx gaze")
        ax3d.scatter(*ctx[-1], s=85, c="#22c55e", marker="*", edgecolors="#111827",
                     linewidths=0.6, alpha=0.95, depthshade=False, zorder=9, label="latest hit (t0)")

    bounds = sel_pts if len(ctx) == 0 else np.vstack([sel_pts, ctx])
    clean3d(ax3d, bounds, elev=elev, azim=azim, margin=0.03)

    cbar = ax3d.get_figure().colorbar(sc, ax=ax3d, shrink=0.72, pad=0.04)
    cbar.set_label("log_gaze_bias  b_i", fontsize=cbar_label_size)
    cbar.ax.tick_params(labelsize=cbar_label_size - 1.0)

    ax3d.set_title(
        f"Selected ({sel_name}, n={len(sel_pts)}) · log_gaze_bias\n"
        f"σ={sigma_mm:g} mm, τ={tau_sec:g} s · range [{vmin:.1f}, {vmax:.1f}]",
        fontsize=title_size, pad=10
    )

def render_input_gaze_log_bias(
    ax3d,
    pay: Dict[str, Any],
    mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    scope: str = "input_all",
    sigma_mm: float = 8.0,
    tau_sec: float = 1.0,
    elev: float = 14.0,
    azim: float = -58.0,
    title_size: float = 13.5,
    cbar_label_size: float = 10.5,
    leg_size: float = 9.5,
) -> None:
    """Plot input context gaze (ctx) and input surface points colored by log_gaze_bias."""
    r3 = pay["replay_3d"]
    ctx = np.asarray(r3.get("ctx_pos_mm") or [], np.float32)
    ctx_t = r3.get("ctx_t_sec") or r3.get("ctx_times_sec") or r3.get("timestamps_sec")
    verts, faces, vcols, surf = get_aligned_pair(pay, mesh_data)

    global_cloud, fov_pts = _extract_foveated_cloud(surf, ctx, radius_mm=60.0, max_fov_pts=512)
    if scope == "foveated":
        pts = fov_pts
        scope_label = "input foveated (<=60mm)"
    elif scope == "cloud":
        pts = global_cloud
        scope_label = "input sampled cloud"
    else:
        combined = [p for p in (global_cloud, fov_pts) if len(p) > 0]
        pts = np.unique(np.vstack(combined), axis=0) if combined else surf
        scope_label = "input cloud + foveated"

    bias = _compute_log_gaze_bias(pts, ctx, ctx_times_sec=ctx_t, sigma_mm=sigma_mm, tau_sec=tau_sec)
    vmin = float(np.min(bias)) if len(bias) else math.log(1e-6)
    vmax = float(np.max(bias)) if len(bias) else 0.0
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 1.0

    sc = ax3d.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        s=14.0 if scope == "foveated" else 8.5,
        c=bias, cmap="plasma", vmin=vmin, vmax=vmax,
        alpha=0.92, depthshade=False, label="input pts (log_gaze_bias)"
    )

    if len(ctx) > 0:
        ax3d.plot(ctx[:, 0], ctx[:, 1], ctx[:, 2], c="#0ea5e9", lw=2.8, alpha=0.90,
                  zorder=8, label="input ctx gaze")
        ax3d.scatter(*ctx[0], s=44, c="#111827", marker="o", alpha=0.92,
                     depthshade=False, zorder=9, label="ctx start")
        ax3d.scatter(*ctx[-1], s=110, c="#22c55e", marker="*", edgecolors="#111827",
                     linewidths=0.7, alpha=0.95, depthshade=False, zorder=10, label="ctx end (t0)")

    bounds = pts if len(ctx) == 0 else np.vstack([pts, ctx])
    clean3d(ax3d, bounds, elev=elev, azim=azim, margin=0.03)

    cbar = ax3d.get_figure().colorbar(sc, ax=ax3d, shrink=0.72, pad=0.04)
    cbar.set_label("input log_gaze_bias  b_i", fontsize=cbar_label_size)
    cbar.ax.tick_params(labelsize=cbar_label_size - 1.0)

    ax3d.legend(fontsize=leg_size, frameon=True, facecolor="white", framealpha=0.92, loc="upper left")
    ax3d.set_title(
        f"INPUT GAZE BIAS · {scope_label} (n={len(pts)})\n"
        f"ctx={len(ctx)}f · σ={sigma_mm:g} mm, τ={tau_sec:g} s · [{vmin:.1f}, {vmax:.1f}]",
        fontsize=title_size, pad=10
    )

def render_input_cloud(ax3d, pay: Dict[str, Any], mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
                       mode: str = "mesh", title_size: float = 13.5, leg_size: float = 10.0) -> None:
    r3 = pay["replay_3d"]
    ctx = np.asarray(r3["ctx_pos_mm"], np.float32)
    head = np.asarray(r3.get("head_pos_mm") or [], np.float32)
    verts, faces, vcols, surf = get_aligned_pair(pay, mesh_data)

    geom_pts = draw_artifact_geometry(ax3d, verts, faces, vcols, surf, mode=mode,
                                      alpha=0.52, max_tris=6000, neutral_tint=False)
    global_cloud, fov_pts = _extract_foveated_cloud(surf, ctx, radius_mm=60.0, max_fov_pts=512)

    if mode == "points" and len(global_cloud):
        ax3d.scatter(global_cloud[:, 0], global_cloud[:, 1], global_cloud[:, 2],
                     s=4.5, c="#94a3b8", alpha=0.65, depthshade=False, label="sampled cloud")
    if len(fov_pts):
        ax3d.scatter(fov_pts[:, 0], fov_pts[:, 1], fov_pts[:, 2],
                     s=12.0, c="#ef4444", alpha=0.90, depthshade=False, label="foveated (<=60mm)")
    if len(ctx):
        ax3d.plot(ctx[:, 0], ctx[:, 1], ctx[:, 2], c=AMBER, lw=3.0, alpha=0.88, zorder=7, label="2s ctx gaze")
        ax3d.scatter(*ctx[0], s=44, c="#111827", alpha=0.90, depthshade=False, zorder=8)
        ax3d.scatter(*ctx[-1], s=115, c=GOLD, marker="*", edgecolors="#111827",
                     linewidths=0.7, alpha=0.95, depthshade=False, zorder=9)
    if len(head) > 0 and len(ctx) > 0:
        h_ctx = head[:min(len(head), len(ctx))]
        ax3d.plot(h_ctx[:, 0], h_ctx[:, 1], h_ctx[:, 2], c=VIOLET, lw=2.2, alpha=0.85, zorder=7, label="ctx head")

    parts = [surf[::4]]
    if len(geom_pts):
        parts.append(geom_pts[::4])
    if len(ctx):
        parts.append(ctx)
    if len(head):
        parts.append(head[::3])
    clean3d(ax3d, np.vstack(parts), elev=14.0, azim=-58.0, margin=0.02)
    ax3d.legend(fontsize=leg_size, frameon=True, facecolor="white", framealpha=0.92, loc="upper left")
    has_faces = len(faces) > 0
    mode_tag = f"{mode} ({len(faces)} tris)" if (mode == "mesh" and has_faces) else mode
    ax3d.set_title(
        f"INPUT ({mode_tag}) · fov ({len(fov_pts)}) + cloud ({len(global_cloud)})\n"
        f"+ {len(ctx)}f ctx gaze ({GLOBAL_PTS}+{FOVEAL_PTS} spec)",
        fontsize=title_size, pad=10
    )


def _draw_single_output_view(ax, verts: np.ndarray, faces: np.ndarray, vcols: Optional[np.ndarray],
                             surf: np.ndarray, pred: np.ndarray, gt: np.ndarray, head: np.ndarray,
                             texts: List[Dict[str, Any]], hz: float,
                             view_label: str, elev: float, azim: float,
                             bound_pts: np.ndarray, mode: str = "mesh",
                             show_legend: bool = False,
                             view_title_size: float = 13.0, leg_size: float = 9.5) -> None:
    draw_artifact_geometry(ax, verts, faces, vcols, surf, mode=mode,
                           alpha=0.52, max_tris=6000, neutral_tint=True)
    if len(gt) > 1:
        ax.plot(gt[::3, 0], gt[::3, 1], gt[::3, 2], c="#334155", lw=1.6, ls="--",
                alpha=0.55, zorder=5, label="GT gaze")
    draw_head_and_sightlines(ax, head, pred, head_lw=2.4, head_alpha=0.88, ray_alpha=0.30, n_rays=14)
    if len(pred) > 1:
        path3d(ax, pred, lw=2.3, cmap="turbo", alpha=0.50, zorder=9)
        ax.scatter(*pred[0], s=42, c="#111827", alpha=0.80, depthshade=False, zorder=10)
    for t in texts:
        i = min(len(pred) - 1, max(0, int(round(float(t.get("timestamp_sec", 0.0)) * hz))))
        if len(pred):
            ax.scatter(*pred[i], s=50, c=GOLD, marker="o", alpha=0.88, depthshade=False,
                       edgecolors="#111827", linewidths=0.75, zorder=11)
    clean3d(ax, bound_pts, elev=elev, azim=azim, margin=0.02)
    ax.set_title(view_label, fontsize=view_title_size, fontweight="bold", pad=4)
    if show_legend:
        ax.legend(fontsize=leg_size, frameon=True, facecolor="white", framealpha=0.92, loc="upper left")


def render_output_4views(ax_placeholder, pay: Dict[str, Any],
                        mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
                        subgrid_spec: Any, mode: str = "mesh",
                        wspace: float = 0.03, hspace: float = 0.24,
                        header_y_pad: float = 0.025, header_size: float = 14.0,
                        view_title_size: float = 13.0, leg_size: float = 9.5) -> None:
    r3, m = pay["replay_3d"], pay["metrics"]
    pred = np.asarray(r3["pred_pos_mm"], np.float32)
    gt = np.asarray(r3["gt_pos_mm"], np.float32)
    head = np.asarray(r3.get("head_pos_mm") or [], np.float32)
    texts = pay["text_head"]["generated_texts_with_ts"]
    hz = float(pay.get("target_hz", 30.0))
    verts, faces, vcols, surf = get_aligned_pair(pay, mesh_data)
    bound_pts = _compute_bounds((verts, faces, vcols), surf, pred, gt, head)

    fig = ax_placeholder.get_figure()
    pos = subgrid_spec.get_position(fig)
    ax_placeholder.remove()
    sub_gs = subgrid_spec.subgridspec(2, 2, wspace=wspace, hspace=hspace)
    for idx, (vname, elev, azim) in enumerate(MULTI_VIEWS):
        vax = fig.add_subplot(sub_gs[idx // 2, idx % 2], projection="3d")
        _draw_single_output_view(
            vax, verts, faces, vcols, surf, pred, gt, head, texts, hz,
            vname, elev, azim, bound_pts, mode=mode, show_legend=(idx == 0),
            view_title_size=view_title_size, leg_size=leg_size
        )
    has_faces = len(faces) > 0
    mode_tag = f"{mode} ({len(faces)} tris)" if (mode == "mesh" and has_faces) else mode
    fig.text(
        pos.x0 + pos.width / 2.0, pos.y1 + header_y_pad,
        f"OUTPUT ({mode_tag} 4-view) · FDE0.5 {m.get('fde_0.50s_mm', 0):.0f} mm · "
        f"miss {m.get('miss_rate', 0):.2f}",
        ha="center", va="bottom", fontsize=header_size, fontweight="bold", color="#111827", fontfamily=JA_FONT
    )


def render_input_16_views_individual(obj_dir: Path, obj: str, pay: Dict[str, Any],
                                     mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
                                     captions: Dict[str, str]) -> Dict[str, List[Path]]:
    r3 = pay["replay_3d"]
    ctx = np.asarray(r3["ctx_pos_mm"], np.float32)
    head = np.asarray(r3.get("head_pos_mm") or [], np.float32)
    verts, faces, vcols, surf = get_aligned_pair(pay, mesh_data)
    global_cloud, fov_pts = _extract_foveated_cloud(surf, ctx, radius_mm=60.0, max_fov_pts=512)

    parts = [surf[::4]]
    if len(verts):
        parts.append(verts[::4])
    if len(ctx):
        parts.append(ctx)
    if len(head):
        parts.append(head[::3])
    bound_pts = np.vstack(parts)

    in_views_sub = obj_dir / "input_views_16"
    in_views_sub.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, List[Path]] = {"mesh": [], "points": []}

    for mode in ("mesh", "points"):
        for idx, (vlabel, elev, azim) in enumerate(VIEWS_16, start=1):
            fig = plt.figure(figsize=(8.0, 7.6))
            ax = fig.add_subplot(111, projection="3d")
            draw_artifact_geometry(ax, verts, faces, vcols, surf, mode=mode,
                                   alpha=0.50, max_tris=6000, neutral_tint=False)
            if mode == "points" and len(global_cloud):
                ax.scatter(global_cloud[:, 0], global_cloud[:, 1], global_cloud[:, 2],
                           s=4.5, c="#94a3b8", alpha=0.65, depthshade=False, label="sampled cloud")
            if len(fov_pts):
                ax.scatter(fov_pts[:, 0], fov_pts[:, 1], fov_pts[:, 2],
                           s=12.0, c="#ef4444", alpha=0.90, depthshade=False, label="foveated (<=60mm)")
            if len(ctx):
                ax.plot(ctx[:, 0], ctx[:, 1], ctx[:, 2], c=AMBER, lw=3.0, alpha=0.88, zorder=7, label="2s ctx gaze")
                ax.scatter(*ctx[0], s=44, c="#111827", alpha=0.90, depthshade=False, zorder=8)
                ax.scatter(*ctx[-1], s=115, c=GOLD, marker="*", edgecolors="#111827",
                           linewidths=0.7, alpha=0.95, depthshade=False, zorder=9)
            if len(head) > 0 and len(ctx) > 0:
                h_ctx = head[:min(len(head), len(ctx))]
                ax.plot(h_ctx[:, 0], h_ctx[:, 1], h_ctx[:, 2], c=VIOLET, lw=2.2, alpha=0.85, zorder=7, label="ctx head")

            clean3d(ax, bound_pts, elev=elev, azim=azim, margin=0.02)
            ax.set_title(f"{obj} · INPUT {vlabel} ({mode})", fontsize=13.5, fontweight="bold", pad=8)
            if idx == 1:
                ax.legend(fontsize=9.5, frameon=True, facecolor="white", framealpha=0.92, loc="upper left")
            p = save_fig(
                fig, in_views_sub, f"input_view_{idx:02d}_{mode}", captions,
                f"Figure ({obj}, Input {vlabel}, {mode}): Individual HD input viewpoint at elevation {elev:.0f} deg, azimuth {azim:.0f} deg."
            )
            saved[mode].append(p)
    return saved


def render_16_views_individual(obj_dir: Path, obj: str, pay: Dict[str, Any],
                               mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
                               captions: Dict[str, str]) -> Dict[str, List[Path]]:
    r3 = pay["replay_3d"]
    pred = np.asarray(r3["pred_pos_mm"], np.float32)
    gt = np.asarray(r3["gt_pos_mm"], np.float32)
    head = np.asarray(r3.get("head_pos_mm") or [], np.float32)
    texts = pay["text_head"]["generated_texts_with_ts"]
    hz = float(pay.get("target_hz", 30.0))
    verts, faces, vcols, surf = get_aligned_pair(pay, mesh_data)
    bound_pts = _compute_bounds((verts, faces, vcols), surf, pred, gt, head)

    views_sub = obj_dir / "views_16"
    views_sub.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, List[Path]] = {"mesh": [], "points": []}

    for mode in ("mesh", "points"):
        for idx, (vlabel, elev, azim) in enumerate(VIEWS_16, start=1):
            fig = plt.figure(figsize=(8.0, 7.6))
            ax = fig.add_subplot(111, projection="3d")
            _draw_single_output_view(
                ax, verts, faces, vcols, surf, pred, gt, head, texts, hz,
                f"{obj} · {vlabel} ({mode})", elev, azim, bound_pts,
                mode=mode, show_legend=(idx == 1), view_title_size=13.5, leg_size=10.0
            )
            p = save_fig(
                fig, views_sub, f"view_{idx:02d}_{mode}", captions,
                f"Figure ({obj}, {vlabel}, {mode}): Individual HD viewpoint at elevation {elev:.0f} deg, azimuth {azim:.0f} deg."
            )
            saved[mode].append(p)
    return saved

def render_input_gaze_log_bias_16(
    obj_dir: Path,
    obj: str,
    pay: Dict[str, Any],
    mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    captions: Dict[str, str],
    scope: str = "input_all",
    sigma_mm: float = 8.0,
    tau_sec: float = 1.0,
) -> List[Path]:
    """Render input log_gaze_bias across all 16 VIEWS_16 directions into <obj_dir>/input_views_16."""
    r3 = pay["replay_3d"]
    ctx = np.asarray(r3.get("ctx_pos_mm") or [], np.float32)
    ctx_t = r3.get("ctx_t_sec") or r3.get("ctx_times_sec") or r3.get("timestamps_sec")
    _, _, _, surf = get_aligned_pair(pay, mesh_data)

    global_cloud, fov_pts = _extract_foveated_cloud(surf, ctx, radius_mm=60.0, max_fov_pts=512)
    if scope == "foveated":
        pts = fov_pts
        scope_tag = "fov"
    elif scope == "cloud":
        pts = global_cloud
        scope_tag = "cloud"
    else:
        combined = [p for p in (global_cloud, fov_pts) if len(p) > 0]
        pts = np.unique(np.vstack(combined), axis=0) if combined else surf
        scope_tag = "all"

    bias = _compute_log_gaze_bias(pts, ctx, ctx_times_sec=ctx_t, sigma_mm=sigma_mm, tau_sec=tau_sec)
    vmin = float(np.min(bias)) if len(bias) else math.log(1e-6)
    vmax = float(np.max(bias)) if len(bias) else 0.0
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 1.0

    bounds = pts if len(ctx) == 0 else np.vstack([pts, ctx])
    out_sub = obj_dir / "input_views_16"
    out_sub.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for idx, (vlabel, elev, azim) in enumerate(VIEWS_16, start=1):
        fig = plt.figure(figsize=(8.6, 7.6))
        ax = fig.add_subplot(111, projection="3d")
        sc = ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            s=14.0 if scope == "foveated" else 8.5,
            c=bias, cmap="plasma", vmin=vmin, vmax=vmax,
            alpha=0.92, depthshade=False, label="input pts (log_gaze_bias)"
        )
        if len(ctx) > 0:
            ax.plot(ctx[:, 0], ctx[:, 1], ctx[:, 2], c="#0ea5e9", lw=2.6, alpha=0.90,
                    zorder=8, label="ctx gaze")
            ax.scatter(*ctx[-1], s=95, c="#22c55e", marker="*", edgecolors="#111827",
                       linewidths=0.7, alpha=0.95, depthshade=False, zorder=9, label="latest (t0)")
        clean3d(ax, bounds, elev=elev, azim=azim, margin=0.03)
        cbar = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.04)
        cbar.set_label("input log_gaze_bias  b_i", fontsize=10.5)
        cbar.ax.tick_params(labelsize=9.5)
        if idx == 1:
            ax.legend(fontsize=9.2, frameon=True, facecolor="white", framealpha=0.92, loc="upper left")
        ax.set_title(
            f"{obj} · INPUT BIAS ({scope_tag}) {vlabel}\nσ={sigma_mm:g}mm, τ={tau_sec:g}s [{vmin:.1f}, {vmax:.1f}]",
            fontsize=12.5, fontweight="bold", pad=8
        )
        p = save_fig(
            fig, out_sub, f"input_bias_{scope_tag}_view_{idx:02d}", captions,
            f"Figure ({obj}, Input log_gaze_bias {scope_tag}, {vlabel}): Input dwell bias across all 16 directions."
        )
        saved.append(p)
    return saved


def render_output_gaze_log_bias_16(
    obj_dir: Path,
    obj: str,
    pay: Dict[str, Any],
    mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    captions: Dict[str, str],
    scope: str = "all",
    sigma_mm: float = 8.0,
    tau_sec: float = 1.0,
) -> List[Path]:
    """Render output log_gaze_bias across all 16 VIEWS_16 directions into <obj_dir>/views_16."""
    r3 = pay["replay_3d"]
    ctx = np.asarray(r3.get("ctx_pos_mm") or [], np.float32)
    pred = np.asarray(r3.get("pred_pos_mm") or [], np.float32)
    gt = np.asarray(r3.get("gt_pos_mm") or [], np.float32)
    head = np.asarray(r3.get("head_pos_mm") or [], np.float32)
    ctx_t = r3.get("ctx_t_sec") or r3.get("ctx_times_sec") or r3.get("timestamps_sec")
    verts, _, _, surf = get_aligned_pair(pay, mesh_data)

    global_cloud, fov_pts = _extract_foveated_cloud(surf, ctx, radius_mm=60.0, max_fov_pts=512)
    if scope == "foveated":
        pts = fov_pts
        scope_tag = "fov"
    elif scope == "cloud":
        pts = global_cloud
        scope_tag = "cloud"
    else:
        combined = [p for p in (global_cloud, fov_pts) if len(p) > 0]
        pts = np.unique(np.vstack(combined), axis=0) if combined else surf
        scope_tag = "all"

    bias = _compute_log_gaze_bias(pts, ctx, ctx_times_sec=ctx_t, sigma_mm=sigma_mm, tau_sec=tau_sec)
    vmin = float(np.min(bias)) if len(bias) else math.log(1e-6)
    vmax = float(np.max(bias)) if len(bias) else 0.0
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 1.0

    bound_pts = _compute_bounds((verts, np.empty((0, 3), np.int32), None), pts, pred, gt, head)
    out_sub = obj_dir / "views_16"
    out_sub.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for idx, (vlabel, elev, azim) in enumerate(VIEWS_16, start=1):
        fig = plt.figure(figsize=(8.6, 7.6))
        ax = fig.add_subplot(111, projection="3d")
        sc = ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            s=14.0 if scope == "foveated" else 8.5,
            c=bias, cmap="inferno", vmin=vmin, vmax=vmax,
            alpha=0.90, depthshade=False, label="pts (log_gaze_bias)"
        )
        if len(gt) > 1:
            ax.plot(gt[::3, 0], gt[::3, 1], gt[::3, 2], c="#334155", lw=1.5, ls="--",
                    alpha=0.50, zorder=5, label="GT gaze")
        draw_head_and_sightlines(ax, head, pred, head_lw=2.2, head_alpha=0.85, ray_alpha=0.25, n_rays=12)
        if len(pred) > 1:
            path3d(ax, pred, lw=2.2, cmap="turbo", alpha=0.55, zorder=9)
        clean3d(ax, bound_pts, elev=elev, azim=azim, margin=0.02)
        cbar = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.04)
        cbar.set_label("log_gaze_bias  b_i", fontsize=10.5)
        cbar.ax.tick_params(labelsize=9.5)
        if idx == 1:
            ax.legend(fontsize=9.2, frameon=True, facecolor="white", framealpha=0.92, loc="upper left")
        ax.set_title(
            f"{obj} · OUTPUT BIAS ({scope_tag}) {vlabel}\nσ={sigma_mm:g}mm, τ={tau_sec:g}s [{vmin:.1f}, {vmax:.1f}]",
            fontsize=12.5, fontweight="bold", pad=8
        )
        p = save_fig(
            fig, out_sub, f"bias_{scope_tag}_view_{idx:02d}", captions,
            f"Figure ({obj}, Output log_gaze_bias {scope_tag}, {vlabel}): Output rollout with dwell bias across all 16 directions."
        )
        saved.append(p)
    return saved

def render_instruction_prompt(axtxt, title_size: float = 13.5, body_size: float = 11.5, meta_size: float = 10.5) -> None:
    axtxt.axis("off")
    axtxt.set_xlim(0, 1)
    axtxt.set_ylim(0, 1)
    body = "\n".join(textwrap.wrap(INSTR_JA, 28))
    axtxt.text(0.02, 0.99, "Instruction Text (frozen prompt)", fontsize=title_size,
               fontweight="bold", va="top", color="#111827", fontfamily=JA_FONT, transform=axtxt.transAxes)
    axtxt.text(0.02, 0.88, body, fontsize=body_size, va="top", linespacing=1.45,
               color="#1f2937", fontfamily=JA_FONT, transform=axtxt.transAxes,
               bbox=dict(fc="#fffbeb", ec=AMBER, lw=1.4, pad=8, boxstyle="round,pad=0.35"))
    axtxt.text(0.02, 0.12, f"frozen Qwen2.5-1.5B · <= {MAX_GEN_TOKENS} tok · <= {MAX_CHARS} ch\n"
                           "emission: rising edge p>thr @30 Hz",
               fontsize=meta_size, va="top", fontfamily=JA_FONT, transform=axtxt.transAxes, color="#4b5563")


def _compute_bounds(mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
                    surf: np.ndarray, pred: np.ndarray, gt: np.ndarray, head: np.ndarray) -> np.ndarray:
    mverts = mesh_data[0]
    parts = [surf[::4]]
    if len(mverts):
        parts.append(mverts[::4])
    if len(pred):
        parts.append(pred)
    if len(gt):
        parts.append(gt)
    if len(head):
        parts.append(head[::3])
    return np.vstack(parts)


def render_utterances(axtxt, pay: Dict[str, Any], title_size: float = 13.5, body_size: float = 11.5) -> None:
    texts = pay["text_head"]["generated_texts_with_ts"]
    axtxt.axis("off")
    axtxt.set_xlim(0, 1)
    axtxt.set_ylim(0, 1)
    axtxt.text(0.02, 0.99, f"Emitted Utterances ({len(texts)} kept)", fontsize=title_size,
               fontweight="bold", va="top", color="#111827", fontfamily=JA_FONT, transform=axtxt.transAxes)
    lines = [f"{float(t.get('timestamp_sec', 0.0)):5.1f}s p={float(t.get('onset_prob', 0.0)):.2f} {t.get('text', '')}"
             for t in texts[:6]] or ["（無発話）"]
    axtxt.text(0.02, 0.88, "\n".join(lines), fontsize=body_size, va="top", linespacing=1.50,
               fontfamily=JA_FONT, color="#111827", transform=axtxt.transAxes,
               bbox=dict(fc="#f0fdf4", ec=JADE, lw=1.4, pad=8, boxstyle="round,pad=0.35"))


def _series(pay: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    steps = pay.get("steps") or []
    hz = float(pay.get("target_hz", 30.0))
    tt = np.array([s.get("t_offset_sec", i / hz) for i, s in enumerate(steps)])
    err = np.array([s.get("step_err_mm", 0.0) for s in steps])
    miss = np.array([s.get("miss", 0.0) for s in steps])
    onset = np.array([s.get("pred_onset_prob", 0.0) for s in steps])
    fix = np.array([s.get("pred_fix_prob", 0.0) for s in steps])
    return tt, err, miss, onset, fix


def render_err_plot(ax, pay: Dict[str, Any], title_size: float = 13.5, label_size: float = 12.0) -> None:
    tt, err, _, _, _ = _series(pay)
    if len(tt) == 0:
        ax.axis("off")
        return
    ax.plot(tt, err, c="#2563eb", lw=2.0)
    ax.set_title("3D Gaze Error (mm)", fontsize=title_size, pad=8)
    ax.set_xlabel("t (s)", fontsize=label_size, labelpad=6)


def render_miss_plot(ax, pay: Dict[str, Any], title_size: float = 13.5, label_size: float = 12.0, leg_size: float = 10.5) -> None:
    tt, _, miss, _, fix = _series(pay)
    if len(tt) == 0:
        ax.axis("off")
        return
    ax.plot(tt, miss, c="#e11d48", lw=2.0, label="miss")
    ax.plot(tt, fix, c="#16a34a", lw=1.8, alpha=0.85, label="fix")
    ax.axhline(0.25, ls=":", c="#374151", lw=1.2)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Raycast Miss & Fixation Prob", fontsize=title_size, pad=8)
    ax.set_xlabel("t (s)", fontsize=label_size, labelpad=6)
    ax.legend(fontsize=leg_size, frameon=False, loc="upper right")


def render_onset_plot(ax, pay: Dict[str, Any], title_size: float = 13.5, label_size: float = 12.0) -> None:
    tt, _, _, onset, _ = _series(pay)
    if len(tt) == 0:
        ax.axis("off")
        return
    ax.plot(tt, onset, c=VIOLET, lw=2.0)
    ax.axhline(0.50, ls="--", c=AMBER, lw=1.3)
    for t in pay["text_head"]["generated_texts_with_ts"]:
        ax.axvline(t["timestamp_sec"], c=JADE, lw=1.6, alpha=0.85)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Onset Probability & Emissions", fontsize=title_size, pad=8)
    ax.set_xlabel("t (s)", fontsize=label_size, labelpad=6)


def _kabsch_align(src: np.ndarray, dst: np.ndarray, allow_scale: bool = True) -> Tuple[np.ndarray, float, np.ndarray]:
    """Find R, s, t such that s * (src @ R.T) + t ~= dst, where src and dst have shape [N, 3]."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    s_c = src - src_mean
    d_c = dst - dst_mean

    cov = (s_c.T @ d_c) / max(len(src), 1)
    U, S, Vt = np.linalg.svd(cov)
    det_sign = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    D = np.diag([1.0, 1.0, det_sign])
    R = (Vt.T @ D @ U.T).astype(np.float32)  # src @ R.T rotates src into dst frame

    if allow_scale:
        src_var = float(np.sum(s_c ** 2))
        scale = float(np.sum(S * np.diag(D))) / max(src_var, 1e-8)
        if not (0.05 <= scale <= 20.0):
            scale = 1.0
    else:
        scale = 1.0

    t = (dst_mean - scale * (src_mean @ R.T)).astype(np.float32)
    return R, scale, t


def _align_mesh_to_surface(verts: np.ndarray, surf_pts: np.ndarray) -> np.ndarray:
    """Align mesh vertices onto object_surface_mm via multi-start + trimmed ICP."""
    if len(verts) == 0 or len(surf_pts) == 0:
        return verts

    v_sub = verts[:: max(1, len(verts) // 1500)].astype(np.float32)
    s_sub = surf_pts[:: max(1, len(surf_pts) // 2500)].astype(np.float32)

    # Candidate initial rotations: identity + 90-deg axis flips/swaps (handles glTF Y-up vs Z-up / mirrored axes)
    rot_candidates: List[np.ndarray] = [np.eye(3, dtype=np.float32)]
    axes = [
        np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32),  # Y-up -> Z-up
        np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32),
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32),  # 180° around X
        np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32), # 180° around Y
        np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float32), # 180° around Z
    ]
    for A in axes:
        rot_candidates.append(A)
        rot_candidates.append(A.T)

    # Also include PCA sign flips
    def _pca_basis(pts: np.ndarray) -> np.ndarray:
        c = pts - pts.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        return vt  # rows are principal axes

    vb = _pca_basis(v_sub)
    sb = _pca_basis(s_sub)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                S_diag = np.diag([sx, sy, sz]).astype(np.float32)
                R_pca = (S_diag @ vb).T @ sb
                if np.linalg.det(R_pca) > 0:
                    rot_candidates.append(R_pca.astype(np.float32))

    # Build simple nearest-neighbor lookup using chunked distances (no scipy required)
    def _nn_dists(q: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dists_list = []
        idx_list = []
        chunk = 256
        for i in range(0, len(q), chunk):
            qc = q[i : i + chunk]
            # [qc, ref] squared distance
            diff = qc[:, None, :] - ref[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            nn_i = np.argmin(d2, axis=1)
            nn_d = np.sqrt(np.maximum(d2[np.arange(len(qc)), nn_i], 0.0))
            dists_list.append(nn_d)
            idx_list.append(nn_i)
        return np.concatenate(dists_list), np.concatenate(idx_list)

    s_span = max(float(np.linalg.norm(s_sub.max(0) - s_sub.min(0))), 1e-3)
    v_span = max(float(np.linalg.norm(v_sub.max(0) - v_sub.min(0))), 1e-6)
    init_scale = s_span / v_span if (s_span / v_span > 20.0 or s_span / v_span < 0.05) else 1.0

    s_center = s_sub.mean(axis=0)
    v_center = v_sub.mean(axis=0)

    best_score = float("inf")
    best_xform = (np.eye(3, dtype=np.float32), 1.0, np.zeros(3, dtype=np.float32))

    for R0 in rot_candidates:
        cur = (v_sub - v_center) * init_scale @ R0.T + s_center
        for _ in range(4):
            dists, nn_idx = _nn_dists(cur, s_sub)
            keep = dists <= np.percentile(dists, 80.0)
            if np.sum(keep) < 20:
                keep = np.ones_like(dists, dtype=bool)
            R_step, sc_step, t_step = _kabsch_align(cur[keep], s_sub[nn_idx[keep]], allow_scale=True)
            cur = sc_step * (cur @ R_step.T) + t_step

        dists_final, _ = _nn_dists(cur, s_sub)
        score = float(np.mean(np.sort(dists_final)[: max(1, int(0.8 * len(dists_final)))]))
        if score < best_score:
            best_score = score
            # Compose total transform from original verts:
            # p -> ((p - v_center) * init_scale @ R0.T + s_center) * sc_step @ R_step.T + t_step
            R_tot = (R_step @ R0).astype(np.float32)
            sc_tot = float(init_scale * sc_step)
            t_tot = (sc_step * (s_center @ R_step.T) - sc_tot * (v_center @ R_tot.T) + t_step).astype(np.float32)
            best_xform = (R_tot, sc_tot, t_tot)

    R_best, sc_best, t_best = best_xform
    return (sc_best * (verts @ R_best.T) + t_best).astype(np.float32)

def _compute_output_gaze_heatmap(
    pts: np.ndarray,
    pred_pos: np.ndarray,
    pred_fix_prob: Optional[np.ndarray] = None,
    sigma_mm: float = 8.0,
    log_scale: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute surface heatmap intensity from predicted rollout trajectory pred_pos_mm."""
    pts_arr = np.asarray(pts, dtype=np.float32)
    if len(pts_arr) == 0:
        return np.zeros((0,), dtype=np.float32)

    pred_arr = np.asarray(pred_pos, dtype=np.float32)
    if pred_arr.ndim != 2 or len(pred_arr) == 0:
        out = np.zeros((len(pts_arr),), dtype=np.float32)
        return np.log(out + eps) if log_scale else out

    if pred_fix_prob is not None and len(pred_fix_prob) == len(pred_arr):
        weights = np.clip(np.asarray(pred_fix_prob, dtype=np.float32), 0.0, 1.0)
        if float(weights.sum()) <= 1e-6:
            weights = np.ones((len(pred_arr),), dtype=np.float32)
    else:
        weights = np.ones((len(pred_arr),), dtype=np.float32)

    # Subsample long rollouts if needed so distance matrix stays fast and memory-safe
    if len(pred_arr) > 450:
        idx = np.linspace(0, len(pred_arr) - 1, 450, dtype=int)
        pred_arr = pred_arr[idx]
        weights = weights[idx]

    diff2 = np.sum((pts_arr[:, None, :] - pred_arr[None, :, :]) ** 2, axis=-1)
    kern = np.exp(-diff2 / max(2.0 * (sigma_mm ** 2), 1e-8))
    heat = kern @ weights

    if log_scale:
        return np.log(np.maximum(heat + eps, eps)).astype(np.float32)
    return heat.astype(np.float32)

def _draw_heatmap_only_geometry(
    ax3d,
    verts: np.ndarray,
    faces: np.ndarray,
    pts: np.ndarray,
    heat_vals: np.ndarray,
    vmin: float,
    vmax: float,
    mode: str = "points",
    cmap: str = "hot",
    alpha: float = 0.92,
    max_tris: int = 6000,
) -> None:
    """Draw ONLY the point cloud or mesh painted with heat_vals — no lines, rays, or markers."""
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    cm = plt.get_cmap(cmap)

    if mode == "mesh" and verts.ndim == 2 and len(verts) > 0 and faces.ndim == 2 and len(faces) > 0:
        valid = (faces >= 0).all(axis=1) & (faces.max(axis=1) < len(verts))
        faces = faces[valid]
        if len(faces) > max_tris:
            step = max(1, len(faces) // max_tris)
            faces = faces[::step]
        tris = verts[faces]

        # Interpolate/map per-vertex heat onto triangle faces
        if len(pts) == len(verts) and len(heat_vals) == len(verts):
            f_heat = heat_vals[faces].mean(axis=1)
        elif len(pts) > 0 and len(heat_vals) > 0:
            centroids = tris.mean(axis=1)
            q_sub = pts[:: max(1, len(pts) // 2048)]
            h_sub = heat_vals[:: max(1, len(pts) // 2048)]
            diff2 = np.sum((centroids[:, None, :] - q_sub[None, :, :]) ** 2, axis=-1)
            nn = np.argmin(diff2, axis=1)
            f_heat = h_sub[nn]
        else:
            f_heat = np.full((len(tris),), vmin, dtype=np.float32)

        base = cm(norm(f_heat))[:, :3].astype(np.float32)
        fcolors = _compute_shaded_face_colors(tris, base, alpha=alpha)
        poly = Poly3DCollection(
            tris,
            facecolors=fcolors,
            edgecolors="none",
            linewidths=0.0,
            shade=False,
        )
        ax3d.add_collection3d(poly)
        return

    if len(pts) > 0:
        ax3d.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            s=10.0, c=heat_vals, cmap=cmap, norm=norm,
            alpha=alpha, depthshade=False, edgecolors="none"
        )


def render_output_heatmap_4views(
    ax_placeholder,
    pay: Dict[str, Any],
    mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    subgrid_spec: Any,
    mode: str = "points",
    sigma_mm: float = 8.0,
    wspace: float = 0.04,
    hspace: float = 0.24,
    header_y_pad: float = 0.025,
    header_size: float = 14.0,
    view_title_size: float = 12.5,
    cbar_label_size: float = 10.0,
) -> None:
    """Render 4-view (Front/Back/Top/Side) heatmap on point cloud or mesh only."""
    r3 = pay["replay_3d"]
    ctx = np.asarray(r3.get("ctx_pos_mm") or [], np.float32)
    pred = np.asarray(r3.get("pred_pos_mm") or [], np.float32)
    steps = pay.get("steps") or []
    fix_prob = np.array([s.get("pred_fix_prob", 1.0) for s in steps], dtype=np.float32) if steps else None

    verts, faces, vcols, surf = get_aligned_pair(pay, mesh_data)
    global_cloud, fov_pts = _extract_foveated_cloud(surf, ctx, radius_mm=60.0, max_fov_pts=512)
    combined = [p for p in (global_cloud, fov_pts) if len(p) > 0]
    pts = np.unique(np.vstack(combined), axis=0) if combined else surf

    heat = _compute_output_gaze_heatmap(pts, pred, pred_fix_prob=fix_prob, sigma_mm=sigma_mm, log_scale=True)
    vmin = float(np.min(heat)) if len(heat) else math.log(1e-6)
    vmax = float(np.max(heat)) if len(heat) else 0.0
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 1.0

    bound_pts = verts if (mode == "mesh" and len(verts) > 0) else pts

    fig = ax_placeholder.get_figure()
    pos = subgrid_spec.get_position(fig)
    ax_placeholder.remove()
    sub_gs = subgrid_spec.subgridspec(2, 2, wspace=wspace, hspace=hspace)

    for idx, (vname, elev, azim) in enumerate(MULTI_VIEWS):
        vax = fig.add_subplot(sub_gs[idx // 2, idx % 2], projection="3d")
        _draw_heatmap_only_geometry(
            vax, verts, faces, pts, heat, vmin=vmin, vmax=vmax,
            mode=mode, cmap="hot", alpha=0.92, max_tris=6000
        )
        clean3d(vax, bound_pts, elev=elev, azim=azim, margin=0.02)
        vax.set_title(vname, fontsize=view_title_size, fontweight="bold", pad=4)

    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=plt.get_cmap("hot"))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.axes, shrink=0.62, pad=0.02)
    cbar.set_label("log output heat", fontsize=cbar_label_size)
    cbar.ax.tick_params(labelsize=cbar_label_size - 1.0)

    fig.text(
        pos.x0 + pos.width / 2.0, pos.y1 + header_y_pad,
        f"OUTPUT HEATMAP ({mode} only, σ={sigma_mm:g}mm) · [{vmin:.1f}, {vmax:.1f}]",
        ha="center", va="bottom", fontsize=header_size, fontweight="bold", color="#111827", fontfamily=JA_FONT
    )


def render_output_heatmap_16(
    obj_dir: Path,
    obj: str,
    pay: Dict[str, Any],
    mesh_data: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    captions: Dict[str, str],
    mode: str = "points",
    sigma_mm: float = 8.0,
) -> List[Path]:
    """Render 16-direction output heatmap on point cloud or mesh only into <obj_dir>/views_16."""
    r3 = pay["replay_3d"]
    ctx = np.asarray(r3.get("ctx_pos_mm") or [], np.float32)
    pred = np.asarray(r3.get("pred_pos_mm") or [], np.float32)
    steps = pay.get("steps") or []
    fix_prob = np.array([s.get("pred_fix_prob", 1.0) for s in steps], dtype=np.float32) if steps else None

    verts, faces, vcols, surf = get_aligned_pair(pay, mesh_data)
    global_cloud, fov_pts = _extract_foveated_cloud(surf, ctx, radius_mm=60.0, max_fov_pts=512)
    combined = [p for p in (global_cloud, fov_pts) if len(p) > 0]
    pts = np.unique(np.vstack(combined), axis=0) if combined else surf

    heat = _compute_output_gaze_heatmap(pts, pred, pred_fix_prob=fix_prob, sigma_mm=sigma_mm, log_scale=True)
    vmin = float(np.min(heat)) if len(heat) else math.log(1e-6)
    vmax = float(np.max(heat)) if len(heat) else 0.0
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 1.0

    bound_pts = verts if (mode == "mesh" and len(verts) > 0) else pts
    out_sub = obj_dir / "views_16"
    out_sub.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=plt.get_cmap("hot"))
    sm.set_array([])

    for idx, (vlabel, elev, azim) in enumerate(VIEWS_16, start=1):
        fig = plt.figure(figsize=(8.6, 7.6))
        ax = fig.add_subplot(111, projection="3d")
        _draw_heatmap_only_geometry(
            ax, verts, faces, pts, heat, vmin=vmin, vmax=vmax,
            mode=mode, cmap="hot", alpha=0.92, max_tris=6000
        )
        clean3d(ax, bound_pts, elev=elev, azim=azim, margin=0.02)
        cbar = fig.colorbar(sm, ax=ax, shrink=0.72, pad=0.04)
        cbar.set_label("log output heat", fontsize=10.5)
        cbar.ax.tick_params(labelsize=9.5)
        ax.set_title(
            f"{obj} · OUTPUT HEATMAP ({mode}) {vlabel}\nσ={sigma_mm:g}mm [{vmin:.1f}, {vmax:.1f}]",
            fontsize=12.5, fontweight="bold", pad=8
        )
        p = save_fig(
            fig, out_sub, f"out_heatmap_{mode}_view_{idx:02d}", captions,
            f"Figure ({obj}, Output Heatmap {mode}, {vlabel}): Predicted gaze heat on {mode} only across all 16 directions."
        )
        saved.append(p)
    return saved

# ------------------------------------------------------- per-object assets
def build_object_assets(obj_dir: Path, pay: Dict[str, Any], bundle_dir: Path,
                        mesh_dir: Optional[Path], captions: Dict[str, str]) -> None:
    obj_dir.mkdir(parents=True, exist_ok=True)
    obj = pay["vessel_base_id"]
    m = pay.get("metrics") or {}
    r_sec = float(pay.get("rollout_sec", 0.0))
    n_utt = len((pay.get("text_head") or {}).get("generated_texts_with_ts") or [])
    fde = float(m.get("fde_0.50s_mm", 0.0))
    ade = float(m.get("ade_0.50s_mm", 0.0))
    miss = float(m.get("miss_rate", 0.0))

    mesh_data = load_artifact_mesh(pay, bundle_dir=bundle_dir, mesh_dir=mesh_dir)
    print(f"    [{obj}] loaded mesh verts={len(mesh_data[0])}, faces={len(mesh_data[1])}", flush=True)

    input_cloud_paths: Dict[str, Path] = {}
    output_4views_paths: Dict[str, Path] = {}

    # 1. Input Cloud (individual HD images for mesh & points)
    for mode in ("mesh", "points"):
        f = plt.figure(figsize=(8.5, 7.6))
        ax = f.add_subplot(111, projection="3d")
        render_input_cloud(ax, pay, mesh_data, mode=mode, title_size=13.5, leg_size=10.5)
        input_cloud_paths[mode] = save_fig(
            f, obj_dir, f"01_input_cloud_{mode}", captions,
            f"Figure ({obj}, Input {mode}): Foveated (<=60 mm) and sampled 3D artifact surface with context gaze and head path."
        )

    # 1b. Input Gaze log_gaze_bias plots (per input scope & 4 angles + grid)
    in_bias_paths: List[Path] = []
    in_bias_labels: List[str] = []
    for scope_key, scope_tag in (
        ("input_all", "Input Cloud+Fov"),
        ("foveated", "Input Foveated <=60mm"),
        ("cloud", "Input Sampled Cloud"),
    ):
        for vname, elev, azim in MULTI_VIEWS:
            f = plt.figure(figsize=(8.8, 7.6))
            ax = f.add_subplot(111, projection="3d")
            render_input_gaze_log_bias(
                ax, pay, mesh_data, scope=scope_key,
                sigma_mm=8.0, tau_sec=1.0, elev=elev, azim=azim,
                title_size=13.0, cbar_label_size=10.5, leg_size=9.2
            )
            stem = f"01b_input_gaze_bias_{scope_key}_{vname.lower()}"
            p = save_fig(
                f, obj_dir, stem, captions,
                f"Figure ({obj}, Input Gaze Bias {scope_tag}, {vname}): Input surface points colored by log_gaze_bias from context gaze (sigma=8 mm, tau=1.0 s)."
            )
            in_bias_paths.append(p)
            in_bias_labels.append(f"{scope_tag} · {vname}")

    make_object_grid(
        in_bias_paths,
        in_bias_labels,
        obj_dir / "grid_input_gaze_bias.png",
        cols=4, cw=980, ch=880, title=f"{obj} — Input Gaze log_gaze_bias (σ=8mm, τ=1.0s)"
    )

    # 2. Instruction Prompt
    f = plt.figure(figsize=(8.0, 7.2))
    ax = f.add_subplot(111)
    render_instruction_prompt(ax, title_size=14.0, body_size=12.0, meta_size=10.8)
    prompt_p = save_fig(f, obj_dir, "02_instruction_prompt", captions,
                        f"Figure ({obj}, Instruction Prompt): Frozen Japanese museum visitor prompt and decoding constraints.")

    # 3. 4-View Output (individual HD images for mesh & points)
    for mode in ("mesh", "points"):
        f = plt.figure(figsize=(11.0, 10.2))
        gs = f.add_gridspec(1, 1, left=0.04, right=0.96, top=0.89, bottom=0.06)
        ax_p = f.add_subplot(gs[0, 0], projection="3d")
        render_output_4views(ax_p, pay, mesh_data, gs[0, 0], mode=mode, wspace=0.04, hspace=0.22,
                             header_y_pad=0.025, header_size=14.5, view_title_size=13.5, leg_size=10.2)
        output_4views_paths[mode] = save_fig(
            f, obj_dir, f"03_output_4views_{mode}", captions,
            f"Figure ({obj}, 4-View Output {mode}): Front, Back, Top, and Side views with gaze path, head movement, and sightlines (FDE@0.5s={fde:.1f} mm, miss={miss:.2f})."
        )

    # 3b. Output gaze heatmap (4-view + all 16 directions in views_16 + grid)
    f = plt.figure(figsize=(11.0, 10.2))
    gs = f.add_gridspec(1, 1, left=0.04, right=0.94, top=0.89, bottom=0.06)
    ax_p = f.add_subplot(gs[0, 0], projection="3d")
    render_output_heatmap_4views(ax_p, pay, mesh_data, gs[0, 0], sigma_mm=8.0)
    save_fig(
        f, obj_dir, "03b_output_heatmap_4views", captions,
        f"Figure ({obj}, Output Heatmap 4-View): Predicted 30 Hz gaze dwell heatmap across Front, Back, Top, and Side views."
    )

    out_heat_16 = render_output_heatmap_16(obj_dir, obj, pay, mesh_data, captions, sigma_mm=8.0)
    make_object_grid(
        out_heat_16,
        [v[0] for v in VIEWS_16],
        obj_dir / "grid_output_heatmap_16.png",
        cols=4, cw=960, ch=880, title=f"{obj} — 16 Output Gaze Heatmap Views (σ=8mm)"
    )

    # 4. Emitted Utterances
    f = plt.figure(figsize=(8.8, 6.4))
    ax = f.add_subplot(111)
    render_utterances(ax, pay, title_size=14.0, body_size=12.0)
    utt_p = save_fig(f, obj_dir, "04_emitted_utterances", captions,
                     f"Figure ({obj}, Emitted Utterances): Onset-triggered Japanese utterances ({n_utt} kept).")

    # 5. 3D Gaze Error
    f = plt.figure(figsize=(8.5, 5.0))
    ax = f.add_subplot(111)
    render_err_plot(ax, pay, title_size=13.5, label_size=12.0)
    save_fig(f, obj_dir, "05_gaze_error_3d", captions,
             f"Figure ({obj}, 3D Gaze Error): Per-step 3D gaze position error over {r_sec:.0f} s rollout (ADE@0.5s={ade:.1f} mm).")

    # 6. Raycast Miss & Fixation Prob
    f = plt.figure(figsize=(8.5, 5.0))
    ax = f.add_subplot(111)
    render_miss_plot(ax, pay, title_size=13.5, label_size=12.0, leg_size=10.5)
    save_fig(f, obj_dir, "06_raycast_miss_fix", captions,
             f"Figure ({obj}, Miss & Fixation): Predicted raycast miss and fixation probabilities over time.")

    # 7. Onset Probability & Emissions
    f = plt.figure(figsize=(8.5, 5.0))
    ax = f.add_subplot(111)
    render_onset_plot(ax, pay, title_size=13.5, label_size=12.0)
    save_fig(f, obj_dir, "07_onset_emissions", captions,
             f"Figure ({obj}, Onset & Emissions): 30 Hz onset probability, threshold (0.50), and utterance timestamps.")

    # 8. Curriculum Stages
    f = plt.figure(figsize=(16.0, 4.5))
    ax = f.add_subplot(111)
    draw_stage_cards(ax)
    save_fig(f, obj_dir, "08_curriculum_stages", captions,
             f"Figure ({obj}, Curriculum): Multi-stage training schedule across Stage A, Stage B, and Stages C1–6.")

    # 8b. Selected points color-coded by fading log_gaze_bias
    bias_paths: List[Path] = []
    bias_labels: List[str] = []
    for sel_key, sel_tag in (("foveated", "Foveated <=60mm"), ("cloud", "Sampled Cloud"), ("both", "Cloud + Foveated")):
        for vname, elev, azim in MULTI_VIEWS:
            f = plt.figure(figsize=(8.6, 7.6))
            ax = f.add_subplot(111, projection="3d")
            render_selected_log_gaze_bias(
                ax, pay, mesh_data, selection=sel_key,
                sigma_mm=8.0, tau_sec=1.0, elev=elev, azim=azim,
                title_size=13.0, cbar_label_size=10.5, show_ctx=True
            )
            stem = f"09_log_gaze_bias_{sel_key}_{vname.lower()}"
            p = save_fig(
                f, obj_dir, stem, captions,
                f"Figure ({obj}, log_gaze_bias {sel_tag}, {vname}): Selected points color-coded by fading dwell bias (sigma=8 mm, tau=1.0 s)."
            )
            bias_paths.append(p)
            bias_labels.append(f"{sel_tag} · {vname}")

    make_object_grid(
        bias_paths,
        bias_labels,
        obj_dir / "grid_log_gaze_bias.png",
        cols=4, cw=960, ch=880, title=f"{obj} — Selected Points log_gaze_bias (σ=8mm, τ=1.0s)"
    )

    # 9. Individual 16 HD Viewpoints for INPUT and OUTPUT + per-object grids per type
    in_16 = render_input_16_views_individual(obj_dir, obj, pay, mesh_data, captions)
    out_16 = render_16_views_individual(obj_dir, obj, pay, mesh_data, captions)

    for mode in ("mesh", "points"):
        make_object_grid(
            in_16[mode],
            [v[0] for v in VIEWS_16],
            obj_dir / f"grid_input_views_16_{mode}.png",
            cols=4, cw=900, ch=860, title=f"{obj} — 16 Input Views ({mode})"
        )
        make_object_grid(
            out_16[mode],
            [v[0] for v in VIEWS_16],
            obj_dir / f"grid_output_views_16_{mode}.png",
            cols=4, cw=900, ch=860, title=f"{obj} — 16 Output Views ({mode})"
        )
        make_object_grid(
            [input_cloud_paths[mode], output_4views_paths[mode], utt_p, prompt_p],
            ["Input", "Output (4-View)", "Utterances", "Prompt"],
            obj_dir / f"grid_overview_{mode}.png",
            cols=2, cw=1150, ch=1050, title=f"{obj} — Overview Grid ({mode})"
        )

    for scope_key in ("all", "foveated", "cloud"):
        in_bias_16 = render_input_gaze_log_bias_16(
            obj_dir, obj, pay, mesh_data, captions,
            scope=scope_key, sigma_mm=8.0, tau_sec=1.0
        )
        out_bias_16 = render_output_gaze_log_bias_16(
            obj_dir, obj, pay, mesh_data, captions,
            scope=scope_key, sigma_mm=8.0, tau_sec=1.0
        )
        make_object_grid(
            in_bias_16,
            [v[0] for v in VIEWS_16],
            obj_dir / f"grid_input_bias_16_{scope_key}.png",
            cols=4, cw=960, ch=880, title=f"{obj} — 16 Input log_gaze_bias ({scope_key})"
        )
        make_object_grid(
            out_bias_16,
            [v[0] for v in VIEWS_16],
            obj_dir / f"grid_output_bias_16_{scope_key}.png",
            cols=4, cw=960, ch=880, title=f"{obj} — 16 Output log_gaze_bias ({scope_key})"
        )

    # 10. Standalone Simple & Full figures for this object
    cap_s = (
        f"Figure ({obj}, Simple Overview): Foveated/sampled 3D cloud and frozen prompt (left), v2.3 pipeline "
        f"(center), and 4-view mesh rollout with head path, sightlines, and Japanese utterances (right; "
        f"FDE@0.5s={fde:.1f} mm, miss={miss:.2f}, {n_utt} utts)."
    )
    fig_s = plt.figure(figsize=(19.0, 8.6))
    gs_s = fig_s.add_gridspec(
        2, 3, height_ratios=[1.35, 0.85], width_ratios=[1.00, 1.48, 1.28],
        left=0.02, right=0.98, top=0.83, bottom=0.13, hspace=0.30, wspace=0.14
    )
    render_input_cloud(fig_s.add_subplot(gs_s[0, 0], projection="3d"), pay, mesh_data, mode="mesh", title_size=12.5, leg_size=9.5)
    render_instruction_prompt(fig_s.add_subplot(gs_s[1, 0]), title_size=12.2, body_size=11.0, meta_size=10.0)
    draw_model_simple(fig_s.add_subplot(gs_s[:, 1]), show_title=True)
    render_output_4views(fig_s.add_subplot(gs_s[0, 2], projection="3d"), pay, mesh_data, gs_s[0, 2],
                         mode="mesh", wspace=0.03, hspace=0.22, header_y_pad=0.022, header_size=13.0, view_title_size=12.2, leg_size=9.0)
    render_utterances(fig_s.add_subplot(gs_s[1, 2]), pay, title_size=12.2, body_size=11.0)
    fig_s.suptitle(f"{obj} — Simple Pipeline Overview (v2.3)", fontsize=16.5, fontweight="bold", y=0.960)
    fig_s.text(0.5, 0.02, "\n".join(textwrap.wrap(cap_s, 135)), ha="center", va="bottom",
               fontsize=11.2, color="#1f2937", fontfamily=JA_FONT)
    save_fig(fig_s, obj_dir, f"paper_figure_{obj}_simple", captions, cap_s)

    cap_f = (
        f"Figure ({obj}, Full Pipeline): Unconditioned {r_sec:.0f} s @ 30 Hz rollout with input cloud & prompt (top-left), "
        f"full module/loss map (top-center), 4-view Front/Back/Top/Side mesh rollout with head & sightlines (right), "
        f"utterances & error/miss traces (lower rows), and A/B/C1–6 curriculum (bottom; FDE@0.5s={fde:.1f} mm, "
        f"ADE@0.5s={ade:.1f} mm, miss={miss:.2f})."
    )
    fig_f = plt.figure(figsize=(20.5, 15.5))
    gs_f = fig_f.add_gridspec(
        4, 3, height_ratios=[1.15, 0.82, 0.72, 0.65], width_ratios=[0.98, 1.54, 1.35],
        left=0.025, right=0.975, top=0.905, bottom=0.085, hspace=0.38, wspace=0.16
    )
    render_input_cloud(fig_f.add_subplot(gs_f[0, 0], projection="3d"), pay, mesh_data, mode="mesh", title_size=12.5, leg_size=9.5)
    render_instruction_prompt(fig_f.add_subplot(gs_f[1, 0]), title_size=12.2, body_size=11.0, meta_size=10.0)
    draw_model_full(fig_f.add_subplot(gs_f[0:2, 1]), show_title=True)
    render_output_4views(fig_f.add_subplot(gs_f[0:2, 2], projection="3d"), pay, mesh_data, gs_f[0:2, 2],
                         mode="mesh", wspace=0.03, hspace=0.22, header_y_pad=0.025, header_size=13.2, view_title_size=12.5, leg_size=9.2)
    render_err_plot(fig_f.add_subplot(gs_f[2, 0]), pay, title_size=12.5, label_size=11.2)
    render_miss_plot(fig_f.add_subplot(gs_f[2, 1]), pay, title_size=12.5, label_size=11.2, leg_size=10.2)
    render_utterances(fig_f.add_subplot(gs_f[2, 2]), pay, title_size=12.2, body_size=10.8)
    draw_stage_cards(fig_f.add_subplot(gs_f[3, :]))
    fig_f.suptitle(f"{obj} — Complete Input → Model → Output & Curriculum (v2.3, unconditioned rollout)",
                   fontsize=17.0, fontweight="bold", y=0.968)
    fig_f.text(0.5, 0.015, "\n".join(textwrap.wrap(cap_f, 145)), ha="center", va="bottom",
               fontsize=11.5, color="#1f2937", fontfamily=JA_FONT)
    save_fig(fig_f, obj_dir, f"paper_figure_{obj}_full", captions, cap_f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render standalone HD images per sub-plot, 16 views, and per-object grids.")
    ap.add_argument("--bundle", type=Path, required=True,
                    help="generate_and_verify bundle (items/<obj>/replay.json)")
    ap.add_argument("--mesh_dir", type=Path, default=Path("/mnt/d/storage/jomon_kaen/d3dj/models"),
                    help="Directory containing 3D mesh files (<obj>.ply/.obj/.glb/.stl)")
    ap.add_argument("--out_dir", type=Path, default=REPO / "diagram_assets")
    ap.add_argument("--num_objects", type=int, default=0, help="0 = all in bundle")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items_dir = args.bundle / "items"
    pays: List[Dict[str, Any]] = []
    for rp in sorted(items_dir.glob("*/replay.json")):
        pays.append(json.loads(rp.read_text(encoding="utf-8")))
    if args.num_objects > 0:
        pays = pays[: args.num_objects]
    if not pays:
        raise RuntimeError(f"No items/*/replay.json under {args.bundle}")

    captions_out: Dict[str, str] = {}

    fig = plt.figure(figsize=(17.0, 6.8))
    ax = fig.add_axes([0.01, 0.14, 0.98, 0.83])
    draw_model_simple(ax, show_title=True)
    cap_s = (
        "Figure (Simple Architecture): Surface-Grounded Trajectory-JEPA v2.3 encodes foveated/global "
        "3D surface clouds and context gaze into latent states, predicts multi-horizon 30 Hz trajectories via "
        "conditional rectified flow and incidence-gated surface raycasting, and triggers frozen Qwen2.5-1.5B "
        "Japanese commentary on rising onset probabilities."
    )
    fig.text(0.5, 0.02, "\n".join(textwrap.wrap(cap_s, 125)),
             ha="center", va="bottom", fontsize=11.0, color="#1f2937", fontfamily=JA_FONT)
    save_fig(fig, args.out_dir, "model_diagram_simple", captions_out, cap_s)

    fig = plt.figure(figsize=(19.5, 13.8))
    ax = fig.add_axes([0.01, 0.07, 0.98, 0.91])
    draw_model_full(ax, show_title=True)
    cap_f = (
        "Figure (Complete Module & Loss Map): End-to-end v2.3 data ingestion (90→30 Hz filtering, foveated "
        "surface cloud, context tensor, and Japanese prompt), encoders/flow-JEPA/auxiliary heads, surface grounding "
        "and onset-gated Qwen2.5-1.5B decoding, closed-loop feedback, and composite training objective."
    )
    fig.text(0.5, 0.015, "\n".join(textwrap.wrap(cap_f, 140)),
             ha="center", va="bottom", fontsize=11.2, color="#1f2937", fontfamily=JA_FONT)
    save_fig(fig, args.out_dir, "model_diagram_full", captions_out, cap_f)

    index: List[Dict[str, Any]] = []
    for pay in pays:
        obj = pay["vessel_base_id"]
        obj_dir = args.out_dir / obj
        build_object_assets(obj_dir, pay, bundle_dir=args.bundle, mesh_dir=args.mesh_dir, captions=captions_out)
        index.append({
            "vessel_base_id": obj,
            "folder": obj,
            "input_views_16_dir": f"{obj}/input_views_16",
            "views_16_dir": f"{obj}/views_16",
            "session_key": pay.get("session_key", ""),
            "metrics": {
                k: pay["metrics"][k] for k in
                ("fde_0.50s_mm", "miss_rate", "head_travel_ratio",
                 "gaze_ray_cos_mean", "text_count")
                if k in pay["metrics"]
            },
        })

    (args.out_dir / "captions.json").write_text(json.dumps(captions_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "index.json").write_text(json.dumps({
        "bundle": str(args.bundle),
        "mesh_dir": str(args.mesh_dir) if args.mesh_dir else "",
        "model_api": "jepa_v2.3",
        "ja_font": JA_FONT,
        "constants": {
            "R_HIT": R_HIT,
            "MIN_COS_INC": MIN_COS_INC,
            "DIR_NOISE_SCALE": DIR_NOISE_SCALE,
            "K_TRAIN": K_SAMPLE_TRAIN,
            "K_EVAL": K_SAMPLE_EVAL,
            "HEAD_V_MAX": HEAD_V_MAX_MM_S,
            "HEAD_DRAG": HEAD_DRAG,
            "HEAD_ENVELOPE": HEAD_ENVELOPE_CANON,
            "FOVEA_SIGMA": [FOVEA_SIGMA_MIN, FOVEA_SIGMA_MAX],
            "cloud": [GLOBAL_PTS, FOVEAL_PTS],
            "tokens": [GLOBAL_TOKENS, FOVEAL_TOKENS],
        },
        "captions": captions_out,
        "objects": index,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {len(pays)} object folders with individual HD images & per-object grids -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()