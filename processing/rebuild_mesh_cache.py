"""Rebuild data/processed/<version>/mesh_features/<base>.npz with the v2 keys.
Emits exactly REQUIRED_MESH_KEYS from models/sequence_dataset.py:
  points_mm, points_norm, normals, colors, bbox_center, vessel_radius_mm,
  fps_idx_12288 (global FPS, local idx), pool_anchor_idx_384 (local stride),
  ray_idx_16384 (local stride into the dense cloud).
Raw mesh frame (NOT upright) — the viewer applies upright separately.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import KinematicsConfig
from processing.metadata import normalize_vessel_id

NUM_POINTS = 262_144
GLOBAL_PTS, GLOBAL_TOK = 12_288, 384
RAY_PTS = 16_384


def fps_torch(pts: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(pts)).to(dev).float()
    n = x.size(0)
    g = torch.Generator(device=dev).manual_seed(seed)
    first = int(torch.randint(0, n, (1,), generator=g, device=dev))
    idx = torch.empty(k, dtype=torch.long, device=dev)
    idx[0] = first
    md = ((x - x[first]) ** 2).sum(-1)
    for i in range(1, k):
        j = int(md.argmax())
        idx[i] = j
        md = torch.minimum(md, ((x - x[j]) ** 2).sum(-1))
        if i % 2048 == 0:
            print(f"    fps {i}/{k}", flush=True)
    return idx.cpu().numpy()


def build_one(src: Path, dst: Path, num_points: int) -> None:
    import trimesh
    from scipy.spatial import cKDTree
    m = trimesh.load(str(src), force="mesh", process=False)
    if isinstance(m, trimesh.Scene):
        parts = [g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices)]
        m = trimesh.util.concatenate(parts) if parts else trimesh.Trimesh()
    pts, face_idx = trimesh.sample.sample_surface(m, num_points)
    pts = pts.astype(np.float32)
    nrm = m.face_normals[face_idx].astype(np.float32)
    # colour from nearest source vertex
    try:
        vc = np.asarray(m.visual.to_color().vertex_colors, np.uint8)[:, :3]
    except Exception:
        vc = np.tile(np.array([168, 149, 126], np.uint8), (len(m.vertices), 1))
    tree = cKDTree(np.asarray(m.vertices, np.float32))
    _, vi = tree.query(pts)
    col = (vc[vi].astype(np.float32) / 255.0)

    center = 0.5 * (pts.min(0) + pts.max(0))
    radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
    pnorm = (pts - center) / radius

    fps = fps_torch(pnorm, GLOBAL_PTS, seed=0)
    pool = (np.arange(GLOBAL_TOK) * GLOBAL_PTS // GLOBAL_TOK).astype(np.int64)
    ray = (np.arange(RAY_PTS) * num_points // RAY_PTS).astype(np.int64)

    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst,
        points_mm=pts, points_norm=pnorm.astype(np.float32), normals=nrm,
        colors=col.astype(np.float32),
        bbox_center=center.astype(np.float32),
        vessel_radius_mm=np.float32(max(radius, 1e-3)),
        fps_idx_12288=fps, pool_anchor_idx_384=pool, ray_idx_16384=ray,
    )
    print(f"[cache] {dst.name}: {num_points:,} pts, R={radius:.1f} mm", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--mesh-dir", type=Path, default=None,
                    help="where the .npz caches live (default cfg.mesh_feature_dir)")
    ap.add_argument("--source-dir", type=Path, default=None,
                    help="raw mesh search root (default cfg.raw_mesh_dir)")
    ap.add_argument("--num-points", type=int, default=NUM_POINTS)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    cfg = KinematicsConfig(dataset_version=args.version)
    out_dir = Path(args.mesh_dir) if args.mesh_dir else cfg.mesh_feature_dir
    src_root = Path(args.source_dir) if args.source_dir else cfg.raw_mesh_dir
    mdf = pd.read_parquet(cfg.manifest_path)
    seen = set()
    for _, row in mdf.iterrows():
        base = normalize_vessel_id(str(row.get("vessel_base_id", row.get("vessel_id", ""))))
        if not base or base in seen:
            continue
        seen.add(base)
        if args.only and base not in args.only:
            continue
        rec = str(row.get("mesh_path", "")).strip()
        src = Path(rec) if rec and Path(rec).is_file() else None
        if src is None:
            for pat in ("*.obj", "*.ply", "*.stl", "*.glb"):
                hits = [p for p in src_root.rglob(pat) if base.lower() in p.stem.lower()]
                if hits:
                    src = hits[0]
                    break
        if src is None:
            raise FileNotFoundError(f"no source mesh for {base} under {src_root}")
        build_one(src, out_dir / f"{base}.npz", args.num_points)
    print(f"[done] {len(seen)} caches under {out_dir}", flush=True)


if __name__ == "__main__":
    main()