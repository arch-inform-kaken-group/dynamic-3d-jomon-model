import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import open3d as o3d
import pandas as pd
import trimesh
from tqdm import tqdm

from config import KinematicsConfig
from processing.metadata import format_vessel_id, normalize_vessel_id
from utils.crash_logger import setup_crash_logger


def load_triangle_mesh_o3d(mesh_path: Path) -> o3d.geometry.TriangleMesh:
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

    mesh_o3d = o3d.geometry.TriangleMesh()
    mesh_o3d.vertices = o3d.utility.Vector3dVector(np.asarray(mesh_tm.vertices, dtype=np.float64))
    mesh_o3d.triangles = o3d.utility.Vector3iVector(np.asarray(mesh_tm.faces, dtype=np.int32))
    if hasattr(mesh_tm.visual, "to_color"):
        v_colors = np.asarray(mesh_tm.visual.to_color().vertex_colors)[:, :3] / 255.0
        mesh_o3d.vertex_colors = o3d.utility.Vector3dVector(v_colors)
    mesh_o3d.compute_vertex_normals()
    return mesh_o3d


def resolve_mesh_path(
    mesh_dir: Path,
    vessel_id: str,
    vessel_base_id: str,
    raw_gaze_path: Optional[str] = None,
) -> Optional[Path]:
    # 1. Check sibling model file inside the artifact session folder first
    if raw_gaze_path:
        parent_dir = Path(raw_gaze_path).parent
        for cand_name in ("model.obj", "model.glb", "model.ply", "model.stl"):
            cand = parent_dir / cand_name
            if cand.exists():
                return cand

    if not mesh_dir.exists():
        return None

    exts = {".obj", ".glb", ".ply", ".stl"}
    formatted = format_vessel_id(vessel_id)
    raw_tokens = [t.lower() for t in (formatted, vessel_id, vessel_base_id) if t and t != "UNKNOWN"]
    norm_tokens = ["".join(ch for ch in t if ch.isalnum()).lower() for t in raw_tokens]

    all_meshes: list[Path] = []
    for root, _, files in os.walk(mesh_dir, followlinks=True):
        for fname in files:
            p = Path(root) / fname
            if p.suffix.lower() in exts:
                all_meshes.append(p)
    all_meshes.sort()

    for tok in raw_tokens:
        for p in all_meshes:
            if tok in p.name.lower():
                return p

    for ntok in norm_tokens:
        if not ntok:
            continue
        for p in all_meshes:
            stem_norm = "".join(ch for ch in p.stem if ch.isalnum()).lower()
            if ntok in stem_norm:
                return p

    return None


def build_and_save_mesh_cache(
    mesh: o3d.geometry.TriangleMesh,
    cache_path: Path,
    num_sample_points: int = 262144,
    source_mesh_path: Optional[str] = None,
) -> None:
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    bbox_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    vessel_radius_mm = float(np.linalg.norm(verts - bbox_center, axis=1).max())
    vessel_radius_mm = max(vessel_radius_mm, 1e-3)

    pcd = mesh.sample_points_uniformly(number_of_points=num_sample_points)
    pts_mm = np.asarray(pcd.points, dtype=np.float32)
    pts_norm = (pts_mm - bbox_center) / vessel_radius_mm
    normals = (np.asarray(pcd.normals, dtype=np.float32)
               if pcd.has_normals() else np.zeros_like(pts_norm))
    colors = (np.asarray(pcd.colors, dtype=np.float32)
              if pcd.has_colors() else np.full_like(pts_norm, 0.5))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "points_mm": pts_mm,
        "points_norm": pts_norm,
        "normals": normals,
        "colors": colors,
        "bbox_center": bbox_center.astype(np.float32),
        "vessel_radius_mm": np.float32(vessel_radius_mm),
        "mesh_cache_num_points": np.int64(num_sample_points),
        "cache_version": np.int32(2),
    }
    if source_mesh_path is not None:
        arrays["source_mesh_path"] = np.array(str(source_mesh_path))
    np.savez_compressed(cache_path, **arrays)


def project_trajectory_onto_mesh(
    df: pd.DataFrame,
    mesh: o3d.geometry.TriangleMesh,
    ray_miss_threshold_mm: float = 5.0,
) -> pd.DataFrame:
    mesh_verts = np.asarray(mesh.vertices, dtype=np.float64)
    mesh_min = mesh_verts.min(axis=0)
    mesh_max = mesh_verts.max(axis=0)
    mesh_center = 0.5 * (mesh_min + mesh_max)
    mesh_ext = np.maximum(mesh_max - mesh_min, 1e-6)

    raw_xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    eye_orig = df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float64)
    head_pos = df[["localHeadX", "localHeadY", "localHeadZ"]].to_numpy(dtype=np.float64)
    eye_dir = df[["localEyeDirX", "localEyeDirY", "localEyeDirZ"]].to_numpy(dtype=np.float64)
    eye_dir_norm = eye_dir / (np.linalg.norm(eye_dir, axis=1, keepdims=True) + 1e-8)

    # Detect frame shift from raw gaze hit points.
    valid_mask = np.isfinite(raw_xyz).all(axis=1)
    frame_shift = np.zeros(3, dtype=np.float64)
    if valid_mask.any():
        pad = 0.5 * mesh_ext
        outside_ratio = np.mean(
            np.all(
                (raw_xyz[valid_mask] < (mesh_min - pad)) |
                (raw_xyz[valid_mask] > (mesh_max + pad)),
                axis=1,
            )
        )
        if outside_ratio > 0.5:
            traj_center = 0.5 * (raw_xyz[valid_mask].min(axis=0) +
                                 raw_xyz[valid_mask].max(axis=0))
            frame_shift = mesh_center - traj_center

    # Idempotent re-run: localEyeOrigin/localHead may already contain a previous shift.
    prev_shift = np.zeros(3, dtype=np.float64)
    if {"frame_shift_x", "frame_shift_y", "frame_shift_z"}.issubset(df.columns):
        prev_shift = df[["frame_shift_x", "frame_shift_y", "frame_shift_z"]].iloc[0].to_numpy(dtype=np.float64)
    delta = frame_shift - prev_shift

    aligned_raw = raw_xyz + frame_shift          # raw x/y/z are never overwritten
    aligned_eye_orig = eye_orig + delta
    aligned_head_pos = head_pos + delta

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    rays = np.hstack([aligned_eye_orig, eye_dir_norm]).astype(np.float32)
    ray_ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
    t_hit = ray_ans["t_hit"].numpy()
    ray_tri_ids = ray_ans["primitive_ids"].numpy()
    valid_ray = (np.isfinite(t_hit) & (t_hit > 0.0) &
                 (ray_tri_ids != o3d.t.geometry.RaycastingScene.INVALID_ID))
    ray_hit_pts = aligned_eye_orig + np.where(valid_ray[:, None], t_hit[:, None], 0.0) * eye_dir_norm
    ray_residual = np.linalg.norm(ray_hit_pts - aligned_raw, axis=1)
    use_ray = valid_ray & (ray_residual <= ray_miss_threshold_mm)

    closest_ans = scene.compute_closest_points(
        o3d.core.Tensor(aligned_raw, dtype=o3d.core.Dtype.Float32))
    closest_pts = closest_ans["points"].numpy()
    closest_tri_ids = closest_ans["primitive_ids"].numpy()

    proj_xyz = np.where(use_ray[:, None], ray_hit_pts, closest_pts)
    tri_ids = np.where(use_ray, ray_tri_ids, closest_tri_ids)

    # On ray-miss fallback, make eye direction point at the closest surface point.
    fallback_dir = closest_pts - aligned_eye_orig
    fallback_dir /= (np.linalg.norm(fallback_dir, axis=1, keepdims=True) + 1e-8)
    eye_dir_used = np.where(use_ray[:, None], eye_dir_norm, fallback_dir)

    mesh_tris = np.asarray(mesh.triangles, dtype=np.int64)
    mesh_vnorms = np.asarray(mesh.vertex_normals, dtype=np.float64)
    hit_tri_verts = mesh_verts[mesh_tris[tri_ids]]
    a, b, c = hit_tri_verts[:, 0], hit_tri_verts[:, 1], hit_tri_verts[:, 2]
    v0, v1 = b - a, c - a
    v2 = proj_xyz.astype(np.float64) - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denom = d00 * d11 - d01 * d01
    denom[np.abs(denom) < 1e-9] = 1e-9
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    bary = np.vstack([u, v, w]).T
    tri_vnorms = mesh_vnorms[mesh_tris[tri_ids]]
    surf_normals = np.einsum("ij,ijk->ik", bary, tri_vnorms)
    surf_normals /= (np.linalg.norm(surf_normals, axis=1, keepdims=True) + 1e-8)

    cos_incidence = np.sum(-eye_dir_used.astype(np.float64) * surf_normals, axis=1)
    incidence_deg = np.degrees(np.arccos(np.clip(cos_incidence, -1.0, 1.0)))

    out = df.copy()
    out["proj_x"] = proj_xyz[:, 0]
    out["proj_y"] = proj_xyz[:, 1]
    out["proj_z"] = proj_xyz[:, 2]
    out["hit_triangle_id"] = tri_ids
    out["is_ray_miss"] = ~use_ray
    out["surf_nx"] = surf_normals[:, 0]
    out["surf_ny"] = surf_normals[:, 1]
    out["surf_nz"] = surf_normals[:, 2]
    out["incidence_deg"] = incidence_deg

    # Write aligned origins back: dataset v2 reads these columns.
    out["localEyeOriginX"] = aligned_eye_orig[:, 0]
    out["localEyeOriginY"] = aligned_eye_orig[:, 1]
    out["localEyeOriginZ"] = aligned_eye_orig[:, 2]
    out["localHeadX"] = aligned_head_pos[:, 0]
    out["localHeadY"] = aligned_head_pos[:, 1]
    out["localHeadZ"] = aligned_head_pos[:, 2]
    out["localEyeDirX"] = eye_dir_used[:, 0]
    out["localEyeDirY"] = eye_dir_used[:, 1]
    out["localEyeDirZ"] = eye_dir_used[:, 2]

    out["frame_shift_x"] = frame_shift[0]
    out["frame_shift_y"] = frame_shift[1]
    out["frame_shift_z"] = frame_shift[2]
    return out


def main():
    setup_crash_logger(run_name="geometry_align")
    cfg = KinematicsConfig()
    parser = argparse.ArgumentParser(description="Project gaze trajectories onto 3D meshes & build surface caches.")
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--mesh_dir", type=Path, default=cfg.raw_mesh_dir)
    parser.add_argument("--num-points", type=int, default=262144)
    parser.add_argument("--force-cache", action="store_true")
    args = parser.parse_args()

    cfg.dataset_version = args.version
    if not cfg.manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {cfg.manifest_path}. Run ingest_gaze.py first.")

    manifest_df = pd.read_parquet(cfg.manifest_path)
    mesh_cache: Dict[str, Optional[o3d.geometry.TriangleMesh]] = {}

    for _, row in tqdm(manifest_df.iterrows(), total=len(manifest_df), desc="Surface Projection"):
        v_base = normalize_vessel_id(str(row["vessel_base_id"]))
        if v_base not in mesh_cache:
            m_path = resolve_mesh_path(
                args.mesh_dir,
                str(row["vessel_id"]),
                v_base,
                raw_gaze_path=str(row.get("raw_gaze_path", "")),
            )
            if m_path is None:
                print(f"[Warn] No mesh found for {row['vessel_id']} ({v_base})")
                mesh_cache[v_base] = None
                continue
            mesh_o3d = load_triangle_mesh_o3d(m_path)
            mesh_cache[v_base] = mesh_o3d
            npz_out = cfg.mesh_feature_dir / f"{v_base}.npz"
            if args.force_cache or not npz_out.exists():
                build_and_save_mesh_cache(
                    mesh_o3d,
                    npz_out,
                    num_sample_points=args.num_points,
                    source_mesh_path=str(m_path),
                )

            # Provenance index for audits / standalone rebuilds.
            idx_path = cfg.mesh_feature_dir / "mesh_source_index.json"
            idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else {}
            idx[v_base] = str(m_path)
            idx_path.write_text(json.dumps(idx, indent=2, ensure_ascii=False), encoding="utf-8")

        if mesh_cache[v_base] is None:
            continue

        traj_path = Path(row["traj_parquet_path"])
        df_traj = pd.read_parquet(traj_path)
        df_proj = project_trajectory_onto_mesh(
            df_traj,
            mesh_cache[v_base],
            ray_miss_threshold_mm=cfg.ray_miss_threshold_mm,
        )
        df_proj.to_parquet(traj_path, index=False)


if __name__ == "__main__":
    main()