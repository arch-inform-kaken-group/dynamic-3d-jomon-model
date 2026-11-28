import argparse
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
        mesh_tm = trimesh.util.concatenate(list(loaded.geometry.values()))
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
    # 1. Check sibling model.obj / model.glb inside the artifact session folder first
    if raw_gaze_path:
        parent_dir = Path(raw_gaze_path).parent
        for cand_name in ("model.obj", "model.glb", "model.ply"):
            cand = parent_dir / cand_name
            if cand.exists():
                return cand

    # 2. Search shared mesh directory by formatted ID e.g. IN0009(5).glb
    if mesh_dir.exists():
        formatted = format_vessel_id(vessel_id)
        for token in (formatted, vessel_id, vessel_base_id):
            if not token or token == "UNKNOWN":
                continue
            for ext in ("obj", "glb", "ply", "stl"):
                matches = list(mesh_dir.rglob(f"*{token}*.{ext}"))
                if matches:
                    return matches[0]
    return None


def build_and_save_mesh_cache(
    mesh: o3d.geometry.TriangleMesh,
    cache_path: Path,
    num_sample_points: int = 32768,
) -> None:
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    bbox_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    vessel_radius_mm = float(np.linalg.norm(verts - bbox_center, axis=1).max())
    vessel_radius_mm = max(vessel_radius_mm, 1e-3)

    pcd = mesh.sample_points_uniformly(number_of_points=num_sample_points)
    pts_mm = np.asarray(pcd.points, dtype=np.float32)
    pts_norm = (pts_mm - bbox_center) / vessel_radius_mm
    normals = np.asarray(pcd.normals, dtype=np.float32) if pcd.has_normals() else np.zeros_like(pts_norm)
    colors = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else np.full_like(pts_norm, 0.5)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        points_mm=pts_mm,
        points_norm=pts_norm,
        normals=normals,
        colors=colors,
        bbox_center=bbox_center.astype(np.float32),
        vessel_radius_mm=np.float32(vessel_radius_mm),
    )


def project_trajectory_onto_mesh(
    df: pd.DataFrame,
    mesh: o3d.geometry.TriangleMesh,
    ray_miss_threshold_mm: float = 5.0,
) -> pd.DataFrame:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    raw_xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    eye_orig = df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float32)
    eye_dir = df[["localEyeDirX", "localEyeDirY", "localEyeDirZ"]].to_numpy(dtype=np.float32)
    eye_dir_norm = eye_dir / (np.linalg.norm(eye_dir, axis=1, keepdims=True) + 1e-8)

    rays = np.hstack([eye_orig, eye_dir_norm]).astype(np.float32)
    ray_ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
    t_hit = ray_ans["t_hit"].numpy()
    ray_tri_ids = ray_ans["primitive_ids"].numpy()

    valid_ray = np.isfinite(t_hit) & (t_hit > 0.0) & (ray_tri_ids != o3d.t.geometry.RaycastingScene.INVALID_ID)
    ray_hit_pts = eye_orig + np.where(valid_ray[:, None], t_hit[:, None], 0.0) * eye_dir_norm
    ray_residual = np.linalg.norm(ray_hit_pts - raw_xyz, axis=1)
    use_ray = valid_ray & (ray_residual <= ray_miss_threshold_mm)

    closest_ans = scene.compute_closest_points(o3d.core.Tensor(raw_xyz, dtype=o3d.core.Dtype.Float32))
    closest_pts = closest_ans["points"].numpy()
    closest_tri_ids = closest_ans["primitive_ids"].numpy()

    proj_xyz = np.where(use_ray[:, None], ray_hit_pts, closest_pts)
    tri_ids = np.where(use_ray, ray_tri_ids, closest_tri_ids)

    mesh_verts = np.asarray(mesh.vertices, dtype=np.float64)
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

    cos_incidence = np.sum(-eye_dir_norm.astype(np.float64) * surf_normals, axis=1)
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
    return out


def main():
    setup_crash_logger(run_name="geometry_align")
    cfg = KinematicsConfig()
    parser = argparse.ArgumentParser(description="Project gaze trajectories onto 3D meshes & build surface caches.")
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--mesh_dir", type=Path, default=cfg.raw_mesh_dir)
    args = parser.parse_args()

    cfg.dataset_version = args.version
    if not cfg.manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {cfg.manifest_path}. Run ingest_gaze.py first.")

    manifest_df = pd.read_parquet(cfg.manifest_path)
    mesh_cache: Dict[str, o3d.geometry.TriangleMesh] = {}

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
                continue
            mesh_o3d = load_triangle_mesh_o3d(m_path)
            mesh_cache[v_base] = mesh_o3d
            npz_out = cfg.mesh_feature_dir / f"{v_base}.npz"
            if not npz_out.exists():
                build_and_save_mesh_cache(mesh_o3d, npz_out, num_sample_points=cfg.mesh_cache_num_points)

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