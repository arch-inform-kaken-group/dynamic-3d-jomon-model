# from pathlib import Path
# from typing import List, Optional, Tuple

# import numpy as np
# from scipy.spatial import cKDTree
# import streamlit as st

# from processing.geometry_align import load_triangle_mesh_o3d


# def apply_up_axis_transform(pts: np.ndarray, upright_z_up: bool = True) -> np.ndarray:
#     """Converts photogrammetry/Unity Y-up coordinates (x, y, z) to upright Z-up (x, -z, y)."""
#     arr = np.asarray(pts, dtype=np.float32)
#     if not upright_z_up or arr.size == 0:
#         return arr
#     out = np.empty_like(arr)
#     out[..., 0] = arr[..., 0]
#     out[..., 1] = -arr[..., 2]
#     out[..., 2] = arr[..., 1]
#     return out


# def compute_scene_bounds(
#     verts: np.ndarray,
#     full_pts: np.ndarray,
#     margin_scale: float = 1.2,
#     min_radius_mm: float = 50.0,
# ) -> Tuple[np.ndarray, float]:
#     """Computes a stable object-centered anchor and symmetric half-extent radius."""
#     if len(verts) > 0:
#         center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
#         r_mesh = float(np.linalg.norm(verts - center, axis=1).max())
#     elif len(full_pts) > 0:
#         center = 0.5 * (full_pts.min(axis=0) + full_pts.max(axis=0))
#         r_mesh = float(np.linalg.norm(full_pts - center, axis=1).max())
#     else:
#         center = np.zeros(3, dtype=np.float32)
#         r_mesh = min_radius_mm

#     r_gaze = float(np.linalg.norm(full_pts - center, axis=1).max()) if len(full_pts) > 0 else 0.0
#     box_r = max(max(r_mesh, r_gaze) * margin_scale, min_radius_mm)
#     return center.astype(np.float32), float(box_r)


# def compute_pov_camera(
#     eye_pt: np.ndarray,
#     gaze_pt: np.ndarray,
#     mesh_center: np.ndarray,
#     follow_pov: bool,
#     cam_dist: float = 1.65,
# ) -> dict:
#     """
#     Computes camera orientation from participant eye -> gaze direction while keeping
#     `center` locked to `(0, 0, 0)` (which corresponds to `mesh_center`) so the artifact
#     never drifts out of frame.
#     """
#     if not follow_pov:
#         return dict(
#             eye=dict(x=1.05, y=-1.15, z=0.75),
#             center=dict(x=0.0, y=0.0, z=0.0),
#             up=dict(x=0.0, y=0.0, z=1.0),
#         )

#     look_vec = gaze_pt - eye_pt
#     if float(np.linalg.norm(look_vec)) < 1e-5:
#         look_vec = mesh_center - eye_pt
#     norm = float(np.linalg.norm(look_vec))
#     if norm < 1e-5:
#         return dict(
#             eye=dict(x=0.0, y=-cam_dist, z=0.35),
#             center=dict(x=0.0, y=0.0, z=0.0),
#             up=dict(x=0.0, y=0.0, z=1.0),
#         )

#     unit_look = look_vec / norm
#     cam_eye = -unit_look * cam_dist
#     return dict(
#         eye=dict(x=float(cam_eye[0]), y=float(cam_eye[1]), z=float(cam_eye[2])),
#         center=dict(x=0.0, y=0.0, z=0.0),
#         up=dict(x=0.0, y=0.0, z=1.0),
#     )


# def lift_surface_marker(
#     pt: np.ndarray,
#     eye_pt: np.ndarray,
#     lift_mm: float = 1.2,
# ) -> np.ndarray:
#     """Nudges an active surface marker slightly toward the viewer along the ray to avoid mesh occlusion."""
#     toward_eye = eye_pt - pt
#     n = float(np.linalg.norm(toward_eye))
#     if n < 1e-5:
#         return pt
#     return pt + (toward_eye / n) * lift_mm


# def compute_sliding_vertex_heatmap(
#     verts: np.ndarray,
#     trail_pts: np.ndarray,
#     trail_ts: np.ndarray,
#     current_t: float,
#     spatial_sigma_mm: float = 1.5,
#     decay_tau_sec: float = 1.0,
# ) -> np.ndarray:
#     intensities = np.zeros(len(verts), dtype=np.float32)
#     if len(verts) == 0 or len(trail_pts) == 0:
#         return intensities

#     temporal_weights = np.exp(-np.maximum(current_t - trail_ts, 0.0) / max(decay_tau_sec, 1e-3))
#     denom = 2.0 * (spatial_sigma_mm ** 2)

#     margin = spatial_sigma_mm * 4.0
#     p_min = trail_pts.min(axis=0) - margin
#     p_max = trail_pts.max(axis=0) + margin
#     cand_idx = np.where(np.all((verts >= p_min) & (verts <= p_max), axis=1))[0]
#     if len(cand_idx) == 0:
#         return intensities

#     cand_verts = verts[cand_idx]
#     diff = cand_verts[:, None, :] - trail_pts[None, :, :]
#     sq_dist = np.sum(diff ** 2, axis=-1)
#     spatial_weights = np.exp(-sq_dist / denom)
#     intensities[cand_idx] = spatial_weights @ temporal_weights

#     max_val = float(intensities.max())
#     if max_val > 1e-8:
#         intensities = np.log1p(intensities) / np.log1p(max_val)
#     return intensities


# @st.cache_data
# def load_textured_mesh_for_plotly(
#     mesh_path: str,
#     max_faces: int = 8000,
# ) -> Tuple[np.ndarray, np.ndarray, Optional[List[str]]]:
#     """Loads a mesh with boundary-preserving decimation and nearest-neighbor vertex color transfer."""
#     p = Path(mesh_path)
#     hi_verts: Optional[np.ndarray] = None
#     hi_rgb: Optional[np.ndarray] = None
#     tm = None

#     try:
#         import trimesh

#         loaded = trimesh.load(str(p), process=False)
#         if isinstance(loaded, trimesh.Scene):
#             geoms = []
#             for node_name in loaded.graph.nodes_geometry:
#                 transform, geom_name = loaded.graph[node_name]
#                 geom = loaded.geometry.get(geom_name)
#                 if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
#                     g = geom.copy()
#                     g.apply_transform(transform)
#                     if hasattr(g.visual, "to_color"):
#                         g.visual = g.visual.to_color()
#                     geoms.append(g)
#             tm = trimesh.util.concatenate(geoms) if geoms else None
#         elif isinstance(loaded, trimesh.Trimesh):
#             tm = loaded.copy()
#             if hasattr(tm.visual, "to_color"):
#                 tm.visual = tm.visual.to_color()

#         if tm is not None and len(tm.vertices) > 0 and len(tm.faces) > 0:
#             if hasattr(tm.visual, "vertex_colors") and tm.visual.vertex_colors is not None:
#                 vc = np.asarray(tm.visual.vertex_colors)
#                 if len(vc) == len(tm.vertices) and vc.shape[1] >= 3:
#                     hi_verts = np.asarray(tm.vertices, dtype=np.float32)
#                     hi_rgb = vc[:, :3].astype(np.uint8)
#     except Exception:
#         tm = None
#         hi_verts, hi_rgb = None, None

#     if tm is not None and len(tm.vertices) > 0 and len(tm.faces) > 0:
#         verts = np.asarray(tm.vertices, dtype=np.float32)
#         faces = np.asarray(tm.faces, dtype=np.int32)
#         if len(faces) > max_faces:
#             import open3d as o3d

#             o3d_m = o3d.geometry.TriangleMesh()
#             o3d_m.vertices = o3d.utility.Vector3dVector(verts.astype(np.float64))
#             o3d_m.triangles = o3d.utility.Vector3iVector(faces)
#             o3d_m = o3d_m.simplify_quadric_decimation(
#                 target_number_of_triangles=max_faces,
#                 boundary_weight=10.0,
#             )
#             o3d_m.compute_vertex_normals()
#             verts = np.asarray(o3d_m.vertices, dtype=np.float32)
#             faces = np.asarray(o3d_m.triangles, dtype=np.int32)
#             if hi_verts is not None and hi_rgb is not None and len(verts) > 0:
#                 _, nn_idx = cKDTree(hi_verts).query(verts, k=1)
#                 rgb = hi_rgb[nn_idx]
#                 return verts, faces, [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
#             return verts, faces, None

#         if hi_rgb is not None and len(verts) == len(hi_rgb):
#             return verts, faces, [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in hi_rgb]
#         return verts, faces, None

#     mesh = load_triangle_mesh_o3d(p)
#     if len(mesh.triangles) > max_faces:
#         mesh = mesh.simplify_quadric_decimation(
#             target_number_of_triangles=max_faces,
#             boundary_weight=10.0,
#         )
#     mesh.compute_vertex_normals()
#     verts = np.asarray(mesh.vertices, dtype=np.float32)
#     faces = np.asarray(mesh.triangles, dtype=np.int32)
#     vertex_colors = None
#     if mesh.has_vertex_colors() and len(verts) > 0:
#         rgb = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
#         vertex_colors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
#     return verts, faces, vertex_colors

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
import streamlit as st

from processing.geometry_align import load_triangle_mesh_o3d


def apply_up_axis_transform(pts: np.ndarray, upright_z_up: bool = True) -> np.ndarray:
    """Converts photogrammetry/Unity Y-up coordinates (x, y, z) to upright Z-up (x, -z, y)."""
    arr = np.asarray(pts, dtype=np.float32)
    if not upright_z_up or arr.size == 0:
        return arr
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = -arr[..., 2]
    out[..., 2] = arr[..., 1]
    return out


def compute_scene_bounds(
    verts: np.ndarray,
    full_pts: np.ndarray,
    margin_scale: float = 1.2,
    min_radius_mm: float = 50.0,
) -> Tuple[np.ndarray, float]:
    """Computes a stable object-centered anchor and symmetric half-extent radius."""
    if len(verts) > 0:
        center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
        r_mesh = float(np.linalg.norm(verts - center, axis=1).max())
    elif len(full_pts) > 0:
        center = 0.5 * (full_pts.min(axis=0) + full_pts.max(axis=0))
        r_mesh = float(np.linalg.norm(full_pts - center, axis=1).max())
    else:
        center = np.zeros(3, dtype=np.float32)
        r_mesh = min_radius_mm

    r_gaze = float(np.linalg.norm(full_pts - center, axis=1).max()) if len(full_pts) > 0 else 0.0
    box_r = max(max(r_mesh, r_gaze) * margin_scale, min_radius_mm)
    return center.astype(np.float32), float(box_r)


def compute_pov_camera(
    eye_pt: np.ndarray,
    gaze_pt: np.ndarray,
    mesh_center: np.ndarray,
    follow_pov: bool,
    cam_dist: float = 1.65,
) -> dict:
    """
    Computes camera orientation from participant eye -> gaze direction while keeping
    `center` locked to `(0, 0, 0)` (which corresponds to `mesh_center`) so the artifact
    never drifts out of frame.
    """
    if not follow_pov:
        return dict(
            eye=dict(x=1.05, y=-1.15, z=0.75),
            center=dict(x=0.0, y=0.0, z=0.0),
            up=dict(x=0.0, y=0.0, z=1.0),
        )

    look_vec = gaze_pt - eye_pt
    if float(np.linalg.norm(look_vec)) < 1e-5:
        look_vec = mesh_center - eye_pt
    norm = float(np.linalg.norm(look_vec))
    if norm < 1e-5:
        return dict(
            eye=dict(x=0.0, y=-cam_dist, z=0.35),
            center=dict(x=0.0, y=0.0, z=0.0),
            up=dict(x=0.0, y=0.0, z=1.0),
        )

    unit_look = look_vec / norm
    cam_eye = -unit_look * cam_dist
    return dict(
        eye=dict(x=float(cam_eye[0]), y=float(cam_eye[1]), z=float(cam_eye[2])),
        center=dict(x=0.0, y=0.0, z=0.0),
        up=dict(x=0.0, y=0.0, z=1.0),
    )


def lift_surface_marker(
    pt: np.ndarray,
    eye_pt: np.ndarray,
    lift_mm: float = 1.2,
) -> np.ndarray:
    """Nudges an active surface marker slightly toward the viewer along the ray to avoid mesh occlusion."""
    toward_eye = eye_pt - pt
    n = float(np.linalg.norm(toward_eye))
    if n < 1e-5:
        return pt
    return pt + (toward_eye / n) * lift_mm


def compute_sliding_vertex_heatmap(
    verts: np.ndarray,
    trail_pts: np.ndarray,
    trail_ts: np.ndarray,
    current_t: float,
    spatial_sigma_mm: float = 1.5,
    decay_tau_sec: float = 1.0,
) -> np.ndarray:
    intensities = np.zeros(len(verts), dtype=np.float32)
    if len(verts) == 0 or len(trail_pts) == 0:
        return intensities

    temporal_weights = np.exp(-np.maximum(current_t - trail_ts, 0.0) / max(decay_tau_sec, 1e-3))
    denom = 2.0 * (spatial_sigma_mm ** 2)

    margin = spatial_sigma_mm * 4.0
    p_min = trail_pts.min(axis=0) - margin
    p_max = trail_pts.max(axis=0) + margin
    cand_idx = np.where(np.all((verts >= p_min) & (verts <= p_max), axis=1))[0]
    if len(cand_idx) == 0:
        return intensities

    cand_verts = verts[cand_idx]
    diff = cand_verts[:, None, :] - trail_pts[None, :, :]
    sq_dist = np.sum(diff ** 2, axis=-1)
    spatial_weights = np.exp(-sq_dist / denom)
    intensities[cand_idx] = spatial_weights @ temporal_weights

    max_val = float(intensities.max())
    if max_val > 1e-8:
        intensities = np.log1p(intensities) / np.log1p(max_val)
    return intensities


@st.cache_data
def load_textured_mesh_for_plotly(
    mesh_path: str,
    max_faces: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[List[str]]]:
    """Loads a mesh at full resolution (when max_faces is None) with vertex colors."""
    p = Path(mesh_path)
    hi_verts: Optional[np.ndarray] = None
    hi_rgb: Optional[np.ndarray] = None
    tm = None

    try:
        import trimesh

        loaded = trimesh.load(str(p), process=False)
        if isinstance(loaded, trimesh.Scene):
            geoms = []
            for node_name in loaded.graph.nodes_geometry:
                transform, geom_name = loaded.graph[node_name]
                geom = loaded.geometry.get(geom_name)
                if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                    g = geom.copy()
                    g.apply_transform(transform)
                    if hasattr(g.visual, "to_color"):
                        g.visual = g.visual.to_color()
                    geoms.append(g)
            tm = trimesh.util.concatenate(geoms) if geoms else None
        elif isinstance(loaded, trimesh.Trimesh):
            tm = loaded.copy()
            if hasattr(tm.visual, "to_color"):
                tm.visual = tm.visual.to_color()

        if tm is not None and len(tm.vertices) > 0 and len(tm.faces) > 0:
            if hasattr(tm.visual, "vertex_colors") and tm.visual.vertex_colors is not None:
                vc = np.asarray(tm.visual.vertex_colors)
                if len(vc) == len(tm.vertices) and vc.shape[1] >= 3:
                    hi_verts = np.asarray(tm.vertices, dtype=np.float32)
                    hi_rgb = vc[:, :3].astype(np.uint8)
    except Exception:
        tm = None
        hi_verts, hi_rgb = None, None

    if tm is not None and len(tm.vertices) > 0 and len(tm.faces) > 0:
        verts = np.asarray(tm.vertices, dtype=np.float32)
        faces = np.asarray(tm.faces, dtype=np.int32)
        if max_faces is not None and len(faces) > max_faces:
            import open3d as o3d

            o3d_m = o3d.geometry.TriangleMesh()
            o3d_m.vertices = o3d.utility.Vector3dVector(verts.astype(np.float64))
            o3d_m.triangles = o3d.utility.Vector3iVector(faces)
            o3d_m = o3d_m.simplify_quadric_decimation(
                target_number_of_triangles=max_faces,
                boundary_weight=10.0,
            )
            o3d_m.compute_vertex_normals()
            verts = np.asarray(o3d_m.vertices, dtype=np.float32)
            faces = np.asarray(o3d_m.triangles, dtype=np.int32)
            if hi_verts is not None and hi_rgb is not None and len(verts) > 0:
                _, nn_idx = cKDTree(hi_verts).query(verts, k=1)
                rgb = hi_rgb[nn_idx]
                return verts, faces, [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
            return verts, faces, None

        if hi_rgb is not None and len(verts) == len(hi_rgb):
            return verts, faces, [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in hi_rgb]
        return verts, faces, None

    mesh = load_triangle_mesh_o3d(p)
    if max_faces is not None and len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(
            target_number_of_triangles=max_faces,
            boundary_weight=10.0,
        )
    mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    vertex_colors = None
    if mesh.has_vertex_colors() and len(verts) > 0:
        rgb = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
        vertex_colors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
    return verts, faces, vertex_colors