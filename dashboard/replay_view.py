# import base64
# import io
# import json
# import wave
# from pathlib import Path
# from typing import Any, Dict, List, Optional, Tuple

# import numpy as np
# import pandas as pd
# import plotly.graph_objects as go
# import streamlit as st
# import streamlit.components.v1 as components
# import trimesh

# from dashboard.geometry_view import apply_up_axis_transform, compute_scene_bounds
# from dashboard.waveform_editor import encode_audio_base64


# def load_json_safe(path: Path, default: Any) -> Any:
#     if not path.exists():
#         return default
#     try:
#         with open(path, "r", encoding="utf-8") as f:
#             return json.load(f)
#     except Exception:
#         return default

# @st.cache_data(show_spinner=False)
# def _resolve_replay_audio(session_key: str, version: str) -> str:
#     """Wire the session's raw audio into replay playback via the processed manifest."""
#     if not session_key:
#         return ""
#     try:
#         from config import KinematicsConfig

#         root = Path(__file__).resolve().parent.parent / "data" / "processed"
#         versions = [version] + [v for v in ("v1", "v2", "raw") if v != version]
#         for ver in versions:
#             cfg = KinematicsConfig(dataset_version=ver, processed_root=root)
#             if not cfg.manifest_path.exists():
#                 continue
#             mdf = pd.read_parquet(cfg.manifest_path)
#             row = mdf[mdf["session_key"].astype(str) == session_key]
#             if len(row) == 0:
#                 continue
#             ap = str(row.iloc[0].get("raw_audio_path", "") or "")
#             if ap and Path(ap).exists() and Path(ap).stat().st_size < 60_000_000:
#                 return ap
#             gp = str(row.iloc[0].get("raw_gaze_path", "") or "")
#             if gp:
#                 for ext in (".wav", ".mp3", ".m4a", ".mp4"):
#                     for cand in sorted(Path(gp).parent.glob(f"*{ext}")):
#                         if cand.stat().st_size < 60_000_000:  # don't base64-embed giant videos
#                             return str(cand)
#             break
#     except Exception:
#         pass
#     return ""
    
# def render_utterance_timeline(
#     utterances: List[Dict[str, Any]],
#     current_t: Optional[float] = None,
#     chart_key: str = "utterance_timeline_default",
# ) -> None:
#     if not utterances:
#         return
#     ordered = sorted(utterances, key=lambda u: float(u.get("start", 0.0)))
#     fig_tl = go.Figure()
#     y_labels: List[str] = []
#     for idx, u in enumerate(ordered):
#         u_s = float(u.get("start", 0.0))
#         u_e = float(u.get("end", u_s + 0.5))
#         txt = str(u.get("text", ""))
#         label = f"U{u.get('id', idx)} ({u_s:.0f}s)"
#         y_labels.append(label)
#         is_active = current_t is not None and (u_s - 0.5) <= current_t <= (u_e + 0.5)
#         color = "#2ecc71" if is_active else "#f39c12"
#         fig_tl.add_trace(
#             go.Scatter(
#                 x=[u_s, u_e],
#                 y=[label, label],
#                 mode="lines+markers",
#                 name=label,
#                 line=dict(width=9 if is_active else 6, color=color),
#                 marker=dict(size=6, color=color),
#                 hovertemplate=f"<b>{txt}</b><br>{u_s:.1f}s – {u_e:.1f}s<extra></extra>",
#             )
#         )
#     if current_t is not None:
#         fig_tl.add_vline(x=current_t, line_width=2, line_dash="dash", line_color="#e74c3c")
#     fig_tl.update_layout(
#         template="plotly_dark",
#         height=200,
#         margin=dict(l=85, r=15, t=26, b=22),
#         title="Utterance Timeline (s)",
#         xaxis=dict(title="Time (s)", showgrid=False),
#         yaxis=dict(
#             showgrid=False,
#             categoryorder="array",
#             categoryarray=list(reversed(y_labels)),
#             tickfont=dict(size=11),
#         ),
#         showlegend=False,
#     )
#     st.plotly_chart(fig_tl, width="stretch", key=chart_key)


# # def _compute_audio_peaks(audio_path: str, max_bins: int = 400) -> List[float]:
# #     """Computes normalized [0..1] amplitude peaks for the live waveform view."""
# #     if not audio_path:
# #         return []
# #     p = Path(audio_path)
# #     if not p.exists():
# #         return []
# #     try:
# #         with wave.open(str(p), "rb") as wf:
# #             n_frames = wf.getnframes()
# #             n_ch = wf.getnchannels()
# #             sw = wf.getsampwidth()
# #             if n_frames <= 0:
# #                 return []
# #             raw = wf.readframes(n_frames)
# #             dtype = np.int16 if sw == 2 else (np.uint8 if sw == 1 else np.int32)
# #             arr = np.frombuffer(raw, dtype=dtype).astype(np.float32)
# #             if n_ch > 1:
# #                 arr = arr.reshape(-1, n_ch).mean(axis=1)
# #             peak_val = float(np.max(np.abs(arr))) if len(arr) > 0 else 1.0
# #             if peak_val > 0:
# #                 arr = arr / peak_val
# #             bins = np.array_split(np.abs(arr), min(max_bins, len(arr)))
# #             return [round(float(np.max(b)), 3) for b in bins]
# #     except Exception:
# #         return []

# def _compute_audio_peaks(audio_path: str, max_bins: int = 400) -> List[float]:
#     """Computes normalized [0..1] amplitude peaks for the live waveform view."""
#     if not audio_path:
#         return []
#     p = Path(audio_path)
#     if not p.exists():
#         return []
#     try:
#         import soundfile as sf

#         data, _ = sf.read(str(p), always_2d=False)
#         arr = np.asarray(data, dtype=np.float32)
#         if arr.ndim > 1:
#             arr = arr.mean(axis=1)
#         if arr.size == 0:
#             return []
#         peak_val = float(np.max(np.abs(arr)))
#         if peak_val > 1e-8:
#             arr = arr / peak_val
#         bins = np.array_split(np.abs(arr), min(max_bins, len(arr)))
#         return [round(float(np.max(b)), 3) for b in bins if len(b) > 0]
#     except Exception:
#         pass
#     try:
#         with wave.open(str(p), "rb") as wf:
#             n_frames = wf.getnframes()
#             n_ch = wf.getnchannels()
#             sw = wf.getsampwidth()
#             if n_frames <= 0:
#                 return []
#             raw = wf.readframes(n_frames)
#             dtype = np.int16 if sw == 2 else (np.uint8 if sw == 1 else np.int32)
#             arr = np.frombuffer(raw, dtype=dtype).astype(np.float32)
#             if n_ch > 1:
#                 arr = arr.reshape(-1, n_ch).mean(axis=1)
#             peak_val = float(np.max(np.abs(arr))) if len(arr) > 0 else 1.0
#             if peak_val > 0:
#                 arr = arr / peak_val
#             bins = np.array_split(np.abs(arr), min(max_bins, len(arr)))
#             return [round(float(np.max(b)), 3) for b in bins if len(b) > 0]
#     except Exception:
#         return []


# def _srgb_to_linear_arr(srgb: np.ndarray) -> np.ndarray:
#     c = np.clip(srgb.astype(np.float32), 0.0, 1.0)
#     return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# def _srgb_hex_to_linear_rgb_flat(hex_list: Optional[List[str]], count: int) -> List[float]:
#     """Converts sRGB #rrggbb or rgb(r,g,b) vertex colors to linear RGB floats for Three.js r128."""
#     if not hex_list or len(hex_list) != count:
#         return []
#     out: List[float] = []
#     for h in hex_list:
#         s = str(h).strip()
#         r = g = b = None
#         if s.startswith("#") and len(s) == 7:
#             r, g, b = int(s[1:3], 16) / 255.0, int(s[3:5], 16) / 255.0, int(s[5:7], 16) / 255.0
#         elif s.lower().startswith("rgb(") and s.endswith(")"):
#             parts = [p.strip() for p in s[4:-1].split(",")]
#             if len(parts) == 3:
#                 r, g, b = float(parts[0]) / 255.0, float(parts[1]) / 255.0, float(parts[2]) / 255.0
#         if r is not None and g is not None and b is not None:
#             c_lin = _srgb_to_linear_arr(np.array([r, g, b], dtype=np.float32))
#             out.extend([float(c_lin[0]), float(c_lin[1]), float(c_lin[2])])
#         else:
#             out.extend([0.55, 0.48, 0.39])
#     return out


# def _find_pil_image(mesh: trimesh.Trimesh, loaded_obj: Any, mesh_path: Path) -> Any:
#     visual = getattr(mesh, "visual", None)
#     mat = getattr(visual, "material", None) if visual is not None else None
#     for attr in ("image", "baseColorTexture", "emissiveTexture"):
#         candidate = getattr(mat, attr, None) if mat is not None else None
#         if candidate is not None and hasattr(candidate, "save"):
#             return candidate
#         if candidate is not None and hasattr(candidate, "image") and hasattr(candidate.image, "save"):
#             return candidate.image

#     if isinstance(loaded_obj, trimesh.Scene):
#         for g in loaded_obj.geometry.values():
#             g_mat = getattr(getattr(g, "visual", None), "material", None)
#             for attr in ("image", "baseColorTexture"):
#                 cand = getattr(g_mat, attr, None) if g_mat is not None else None
#                 if cand is not None and hasattr(cand, "save"):
#                     return cand

#     mtl_path = mesh_path.with_suffix(".mtl")
#     if mtl_path.exists():
#         try:
#             for line in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
#                 parts = line.strip().split()
#                 if len(parts) >= 2 and parts[0].lower() == "map_kd":
#                     tex_file = (mtl_path.parent / parts[-1]).resolve()
#                     if tex_file.exists():
#                         from PIL import Image
#                         return Image.open(tex_file)
#         except Exception:
#             pass

#     for candidate_name in [f"{mesh_path.stem}.png", f"{mesh_path.stem}.jpg", f"{mesh_path.stem}.jpeg", "texture.png", "material_0.png"]:
#         for cand_path in [mesh_path.parent / candidate_name, mesh_path.parent.parent / candidate_name]:
#             if cand_path.exists():
#                 try:
#                     from PIL import Image
#                     return Image.open(cand_path)
#                 except Exception:
#                     pass
#     return None


# # def extract_unrolled_textured_mesh(
# #     mesh_path: str,
# #     upright_z_up: bool = True,
# #     max_faces: int = 8000,
# # ) -> Optional[Dict[str, Any]]:
# #     """
# #     Loads a mesh and builds a non-indexed triangle-corner buffer (`unrolledPos`,
# #     `unrolledUv`) + base64 PNG texture so per-face-corner UVs (`F * 3`) or
# #     per-vertex UVs map without vertex-index scrambling.
# #     """
# #     if not mesh_path:
# #         return None
# #     p = Path(mesh_path)
# #     if not p.exists():
# #         return None

# #     try:
# #         loaded = trimesh.load(str(p), force="mesh")
# #         if isinstance(loaded, trimesh.Scene):
# #             geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
# #             if not geoms:
# #                 return None
# #             mesh = trimesh.util.concatenate(geoms)
# #         elif isinstance(loaded, trimesh.Trimesh):
# #             mesh = loaded
# #         else:
# #             return None

# #         if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
# #             return None

# #         img = _find_pil_image(mesh, loaded, p)
# #         if img is None:
# #             return None

# #         uv = getattr(getattr(mesh, "visual", None), "uv", None)
# #         if uv is None or len(uv) == 0:
# #             return None

# #         uv_arr = np.asarray(uv, dtype=np.float32)
# #         faces = np.asarray(mesh.faces, dtype=np.int32)
# #         verts = np.asarray(mesh.vertices, dtype=np.float32)

# #         if len(uv_arr) == len(verts):
# #             fc_uv = uv_arr[faces]
# #         elif len(uv_arr) == len(faces) * 3:
# #             fc_uv = uv_arr.reshape(len(faces), 3, 2)
# #         else:
# #             return None

# #         if len(faces) > max_faces:
# #             step = max(1, len(faces) // max_faces)
# #             keep = np.arange(0, len(faces), step)
# #             faces = faces[keep]
# #             fc_uv = fc_uv[keep]

# #         fc_pos = verts[faces]
# #         flat_pos = fc_pos.reshape(-1, 3)
# #         if upright_z_up:
# #             flat_pos = apply_up_axis_transform(flat_pos, upright_z_up=True)

# #         img_rgb = img.convert("RGB")
# #         if max(img_rgb.size) > 1024:
# #             img_rgb.thumbnail((1024, 1024))
# #         buf = io.BytesIO()
# #         img_rgb.save(buf, format="PNG")
# #         b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

# #         return {
# #             "unrolledPos": np.round(flat_pos, 2).tolist(),
# #             "unrolledUv": np.round(fc_uv.reshape(-1, 2), 4).tolist(),
# #             "texPngB64": b64_png,
# #         }
# #     except Exception:
# #         return None

# def extract_unrolled_textured_mesh(
#     mesh_path: str,
#     upright_z_up: bool = True,
#     max_faces: Optional[int] = None,
# ) -> Optional[Dict[str, Any]]:
#     """
#     Loads a mesh and builds a non-indexed triangle-corner buffer (`unrolledPos`,
#     `unrolledUv`) + base64 PNG texture so per-face-corner UVs (`F * 3`) or
#     per-vertex UVs map without vertex-index scrambling.
#     """
#     if not mesh_path:
#         return None
#     p = Path(mesh_path)
#     if not p.exists():
#         return None

#     try:
#         loaded = trimesh.load(str(p), force="mesh", process=False)
#         if isinstance(loaded, trimesh.Scene):
#             geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
#             if not geoms:
#                 return None
#             mesh = trimesh.util.concatenate(geoms)
#         elif isinstance(loaded, trimesh.Trimesh):
#             mesh = loaded
#         else:
#             return None

#         if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
#             return None

#         img = _find_pil_image(mesh, loaded, p)
#         if img is None:
#             return None

#         uv = getattr(getattr(mesh, "visual", None), "uv", None)
#         if uv is None or len(uv) == 0:
#             return None

#         uv_arr = np.asarray(uv, dtype=np.float32)
#         faces = np.asarray(mesh.faces, dtype=np.int32)
#         verts = np.asarray(mesh.vertices, dtype=np.float32)

#         if len(uv_arr) == len(verts):
#             fc_uv = uv_arr[faces]
#         elif len(uv_arr) == len(faces) * 3:
#             fc_uv = uv_arr.reshape(len(faces), 3, 2)
#         else:
#             return None

#         if max_faces is not None and max_faces > 0 and len(faces) > max_faces:
#             step = max(1, len(faces) // max_faces)
#             keep = np.arange(0, len(faces), step)
#             faces = faces[keep]
#             fc_uv = fc_uv[keep]

#         fc_pos = verts[faces]
#         flat_pos = fc_pos.reshape(-1, 3)
#         if upright_z_up:
#             flat_pos = apply_up_axis_transform(flat_pos, upright_z_up=True)

#         img_rgb = img.convert("RGB")
#         if max(img_rgb.size) > 1024:
#             img_rgb.thumbnail((1024, 1024))
#         buf = io.BytesIO()
#         img_rgb.save(buf, format="PNG")
#         b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

#         return {
#             "unrolledPos": np.round(flat_pos, 2).tolist(),
#             "unrolledUv": np.round(fc_uv.reshape(-1, 2), 4).tolist(),
#             "texPngB64": b64_png,
#         }
#     except Exception:
#         return None


# def extract_mesh_uv_and_texture(
#     mesh_path: str,
#     max_faces: int = 8000,
#     target_vert_count: Optional[int] = None,
# ) -> Dict[str, Any]:
#     """Backwards-compatible texture extractor using unrolled triangle buffers."""
#     unrolled = extract_unrolled_textured_mesh(mesh_path, upright_z_up=True, max_faces=max_faces)
#     return unrolled or {}


# def _build_player_payload(
#     verts: np.ndarray,
#     faces: np.ndarray,
#     vertex_colors: Optional[List[str]],
#     full_pts: np.ndarray,
#     eye_orig_pts: np.ndarray,
#     timestamps: np.ndarray,
#     speeds: np.ndarray,
#     ang_vels: np.ndarray,
#     fixations: np.ndarray,
#     utterances: List[Dict[str, Any]],
#     win_mode: str,
#     win_sec: float,
#     win_pts: int,
#     show_eye_ray: bool,
#     start_idx: int,
#     pred_pts: Optional[np.ndarray],
#     surf_pts: Optional[np.ndarray],
#     playback_speed: float,
#     unrolled_mesh: Optional[Dict[str, Any]] = None,
#     waveform_peaks: Optional[List[float]] = None,
#     info_badge: str = "",
# ) -> Tuple[Dict[str, Any], np.ndarray, float]:
#     has_mesh = len(verts) > 0
#     has_unrolled = bool(
#         unrolled_mesh
#         and unrolled_mesh.get("unrolledPos")
#         and unrolled_mesh.get("unrolledUv")
#         and unrolled_mesh.get("texPngB64")
#     )

#     if has_unrolled:
#         u_all = np.asarray(unrolled_mesh["unrolledPos"], dtype=np.float32)
#         mesh_center = 0.5 * (u_all.min(axis=0) + u_all.max(axis=0))
#         mesh_r = max(float(np.linalg.norm(u_all - mesh_center, axis=1).max()), 1.0)
#     elif has_mesh:
#         v_arr = np.asarray(verts, dtype=np.float32)
#         mesh_center = 0.5 * (v_arr.min(axis=0) + v_arr.max(axis=0))
#         mesh_r = max(float(np.linalg.norm(v_arr - mesh_center, axis=1).max()), 1.0)
#     elif surf_pts is not None and len(surf_pts) > 0:
#         s_arr = np.asarray(surf_pts, dtype=np.float32)
#         mesh_center = 0.5 * (s_arr.min(axis=0) + s_arr.max(axis=0))
#         mesh_r = max(float(np.linalg.norm(s_arr - mesh_center, axis=1).max()), 1.0)
#     else:
#         mesh_center = np.zeros(3, dtype=np.float32)
#         mesh_r = 50.0

#     pts_arr = np.asarray(full_pts, dtype=np.float32)
#     n_len = len(pts_arr)
#     p_arr = np.asarray(pred_pts, dtype=np.float32) if (pred_pts is not None and len(pred_pts) > 0) else None
#     e_raw = (
#         np.asarray(eye_orig_pts, dtype=np.float32)
#         if (eye_orig_pts is not None and len(eye_orig_pts) == n_len and n_len > 0)
#         else None
#     )

#     if n_len > 0:
#         pts_centroid = 0.5 * (pts_arr.min(axis=0) + pts_arr.max(axis=0))
#         pts_span = max(float(np.linalg.norm(pts_arr - pts_centroid, axis=1).max()), 1e-3)
#         offset_from_mesh = float(np.linalg.norm(pts_centroid - mesh_center))

#         if (has_mesh or has_unrolled) and mesh_r > 20.0 and (pts_span < 2.0 or offset_from_mesh > mesh_r * 1.5):
#             scale_to_mesh = (mesh_r * 0.55) / pts_span if pts_span < 2.0 else 1.0
#             pts_rel = (pts_arr - pts_centroid) * scale_to_mesh
#             pred_rel = ((p_arr - pts_centroid) * scale_to_mesh) if p_arr is not None else None
#             if e_raw is not None:
#                 e_span = max(float(np.linalg.norm(e_raw - e_raw.mean(axis=0), axis=1).max()), 1e-3)
#                 e_scale = scale_to_mesh if e_span < 2.0 else 1.0
#                 eye_rel = (e_raw - pts_centroid) * e_scale
#             else:
#                 eye_rel = pts_rel + np.array([0.0, -mesh_r * 2.2, mesh_r * 1.1], dtype=np.float32)
#         else:
#             pts_rel = pts_arr - mesh_center
#             pred_rel = (p_arr - mesh_center) if p_arr is not None else None
#             eye_rel = (
#                 (e_raw - mesh_center)
#                 if e_raw is not None
#                 else (pts_rel + np.array([0.0, -mesh_r * 2.2, mesh_r * 1.1], dtype=np.float32))
#             )
#     else:
#         pts_rel = np.empty((0, 3), dtype=np.float32)
#         pred_rel = (p_arr - mesh_center) if p_arr is not None else None
#         eye_rel = np.empty((0, 3), dtype=np.float32)

#     r_pts = float(np.linalg.norm(pts_rel, axis=1).max()) if len(pts_rel) > 0 else 0.0
#     box_r = max(mesh_r, min(r_pts, mesh_r * 1.6)) * 1.2
#     box_r = max(box_r, 20.0)

#     ts_arr = np.asarray(timestamps, dtype=np.float32) if len(timestamps) == n_len else np.arange(n_len, dtype=np.float32) / 30.0
#     sp_arr = np.asarray(speeds, dtype=np.float32) if len(speeds) == n_len else np.zeros(n_len, dtype=np.float32)
#     av_arr = np.asarray(ang_vels, dtype=np.float32) if len(ang_vels) == n_len else np.zeros(n_len, dtype=np.float32)
#     fx_arr = np.asarray(fixations, dtype=int) if len(fixations) == n_len else np.ones(n_len, dtype=int)

#     v_rel = (np.asarray(verts, dtype=np.float32) - mesh_center) if has_mesh else np.empty((0, 3), dtype=np.float32)
#     f_arr = np.asarray(faces, dtype=np.int32) if (has_mesh and len(faces) > 0) else np.empty((0, 3), dtype=np.int32)
#     lin_rgb_flat = _srgb_hex_to_linear_rgb_flat(vertex_colors, len(v_rel))

#     unrolled_pos_rel: List[List[float]] = []
#     unrolled_uv: List[List[float]] = []
#     tex_b64 = ""
#     if has_unrolled:
#         u_pos = np.asarray(unrolled_mesh["unrolledPos"], dtype=np.float32) - mesh_center
#         unrolled_pos_rel = np.round(u_pos, 2).tolist()
#         unrolled_uv = unrolled_mesh["unrolledUv"]
#         tex_b64 = str(unrolled_mesh["texPngB64"])

#     surf_rel = (np.asarray(surf_pts, dtype=np.float32) - mesh_center) if (surf_pts is not None and len(surf_pts) > 0) else None
#     pred_list = np.round(pred_rel, 2).tolist() if (pred_rel is not None and len(pred_rel) > 0) else []
#     surf_list = np.round(surf_rel, 2).tolist() if (surf_rel is not None and len(surf_rel) > 0) else []

#     payload = {
#         "verts": np.round(v_rel, 2).tolist() if len(v_rel) > 0 else [],
#         "faces": f_arr.tolist() if len(f_arr) > 0 else [],
#         "linRgbFlat": lin_rgb_flat,
#         "unrolledPos": unrolled_pos_rel,
#         "unrolledUv": unrolled_uv,
#         "texPngB64": tex_b64,
#         "surfPts": surf_list,
#         "meshCenter": [0.0, 0.0, 0.0],
#         "boxR": round(float(box_r), 2),
#         "pts": np.round(pts_rel, 2).tolist(),
#         "predPts": pred_list,
#         "eyeOrig": np.round(eye_rel, 2).tolist(),
#         "ts": np.round(ts_arr, 3).tolist(),
#         "speed": np.round(sp_arr, 1).tolist(),
#         "angVel": np.round(av_arr, 1).tolist(),
#         "fix": fx_arr.tolist(),
#         "utterances": utterances,
#         "waveformPeaks": waveform_peaks or [],
#         "winMode": win_mode,
#         "winSec": float(win_sec or 0.5),
#         "winPts": int(np.clip(win_pts or 5, 1, 5)),
#         "showEyeRay": bool(show_eye_ray),
#         "startIdx": int(np.clip(start_idx, 0, max(0, n_len - 1))),
#         "playbackSpeed": float(playback_speed or 1.0),
#         "infoBadge": info_badge,
#     }
#     return payload, mesh_center, float(box_r)


# _THREE_SCENE_HELPER_JS = """
# function createSceneBundle(mountEl, R, anc, D, isPovInitial, canvasHeight) {
#     const scene = new THREE.Scene();
#     scene.background = new THREE.Color(0x161920);
#     scene.up.set(0, 0, 1);

#     let curW = Math.max(mountEl.clientWidth || 440, 220);
#     let curH = Math.max(mountEl.clientHeight || canvasHeight || 140, 140);
#     const camera = new THREE.PerspectiveCamera(42, curW / curH, R * 0.01, R * 30);

#     const renderer = new THREE.WebGLRenderer({ antialias: true });
#     renderer.setSize(curW, curH);
#     renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
#     renderer.outputEncoding = THREE.sRGBEncoding;
#     renderer.toneMapping = THREE.ACESFilmicToneMapping;
#     renderer.toneMappingExposure = 0.92;
#     mountEl.innerHTML = "";
#     mountEl.appendChild(renderer.domElement);

#     function syncViewportSize() {
#         const nw = Math.max(mountEl.clientWidth || curW || 440, 220);
#         const nh = Math.max(mountEl.clientHeight || canvasHeight || 140, 140);
#         if (nw !== curW || nh !== curH) {
#             curW = nw;
#             curH = nh;
#             camera.aspect = curW / curH;
#             camera.updateProjectionMatrix();
#             renderer.setSize(curW, curH);
#         }
#     }
#     if (window.ResizeObserver) {
#         new ResizeObserver(() => syncViewportSize()).observe(mountEl);
#     }
#     window.addEventListener("resize", syncViewportSize);

#     scene.add(new THREE.AmbientLight(0xffffff, 0.58));
#     const keyLight = new THREE.DirectionalLight(0xfff8ee, 0.65);
#     keyLight.position.set(R * 2.2, -R * 2.2, R * 2.4);
#     scene.add(keyLight);
#     const fillLight = new THREE.DirectionalLight(0xdbe8ff, 0.30);
#     fillLight.position.set(-R * 2.0, R * 1.8, -R * 1.2);
#     scene.add(fillLight);

#     if (D.texPngB64 && D.unrolledPos && D.unrolledPos.length > 0 && D.unrolledUv && D.unrolledUv.length === D.unrolledPos.length) {
#         const geom = new THREE.BufferGeometry();
#         geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(D.unrolledPos.flat()), 3));
#         geom.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(D.unrolledUv.flat()), 2));
#         const tex = new THREE.TextureLoader().load("data:image/png;base64," + D.texPngB64, (t) => {
#             t.needsUpdate = true;
#         });
#         tex.encoding = THREE.sRGBEncoding;
#         tex.flipY = true;
#         const mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.85, metalness: 0.02, side: THREE.DoubleSide });
#         geom.computeVertexNormals();
#         scene.add(new THREE.Mesh(geom, mat));
#     } else if (D.verts && D.verts.length > 0 && D.faces && D.faces.length > 0) {
#         const geom = new THREE.BufferGeometry();
#         geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(D.verts.flat()), 3));
#         geom.setIndex(new THREE.BufferAttribute(new Uint32Array(D.faces.flat()), 1));
#         let mat;
#         if (D.linRgbFlat && D.linRgbFlat.length === D.verts.length * 3) {
#             geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(D.linRgbFlat), 3));
#             mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, metalness: 0.02, side: THREE.DoubleSide });
#         } else {
#             mat = new THREE.MeshStandardMaterial({ color: 0xa8957e, roughness: 0.85, metalness: 0.02, side: THREE.DoubleSide });
#         }
#         geom.computeVertexNormals();
#         scene.add(new THREE.Mesh(geom, mat));
#     } else if (D.surfPts && D.surfPts.length > 0) {
#         const sFlat = [];
#         for (const p of D.surfPts) sFlat.push(p[0] - anc[0], p[1] - anc[1], p[2] - anc[2]);
#         const sGeom = new THREE.BufferGeometry();
#         sGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(sFlat), 3));
#         scene.add(new THREE.Points(sGeom, new THREE.PointsMaterial({ color: 0x95a5a6, size: Math.max(R * 0.025, 1.5), transparent: true, opacity: 0.55 })));
#     }

#     const trailGeom = new THREE.BufferGeometry();
#     const trailLine = new THREE.Line(trailGeom, new THREE.LineBasicMaterial({ color: 0xe63946, linewidth: 3 }));
#     scene.add(trailLine);

#     const activeSphere = new THREE.Mesh(
#         new THREE.SphereGeometry(Math.max(R * 0.032, 1.8), 16, 16),
#         new THREE.MeshBasicMaterial({ color: 0xffff00 })
#     );
#     scene.add(activeSphere);

#     const rayGeom = new THREE.BufferGeometry();
#     const rayLine = new THREE.Line(rayGeom, new THREE.LineBasicMaterial({ color: 0x00f5d4 }));
#     rayLine.visible = Boolean(D.showEyeRay);
#     scene.add(rayLine);

#     const hasPred = D.predPts && D.predPts.length > 0;
#     const predGeom = new THREE.BufferGeometry();
#     const predLine = new THREE.Line(predGeom, new THREE.LineBasicMaterial({ color: 0x2ecc71 }));
#     predLine.visible = Boolean(hasPred);
#     scene.add(predLine);

#     let povLocked = Boolean(isPovInitial);
#     let camRadius = R * 2.55;
#     let camTheta = -0.82;
#     let camPhi = 1.05;

#     function setCameraFromSpherical() {
#         const sinP = Math.sin(camPhi);
#         camera.position.set(
#             camRadius * sinP * Math.cos(camTheta),
#             camRadius * sinP * Math.sin(camTheta),
#             camRadius * Math.cos(camPhi)
#         );
#         camera.up.set(0, 0, 1);
#         camera.lookAt(0, 0, 0);
#     }

#     function syncSphericalFromCamera() {
#         const len = Math.max(camera.position.length(), 1e-4);
#         camRadius = len;
#         camPhi = THREE.MathUtils.clamp(Math.acos(THREE.MathUtils.clamp(camera.position.z / len, -1, 1)), 0.05, Math.PI - 0.05);
#         camTheta = Math.atan2(camera.position.y, camera.position.x);
#     }

#     function applyPovForFrame(idx) {
#         const e = D.eyeOrig[idx] || [0, -450, 220];
#         const g = D.pts[idx] || anc;
#         let vx = g[0] - e[0], vy = g[1] - e[1], vz = g[2] - e[2];
#         let dist = Math.hypot(vx, vy, vz);
#         if (dist < 1e-5) {
#             vx = anc[0] - e[0]; vy = anc[1] - e[1]; vz = anc[2] - e[2];
#             dist = Math.hypot(vx, vy, vz) || 1.0;
#         }
#         const ux = vx / dist, uy = vy / dist, uz = vz / dist;
#         const d = R * 2.45;
#         camera.position.set(-ux * d, -uy * d, -uz * d);
#         camera.up.set(0, 0, 1);
#         camera.lookAt(0, 0, 0);
#     }

#     if (povLocked) applyPovForFrame(D.startIdx || 0);
#     else setCameraFromSpherical();

#     let dragging = false;
#     let prevX = 0, prevY = 0;
#     renderer.domElement.addEventListener("pointerdown", (ev) => {
#         dragging = true;
#         prevX = ev.clientX;
#         prevY = ev.clientY;
#         renderer.domElement.style.cursor = "grabbing";
#         if (povLocked) {
#             povLocked = false;
#             syncSphericalFromCamera();
#         }
#     });
#     window.addEventListener("pointerup", () => {
#         dragging = false;
#         renderer.domElement.style.cursor = "grab";
#     });
#     window.addEventListener("pointermove", (ev) => {
#         if (!dragging || povLocked) return;
#         const dx = ev.clientX - prevX;
#         const dy = ev.clientY - prevY;
#         prevX = ev.clientX;
#         prevY = ev.clientY;
#         camTheta -= dx * 0.008;
#         camPhi = THREE.MathUtils.clamp(camPhi - dy * 0.008, 0.05, Math.PI - 0.05);
#         setCameraFromSpherical();
#     });
#     renderer.domElement.addEventListener("wheel", (ev) => {
#         ev.preventDefault();
#         if (povLocked) {
#             povLocked = false;
#             syncSphericalFromCamera();
#         }
#         camRadius = THREE.MathUtils.clamp(camRadius * (1 + ev.deltaY * 0.001), R * 0.45, R * 7.5);
#         setCameraFromSpherical();
#     }, { passive: false });

#     function updateFrame(idx, winSlice) {
#         const [s, e] = winSlice;
#         const tPts = D.pts.slice(s, e);
#         const tFlat = [];
#         for (const pt of tPts) tFlat.push(pt[0] - anc[0], pt[1] - anc[1], pt[2] - anc[2]);
#         trailGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(tFlat), 3));
#         trailGeom.computeBoundingSphere();

#         const curP = D.pts[idx] || anc;
#         const eyeP = D.eyeOrig[idx] || curP;
#         const vx = curP[0] - eyeP[0], vy = curP[1] - eyeP[1], vz = curP[2] - eyeP[2];
#         const dist = Math.hypot(vx, vy, vz) || 1.0;
#         const ux = vx / dist, uy = vy / dist, uz = vz / dist;
#         const lift = Math.max(R * 0.015, 1.0);
#         const cx = (curP[0] + ux * lift) - anc[0];
#         const cy = (curP[1] + uy * lift) - anc[1];
#         const cz = (curP[2] + uz * lift) - anc[2];
#         activeSphere.position.set(cx, cy, cz);

#         const rayLen = Math.max(R * 0.75, 40.0);
#         const rx0 = curP[0] - ux * rayLen - anc[0];
#         const ry0 = curP[1] - uy * rayLen - anc[1];
#         const rz0 = curP[2] - uz * rayLen - anc[2];
#         rayGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array([rx0, ry0, rz0, cx, cy, cz]), 3));
#         rayGeom.computeBoundingSphere();

#         if (hasPred) {
#             const pIdx = Math.min(D.predPts.length - 1, Math.round((idx / Math.max(1, D.ts.length - 1)) * (D.predPts.length - 1)));
#             const pSlice = D.predPts.slice(Math.max(0, pIdx - 6), pIdx + 1);
#             const pFlat = [];
#             for (const pt of pSlice) pFlat.push(pt[0] - anc[0], pt[1] - anc[1], pt[2] - anc[2]);
#             predGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pFlat), 3));
#             predGeom.computeBoundingSphere();
#         }

#         if (povLocked) applyPovForFrame(idx);
#     }

#     return {
#         updateFrame,
#         render: () => {
#             syncViewportSize();
#             renderer.render(scene, camera);
#         },
#         resetAngle: () => {
#             povLocked = false;
#             camRadius = R * 2.55;
#             camTheta = -0.82;
#             camPhi = 1.05;
#             setCameraFromSpherical();
#         },
#         setPovLocked: (v, idx) => {
#             povLocked = Boolean(v);
#             if (povLocked) applyPovForFrame(idx);
#             else syncSphericalFromCamera();
#         },
#     };
# }
# """


# def render_side_by_side_visitor_players(
#     verts: np.ndarray,
#     faces: np.ndarray,
#     vertex_colors: Optional[List[str]],
#     full_pts: np.ndarray,
#     eye_orig_pts: np.ndarray,
#     timestamps: np.ndarray,
#     speeds: np.ndarray,
#     ang_vels: np.ndarray,
#     fixations: np.ndarray,
#     utterances: List[Dict[str, Any]],
#     audio_path: str = "",
#     win_pts: int = 5,
#     playback_speed: float = 1.0,
#     unrolled_mesh: Optional[Dict[str, Any]] = None,
#     player_key: str = "visitor_pair",
#     card_height: int = 575,
#     show_transcript_panel: bool = True,
# ) -> None:
#     """
#     Renders equal-height side-by-side POV and Controllable 3D views on top, with a
#     single below-view audio waveform (with Gain), live utterance timeline with
#     active-utterance highlight, and a synchronized right-hand transcript panel.
#     """
#     peaks = _compute_audio_peaks(audio_path, max_bins=400)
#     payload, _, _ = _build_player_payload(
#         verts=verts,
#         faces=faces,
#         vertex_colors=vertex_colors,
#         full_pts=full_pts,
#         eye_orig_pts=eye_orig_pts,
#         timestamps=timestamps,
#         speeds=speeds,
#         ang_vels=ang_vels,
#         fixations=fixations,
#         utterances=utterances,
#         win_mode="Gaze Points (frames)",
#         win_sec=0.5,
#         win_pts=win_pts,
#         show_eye_ray=True,
#         start_idx=0,
#         pred_pts=None,
#         surf_pts=None,
#         playback_speed=playback_speed,
#         unrolled_mesh=unrolled_mesh,
#         waveform_peaks=peaks,
#     )
#     json_blob = json.dumps(payload, ensure_ascii=False)

#     p = Path(audio_path) if audio_path else Path("")
#     has_audio = bool(audio_path and p.exists())
#     mime, b64_audio = encode_audio_base64(str(p)) if has_audio else ("audio/wav", "")
#     audio_tag = (
#         f'<audio id="rt_audio" preload="auto" style="display:none;"><source src="data:{mime};base64,{b64_audio}" type="{mime}"></audio>'
#         if has_audio
#         else ""
#     )

#     top_card_h = 425
#     canvas_h = top_card_h - 58
#     safe_key = "".join(ch if ch.isalnum() else "_" for ch in player_key)

#     tx_cards = []
#     for i, u in enumerate(utterances or []):
#         u_s = float(u.get("start", 0.0))
#         u_e = float(u.get("end", 0.0))
#         u_txt = str(u.get("text", "")).replace("<", "&lt;").replace(">", "&gt;")
#         tx_cards.append(
#             f'<div id="tx_row_{i}" style="padding:7px 9px;margin-bottom:6px;border-radius:6px;border-left:3px solid transparent;background:rgba(255,255,255,0.02);transition:all 0.12s ease;">'
#             f'<div style="font-size:11px;font-weight:bold;color:#9ca3af;">#{i + 1} [{u_s:.1f}s – {u_e:.1f}s]</div>'
#             f'<div style="font-size:13px;color:#e5e7eb;margin-top:2px;line-height:1.35;">{u_txt}</div>'
#             f"</div>"
#         )
#     empty_tx_html = '<div style="color:#9ca3af;font-size:13px;">No utterances recorded for this visitor session.</div>'
#     tx_body_html = "".join(tx_cards) if tx_cards else empty_tx_html
#     tx_panel_html = (
#         f'<div style="box-sizing:border-box;height:{card_height}px;background:#161920;padding:12px;border-radius:8px;overflow-y:auto;">'
#         f'<div style="font-size:16px;font-weight:bold;color:#f9fafb;margin-bottom:10px;">Commentary Transcript</div>'
#         f"{tx_body_html}"
#         f"</div>"
#         if show_transcript_panel
#         else ""
#     )
#     outer_cols = "2.1fr 0.9fr" if show_transcript_panel else "1fr"

#     html = f"""
#     <div style="box-sizing: border-box; height: {card_height}px; width: 100%; display: grid; grid-template-columns: {outer_cols}; gap: 14px; font-family: sans-serif; color: #eee;">
#         <div id="wrap_{safe_key}" style="box-sizing: border-box; height: {card_height}px; width: 100%; display: flex; flex-direction: column; gap: 8px;">
#             <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px; height: {top_card_h}px; width: 100%;">
#                 <div style="box-sizing: border-box; height: {top_card_h}px; background: #161920; padding: 10px; border-radius: 8px; display: flex; flex-direction: column; overflow: hidden;">
#                     <div style="display:flex; gap:5px; align-items:center; min-height:32px; margin-bottom:6px; flex-wrap:wrap; row-gap:4px;">
#                         <span style="font-size:12px;font-weight:bold;color:#90e0ef;margin-right:2px;white-space:nowrap;">POV View</span>
#                         <button id="btn_play" style="background:#e63946;color:white;border:none;padding:4px 9px;border-radius:5px;font-weight:bold;cursor:pointer;font-size:11px;">▶ Play</button>
#                         <button id="btn_restart" style="background:#2b2d42;color:white;border:1px solid #555;padding:4px 7px;border-radius:5px;cursor:pointer;font-size:11px;">↺ Reset</button>
#                         <button id="btn_reset_pov" style="background:#2b2d42;color:white;border:1px solid #555;padding:4px 7px;border-radius:5px;cursor:pointer;font-size:11px;">Reset Cam</button>
#                         <label style="font-size:11px;cursor:pointer;white-space:nowrap;"><input type="checkbox" id="chk_pov" checked> POV Lock</label>
#                     </div>
#                     <div id="mount_pov" style="height:{canvas_h}px;width:100%;border-radius:6px;overflow:hidden;cursor:grab;background:#161920;"></div>
#                 </div>

#                 <div style="box-sizing: border-box; height: {top_card_h}px; background: #161920; padding: 10px; border-radius: 8px; display: flex; flex-direction: column; overflow: hidden;">
#                     <div style="display:flex; gap:6px; align-items:center; height:32px; margin-bottom:6px; flex-wrap:nowrap;">
#                         <span style="font-size:12px;font-weight:bold;color:#90e0ef;margin-right:4px;white-space:nowrap;">Controllable View</span>
#                         <button id="btn_reset_ctrl" style="background:#2b2d42;color:white;border:1px solid #555;padding:5px 10px;border-radius:5px;cursor:pointer;font-size:12px;">Reset Angle</button>
#                     </div>
#                     <div id="mount_ctrl" style="height:{canvas_h}px;width:100%;border-radius:6px;overflow:hidden;cursor:grab;background:#161920;"></div>
#                 </div>
#             </div>

#             <div style="box-sizing: border-box; background: #161920; padding: 8px 12px; border-radius: 8px; display: flex; flex-direction: column; gap: 5px;">
#                 {audio_tag}
#                 <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
#                     <div id="hud_utt" style="flex:1; height:24px; line-height:24px; padding:0 10px; background:#1f2430; border-left:4px solid #2ecc71; border-radius:4px; font-size:12px; font-weight:bold; color:#e9fffa; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;"></div>
#                     <label style="font-size:11px; white-space:nowrap; color:#ffd166;">Gain <span id="lbl_gain">1.5x</span> <input id="rng_gain" type="range" min="0.5" max="4.0" step="0.1" value="1.5" style="width:72px; vertical-align:middle;"></label>
#                 </div>
#                 <canvas id="wave_canvas" style="width:100%; height:36px; background:#10131a; border-radius:4px;"></canvas>
#                 <canvas id="tl_canvas" style="width:100%; height:38px; background:#10131a; border-radius:4px;"></canvas>
#             </div>
#         </div>
#         {tx_panel_html}
#     </div>

#     <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
#     <script>
#         {_THREE_SCENE_HELPER_JS}

#         const D = {json_blob};
#         const N = D.ts.length;
#         const R = D.boxR;
#         const anc = D.meshCenter;
#         const speedMult = Math.max(0.05, Number(D.playbackSpeed || 1.0));

#         let curIdx = Math.min(Math.max(0, D.startIdx), Math.max(0, N - 1));
#         let isPlaying = false;
#         let simTime = N > 0 ? D.ts[curIdx] : 0.0;
#         let lastWall = performance.now();
#         let lastRenderedIdx = -1;
#         let syncingAudio = false;

#         const audio = document.getElementById("rt_audio");
#         const btnPlay = document.getElementById("btn_play");
#         const btnRestart = document.getElementById("btn_restart");
#         const btnResetPov = document.getElementById("btn_reset_pov");
#         const btnResetCtrl = document.getElementById("btn_reset_ctrl");
#         const chkPov = document.getElementById("chk_pov");
#         const rngGain = document.getElementById("rng_gain");
#         const lblGain = document.getElementById("lbl_gain");
#         const hudUtt = document.getElementById("hud_utt");
#         const waveCanvas = document.getElementById("wave_canvas");
#         const tlCanvas = document.getElementById("tl_canvas");

#         const povView = createSceneBundle(document.getElementById("mount_pov"), R, anc, D, true, {canvas_h});
#         const ctrlView = createSceneBundle(document.getElementById("mount_ctrl"), R, anc, D, false, {canvas_h});

#         function syncPlayLabel() {{
#             btnPlay.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
#         }}

#         function getWindowSlice(idx) {{
#             const span = Math.max(1, Math.min(5, D.winPts || 5));
#             const s = Math.max(0, idx - span + 1);
#             return [s, idx + 1];
#         }}

#         function drawWaveAndTimeline(tSec, activeUtt) {{
#             const dur = Math.max(D.ts[N - 1] || 1.0, 0.1);
#             const prog = Math.min(1.0, Math.max(0.0, tSec / dur));
#             const gain = parseFloat(rngGain ? rngGain.value : "1.5") || 1.5;
#             if (lblGain) lblGain.textContent = `${{gain.toFixed(1)}}x`;

#             const peaks = D.waveformPeaks || [];
#             const barCount = peaks.length || 160;

#             if (waveCanvas) {{
#                 const ctx = waveCanvas.getContext("2d");
#                 const ww = waveCanvas.clientWidth || 640;
#                 const wh = waveCanvas.clientHeight || 36;
#                 if (waveCanvas.width !== ww || waveCanvas.height !== wh) {{
#                     waveCanvas.width = ww;
#                     waveCanvas.height = wh;
#                 }}
#                 ctx.clearRect(0, 0, ww, wh);
#                 const stepW = ww / barCount;
#                 for (let i = 0; i < barCount; i++) {{
#                     const pVal = peaks.length > 0 ? peaks[i] : (0.16 + 0.12 * Math.abs(Math.sin(i * 0.28)));
#                     const amp = Math.min(1.0, pVal * gain) * (wh * 0.44);
#                     const x = i * stepW;
#                     ctx.fillStyle = (i / barCount) <= prog ? "#4cc9f0" : "#3a4052";
#                     ctx.fillRect(x, (wh * 0.5) - amp, Math.max(1, stepW - 1), amp * 2);
#                 }}
#                 const px = prog * ww;
#                 ctx.strokeStyle = "#ff595e";
#                 ctx.lineWidth = 2;
#                 ctx.beginPath();
#                 ctx.moveTo(px, 0);
#                 ctx.lineTo(px, wh);
#                 ctx.stroke();
#             }}

#             if (tlCanvas) {{
#                 const ctx = tlCanvas.getContext("2d");
#                 const tw = tlCanvas.clientWidth || 640;
#                 const th = tlCanvas.clientHeight || 38;
#                 if (tlCanvas.width !== tw || tlCanvas.height !== th) {{
#                     tlCanvas.width = tw;
#                     tlCanvas.height = th;
#                 }}
#                 ctx.clearRect(0, 0, tw, th);
#                 const utts = D.utterances || [];
#                 utts.forEach((u, i) => {{
#                     const x0 = (Math.max(0, u.start) / dur) * tw;
#                     const x1 = (Math.min(dur, u.end) / dur) * tw;
#                     const isAct = activeUtt && activeUtt === u;
#                     ctx.fillStyle = isAct ? "#2ecc71" : "#f39c12";
#                     const yBar = 6 + (i % 2) * 14;
#                     ctx.fillRect(x0, yBar, Math.max(4, x1 - x0), 10);
#                 }});
#                 const cx = prog * tw;
#                 ctx.strokeStyle = "#ff595e";
#                 ctx.lineWidth = 2;
#                 ctx.beginPath();
#                 ctx.moveTo(cx, 0);
#                 ctx.lineTo(cx, th);
#                 ctx.stroke();
#             }}
#         }}

#         function updateHUD(idx) {{
#             if (N === 0) return;
#             const t = D.ts[idx];
#             const utts = D.utterances || [];
#             const activeIdx = utts.findIndex(u => t >= u.start && t <= u.end);
#             const active = activeIdx >= 0 ? utts[activeIdx] : null;
#             if (hudUtt) {{
#                 hudUtt.textContent = active ? `[${{active.start.toFixed(1)}}s–${{active.end.toFixed(1)}}s] ${{active.text}}` : "（無発話 / Silent）";
#                 hudUtt.style.borderLeftColor = active ? "#2ecc71" : "#6c757d";
#             }}
#             utts.forEach((_, i) => {{
#                 const row = document.getElementById(`tx_row_${{i}}`);
#                 if (!row) return;
#                 const isAct = i === activeIdx;
#                 row.style.background = isAct ? "rgba(46, 204, 113, 0.22)" : "rgba(255, 255, 255, 0.02)";
#                 row.style.borderLeftColor = isAct ? "#2ecc71" : "transparent";
#                 if (isAct) {{
#                     row.scrollIntoView({{ block: "nearest", behavior: "smooth" }});
#                 }}
#             }});
#             drawWaveAndTimeline(t, active);
#         }}

#         function renderFrame(idx) {{
#             if (N === 0) return;
#             lastRenderedIdx = idx;
#             const slice = getWindowSlice(idx);
#             povView.updateFrame(idx, slice);
#             ctrlView.updateFrame(idx, slice);
#             updateHUD(idx);
#         }}

#         if (rngGain) {{
#             rngGain.oninput = () => renderFrame(curIdx);
#         }}

#         if (audio) {{
#             audio.pause();
#             audio.playbackRate = speedMult;
#             audio.currentTime = simTime;
#             audio.addEventListener("play", () => {{
#                 if (syncingAudio) return;
#                 isPlaying = true;
#                 lastWall = performance.now();
#                 syncPlayLabel();
#             }});
#             audio.addEventListener("pause", () => {{
#                 if (syncingAudio) return;
#                 isPlaying = false;
#                 syncPlayLabel();
#             }});
#             audio.addEventListener("seeked", () => {{
#                 simTime = audio.currentTime || 0.0;
#                 curIdx = 0;
#                 while (curIdx < N - 1 && D.ts[curIdx + 1] <= simTime) curIdx++;
#                 renderFrame(curIdx);
#             }});
#         }}

#         btnPlay.onclick = () => {{
#             isPlaying = !isPlaying;
#             lastWall = performance.now();
#             syncPlayLabel();
#             if (audio) {{
#                 syncingAudio = true;
#                 try {{
#                     if (isPlaying) {{
#                         audio.playbackRate = speedMult;
#                         audio.currentTime = simTime;
#                         audio.play().catch(() => {{}});
#                     }} else {{
#                         audio.pause();
#                     }}
#                 }} finally {{
#                     setTimeout(() => {{ syncingAudio = false; }}, 50);
#                 }}
#             }}
#         }};

#         btnRestart.onclick = () => {{
#             isPlaying = false;
#             curIdx = 0;
#             simTime = N > 0 ? D.ts[0] : 0.0;
#             syncPlayLabel();
#             if (audio) {{
#                 syncingAudio = true;
#                 try {{
#                     audio.pause();
#                     audio.currentTime = simTime;
#                 }} finally {{
#                     setTimeout(() => {{ syncingAudio = false; }}, 50);
#                 }}
#             }}
#             renderFrame(curIdx);
#         }};

#         btnResetPov.onclick = () => {{
#             chkPov.checked = false;
#             povView.resetAngle();
#         }};

#         btnResetCtrl.onclick = () => {{
#             ctrlView.resetAngle();
#         }};

#         chkPov.onchange = () => {{
#             povView.setPovLocked(chkPov.checked, curIdx);
#         }};

#         renderFrame(curIdx);
#         syncPlayLabel();

#         function animate(now) {{
#             if (isPlaying && N > 1) {{
#                 if (audio && !audio.paused && !audio.ended) {{
#                     audio.playbackRate = speedMult;
#                     simTime = audio.currentTime;
#                 }} else {{
#                     simTime += ((now - lastWall) / 1000.0) * speedMult;
#                 }}
#                 lastWall = now;
#                 let nextIdx = curIdx;
#                 while (nextIdx < N - 1 && D.ts[nextIdx + 1] <= simTime) nextIdx++;
#                 if (nextIdx !== curIdx || lastRenderedIdx === -1) {{
#                     curIdx = nextIdx;
#                     renderFrame(curIdx);
#                 }}
#                 if (curIdx >= N - 1) {{
#                     isPlaying = false;
#                     syncPlayLabel();
#                     if (audio) {{
#                         syncingAudio = true;
#                         audio.pause();
#                         setTimeout(() => {{ syncingAudio = false; }}, 50);
#                     }}
#                 }}
#             }} else {{
#                 lastWall = now;
#             }}
#             povView.render();
#             ctrlView.render();
#             requestAnimationFrame(animate);
#         }}
#         requestAnimationFrame(animate);
#     </script>
#     """
#     components.html(html, height=card_height)


# def render_realtime_synced_player(
#     verts: np.ndarray,
#     faces: np.ndarray,
#     vertex_colors: Optional[List[str]],
#     full_pts: np.ndarray,
#     eye_orig_pts: np.ndarray,
#     timestamps: np.ndarray,
#     speeds: np.ndarray,
#     ang_vels: np.ndarray,
#     fixations: np.ndarray,
#     utterances: List[Dict[str, Any]],
#     audio_path: str = "",
#     win_mode: str = "Time Window (s)",
#     win_sec: float = 0.5,
#     win_pts: int = 5,
#     follow_pov: bool = False,
#     show_eye_ray: bool = True,
#     start_idx: int = 0,
#     pred_pts: Optional[np.ndarray] = None,
#     surf_pts: Optional[np.ndarray] = None,
#     auto_play: bool = False,
#     compact_visitor_hud: bool = False,
#     player_key: str = "default_player",
#     uv_tex_data: Optional[Dict[str, Any]] = None,
#     playback_speed: float = 1.0,
#     show_transport_bar: bool = True,
#     view_title: str = "",
#     card_height: Optional[int] = None,
#     info_badge: str = "",
# ) -> None:
#     """Single-pane Three.js WebGL 3D gaze & utterance player with legend & info strip."""
#     payload, _, _ = _build_player_payload(
#         verts=verts,
#         faces=faces,
#         vertex_colors=vertex_colors,
#         full_pts=full_pts,
#         eye_orig_pts=eye_orig_pts,
#         timestamps=timestamps,
#         speeds=speeds,
#         ang_vels=ang_vels,
#         fixations=fixations,
#         utterances=utterances,
#         win_mode=win_mode,
#         win_sec=win_sec,
#         win_pts=win_pts,
#         show_eye_ray=show_eye_ray,
#         start_idx=start_idx,
#         pred_pts=pred_pts,
#         surf_pts=surf_pts,
#         playback_speed=playback_speed,
#         unrolled_mesh=uv_tex_data,
#         info_badge=info_badge,
#     )
#     payload["followPov"] = bool(follow_pov)
#     payload["autoPlay"] = bool(auto_play)
#     json_blob = json.dumps(payload, ensure_ascii=False)

#     p = Path(audio_path) if audio_path else Path("")
#     has_audio = bool(audio_path and p.exists() and show_transport_bar)
#     mime, b64_audio = encode_audio_base64(str(p)) if has_audio else ("audio/wav", "")
#     audio_tag = (
#         f'<audio id="rt_audio" preload="auto" style="display:none;"><source src="data:{mime};base64,{b64_audio}" type="{mime}"></audio>'
#         if has_audio
#         else ""
#     )
#     stats_display = "display:none;" if compact_visitor_hud else ""
#     total_h = card_height if card_height is not None else (560 if compact_visitor_hud else 720)
#     canvas_h = max(240, total_h - (142 if show_transport_bar else 104))
#     safe_key = "".join(ch if ch.isalnum() else "_" for ch in player_key)

#     has_pred_py = bool(pred_pts is not None and len(pred_pts) > 0)
#     pred_legend_item = (
#         '<span><span style="display:inline-block;width:12px;height:3px;background:#2ecc71;vertical-align:middle;margin-right:4px;"></span>Pred Rollout</span>'
#         if has_pred_py
#         else ""
#     )
#     badge_html = (
#         f'<span style="color:#90e0ef;font-weight:bold;margin-left:8px;">{info_badge}</span>'
#         if info_badge
#         else ""
#     )

#     html = f"""
#     <div id="wrap_{safe_key}" style="box-sizing: border-box; height: {total_h}px; width: 100%; font-family: sans-serif; color: #eee; background: #161920; padding: 10px; border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; gap: 6px;">
#         <div style="display:flex; gap:6px; align-items:center; height:32px; flex-wrap:nowrap;">
#             <button id="btn_play" style="background:#e63946;color:white;border:none;padding:5px 11px;border-radius:5px;font-weight:bold;cursor:pointer;font-size:12px;">▶ Play</button>
#             <button id="btn_restart" style="background:#2b2d42;color:white;border:1px solid #555;padding:5px 9px;border-radius:5px;cursor:pointer;font-size:12px;">↺ Reset</button>
#             <button id="btn_reset_cam" style="background:#2b2d42;color:white;border:1px solid #555;padding:5px 9px;border-radius:5px;cursor:pointer;font-size:12px;">Reset Angle</button>
#             <label style="font-size:11px;cursor:pointer;"><input type="checkbox" id="chk_pov" {"checked" if follow_pov else ""}> POV Lock</label>
#             <span id="hud_stats" style="{stats_display}font-size:12px;margin-left:auto;color:#ffd166;font-weight:bold;"></span>
#         </div>
#         {audio_tag}
#         <div id="hud_utt" style="height:26px;line-height:26px;padding:0 10px;background:#1f2430;border-left:4px solid #06d6a0;border-radius:4px;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"></div>
#         <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:11px;color:#cbd5e1;background:#10131a;padding:5px 10px;border-radius:5px;flex-wrap:wrap;">
#             <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
#                 <span><span style="display:inline-block;width:12px;height:3px;background:#e63946;vertical-align:middle;margin-right:4px;"></span>GT Gaze Trail</span>
#                 {pred_legend_item}
#                 <span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#ffff00;display:inline-block;vertical-align:middle;margin-right:4px;"></span>Active Gaze</span>
#                 <span><span style="display:inline-block;width:12px;height:2px;background:#00f5d4;vertical-align:middle;margin-right:4px;"></span>Eye Ray</span>
#                 <span>Drag to orbit · Scroll to zoom</span>
#             </div>
#             <div>{badge_html}</div>
#         </div>
#         <div id="three_mount" style="height:{canvas_h}px;width:100%;border-radius:6px;overflow:hidden;cursor:grab;background:#161920;"></div>
#     </div>

#     <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
#     <script>
#         {_THREE_SCENE_HELPER_JS}

#         const D = {json_blob};
#         const N = D.ts.length;
#         const R = D.boxR;
#         const anc = D.meshCenter;
#         const speedMult = Math.max(0.05, Number(D.playbackSpeed || 1.0));

#         let curIdx = Math.min(Math.max(0, D.startIdx), Math.max(0, N - 1));
#         let isPlaying = Boolean(D.autoPlay) && N > 1;
#         let simTime = N > 0 ? D.ts[curIdx] : 0.0;
#         let lastWall = performance.now();
#         let lastRenderedIdx = -1;
#         let syncingAudio = false;

#         const audio = document.getElementById("rt_audio");
#         const btnPlay = document.getElementById("btn_play");
#         const btnRestart = document.getElementById("btn_restart");
#         const btnResetCam = document.getElementById("btn_reset_cam");
#         const chkPov = document.getElementById("chk_pov");
#         const hudStats = document.getElementById("hud_stats");
#         const hudUtt = document.getElementById("hud_utt");

#         const view = createSceneBundle(document.getElementById("three_mount"), R, anc, D, Boolean(D.followPov), {canvas_h});

#         function syncPlayLabel() {{
#             btnPlay.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
#         }}

#         function getWindowSlice(idx) {{
#             if (D.winMode === "Gaze Points (frames)") {{
#                 const span = Math.max(1, Math.min(5, D.winPts || 5));
#                 return [Math.max(0, idx - span + 1), idx + 1];
#             }}
#             const tStart = D.ts[idx] - D.winSec;
#             let s = idx;
#             while (s > 0 && D.ts[s - 1] >= tStart) s--;
#             return [s, idx + 1];
#         }}

#         function updateHUD(idx) {{
#             if (N === 0) return;
#             const t = D.ts[idx];
#             const stateStr = D.fix[idx] ? "FIXATION" : "SACCADE";
#             hudStats.textContent = `t = ${{t.toFixed(2)}}s (${{speedMult.toFixed(2)}}x) | Speed: ${{D.speed[idx].toFixed(1)}} mm/s | ${{stateStr}}`;
#             const active = (D.utterances || []).find(u => t >= u.start && t <= u.end);
#             hudUtt.textContent = active ? `[${{active.start.toFixed(1)}}s-${{active.end.toFixed(1)}}s] ${{active.text}}` : "（無発話 / Silent）";
#         }}

#         function renderFrame(idx) {{
#             if (N === 0) return;
#             lastRenderedIdx = idx;
#             view.updateFrame(idx, getWindowSlice(idx));
#             updateHUD(idx);
#         }}

#         if (audio) {{
#             audio.pause();
#             audio.playbackRate = speedMult;
#             audio.currentTime = simTime;
#             audio.addEventListener("play", () => {{
#                 if (syncingAudio) return;
#                 isPlaying = true;
#                 lastWall = performance.now();
#                 syncPlayLabel();
#             }});
#             audio.addEventListener("pause", () => {{
#                 if (syncingAudio) return;
#                 isPlaying = false;
#                 syncPlayLabel();
#             }});
#             audio.addEventListener("seeked", () => {{
#                 simTime = audio.currentTime || 0.0;
#                 curIdx = 0;
#                 while (curIdx < N - 1 && D.ts[curIdx + 1] <= simTime) curIdx++;
#                 renderFrame(curIdx);
#             }});
#         }}

#         btnPlay.onclick = () => {{
#             isPlaying = !isPlaying;
#             lastWall = performance.now();
#             syncPlayLabel();
#             if (audio) {{
#                 syncingAudio = true;
#                 try {{
#                     if (isPlaying) {{
#                         audio.playbackRate = speedMult;
#                         audio.currentTime = simTime;
#                         audio.play().catch(() => {{}});
#                     }} else {{
#                         audio.pause();
#                     }}
#                 }} finally {{
#                     setTimeout(() => {{ syncingAudio = false; }}, 50);
#                 }}
#             }}
#         }};

#         btnRestart.onclick = () => {{
#             isPlaying = false;
#             curIdx = 0;
#             simTime = N > 0 ? D.ts[0] : 0.0;
#             syncPlayLabel();
#             if (audio) {{
#                 syncingAudio = true;
#                 try {{
#                     audio.pause();
#                     audio.currentTime = simTime;
#                 }} finally {{
#                     setTimeout(() => {{ syncingAudio = false; }}, 50);
#                 }}
#             }}
#             renderFrame(curIdx);
#         }};

#         btnResetCam.onclick = () => {{
#             chkPov.checked = false;
#             view.resetAngle();
#         }};

#         chkPov.onchange = () => {{
#             view.setPovLocked(chkPov.checked, curIdx);
#         }};

#         renderFrame(curIdx);
#         syncPlayLabel();

#         function animate(now) {{
#             if (isPlaying && N > 1) {{
#                 if (audio && !audio.paused && !audio.ended) {{
#                     audio.playbackRate = speedMult;
#                     simTime = audio.currentTime;
#                 }} else {{
#                     simTime += ((now - lastWall) / 1000.0) * speedMult;
#                 }}
#                 lastWall = now;
#                 let nextIdx = curIdx;
#                 while (nextIdx < N - 1 && D.ts[nextIdx + 1] <= simTime) nextIdx++;
#                 if (nextIdx !== curIdx || lastRenderedIdx === -1) {{
#                     curIdx = nextIdx;
#                     renderFrame(curIdx);
#                 }}
#                 if (curIdx >= N - 1) {{
#                     isPlaying = false;
#                     syncPlayLabel();
#                     if (audio) {{
#                         syncingAudio = true;
#                         audio.pause();
#                         setTimeout(() => {{ syncingAudio = false; }}, 50);
#                     }}
#                 }}
#             }} else {{
#                 lastWall = now;
#             }}
#             view.render();
#             requestAnimationFrame(animate);
#         }}
#         requestAnimationFrame(animate);
#     </script>
#     """
#     components.html(html, height=total_h)


# def render_gaze_progressive_3d_replay(
#     replay_3d: Dict[str, Any],
#     combo_id: str,
#     utterances: List[Dict[str, Any]],
#     upright_z_up: bool = True,
#     steps: Optional[List[Dict[str, Any]]] = None,
#     target_hz: float = 30.0,
#     audio_path: str = "",
#     key_salt: str = "",
# ) -> None:
#     pred_raw = np.asarray(replay_3d.get("pred_pos_mm", []), dtype=np.float32)
#     gt_raw = np.asarray(replay_3d.get("gt_pos_mm", []), dtype=np.float32)
#     if len(pred_raw) == 0 or len(gt_raw) == 0:
#         st.info("No 3D rollout coordinates found in this replay payload.")
#         return
#     n_anim = min(len(pred_raw), len(gt_raw))

#     # FIX: exporter already writes upright coords (upright_z_up=True) -> don't rotate twice.
#     already_up = bool(replay_3d.get("upright_z_up", False))

#     def _tf(arr: Any) -> np.ndarray:
#         a = np.asarray(arr, dtype=np.float32)
#         if already_up or not upright_z_up or a.size == 0:
#             return a
#         return apply_up_axis_transform(a, upright_z_up=True)

#     pred_xyz = _tf(pred_raw[:n_anim])
#     gt_xyz = _tf(gt_raw[:n_anim])

#     # FIX: exporter's key is eye_orig_mm (keep old keys as fallback for smoke payloads).
#     eye_raw = (
#         replay_3d.get("eye_orig_mm")
#         or replay_3d.get("eye_pos_mm")
#         or replay_3d.get("eye_origin_mm")
#     )
#     if eye_raw is not None and len(eye_raw) > 0:
#         eye_arr = np.asarray(eye_raw, dtype=np.float32)
#         if len(eye_arr) < n_anim:
#             eye_arr = np.vstack([eye_arr, np.repeat(eye_arr[-1:], n_anim - len(eye_arr), axis=0)])
#         eye_xyz = _tf(eye_arr[:n_anim])
#     else:
#         eye_xyz = gt_xyz + np.array([0.0, -450.0, 220.0], dtype=np.float32)

#     surf_raw = replay_3d.get("object_surface_mm")
#     surf_xyz = _tf(surf_raw) if surf_raw else None

#     mesh_dict = replay_3d.get("full_mesh") or {}
#     m_verts_raw = np.asarray(mesh_dict.get("verts", []), dtype=np.float32)
#     m_verts = _tf(m_verts_raw) if len(m_verts_raw) > 0 else np.empty((0, 3), dtype=np.float32)
#     m_faces = np.asarray(mesh_dict.get("faces", []), dtype=np.int32) if len(m_verts) > 0 else np.empty((0, 3), dtype=np.int32)
#     m_vcolors = mesh_dict.get("vertex_colors") or None

#     # FIX: uniform 30 Hz absolute timestamps from the per-step table,
#     # not the strided progressive_segments (which desynced the timeline).
#     hz = float(target_hz or 30.0)
#     steps = steps or []
#     prog_segs = replay_3d.get("progressive_segments", [])
#     if len(steps) >= n_anim:
#         ts_arr = np.asarray(
#             [float(s.get("timestamp_sec", i / hz)) for i, s in enumerate(steps[:n_anim])],
#             dtype=np.float32,
#         )
#     elif len(prog_segs) >= n_anim:
#         ts_arr = np.asarray(
#             [float(s.get("timestamp_sec", i / hz)) for i, s in enumerate(prog_segs[:n_anim])],
#             dtype=np.float32,
#         )
#     else:
#         t0 = 0.0
#         if steps:
#             t0 = float(steps[0].get("timestamp_sec", 0.0)) - float(steps[0].get("t_offset_sec", 0.0))
#         ts_arr = (t0 + np.arange(n_anim, dtype=np.float32) / hz).astype(np.float32)

#     # Real HUD telemetry instead of constants.
#     gt_fix = np.asarray(replay_3d.get("gt_fix", []), dtype=np.float32)
#     fixations = (gt_fix[:n_anim] >= 0.5).astype(int) if len(gt_fix) >= n_anim else np.ones(n_anim, dtype=int)
#     speeds = np.zeros(n_anim, dtype=np.float32)
#     if n_anim > 1:
#         speeds[1:] = np.linalg.norm(np.diff(gt_xyz, axis=0), axis=1) * hz

#     suffix = f"{key_salt}_{combo_id}" if key_salt else combo_id
#     render_utterance_timeline(utterances=utterances, current_t=None, chart_key=f"utt_tl_prog_{suffix}")
#     if utterances:
#         with st.expander(f"Utterance Transcripts ({len(utterances)})", expanded=False):
#             for idx, u in enumerate(utterances):
#                 u_s = float(u.get("start", 0.0))
#                 u_e = float(u.get("end", 0.0))
#                 u_txt = str(u.get("text", "")).strip()
#                 st.markdown(f"**U{u.get('id', idx)}** `[{u_s:.1f}s – {u_e:.1f}s]` — {u_txt}")

#     render_realtime_synced_player(
#         verts=m_verts,
#         faces=m_faces,
#         vertex_colors=m_vcolors,
#         full_pts=gt_xyz,
#         eye_orig_pts=eye_xyz,
#         timestamps=ts_arr,
#         speeds=speeds,
#         ang_vels=np.zeros(n_anim, dtype=np.float32),
#         fixations=fixations,
#         utterances=utterances,
#         audio_path=audio_path,
#         win_mode="Time Window (s)",
#         win_sec=1.5,
#         win_pts=5,
#         follow_pov=False,
#         show_eye_ray=True,
#         start_idx=0,
#         pred_pts=pred_xyz,
#         surf_pts=surf_xyz,
#         auto_play=False,
#         compact_visitor_hud=False,
#         player_key=f"prog_{suffix}",
#         uv_tex_data=replay_3d.get("unrolled_mesh"),
#         playback_speed=1.0,
#         info_badge=f"Combo: {combo_id} | Steps: {n_anim} | {hz:.0f} Hz",
#     )


# def render_full_replay_dashboard(replay_root: Path = Path("replay_bundles")) -> None:
#     st.subheader("Full Model × Rollout Replay & Evaluation")
#     if not replay_root.exists():
#         st.info(f"No replay bundles found at `{replay_root}`. Run `./scripts/run_all_train_eval_replay.sh` first.")
#         return

#     candidates = []
#     for p in sorted(replay_root.iterdir(), reverse=True):
#         if not p.is_dir():
#             continue
#         has_manifest = (p / "manifest.json").exists()
#         n_replays = len(list((p / "replays").glob("*.json"))) if (p / "replays").is_dir() else 0
#         if has_manifest or n_replays > 0 or (p / "summary_table.json").exists():
#             candidates.append((p, has_manifest, n_replays))
#     if not candidates:
#         st.warning(f"No replay bundles (complete or in-progress) found in `{replay_root}`.")
#         return

#     name_to_label = {
#         p.name: f"{p.name}  ·  {'✅ complete' if hm else f'⏳ in progress ({nr} replays)'}"
#         for p, hm, nr in candidates
#     }
#     names = list(name_to_label.keys())
#     if st.session_state.get("replay_bundle_choice") not in names:
#         st.session_state["replay_bundle_choice"] = names[0]

#     c_sel, c_ref = st.columns([4, 1])
#     with c_sel:
#         chosen_name = st.selectbox(
#             "Replay Bundle", names,
#             format_func=lambda n: name_to_label[n],
#             key="replay_bundle_choice",
#         )
#     with c_ref:
#         st.write("")
#         if st.button("🔄 Refresh", use_container_width=True, key="replay_refresh_btn"):
#             st.rerun()

#     run_dir, has_manifest, _ = next(c for c in candidates if c[0].name == chosen_name)
#     manifest_meta = load_json_safe(run_dir / "manifest.json", {})
#     if not has_manifest:
#         st.info("⏳ Run in progress — replays appear as each model/dropout combo finishes. Click **Refresh** to update.")

#     replay_files = sorted((run_dir / "replays").glob("*.json"))
#     combos = []
#     for f in replay_files:
#         parts = f.stem.split("__")
#         if len(parts) == 3:
#             combos.append((parts[0], parts[1], parts[2]))
#     if not combos:
#         st.warning("No replay JSONs written yet — the first combination is still training.")
#         return

#     # Keys include the bundle + parent selections so cascading filters never reuse a
#     # stale value and never collide with the smoke-test tab's identical selectboxes.
#     sel1, sel2, sel3 = st.columns(3)
#     models = sorted({c[0] for c in combos})
#     with sel1:
#         chosen_model = st.selectbox("Model", models, index=0, key="replay_model")

#     drops = sorted({c[1] for c in combos if c[0] == chosen_model})
#     if st.session_state.get("replay_drop") not in drops:
#         st.session_state["replay_drop"] = drops[0]
#     with sel2:
#         chosen_drop = st.selectbox("Dropout Mode", drops, key="replay_drop")

#     rolls = sorted({c[2] for c in combos if c[0] == chosen_model and c[1] == chosen_drop})
#     if st.session_state.get("replay_roll") not in rolls:
#         st.session_state["replay_roll"] = rolls[0]
#     with sel3:
#         chosen_roll = st.selectbox("Rollout Mode", rolls, key="replay_roll")

#     combo_id = f"{chosen_model}__{chosen_drop}__{chosen_roll}"
#     st.caption(f"Loaded combo: `{combo_id}`")   # <- verify the loaded file matches your selection
#     detail = load_json_safe(run_dir / "replays" / f"{combo_id}.json", {})
#     if not detail:
#         st.warning(f"Replay JSON not found for `{combo_id}`.")
#         return

#     tab_3d, tab_bench, tab_steps = st.tabs(["3D Replay & Utterances", "Benchmark Table", "Step Telemetry"])

#     with tab_3d:
#         txt_head = detail.get("text_head", {})
#         mets = detail.get("metrics", {})
#         m1, m2, m3, m4, m5 = st.columns(5)
#         m1.metric("Predicted Text", str(txt_head.get("predicted_text", "N/A")))
#         sim = txt_head.get("cosine_similarity")
#         m2.metric("Cosine Sim", f"{float(sim):.4f}" if sim is not None else "N/A")
#         m3.metric("FDE 0.50s (mm)", str(mets.get("fde_0.50s_mm", "N/A")))
#         m4.metric("Loss", str(detail.get("loss", "N/A")))
#         m5.metric("Best Epoch", str(detail.get("best_epoch", "N/A")))
#         st.caption(f"Session: `{detail.get('session_key', 'N/A')}` · weights: `{detail.get('weights_source', 'N/A')}`")

#         audio_path = _resolve_replay_audio(
#             str(detail.get("session_key", "")), str(manifest_meta.get("version", "v1"))
#         )
#         render_gaze_progressive_3d_replay(
#             replay_3d=detail.get("replay_3d", {}),
#             combo_id=combo_id,
#             utterances=detail.get("utterances", []),
#             steps=detail.get("steps", []),
#             target_hz=float(detail.get("target_hz", 30.0)),
#             audio_path=audio_path,
#             upright_z_up=True,
#             key_salt="replay",
#         )

#     with tab_bench:
#         summary_rows = load_json_safe(run_dir / "summary_table.json", [])
#         if summary_rows:
#             st.dataframe(pd.DataFrame(summary_rows), width="stretch")
#         else:
#             st.caption("`summary_table.json` is written when the full run completes. This combo's metrics meanwhile:")
#             st.json(detail.get("metrics", {}))
#             st.write({k: detail.get(k) for k in
#                       ("best_epoch", "best_val_score", "best_val_fde_1.00s_mm",
#                        "val_monitor_metric", "val_source", "loss")})

#     with tab_steps:
#         steps = detail.get("steps", [])
#         if steps:
#             st.dataframe(pd.DataFrame(steps), width="stretch", height=280)
#         else:
#             st.info("No step telemetry in this replay.")

import base64
import html as html_lib
import io
import json
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import trimesh

from dashboard.geometry_view import apply_up_axis_transform
from dashboard.waveform_editor import encode_audio_base64


def load_json_safe(path: Path, default: Any = None) -> Any:
    if path is None:
        return {} if default is None else default
    p = Path(path)
    if not p.exists():
        return {} if default is None else default
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {} if default is None else default


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str, mtime_ns: int) -> Any:
    return load_json_safe(Path(path_str), {})


def _read_json_fast(path: Path, default: Any = None) -> Any:
    if path is None:
        return {} if default is None else default
    p = Path(path)
    if not p.exists():
        return {} if default is None else default
    try:
        st_stat = p.stat()
        return _load_json_cached(str(p.resolve()), st_stat.st_mtime_ns)
    except Exception:
        return load_json_safe(p, {} if default is None else default)


def _extract_model_utterances(
    detail: Optional[Dict[str, Any]],
    replay_3d: Optional[Dict[str, Any]],
) -> List[str]:
    d = detail or {}
    r = replay_3d or {}
    txt_head = d.get("text_head") or r.get("text_head") or {}

    out: List[str] = []
    seen = set()

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple)):
            for item in val:
                _add(item)
            return
        s = str(val).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)

    _add(txt_head.get("generated_texts"))
    for key, tag in (("texts_resampler", "resampler"), ("texts_flow", "flow")):
        for s in (txt_head.get(key) or []):
            s = str(s).strip()
            if s:
                _add(f"[{tag}] {s}")
    for cand in (
        txt_head.get("predicted_text"),
        txt_head.get("utterance"),
        txt_head.get("text"),
        d.get("predicted_utterance"),
        d.get("model_utterance"),
        r.get("predicted_utterance"),
        r.get("model_utterance"),
    ):
        _add(cand)

    return out


def _extract_model_utterance(
    detail: Optional[Dict[str, Any]],
    replay_3d: Optional[Dict[str, Any]],
) -> str:
    utts = _extract_model_utterances(detail, replay_3d)
    return utts[0] if utts else ""


@st.cache_data(show_spinner=False)
def _resolve_replay_audio(session_key: str, version: str) -> str:
    if not session_key:
        return ""
    try:
        from config import KinematicsConfig

        root = Path(__file__).resolve().parent.parent / "data" / "processed"
        versions = [version] + [v for v in ("v1", "v2", "raw") if v != version]
        for ver in versions:
            cfg = KinematicsConfig(dataset_version=ver, processed_root=root)
            if not cfg.manifest_path.exists():
                continue
            mdf = pd.read_parquet(cfg.manifest_path)
            row = mdf[mdf["session_key"].astype(str) == session_key]
            if len(row) == 0:
                continue
            ap = str(row.iloc[0].get("raw_audio_path", "") or "")
            if ap and Path(ap).exists() and Path(ap).stat().st_size < 60_000_000:
                return ap
            gp = str(row.iloc[0].get("raw_gaze_path", "") or "")
            if gp:
                for ext in (".wav", ".mp3", ".m4a", ".mp4"):
                    for cand in sorted(Path(gp).parent.glob(f"*{ext}")):
                        if cand.stat().st_size < 60_000_000:
                            return str(cand)
            break
    except Exception:
        pass
    return ""


def render_utterance_timeline(
    utterances: List[Dict[str, Any]],
    current_t: Optional[float] = None,
    chart_key: str = "utterance_timeline_default",
    model_utterance: str = "",
    model_utterances: Optional[List[str]] = None,
) -> None:
    clean_model_utts: List[str] = []
    seen = set()
    for item in (model_utterances or []):
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            clean_model_utts.append(s)
    fallback_single = str(model_utterance or "").strip()
    if fallback_single and fallback_single not in seen:
        seen.add(fallback_single)
        clean_model_utts.insert(0, fallback_single)

    if not utterances and not clean_model_utts:
        return

    if clean_model_utts:
        items_html = "".join(
            f"<li style='margin:2px 0;'>{html_lib.escape(txt)}</li>"
            for txt in clean_model_utts
        )
        st.markdown(
            f"<div style='padding:7px 11px; margin-bottom:8px; border-left:4px solid #22c55e; "
            f"background:#112218; color:#dcfce7; font-size:0.90rem; border-radius:4px;'>"
            f"<strong>Model Generated Texts ({len(clean_model_utts)}):</strong>"
            f"<ul style='margin:4px 0 0 18px; padding:0;'>{items_html}</ul></div>",
            unsafe_allow_html=True,
        )

    ordered = sorted(utterances or [], key=lambda u: float(u.get("start", 0.0)))
    fig_tl = go.Figure()
    y_labels: List[str] = []

    max_end = max([float(u.get("end", 0.0)) for u in ordered] + [1.0])
    if clean_model_utts:
        hover_all = "<br>".join(f"• {html_lib.escape(t)}" for t in clean_model_utts)
        for m_idx, m_txt in enumerate(clean_model_utts):
            m_label = f"Model Out #{m_idx + 1}" if len(clean_model_utts) > 1 else "Model Out"
            y_labels.append(m_label)
            fig_tl.add_trace(
                go.Scatter(
                    x=[0.0, max_end],
                    y=[m_label, m_label],
                    mode="lines+markers",
                    name=m_label,
                    line=dict(width=6, color="#22c55e"),
                    marker=dict(size=6, color="#22c55e"),
                    hovertemplate=(
                        f"<b>#{m_idx + 1}:</b> {html_lib.escape(m_txt)}"
                        f"<br><br><b>All Generated Texts:</b><br>{hover_all}<extra></extra>"
                    ),
                )
            )

    for idx, u in enumerate(ordered):
        u_s = float(u.get("start", 0.0))
        u_e = float(u.get("end", u_s + 0.5))
        txt = str(u.get("text", ""))
        label = f"U{u.get('id', idx)} ({u_s:.0f}s)"
        y_labels.append(label)
        is_active = current_t is not None and (u_s - 0.5) <= current_t <= (u_e + 0.5)
        color = "#2ecc71" if is_active else "#f39c12"
        fig_tl.add_trace(
            go.Scatter(
                x=[u_s, u_e],
                y=[label, label],
                mode="lines+markers",
                name=label,
                line=dict(width=9 if is_active else 6, color=color),
                marker=dict(size=6, color=color),
                hovertemplate=f"<b>{html_lib.escape(txt)}</b><br>{u_s:.1f}s – {u_e:.1f}s<extra></extra>",
            )
        )
    if current_t is not None:
        fig_tl.add_vline(x=current_t, line_width=2, line_dash="dash", line_color="#e74c3c")
    fig_tl.update_layout(
        template="plotly_dark",
        height=max(180, 42 + 28 * len(y_labels)),
        margin=dict(l=110, r=15, t=24, b=20),
        title="Utterance Timeline (s)",
        xaxis=dict(title="Time (s)", showgrid=False),
        yaxis=dict(
            showgrid=False,
            categoryorder="array",
            categoryarray=list(reversed(y_labels)),
            tickfont=dict(size=11),
        ),
        showlegend=False,
    )
    st.plotly_chart(fig_tl, use_container_width=True, key=chart_key)


def _compute_audio_peaks(audio_path: str, max_bins: int = 400) -> List[float]:
    if not audio_path:
        return []
    p = Path(audio_path)
    if not p.exists():
        return []
    try:
        import soundfile as sf

        data, _ = sf.read(str(p), always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if arr.size == 0:
            return []
        peak_val = float(np.max(np.abs(arr)))
        if peak_val > 1e-8:
            arr = arr / peak_val
        bins = np.array_split(np.abs(arr), min(max_bins, len(arr)))
        return [round(float(np.max(b)), 3) for b in bins if len(b) > 0]
    except Exception:
        pass
    try:
        with wave.open(str(p), "rb") as wf:
            n_frames = wf.getnframes()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            if n_frames <= 0:
                return []
            raw = wf.readframes(n_frames)
            dtype = np.int16 if sw == 2 else (np.uint8 if sw == 1 else np.int32)
            arr = np.frombuffer(raw, dtype=dtype).astype(np.float32)
            if n_ch > 1:
                arr = arr.reshape(-1, n_ch).mean(axis=1)
            peak_val = float(np.max(np.abs(arr))) if len(arr) > 0 else 1.0
            if peak_val > 0:
                arr = arr / peak_val
            bins = np.array_split(np.abs(arr), min(max_bins, len(arr)))
            return [round(float(np.max(b)), 3) for b in bins if len(b) > 0]
    except Exception:
        return []


def _srgb_to_linear_arr(srgb: np.ndarray) -> np.ndarray:
    c = np.clip(srgb.astype(np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb_hex_to_linear_rgb_flat(hex_list: Optional[List[str]], count: int) -> List[float]:
    if not hex_list or len(hex_list) != count:
        return []
    out: List[float] = []
    for h in hex_list:
        s = str(h).strip()
        r = g = b = None
        if s.startswith("#") and len(s) == 7:
            r, g, b = int(s[1:3], 16) / 255.0, int(s[3:5], 16) / 255.0, int(s[5:7], 16) / 255.0
        elif s.lower().startswith("rgb(") and s.endswith(")"):
            parts = [p.strip() for p in s[4:-1].split(",")]
            if len(parts) == 3:
                r, g, b = float(parts[0]) / 255.0, float(parts[1]) / 255.0, float(parts[2]) / 255.0
        if r is not None and g is not None and b is not None:
            c_lin = _srgb_to_linear_arr(np.array([r, g, b], dtype=np.float32))
            out.extend([float(c_lin[0]), float(c_lin[1]), float(c_lin[2])])
        else:
            out.extend([0.55, 0.48, 0.39])
    return out


def _find_pil_image(mesh: trimesh.Trimesh, loaded_obj: Any, mesh_path: Path) -> Any:
    visual = getattr(mesh, "visual", None)
    mat = getattr(visual, "material", None) if visual is not None else None
    for attr in ("image", "baseColorTexture", "emissiveTexture"):
        candidate = getattr(mat, attr, None) if mat is not None else None
        if candidate is not None and hasattr(candidate, "save"):
            return candidate
        if candidate is not None and hasattr(candidate, "image") and hasattr(candidate.image, "save"):
            return candidate.image

    if isinstance(loaded_obj, trimesh.Scene):
        for g in loaded_obj.geometry.values():
            g_mat = getattr(getattr(g, "visual", None), "material", None)
            for attr in ("image", "baseColorTexture"):
                cand = getattr(g_mat, attr, None) if g_mat is not None else None
                if cand is not None and hasattr(cand, "save"):
                    return cand

    mtl_path = mesh_path.with_suffix(".mtl")
    if mtl_path.exists():
        try:
            for line in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0].lower() == "map_kd":
                    tex_file = (mtl_path.parent / parts[-1]).resolve()
                    if tex_file.exists():
                        from PIL import Image

                        return Image.open(tex_file)
        except Exception:
            pass

    for candidate_name in [
        f"{mesh_path.stem}.png",
        f"{mesh_path.stem}.jpg",
        f"{mesh_path.stem}.jpeg",
        "texture.png",
        "material_0.png",
    ]:
        for cand_path in [mesh_path.parent / candidate_name, mesh_path.parent.parent / candidate_name]:
            if cand_path.exists():
                try:
                    from PIL import Image

                    return Image.open(cand_path)
                except Exception:
                    pass
    return None


def extract_unrolled_textured_mesh(
    mesh_path: str,
    upright_z_up: bool = True,
    max_faces: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    if not mesh_path:
        return None
    p = Path(mesh_path)
    if not p.exists():
        return None

    try:
        loaded = trimesh.load(str(p), force="mesh", process=False)
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
            if not geoms:
                return None
            mesh = trimesh.util.concatenate(geoms)
        elif isinstance(loaded, trimesh.Trimesh):
            mesh = loaded
        else:
            return None

        if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
            return None

        img = _find_pil_image(mesh, loaded, p)
        if img is None:
            return None

        uv = getattr(getattr(mesh, "visual", None), "uv", None)
        if uv is None or len(uv) == 0:
            return None

        uv_arr = np.asarray(uv, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        verts = np.asarray(mesh.vertices, dtype=np.float32)

        if len(uv_arr) == len(verts):
            fc_uv = uv_arr[faces]
        elif len(uv_arr) == len(faces) * 3:
            fc_uv = uv_arr.reshape(len(faces), 3, 2)
        else:
            return None

        if max_faces is not None and max_faces > 0 and len(faces) > max_faces:
            step = max(1, len(faces) // max_faces)
            keep = np.arange(0, len(faces), step)
            faces = faces[keep]
            fc_uv = fc_uv[keep]

        fc_pos = verts[faces]
        flat_pos = fc_pos.reshape(-1, 3)
        if upright_z_up:
            flat_pos = apply_up_axis_transform(flat_pos, upright_z_up=True)

        img_rgb = img.convert("RGB")
        if max(img_rgb.size) > 1024:
            img_rgb.thumbnail((1024, 1024))
        buf = io.BytesIO()
        img_rgb.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "unrolledPos": np.round(flat_pos, 2).tolist(),
            "unrolledUv": np.round(fc_uv.reshape(-1, 2), 4).tolist(),
            "texPngB64": b64_png,
        }
    except Exception:
        return None


def extract_mesh_uv_and_texture(
    mesh_path: str,
    max_faces: int = 8000,
    target_vert_count: Optional[int] = None,
) -> Dict[str, Any]:
    unrolled = extract_unrolled_textured_mesh(mesh_path, upright_z_up=True, max_faces=max_faces)
    return unrolled or {}


def _build_player_payload(
    verts: np.ndarray,
    faces: np.ndarray,
    vertex_colors: Optional[List[str]],
    full_pts: np.ndarray,
    eye_orig_pts: np.ndarray,
    timestamps: np.ndarray,
    speeds: np.ndarray,
    ang_vels: np.ndarray,
    fixations: np.ndarray,
    utterances: List[Dict[str, Any]],
    win_mode: str,
    win_sec: float,
    win_pts: int,
    show_eye_ray: bool,
    start_idx: int,
    pred_pts: Optional[np.ndarray],
    surf_pts: Optional[np.ndarray],
    playback_speed: float,
    unrolled_mesh: Optional[Dict[str, Any]] = None,
    waveform_peaks: Optional[List[float]] = None,
    info_badge: str = "",
    model_utterance: str = "",
    model_utterances: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], np.ndarray, float]:
    has_mesh = len(verts) > 0
    has_unrolled = bool(
        unrolled_mesh
        and unrolled_mesh.get("unrolledPos")
        and unrolled_mesh.get("unrolledUv")
        and unrolled_mesh.get("texPngB64")
    )

    if has_unrolled:
        u_all = np.asarray(unrolled_mesh["unrolledPos"], dtype=np.float32)
        mesh_center = 0.5 * (u_all.min(axis=0) + u_all.max(axis=0))
        mesh_r = max(float(np.linalg.norm(u_all - mesh_center, axis=1).max()), 1.0)
    elif has_mesh:
        v_arr = np.asarray(verts, dtype=np.float32)
        mesh_center = 0.5 * (v_arr.min(axis=0) + v_arr.max(axis=0))
        mesh_r = max(float(np.linalg.norm(v_arr - mesh_center, axis=1).max()), 1.0)
    elif surf_pts is not None and len(surf_pts) > 0:
        s_arr = np.asarray(surf_pts, dtype=np.float32)
        mesh_center = 0.5 * (s_arr.min(axis=0) + s_arr.max(axis=0))
        mesh_r = max(float(np.linalg.norm(s_arr - mesh_center, axis=1).max()), 1.0)
    else:
        mesh_center = np.zeros(3, dtype=np.float32)
        mesh_r = 50.0

    pts_arr = np.asarray(full_pts, dtype=np.float32)
    n_len = len(pts_arr)
    p_arr = np.asarray(pred_pts, dtype=np.float32) if (pred_pts is not None and len(pred_pts) > 0) else None
    e_raw = (
        np.asarray(eye_orig_pts, dtype=np.float32)
        if (eye_orig_pts is not None and len(eye_orig_pts) == n_len and n_len > 0)
        else None
    )

    if p_arr is not None and len(p_arr) > 0:
        anchor_pts = p_arr
    elif n_len > 0:
        anchor_pts = pts_arr
    else:
        anchor_pts = np.zeros((1, 3), dtype=np.float32)
    if len(anchor_pts) > 0:
        pts_centroid = 0.5 * (anchor_pts.min(axis=0) + anchor_pts.max(axis=0))
        pts_span = max(float(np.linalg.norm(anchor_pts - pts_centroid, axis=1).max()), 1e-3)
        offset_from_mesh = float(np.linalg.norm(pts_centroid - mesh_center))

        if (has_mesh or has_unrolled) and mesh_r > 20.0 and (pts_span < 2.0 or offset_from_mesh > mesh_r * 1.5):
            scale_to_mesh = (mesh_r * 0.55) / pts_span if pts_span < 2.0 else 1.0
            pts_rel = ((pts_arr - pts_centroid) * scale_to_mesh) if n_len > 0 else np.empty((0, 3), dtype=np.float32)
            pred_rel = ((p_arr - pts_centroid) * scale_to_mesh) if p_arr is not None else None
            if e_raw is not None:
                e_span = max(float(np.linalg.norm(e_raw - e_raw.mean(axis=0), axis=1).max()), 1e-3)
                e_scale = scale_to_mesh if e_span < 2.0 else 1.0
                eye_rel = (e_raw - pts_centroid) * e_scale
            else:
                base_rel = pred_rel if pred_rel is not None else pts_rel
                eye_rel = base_rel + np.array([0.0, -mesh_r * 2.2, mesh_r * 1.1], dtype=np.float32)
        else:
            pts_rel = (pts_arr - mesh_center) if n_len > 0 else np.empty((0, 3), dtype=np.float32)
            pred_rel = (p_arr - mesh_center) if p_arr is not None else None
            eye_rel = (
                (e_raw - mesh_center)
                if e_raw is not None
                else ((pred_rel if pred_rel is not None else pts_rel) + np.array([0.0, -mesh_r * 2.2, mesh_r * 1.1], dtype=np.float32))
            )
    else:
        pts_rel = np.empty((0, 3), dtype=np.float32)
        pred_rel = None
        eye_rel = np.empty((0, 3), dtype=np.float32)

    r_pts = float(np.linalg.norm(pts_rel, axis=1).max()) if len(pts_rel) > 0 else 0.0
    r_pred = float(np.linalg.norm(pred_rel, axis=1).max()) if (pred_rel is not None and len(pred_rel) > 0) else 0.0
    box_r = max(mesh_r, min(max(r_pts, r_pred), mesh_r * 1.6)) * 1.2
    box_r = max(box_r, 20.0)

    eff_len = len(pred_rel) if (pred_rel is not None and len(pred_rel) > 0) else n_len
    ts_arr = np.asarray(timestamps, dtype=np.float32) if len(timestamps) == eff_len else np.arange(eff_len, dtype=np.float32) / 30.0
    sp_arr = np.asarray(speeds, dtype=np.float32) if len(speeds) == eff_len else np.zeros(eff_len, dtype=np.float32)
    av_arr = np.asarray(ang_vels, dtype=np.float32) if len(ang_vels) == eff_len else np.zeros(eff_len, dtype=np.float32)
    fx_arr = np.asarray(fixations, dtype=int) if len(fixations) == eff_len else np.ones(eff_len, dtype=int)

    v_rel = (np.asarray(verts, dtype=np.float32) - mesh_center) if has_mesh else np.empty((0, 3), dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32) if (has_mesh and len(faces) > 0) else np.empty((0, 3), dtype=np.int32)
    lin_rgb_flat = _srgb_hex_to_linear_rgb_flat(vertex_colors, len(v_rel))

    unrolled_pos_rel: List[List[float]] = []
    unrolled_uv: List[List[float]] = []
    tex_b64 = ""
    if has_unrolled:
        u_pos = np.asarray(unrolled_mesh["unrolledPos"], dtype=np.float32) - mesh_center
        unrolled_pos_rel = np.round(u_pos, 2).tolist()
        unrolled_uv = unrolled_mesh["unrolledUv"]
        tex_b64 = str(unrolled_mesh["texPngB64"])

    surf_rel = (np.asarray(surf_pts, dtype=np.float32) - mesh_center) if (surf_pts is not None and len(surf_pts) > 0) else None
    pred_list = np.round(pred_rel, 2).tolist() if (pred_rel is not None and len(pred_rel) > 0) else []
    surf_list = np.round(surf_rel, 2).tolist() if (surf_rel is not None and len(surf_rel) > 0) else []

    all_model_utts: List[str] = []
    seen_utts = set()
    for u_item in (model_utterances or []):
        s = str(u_item).strip()
        if s and s not in seen_utts:
            seen_utts.add(s)
            all_model_utts.append(s)
    single_u = str(model_utterance or "").strip()
    if single_u and single_u not in seen_utts:
        seen_utts.add(single_u)
        all_model_utts.insert(0, single_u)

    payload = {
        "verts": np.round(v_rel, 2).tolist() if len(v_rel) > 0 else [],
        "faces": f_arr.tolist() if len(f_arr) > 0 else [],
        "linRgbFlat": lin_rgb_flat,
        "unrolledPos": unrolled_pos_rel,
        "unrolledUv": unrolled_uv,
        "texPngB64": tex_b64,
        "surfPts": surf_list,
        "meshCenter": [0.0, 0.0, 0.0],
        "boxR": round(float(box_r), 2),
        "pts": np.round(pts_rel, 2).tolist(),
        "predPts": pred_list,
        "eyeOrig": np.round(eye_rel, 2).tolist(),
        "ts": np.round(ts_arr, 3).tolist(),
        "speed": np.round(sp_arr, 1).tolist(),
        "angVel": np.round(av_arr, 1).tolist(),
        "fix": fx_arr.tolist(),
        "utterances": utterances,
        "modelUtterance": all_model_utts[0] if all_model_utts else "",
        "modelUtterances": all_model_utts,
        "waveformPeaks": waveform_peaks or [],
        "winMode": win_mode,
        "winSec": float(win_sec or 0.5),
        "winPts": int(np.clip(win_pts or 5, 1, 5)),
        "showEyeRay": bool(show_eye_ray),
        "startIdx": int(np.clip(start_idx, 0, max(0, eff_len - 1))),
        "playbackSpeed": float(playback_speed or 1.0),
        "infoBadge": info_badge,
    }
    return payload, mesh_center, float(box_r)


_THREE_SCENE_HELPER_JS = """
function createSceneBundle(mountEl, R, anc, D, isPovInitial, canvasHeight) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x161920);
    scene.up.set(0, 0, 1);

    let curW = Math.max(mountEl.clientWidth || 440, 220);
    let curH = Math.max(mountEl.clientHeight || canvasHeight || 140, 140);
    const camera = new THREE.PerspectiveCamera(42, curW / curH, R * 0.01, R * 30);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(curW, curH);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.92;
    mountEl.innerHTML = "";
    mountEl.appendChild(renderer.domElement);

    function syncViewportSize() {
        const nw = Math.max(mountEl.clientWidth || curW || 440, 220);
        const nh = Math.max(mountEl.clientHeight || canvasHeight || 140, 140);
        if (nw !== curW || nh !== curH) {
            curW = nw;
            curH = nh;
            camera.aspect = curW / curH;
            camera.updateProjectionMatrix();
            renderer.setSize(curW, curH);
        }
    }
    if (window.ResizeObserver) {
        new ResizeObserver(() => syncViewportSize()).observe(mountEl);
    }
    window.addEventListener("resize", syncViewportSize);

    scene.add(new THREE.AmbientLight(0xffffff, 0.58));
    const keyLight = new THREE.DirectionalLight(0xfff8ee, 0.65);
    keyLight.position.set(R * 2.2, -R * 2.2, R * 2.4);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xdbe8ff, 0.30);
    fillLight.position.set(-R * 2.0, R * 1.8, -R * 1.2);
    scene.add(fillLight);

    if (D.texPngB64 && D.unrolledPos && D.unrolledPos.length > 0 && D.unrolledUv && D.unrolledUv.length === D.unrolledPos.length) {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(D.unrolledPos.flat()), 3));
        geom.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(D.unrolledUv.flat()), 2));
        const tex = new THREE.TextureLoader().load("data:image/png;base64," + D.texPngB64, (t) => {
            t.needsUpdate = true;
        });
        tex.encoding = THREE.sRGBEncoding;
        tex.flipY = true;
        const mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.85, metalness: 0.02, side: THREE.DoubleSide });
        geom.computeVertexNormals();
        scene.add(new THREE.Mesh(geom, mat));
    } else if (D.verts && D.verts.length > 0 && D.faces && D.faces.length > 0) {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(D.verts.flat()), 3));
        geom.setIndex(new THREE.BufferAttribute(new Uint32Array(D.faces.flat()), 1));
        let mat;
        if (D.linRgbFlat && D.linRgbFlat.length === D.verts.length * 3) {
            geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(D.linRgbFlat), 3));
            mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, metalness: 0.02, side: THREE.DoubleSide });
        } else {
            mat = new THREE.MeshStandardMaterial({ color: 0xa8957e, roughness: 0.85, metalness: 0.02, side: THREE.DoubleSide });
        }
        geom.computeVertexNormals();
        scene.add(new THREE.Mesh(geom, mat));
    } else if (D.surfPts && D.surfPts.length > 0) {
        const sFlat = [];
        for (const p of D.surfPts) sFlat.push(p[0] - anc[0], p[1] - anc[1], p[2] - anc[2]);
        const sGeom = new THREE.BufferGeometry();
        sGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(sFlat), 3));
        scene.add(new THREE.Points(sGeom, new THREE.PointsMaterial({ color: 0x95a5a6, size: Math.max(R * 0.025, 1.5), transparent: true, opacity: 0.55 })));
    }

    const hasPred = D.predPts && D.predPts.length > 0;
    const hasInput = D.pts && D.pts.length > 0;

    const inputGeom = new THREE.BufferGeometry();
    const inputLine = new THREE.Line(
        inputGeom,
        new THREE.LineBasicMaterial({ color: hasPred ? 0xf59e0b : 0xe63946, linewidth: 2 })
    );
    inputLine.visible = Boolean(hasInput);
    scene.add(inputLine);

    const predGeom = new THREE.BufferGeometry();
    const predLine = new THREE.Line(
        predGeom,
        new THREE.LineBasicMaterial({ color: 0x22c55e, linewidth: 4 })
    );
    predLine.visible = Boolean(hasPred);
    scene.add(predLine);

    const activeSphere = new THREE.Mesh(
        new THREE.SphereGeometry(Math.max(R * 0.032, 1.8), 16, 16),
        new THREE.MeshBasicMaterial({ color: 0xfacc15 })
    );
    scene.add(activeSphere);

    const rayGeom = new THREE.BufferGeometry();
    const rayLine = new THREE.Line(rayGeom, new THREE.LineBasicMaterial({ color: 0x00f5d4 }));
    rayLine.visible = Boolean(D.showEyeRay);
    scene.add(rayLine);

    let povLocked = Boolean(isPovInitial);
    let camRadius = R * 2.55;
    let camTheta = -0.82;
    let camPhi = 1.05;

    function setCameraFromSpherical() {
        const sinP = Math.sin(camPhi);
        camera.position.set(
            camRadius * sinP * Math.cos(camTheta),
            camRadius * sinP * Math.sin(camTheta),
            camRadius * Math.cos(camPhi)
        );
        camera.up.set(0, 0, 1);
        camera.lookAt(0, 0, 0);
    }

    function syncSphericalFromCamera() {
        const len = Math.max(camera.position.length(), 1e-4);
        camRadius = len;
        camPhi = THREE.MathUtils.clamp(Math.acos(THREE.MathUtils.clamp(camera.position.z / len, -1, 1)), 0.05, Math.PI - 0.05);
        camTheta = Math.atan2(camera.position.y, camera.position.x);
    }

    function applyPovForFrame(idx) {
        const e = (D.eyeOrig && D.eyeOrig[idx]) || [0, -450, 220];
        const g = (hasPred && D.predPts[idx]) ? D.predPts[idx] : ((D.pts && D.pts[idx]) || anc);
        let vx = g[0] - e[0], vy = g[1] - e[1], vz = g[2] - e[2];
        let dist = Math.hypot(vx, vy, vz);
        if (dist < 1e-5) {
            vx = anc[0] - e[0]; vy = anc[1] - e[1]; vz = anc[2] - e[2];
            dist = Math.hypot(vx, vy, vz) || 1.0;
        }
        const ux = vx / dist, uy = vy / dist, uz = vz / dist;
        const d = R * 2.45;
        camera.position.set(-ux * d, -uy * d, -uz * d);
        camera.up.set(0, 0, 1);
        camera.lookAt(0, 0, 0);
    }

    if (povLocked) applyPovForFrame(D.startIdx || 0);
    else setCameraFromSpherical();

    let dragging = false;
    let prevX = 0, prevY = 0;
    renderer.domElement.addEventListener("pointerdown", (ev) => {
        dragging = true;
        prevX = ev.clientX;
        prevY = ev.clientY;
        renderer.domElement.style.cursor = "grabbing";
        if (povLocked) {
            povLocked = false;
            syncSphericalFromCamera();
        }
    });
    window.addEventListener("pointerup", () => {
        dragging = false;
        renderer.domElement.style.cursor = "grab";
    });
    window.addEventListener("pointermove", (ev) => {
        if (!dragging || povLocked) return;
        const dx = ev.clientX - prevX;
        const dy = ev.clientY - prevY;
        prevX = ev.clientX;
        prevY = ev.clientY;
        camTheta -= dx * 0.008;
        camPhi = THREE.MathUtils.clamp(camPhi - dy * 0.008, 0.05, Math.PI - 0.05);
        setCameraFromSpherical();
    });
    renderer.domElement.addEventListener("wheel", (ev) => {
        ev.preventDefault();
        if (povLocked) {
            povLocked = false;
            syncSphericalFromCamera();
        }
        camRadius = THREE.MathUtils.clamp(camRadius * (1 + ev.deltaY * 0.001), R * 0.45, R * 7.5);
        setCameraFromSpherical();
    }, { passive: false });

    function updateFrame(idx, winSlice) {
        const [s, e] = winSlice;
        if (hasInput) {
            const inSlice = hasPred ? D.pts.slice(0, Math.min(D.pts.length, idx + 1)) : D.pts.slice(s, e);
            const inFlat = [];
            for (const pt of inSlice) inFlat.push(pt[0] - anc[0], pt[1] - anc[1], pt[2] - anc[2]);
            inputGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(inFlat), 3));
            inputGeom.computeBoundingSphere();
        }

        if (hasPred) {
            const pIdx = Math.min(D.predPts.length - 1, Math.max(0, idx));
            const pSlice = D.predPts.slice(0, pIdx + 1);
            const pFlat = [];
            for (const pt of pSlice) pFlat.push(pt[0] - anc[0], pt[1] - anc[1], pt[2] - anc[2]);
            predGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pFlat), 3));
            predGeom.computeBoundingSphere();
        }

        const activeArray = hasPred ? D.predPts : D.pts;
        const curP = (activeArray && activeArray[Math.min(activeArray.length - 1, idx)]) || anc;
        const eyeP = (D.eyeOrig && D.eyeOrig[Math.min(D.eyeOrig.length - 1, idx)]) || curP;
        const vx = curP[0] - eyeP[0], vy = curP[1] - eyeP[1], vz = curP[2] - eyeP[2];
        const dist = Math.hypot(vx, vy, vz) || 1.0;
        const ux = vx / dist, uy = vy / dist, uz = vz / dist;
        const lift = Math.max(R * 0.015, 1.0);
        const cx = (curP[0] + ux * lift) - anc[0];
        const cy = (curP[1] + uy * lift) - anc[1];
        const cz = (curP[2] + uz * lift) - anc[2];
        activeSphere.position.set(cx, cy, cz);

        const rayLen = Math.max(R * 0.75, 40.0);
        const rx0 = curP[0] - ux * rayLen - anc[0];
        const ry0 = curP[1] - uy * rayLen - anc[1];
        const rz0 = curP[2] - uz * rayLen - anc[2];
        rayGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array([rx0, ry0, rz0, cx, cy, cz]), 3));
        rayGeom.computeBoundingSphere();

        if (povLocked) applyPovForFrame(idx);
    }

    return {
        updateFrame,
        render: () => {
            syncViewportSize();
            renderer.render(scene, camera);
        },
        resetAngle: () => {
            povLocked = false;
            camRadius = R * 2.55;
            camTheta = -0.82;
            camPhi = 1.05;
            setCameraFromSpherical();
        },
        setPovLocked: (v, idx) => {
            povLocked = Boolean(v);
            if (povLocked) applyPovForFrame(idx);
            else syncSphericalFromCamera();
        },
    };
}
"""


def render_side_by_side_visitor_players(
    verts: np.ndarray,
    faces: np.ndarray,
    vertex_colors: Optional[List[str]],
    full_pts: np.ndarray,
    eye_orig_pts: np.ndarray,
    timestamps: np.ndarray,
    speeds: np.ndarray,
    ang_vels: np.ndarray,
    fixations: np.ndarray,
    utterances: List[Dict[str, Any]],
    audio_path: str = "",
    win_pts: int = 5,
    playback_speed: float = 1.0,
    unrolled_mesh: Optional[Dict[str, Any]] = None,
    player_key: str = "visitor_pair",
    card_height: int = 575,
    show_transcript_panel: bool = True,
) -> None:
    peaks = _compute_audio_peaks(audio_path, max_bins=400)
    payload, _, _ = _build_player_payload(
        verts=verts,
        faces=faces,
        vertex_colors=vertex_colors,
        full_pts=full_pts,
        eye_orig_pts=eye_orig_pts,
        timestamps=timestamps,
        speeds=speeds,
        ang_vels=ang_vels,
        fixations=fixations,
        utterances=utterances,
        win_mode="Gaze Points (frames)",
        win_sec=0.5,
        win_pts=win_pts,
        show_eye_ray=True,
        start_idx=0,
        pred_pts=None,
        surf_pts=None,
        playback_speed=playback_speed,
        unrolled_mesh=unrolled_mesh,
        waveform_peaks=peaks,
    )
    json_blob = json.dumps(payload, ensure_ascii=False)

    p = Path(audio_path) if audio_path else Path("")
    has_audio = bool(audio_path and p.exists())
    mime, b64_audio = encode_audio_base64(str(p)) if has_audio else ("audio/wav", "")
    audio_tag = (
        f'<audio id="rt_audio" preload="auto" style="display:none;"><source src="data:{mime};base64,{b64_audio}" type="{mime}"></audio>'
        if has_audio
        else ""
    )

    top_card_h = 425
    canvas_h = top_card_h - 58
    safe_key = "".join(ch if ch.isalnum() else "_" for ch in player_key)

    tx_cards = []
    for i, u in enumerate(utterances or []):
        u_s = float(u.get("start", 0.0))
        u_e = float(u.get("end", 0.0))
        u_txt = str(u.get("text", "")).replace("<", "&lt;").replace(">", "&gt;")
        tx_cards.append(
            f'<div id="tx_row_{i}" style="padding:7px 9px;margin-bottom:6px;border-radius:6px;border-left:3px solid transparent;background:rgba(255,255,255,0.02);transition:all 0.12s ease;">'
            f'<div style="font-size:11px;font-weight:bold;color:#9ca3af;">#{i + 1} [{u_s:.1f}s – {u_e:.1f}s]</div>'
            f'<div style="font-size:13px;color:#e5e7eb;margin-top:2px;line-height:1.35;">{u_txt}</div>'
            f"</div>"
        )
    empty_tx_html = '<div style="color:#9ca3af;font-size:13px;">No utterances recorded for this visitor session.</div>'
    tx_body_html = "".join(tx_cards) if tx_cards else empty_tx_html
    tx_panel_html = (
        f'<div style="box-sizing:border-box;height:{card_height}px;background:#161920;padding:12px;border-radius:8px;overflow-y:auto;">'
        f'<div style="font-size:16px;font-weight:bold;color:#f9fafb;margin-bottom:10px;">Commentary Transcript</div>'
        f"{tx_body_html}"
        f"</div>"
        if show_transcript_panel
        else ""
    )
    outer_cols = "2.1fr 0.9fr" if show_transcript_panel else "1fr"

    html = f"""
    <div style="box-sizing: border-box; height: {card_height}px; width: 100%; display: grid; grid-template-columns: {outer_cols}; gap: 14px; font-family: sans-serif; color: #eee;">
        <div id="wrap_{safe_key}" style="box-sizing: border-box; height: {card_height}px; width: 100%; display: flex; flex-direction: column; gap: 8px;">
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px; height: {top_card_h}px; width: 100%;">
                <div style="box-sizing: border-box; height: {top_card_h}px; background: #161920; padding: 10px; border-radius: 8px; display: flex; flex-direction: column; overflow: hidden;">
                    <div style="display:flex; gap:5px; align-items:center; min-height:32px; margin-bottom:6px; flex-wrap:wrap; row-gap:4px;">
                        <span style="font-size:12px;font-weight:bold;color:#90e0ef;margin-right:2px;white-space:nowrap;">POV View</span>
                        <button id="btn_play" style="background:#e63946;color:white;border:none;padding:4px 9px;border-radius:5px;font-weight:bold;cursor:pointer;font-size:11px;">▶ Play</button>
                        <button id="btn_restart" style="background:#2b2d42;color:white;border:1px solid #555;padding:4px 7px;border-radius:5px;cursor:pointer;font-size:11px;">↺ Reset</button>
                        <button id="btn_reset_pov" style="background:#2b2d42;color:white;border:1px solid #555;padding:4px 7px;border-radius:5px;cursor:pointer;font-size:11px;">Reset Cam</button>
                        <label style="font-size:11px;cursor:pointer;white-space:nowrap;"><input type="checkbox" id="chk_pov" checked> POV Lock</label>
                    </div>
                    <div id="mount_pov" style="height:{canvas_h}px;width:100%;border-radius:6px;overflow:hidden;cursor:grab;background:#161920;"></div>
                </div>

                <div style="box-sizing: border-box; height: {top_card_h}px; background: #161920; padding: 10px; border-radius: 8px; display: flex; flex-direction: column; overflow: hidden;">
                    <div style="display:flex; gap:6px; align-items:center; height:32px; margin-bottom:6px; flex-wrap:nowrap;">
                        <span style="font-size:12px;font-weight:bold;color:#90e0ef;margin-right:4px;white-space:nowrap;">Controllable View</span>
                        <button id="btn_reset_ctrl" style="background:#2b2d42;color:white;border:1px solid #555;padding:5px 10px;border-radius:5px;cursor:pointer;font-size:12px;">Reset Angle</button>
                    </div>
                    <div id="mount_ctrl" style="height:{canvas_h}px;width:100%;border-radius:6px;overflow:hidden;cursor:grab;background:#161920;"></div>
                </div>
            </div>

            <div style="box-sizing: border-box; background: #161920; padding: 8px 12px; border-radius: 8px; display: flex; flex-direction: column; gap: 5px;">
                {audio_tag}
                <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
                    <div id="hud_utt" style="flex:1; height:24px; line-height:24px; padding:0 10px; background:#1f2430; border-left:4px solid #2ecc71; border-radius:4px; font-size:12px; font-weight:bold; color:#e9fffa; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;"></div>
                    <label style="font-size:11px; white-space:nowrap; color:#ffd166;">Gain <span id="lbl_gain">1.5x</span> <input id="rng_gain" type="range" min="0.5" max="4.0" step="0.1" value="1.5" style="width:72px; vertical-align:middle;"></label>
                </div>
                <canvas id="wave_canvas" style="width:100%; height:36px; background:#10131a; border-radius:4px;"></canvas>
                <canvas id="tl_canvas" style="width:100%; height:38px; background:#10131a; border-radius:4px;"></canvas>
            </div>
        </div>
        {tx_panel_html}
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
        {_THREE_SCENE_HELPER_JS}

        const D = {json_blob};
        const N = D.ts.length;
        const R = D.boxR;
        const anc = D.meshCenter;
        const speedMult = Math.max(0.05, Number(D.playbackSpeed || 1.0));

        let curIdx = Math.min(Math.max(0, D.startIdx), Math.max(0, N - 1));
        let isPlaying = false;
        let simTime = N > 0 ? D.ts[curIdx] : 0.0;
        let lastWall = performance.now();
        let lastRenderedIdx = -1;
        let syncingAudio = false;

        const audio = document.getElementById("rt_audio");
        const btnPlay = document.getElementById("btn_play");
        const btnRestart = document.getElementById("btn_restart");
        const btnResetPov = document.getElementById("btn_reset_pov");
        const btnResetCtrl = document.getElementById("btn_reset_ctrl");
        const chkPov = document.getElementById("chk_pov");
        const rngGain = document.getElementById("rng_gain");
        const lblGain = document.getElementById("lbl_gain");
        const hudUtt = document.getElementById("hud_utt");
        const waveCanvas = document.getElementById("wave_canvas");
        const tlCanvas = document.getElementById("tl_canvas");

        const povView = createSceneBundle(document.getElementById("mount_pov"), R, anc, D, true, {canvas_h});
        const ctrlView = createSceneBundle(document.getElementById("mount_ctrl"), R, anc, D, false, {canvas_h});

        function syncPlayLabel() {{
            btnPlay.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
        }}

        function getWindowSlice(idx) {{
            const span = Math.max(1, Math.min(5, D.winPts || 5));
            const s = Math.max(0, idx - span + 1);
            return [s, idx + 1];
        }}

        function drawWaveAndTimeline(tSec, activeUtt) {{
            const dur = Math.max(D.ts[N - 1] || 1.0, 0.1);
            const prog = Math.min(1.0, Math.max(0.0, tSec / dur));
            const gain = parseFloat(rngGain ? rngGain.value : "1.5") || 1.5;
            if (lblGain) lblGain.textContent = `${{gain.toFixed(1)}}x`;

            const peaks = D.waveformPeaks || [];
            const barCount = peaks.length || 160;

            if (waveCanvas) {{
                const ctx = waveCanvas.getContext("2d");
                const ww = waveCanvas.clientWidth || 640;
                const wh = waveCanvas.clientHeight || 36;
                if (waveCanvas.width !== ww || waveCanvas.height !== wh) {{
                    waveCanvas.width = ww;
                    waveCanvas.height = wh;
                }}
                ctx.clearRect(0, 0, ww, wh);
                const stepW = ww / barCount;
                for (let i = 0; i < barCount; i++) {{
                    const pVal = peaks.length > 0 ? peaks[i] : (0.16 + 0.12 * Math.abs(Math.sin(i * 0.28)));
                    const amp = Math.min(1.0, pVal * gain) * (wh * 0.44);
                    const x = i * stepW;
                    ctx.fillStyle = (i / barCount) <= prog ? "#4cc9f0" : "#3a4052";
                    ctx.fillRect(x, (wh * 0.5) - amp, Math.max(1, stepW - 1), amp * 2);
                }}
                const px = prog * ww;
                ctx.strokeStyle = "#ff595e";
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(px, 0);
                ctx.lineTo(px, wh);
                ctx.stroke();
            }}

            if (tlCanvas) {{
                const ctx = tlCanvas.getContext("2d");
                const tw = tlCanvas.clientWidth || 640;
                const th = tlCanvas.clientHeight || 38;
                if (tlCanvas.width !== tw || tlCanvas.height !== th) {{
                    tlCanvas.width = tw;
                    tlCanvas.height = th;
                }}
                ctx.clearRect(0, 0, tw, th);
                const utts = D.utterances || [];
                utts.forEach((u, i) => {{
                    const x0 = (Math.max(0, u.start) / dur) * tw;
                    const x1 = (Math.min(dur, u.end) / dur) * tw;
                    const isAct = activeUtt && activeUtt === u;
                    ctx.fillStyle = isAct ? "#2ecc71" : "#f39c12";
                    const yBar = 6 + (i % 2) * 14;
                    ctx.fillRect(x0, yBar, Math.max(4, x1 - x0), 10);
                }});
                const cx = prog * tw;
                ctx.strokeStyle = "#ff595e";
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(cx, 0);
                ctx.lineTo(cx, th);
                ctx.stroke();
            }}
        }}

        function updateHUD(idx) {{
            if (N === 0) return;
            const t = D.ts[idx];
            const utts = D.utterances || [];
            const activeIdx = utts.findIndex(u => t >= u.start && t <= u.end);
            const active = activeIdx >= 0 ? utts[activeIdx] : null;
            if (hudUtt) {{
                hudUtt.textContent = active ? `[${{active.start.toFixed(1)}}s–${{active.end.toFixed(1)}}s] ${{active.text}}` : "（無発話 / Silent）";
                hudUtt.style.borderLeftColor = active ? "#2ecc71" : "#6c757d";
            }}
            utts.forEach((_, i) => {{
                const row = document.getElementById(`tx_row_${{i}}`);
                if (!row) return;
                const isAct = i === activeIdx;
                row.style.background = isAct ? "rgba(46, 204, 113, 0.22)" : "rgba(255, 255, 255, 0.02)";
                row.style.borderLeftColor = isAct ? "#2ecc71" : "transparent";
                if (isAct) {{
                    row.scrollIntoView({{ block: "nearest", behavior: "smooth" }});
                }}
            }});
            drawWaveAndTimeline(t, active);
        }}

        function renderFrame(idx) {{
            if (N === 0) return;
            lastRenderedIdx = idx;
            const slice = getWindowSlice(idx);
            povView.updateFrame(idx, slice);
            ctrlView.updateFrame(idx, slice);
            updateHUD(idx);
        }}

        if (rngGain) {{
            rngGain.oninput = () => renderFrame(curIdx);
        }}

        if (audio) {{
            audio.pause();
            audio.playbackRate = speedMult;
            audio.currentTime = simTime;
            audio.addEventListener("play", () => {{
                if (syncingAudio) return;
                isPlaying = true;
                lastWall = performance.now();
                syncPlayLabel();
            }});
            audio.addEventListener("pause", () => {{
                if (syncingAudio) return;
                isPlaying = false;
                syncPlayLabel();
            }});
            audio.addEventListener("seeked", () => {{
                simTime = audio.currentTime || 0.0;
                curIdx = 0;
                while (curIdx < N - 1 && D.ts[curIdx + 1] <= simTime) curIdx++;
                renderFrame(curIdx);
            }});
        }}

        btnPlay.onclick = () => {{
            isPlaying = !isPlaying;
            lastWall = performance.now();
            syncPlayLabel();
            if (audio) {{
                syncingAudio = true;
                try {{
                    if (isPlaying) {{
                        audio.playbackRate = speedMult;
                        audio.currentTime = simTime;
                        audio.play().catch(() => {{}});
                    }} else {{
                        audio.pause();
                    }}
                }} finally {{
                    setTimeout(() => {{ syncingAudio = false; }}, 50);
                }}
            }}
        }};

        btnRestart.onclick = () => {{
            isPlaying = false;
            curIdx = 0;
            simTime = N > 0 ? D.ts[0] : 0.0;
            syncPlayLabel();
            if (audio) {{
                syncingAudio = true;
                try {{
                    audio.pause();
                    audio.currentTime = simTime;
                }} finally {{
                    setTimeout(() => {{ syncingAudio = false; }}, 50);
                }}
            }}
            renderFrame(curIdx);
        }};

        btnResetPov.onclick = () => {{
            chkPov.checked = false;
            povView.resetAngle();
        }};

        btnResetCtrl.onclick = () => {{
            ctrlView.resetAngle();
        }};

        chkPov.onchange = () => {{
            povView.setPovLocked(chkPov.checked, curIdx);
        }};

        renderFrame(curIdx);
        syncPlayLabel();

        function animate(now) {{
            if (isPlaying && N > 1) {{
                if (audio && !audio.paused && !audio.ended) {{
                    audio.playbackRate = speedMult;
                    simTime = audio.currentTime;
                }} else {{
                    simTime += ((now - lastWall) / 1000.0) * speedMult;
                }}
                lastWall = now;
                let nextIdx = curIdx;
                while (nextIdx < N - 1 && D.ts[nextIdx + 1] <= simTime) nextIdx++;
                if (nextIdx !== curIdx || lastRenderedIdx === -1) {{
                    curIdx = nextIdx;
                    renderFrame(curIdx);
                }}
                if (curIdx >= N - 1) {{
                    isPlaying = false;
                    syncPlayLabel();
                    if (audio) {{
                        syncingAudio = true;
                        audio.pause();
                        setTimeout(() => {{ syncingAudio = false; }}, 50);
                    }}
                }}
            }} else {{
                lastWall = now;
            }}
            povView.render();
            ctrlView.render();
            requestAnimationFrame(animate);
        }}
        requestAnimationFrame(animate);
    </script>
    """
    components.html(html, height=card_height)


def render_realtime_synced_player(
    verts: np.ndarray,
    faces: np.ndarray,
    vertex_colors: Optional[List[str]],
    full_pts: np.ndarray,
    eye_orig_pts: np.ndarray,
    timestamps: np.ndarray,
    speeds: np.ndarray,
    ang_vels: np.ndarray,
    fixations: np.ndarray,
    utterances: List[Dict[str, Any]],
    audio_path: str = "",
    win_mode: str = "Time Window (s)",
    win_sec: float = 0.5,
    win_pts: int = 5,
    follow_pov: bool = False,
    show_eye_ray: bool = True,
    start_idx: int = 0,
    pred_pts: Optional[np.ndarray] = None,
    surf_pts: Optional[np.ndarray] = None,
    auto_play: bool = False,
    compact_visitor_hud: bool = False,
    player_key: str = "default_player",
    uv_tex_data: Optional[Dict[str, Any]] = None,
    playback_speed: float = 1.0,
    show_transport_bar: bool = True,
    view_title: str = "",
    card_height: Optional[int] = None,
    info_badge: str = "",
    model_utterance: str = "",
    model_utterances: Optional[List[str]] = None,
) -> None:
    payload, _, _ = _build_player_payload(
        verts=verts,
        faces=faces,
        vertex_colors=vertex_colors,
        full_pts=full_pts,
        eye_orig_pts=eye_orig_pts,
        timestamps=timestamps,
        speeds=speeds,
        ang_vels=ang_vels,
        fixations=fixations,
        utterances=utterances,
        win_mode=win_mode,
        win_sec=win_sec,
        win_pts=win_pts,
        show_eye_ray=show_eye_ray,
        start_idx=start_idx,
        pred_pts=pred_pts,
        surf_pts=surf_pts,
        playback_speed=playback_speed,
        unrolled_mesh=uv_tex_data,
        info_badge=info_badge,
        model_utterance=model_utterance,
        model_utterances=model_utterances,
    )
    payload["followPov"] = bool(follow_pov)
    payload["autoPlay"] = bool(auto_play)
    json_blob = json.dumps(payload, ensure_ascii=False)

    p = Path(audio_path) if audio_path else Path("")
    has_audio = bool(audio_path and p.exists() and show_transport_bar)
    mime, b64_audio = encode_audio_base64(str(p)) if has_audio else ("audio/wav", "")
    audio_tag = (
        f'<audio id="rt_audio" preload="auto" style="display:none;"><source src="data:{mime};base64,{b64_audio}" type="{mime}"></audio>'
        if has_audio
        else ""
    )
    stats_display = "display:none;" if compact_visitor_hud else ""
    total_h = card_height if card_height is not None else (560 if compact_visitor_hud else 720)
    canvas_h = max(240, total_h - (142 if show_transport_bar else 104))
    safe_key = "".join(ch if ch.isalnum() else "_" for ch in player_key)

    has_pred_py = bool(pred_pts is not None and len(pred_pts) > 0)
    has_input_py = bool(full_pts is not None and len(full_pts) > 0)
    input_legend_item = (
        '<span><span style="display:inline-block;width:12px;height:3px;background:#f59e0b;vertical-align:middle;margin-right:4px;"></span>Input / Ref Path</span>'
        if (has_pred_py and has_input_py)
        else (
            '<span><span style="display:inline-block;width:12px;height:3px;background:#e63946;vertical-align:middle;margin-right:4px;"></span>Gaze Trail</span>'
            if has_input_py
            else ""
        )
    )
    pred_legend_item = (
        '<span><span style="display:inline-block;width:12px;height:3px;background:#22c55e;vertical-align:middle;margin-right:4px;"></span>Model Output</span>'
        if has_pred_py
        else ""
    )
    badge_html = (
        f'<span style="color:#90e0ef;font-weight:bold;margin-left:8px;">{info_badge}</span>'
        if info_badge
        else ""
    )

    html = f"""
    <div id="wrap_{safe_key}" style="box-sizing: border-box; height: {total_h}px; width: 100%; font-family: sans-serif; color: #eee; background: #161920; padding: 10px; border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; gap: 6px;">
        <div style="display:flex; gap:6px; align-items:center; height:32px; flex-wrap:nowrap;">
            <button id="btn_play" style="background:#e63946;color:white;border:none;padding:5px 11px;border-radius:5px;font-weight:bold;cursor:pointer;font-size:12px;">▶ Play</button>
            <button id="btn_restart" style="background:#2b2d42;color:white;border:1px solid #555;padding:5px 9px;border-radius:5px;cursor:pointer;font-size:12px;">↺ Reset</button>
            <button id="btn_reset_cam" style="background:#2b2d42;color:white;border:1px solid #555;padding:5px 9px;border-radius:5px;cursor:pointer;font-size:12px;">Reset Angle</button>
            <label style="font-size:11px;cursor:pointer;"><input type="checkbox" id="chk_pov" {"checked" if follow_pov else ""}> POV Lock</label>
            <span id="hud_stats" style="{stats_display}font-size:12px;margin-left:auto;color:#ffd166;font-weight:bold;"></span>
        </div>
        {audio_tag}
        <div id="hud_utt" style="height:26px;line-height:26px;padding:0 10px;background:#1f2430;border-left:4px solid #22c55e;border-radius:4px;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"></div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:11px;color:#cbd5e1;background:#10131a;padding:5px 10px;border-radius:5px;flex-wrap:wrap;">
            <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                {input_legend_item}
                {pred_legend_item}
                <span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#facc15;display:inline-block;vertical-align:middle;margin-right:4px;"></span>Active Output Gaze</span>
                <span><span style="display:inline-block;width:12px;height:2px;background:#00f5d4;vertical-align:middle;margin-right:4px;"></span>Eye Ray</span>
                <span>Drag to orbit · Scroll to zoom</span>
            </div>
            <div>{badge_html}</div>
        </div>
        <div id="three_mount" style="height:{canvas_h}px;width:100%;border-radius:6px;overflow:hidden;cursor:grab;background:#161920;"></div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
        {_THREE_SCENE_HELPER_JS}

        const D = {json_blob};
        const N = D.ts.length;
        const R = D.boxR;
        const anc = D.meshCenter;
        const speedMult = Math.max(0.05, Number(D.playbackSpeed || 1.0));

        let curIdx = Math.min(Math.max(0, D.startIdx), Math.max(0, N - 1));
        let isPlaying = Boolean(D.autoPlay) && N > 1;
        let simTime = N > 0 ? D.ts[curIdx] : 0.0;
        let lastWall = performance.now();
        let lastRenderedIdx = -1;
        let syncingAudio = false;

        const audio = document.getElementById("rt_audio");
        const btnPlay = document.getElementById("btn_play");
        const btnRestart = document.getElementById("btn_restart");
        const btnResetCam = document.getElementById("btn_reset_cam");
        const chkPov = document.getElementById("chk_pov");
        const hudStats = document.getElementById("hud_stats");
        const hudUtt = document.getElementById("hud_utt");

        const view = createSceneBundle(document.getElementById("three_mount"), R, anc, D, Boolean(D.followPov), {canvas_h});

        function syncPlayLabel() {{
            btnPlay.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
        }}

        function getWindowSlice(idx) {{
            if (D.winMode === "Gaze Points (frames)") {{
                const span = Math.max(1, Math.min(5, D.winPts || 5));
                return [Math.max(0, idx - span + 1), idx + 1];
            }}
            const tStart = D.ts[idx] - D.winSec;
            let s = idx;
            while (s > 0 && D.ts[s - 1] >= tStart) s--;
            return [s, idx + 1];
        }}

        function updateHUD(idx) {{
            if (N === 0) return;
            const t = D.ts[idx];
            const stateStr = D.fix[idx] ? "FIXATION" : "SACCADE";
            hudStats.textContent = `Step ${{idx + 1}}/${{N}} · t=${{t.toFixed(2)}}s (${{speedMult.toFixed(2)}}x) | ${{D.speed[idx].toFixed(1)}} mm/s | ${{stateStr}}`;
            const active = (D.utterances || []).find(u => t >= u.start && t <= u.end);
            const allModel = (D.modelUtterances && D.modelUtterances.length > 0)
                ? D.modelUtterances
                : ((D.modelUtterance || "").trim() ? [(D.modelUtterance || "").trim()] : []);
            if (allModel.length > 0) {{
                const joinedModel = allModel.join(" | ");
                hudUtt.title = joinedModel;
                hudUtt.textContent = active
                    ? `Model Output (${{allModel.length}}): ${{joinedModel}}  ·  Ref Cue [${{active.start.toFixed(1)}}s–${{active.end.toFixed(1)}}s]: ${{active.text || ""}}`
                    : `Model Output (${{allModel.length}}): ${{joinedModel}}`;
            }} else {{
                hudUtt.textContent = active
                    ? `Ref Utterance [${{active.start.toFixed(1)}}s–${{active.end.toFixed(1)}}s]: ${{active.text || ""}}`
                    : "Model Output Rollout (No model utterance in payload)";
            }}
        }}

        function renderFrame(idx) {{
            if (N === 0) return;
            lastRenderedIdx = idx;
            view.updateFrame(idx, getWindowSlice(idx));
            updateHUD(idx);
        }}

        if (audio) {{
            audio.pause();
            audio.playbackRate = speedMult;
            audio.currentTime = simTime;
            audio.addEventListener("play", () => {{
                if (syncingAudio) return;
                isPlaying = true;
                lastWall = performance.now();
                syncPlayLabel();
            }});
            audio.addEventListener("pause", () => {{
                if (syncingAudio) return;
                isPlaying = false;
                syncPlayLabel();
            }});
            audio.addEventListener("seeked", () => {{
                simTime = audio.currentTime || 0.0;
                curIdx = 0;
                while (curIdx < N - 1 && D.ts[curIdx + 1] <= simTime) curIdx++;
                renderFrame(curIdx);
            }});
        }}

        btnPlay.onclick = () => {{
            isPlaying = !isPlaying;
            lastWall = performance.now();
            syncPlayLabel();
            if (audio) {{
                syncingAudio = true;
                try {{
                    if (isPlaying) {{
                        audio.playbackRate = speedMult;
                        audio.currentTime = simTime;
                        audio.play().catch(() => {{}});
                    }} else {{
                        audio.pause();
                    }}
                }} finally {{
                    setTimeout(() => {{ syncingAudio = false; }}, 50);
                }}
            }}
        }};

        btnRestart.onclick = () => {{
            isPlaying = false;
            curIdx = 0;
            simTime = N > 0 ? D.ts[0] : 0.0;
            syncPlayLabel();
            if (audio) {{
                syncingAudio = true;
                try {{
                    audio.pause();
                    audio.currentTime = simTime;
                }} finally {{
                    setTimeout(() => {{ syncingAudio = false; }}, 50);
                }}
            }}
            renderFrame(curIdx);
        }};

        btnResetCam.onclick = () => {{
            chkPov.checked = false;
            view.resetAngle();
        }};

        chkPov.onchange = () => {{
            view.setPovLocked(chkPov.checked, curIdx);
        }};

        renderFrame(curIdx);
        syncPlayLabel();

        function animate(now) {{
            if (isPlaying && N > 1) {{
                if (audio && !audio.paused && !audio.ended) {{
                    audio.playbackRate = speedMult;
                    simTime = audio.currentTime;
                }} else {{
                    simTime += ((now - lastWall) / 1000.0) * speedMult;
                }}
                lastWall = now;
                let nextIdx = curIdx;
                while (nextIdx < N - 1 && D.ts[nextIdx + 1] <= simTime) nextIdx++;
                if (nextIdx !== curIdx || lastRenderedIdx === -1) {{
                    curIdx = nextIdx;
                    renderFrame(curIdx);
                }}
                if (curIdx >= N - 1) {{
                    isPlaying = false;
                    syncPlayLabel();
                    if (audio) {{
                        syncingAudio = true;
                        audio.pause();
                        setTimeout(() => {{ syncingAudio = false; }}, 50);
                    }}
                }}
            }} else {{
                lastWall = now;
            }}
            view.render();
            requestAnimationFrame(animate);
        }}
        requestAnimationFrame(animate);
    </script>
    """
    components.html(html, height=total_h)


def _render_input_to_output_flow_banner(
    detail: Dict[str, Any],
    replay_3d: Dict[str, Any],
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    ctx_xyz: np.ndarray,
) -> None:
    full_io = detail.get("full_io_replay") or {}
    inp = full_io.get("inputs") or {}
    mets = detail.get("metrics") or {}

    ctx_steps = int(len(ctx_xyz)) if len(ctx_xyz) > 0 else int(inp.get("ctx_pos_steps") or 0)
    surf_pts = int(inp.get("surface_cloud_points") or len(replay_3d.get("object_surface_mm") or []))
    cond_mode = str(detail.get("conditioning") or "unconditioned_rollout")
    roll_mode = str(detail.get("rollout_mode") or "rollout")
    out_steps = int(len(pred_xyz))

    start_pt = pred_xyz[0].tolist() if len(pred_xyz) > 0 else [0.0, 0.0, 0.0]
    end_pt = pred_xyz[-1].tolist() if len(pred_xyz) > 0 else [0.0, 0.0, 0.0]
    disp_mm = float(np.linalg.norm(pred_xyz[-1] - pred_xyz[0])) if len(pred_xyz) > 1 else 0.0
    fde_05 = mets.get("fde_0.50s_mm", "N/A")

    model_utts = _extract_model_utterances(detail, replay_3d)
    if model_utts:
        joined_escaped = html_lib.escape(" | ".join(model_utts))
        list_items_html = "".join(
            f"<li style='margin:1px 0;'>{html_lib.escape(u)}</li>" for u in model_utts
        )
        model_utt_html = (
            f'<div style="color:#bbf7d0;font-size:0.76rem;margin-top:4px;" title="{joined_escaped}">'
            f'Utterances ({len(model_utts)}):'
            f'<ul style="margin:2px 0 0 16px;padding:0;">{list_items_html}</ul></div>'
        )
    else:
        model_utt_html = '<div style="color:#86efac;font-size:0.74rem;margin-top:4px;">Utterance: <i>none in replay JSON</i></div>'

    st.markdown(
        f"""
        <div style="background:#141821;border:1px solid #2b3242;border-radius:10px;padding:12px 14px;margin:6px 0 10px 0;">
          <div style="display:grid;grid-template-columns:1fr auto 1fr auto 1.15fr;gap:10px;align-items:center;font-family:monospace;font-size:0.8rem;">
            <div style="background:#1b2232;border:1px solid #d97706;border-radius:8px;padding:9px 11px;">
              <div style="color:#fbbf24;font-weight:700;margin-bottom:3px;">1. MODEL INPUT</div>
              <div style="color:#e2e8f0;">Context steps: <b>{ctx_steps}</b> · Surface pts: <b>{surf_pts}</b></div>
              <div style="color:#94a3b8;font-size:0.74rem;margin-top:2px;">Conditioning: {cond_mode}</div>
            </div>
            <div style="color:#64748b;font-size:1.2rem;font-weight:700;">&#10142;</div>
            <div style="background:#192334;border:1px solid #38bdf8;border-radius:8px;padding:9px 11px;">
              <div style="color:#38bdf8;font-weight:700;margin-bottom:3px;">2. ROLLOUT ENGINE</div>
              <div style="color:#e2e8f0;">Mode: <b>{roll_mode}</b> · Horizon: <b>{out_steps}</b> steps</div>
              <div style="color:#94a3b8;font-size:0.74rem;margin-top:2px;">FDE@0.50s: {fde_05} mm</div>
            </div>
            <div style="color:#64748b;font-size:1.2rem;font-weight:700;">&#10142;</div>
            <div style="background:#172921;border:1px solid #22c55e;border-radius:8px;padding:9px 11px;">
              <div style="color:#4ade80;font-weight:700;margin-bottom:3px;">3. MODEL OUTPUT (PREDICTED)</div>
              <div style="color:#e2e8f0;">Span: <b>{disp_mm:.1f} mm</b> across <b>{out_steps}</b> pts</div>
              <div style="color:#94a3b8;font-size:0.74rem;margin-top:2px;">Start ({start_pt[0]:.0f}, {start_pt[1]:.0f}, {start_pt[2]:.0f}) &rarr; End ({end_pt[0]:.0f}, {end_pt[1]:.0f}, {end_pt[2]:.0f})</div>
              {model_utt_html}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_5s_snapshot_viewer(
    snapshots_5s: List[Dict[str, Any]],
    combo_id: str,
    key_salt: str = "",
) -> None:
    if not snapshots_5s:
        st.info("No 5-second snapshots saved in this replay payload.")
        return

    labels = [
        f"t={float(s.get('elapsed_sec', 0.0)):.0f}s (abs={float(s.get('timestamp_sec', 0.0)):.2f}s, step={s.get('step', 0)})"
        for s in snapshots_5s
    ]
    sel_idx = int(
        st.selectbox(
            "5-Second Rollout Snapshot (Input/Ref vs. Model Output)",
            options=list(range(len(snapshots_5s))),
            format_func=lambda i: labels[i],
            key=f"snap5s_sel_{key_salt}_{combo_id}",
        )
    )
    snap = snapshots_5s[sel_idx]
    gazes = snap.get("gazes_mm") or {}
    lines = snap.get("trajectory_lines_mm") or {}
    loss_d = snap.get("loss_details") or {}
    pc = np.asarray(snap.get("point_cloud_mm") or [], dtype=np.float32)
    pred_line = np.asarray(lines.get("pred_line_mm") or [], dtype=np.float32)
    gt_line = np.asarray(lines.get("gt_line_mm") or [], dtype=np.float32)
    pred_gaze = np.asarray(gazes.get("active_pred_gaze_mm") or [0.0, 0.0, 0.0], dtype=np.float32)
    gt_gaze = np.asarray(gazes.get("active_gt_gaze_mm") or [0.0, 0.0, 0.0], dtype=np.float32)
    eye_pt = np.asarray(gazes.get("eye_origin_mm") or [0.0, -450.0, 220.0], dtype=np.float32)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Output vs Ref Err (mm)", str(loss_d.get("instant_pos_err_mm", "N/A")))
    m2.metric("Pred Fix Prob", str(gazes.get("pred_fix_prob", "N/A")))
    m3.metric("Output Line Pts", str(len(pred_line)))
    m4.metric("Surface Cloud Pts", str(snap.get("point_cloud_count", len(pc))))

    fig = go.Figure()
    if len(pc) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=pc[:, 0], y=pc[:, 1], z=pc[:, 2],
                mode="markers",
                marker=dict(size=2.5, color="#94a3b8", opacity=0.45),
                name="Surface Cloud",
            )
        )
    if len(gt_line) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=gt_line[:, 0], y=gt_line[:, 1], z=gt_line[:, 2],
                mode="lines",
                line=dict(color="#f59e0b", width=4, dash="dash"),
                name="Input / Reference Line",
            )
        )
    if len(pred_line) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=pred_line[:, 0], y=pred_line[:, 1], z=pred_line[:, 2],
                mode="lines",
                line=dict(color="#22c55e", width=5),
                name="Model Output Line",
            )
        )
    fig.add_trace(
        go.Scatter3d(
            x=[pred_gaze[0]], y=[pred_gaze[1]], z=[pred_gaze[2]],
            mode="markers",
            marker=dict(size=8, color="#facc15"),
            name="Active Model Output Gaze",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[gt_gaze[0]], y=[gt_gaze[1]], z=[gt_gaze[2]],
            mode="markers",
            marker=dict(size=6, color="#f97316"),
            name="Input / Ref Gaze",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[eye_pt[0], pred_gaze[0]],
            y=[eye_pt[1], pred_gaze[1]],
            z=[eye_pt[2], pred_gaze[2]],
            mode="lines+markers",
            line=dict(color="#00f5d4", width=3, dash="dash"),
            marker=dict(size=4, color="#00f5d4"),
            name="Eye Origin → Output Gaze",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#161920",
        height=380,
        margin=dict(l=0, r=0, t=25, b=0),
        legend=dict(orientation="h", y=1.02),
        uirevision=f"snap5s_{key_salt}_{combo_id}",
        scene=dict(aspectmode="data", bgcolor="#161920"),
    )
    st.plotly_chart(fig, use_container_width=True, key=f"snap5s_fig_{key_salt}_{combo_id}_{sel_idx}")


def _render_full_io_inspector(detail: Dict[str, Any], combo_id: str, key_salt: str = "") -> None:
    full_io = detail.get("full_io_replay") or {}
    inp = full_io.get("inputs") or {}
    out = full_io.get("outputs") or {}
    r3d = detail.get("replay_3d") or {}

    ctx_pos = np.asarray(inp.get("ctx_pos_mm") or r3d.get("ctx_pos_mm") or [], dtype=np.float32)
    pred_pos = np.asarray(out.get("pred_pos_mm") or r3d.get("pred_pos_mm") or [], dtype=np.float32)
    gt_pos = np.asarray(out.get("gt_pos_mm") or r3d.get("gt_pos_mm") or [], dtype=np.float32)
    surf_pts = np.asarray(inp.get("surface_cloud_mm") or r3d.get("object_surface_mm") or [], dtype=np.float32)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Model Input Summary**")
        st.json({
            "conditioning": detail.get("conditioning", "unconditioned_rollout"),
            "ctx_pos_steps": int(len(ctx_pos)),
            "ctx_feature_dim": inp.get("ctx_feature_dim"),
            "surface_cloud_points": int(len(surf_pts)),
            "vessel_radius_mm": inp.get("vessel_radius_mm"),
        })
    with c2:
        st.markdown("**Full Outputs Summary**")
        chunks = out.get("rollout_chunks") or []
        st.json({
            "rollout_mode": detail.get("rollout_mode", ""),
            "text_head": detail.get("text_head") or r3d.get("text_head") or {},
            "pred_pos_steps": int(len(pred_pos)),
            "pred_fix_steps": int(len(out.get("pred_fix_prob") or [])),
            "rollout_chunks": int(len(chunks)),
            "metrics": detail.get("metrics") or {},
            "loss": detail.get("loss"),
        })

    if len(pred_pos) > 0 or len(gt_pos) > 0 or len(ctx_pos) > 0:
        max_steps = max(len(pred_pos), len(gt_pos), 1)
        step_sel = int(
            st.slider(
                "Step Scrubbing (Input Context / Model Output / Reference)",
                min_value=0,
                max_value=max(0, max_steps - 1),
                value=0,
                step=1,
                key=f"full_io_step_{key_salt}_{combo_id}",
            )
        )
        fig = go.Figure()
        if len(surf_pts) > 0:
            fig.add_trace(
                go.Scatter3d(
                    x=surf_pts[:, 0], y=surf_pts[:, 1], z=surf_pts[:, 2],
                    mode="markers",
                    marker=dict(size=2.2, color="#94a3b8", opacity=0.35),
                    name="Surface Cloud",
                )
            )
        if len(ctx_pos) > 0:
            fig.add_trace(
                go.Scatter3d(
                    x=ctx_pos[:, 0], y=ctx_pos[:, 1], z=ctx_pos[:, 2],
                    mode="lines+markers",
                    line=dict(color="#38bdf8", width=4),
                    marker=dict(size=3.5, color="#38bdf8"),
                    name="Input Context",
                )
            )
        if len(gt_pos) > 0:
            fig.add_trace(
                go.Scatter3d(
                    x=gt_pos[:, 0], y=gt_pos[:, 1], z=gt_pos[:, 2],
                    mode="lines",
                    line=dict(color="#f59e0b", width=4, dash="dash"),
                    name="Reference Path",
                )
            )
        if len(pred_pos) > 0:
            fig.add_trace(
                go.Scatter3d(
                    x=pred_pos[:, 0], y=pred_pos[:, 1], z=pred_pos[:, 2],
                    mode="lines",
                    line=dict(color="#22c55e", width=5),
                    name="Model Output Rollout",
                )
            )
            p_i = min(step_sel, len(pred_pos) - 1)
            fig.add_trace(
                go.Scatter3d(
                    x=[pred_pos[p_i, 0]], y=[pred_pos[p_i, 1]], z=[pred_pos[p_i, 2]],
                    mode="markers",
                    marker=dict(size=8, color="#facc15"),
                    name=f"Model Output @ Step {p_i}",
                )
            )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#161920",
            height=410,
            margin=dict(l=0, r=0, t=24, b=0),
            legend=dict(orientation="h", y=1.02),
            uirevision=f"full_io_3d_{key_salt}_{combo_id}",
            scene=dict(aspectmode="data", bgcolor="#161920"),
        )
        st.plotly_chart(fig, use_container_width=True, key=f"full_io_fig_{key_salt}_{combo_id}")

    chunks = out.get("rollout_chunks") or []
    if chunks:
        with st.expander(f"Rollout Chunks ({len(chunks)})", expanded=False):
            c_idx = int(
                st.selectbox(
                    "Select Rollout Chunk",
                    list(range(len(chunks))),
                    format_func=lambda i: f"Chunk {chunks[i].get('chunk_index', i)}",
                    key=f"chunk_sel_{key_salt}_{combo_id}",
                )
            )
            st.json(chunks[c_idx])


def render_gaze_progressive_3d_replay(
    replay_3d: Dict[str, Any],
    combo_id: str,
    utterances: List[Dict[str, Any]],
    upright_z_up: bool = True,
    steps: Optional[List[Dict[str, Any]]] = None,
    snapshots_5s: Optional[List[Dict[str, Any]]] = None,
    target_hz: float = 30.0,
    audio_path: str = "",
    key_salt: str = "",
    detail: Optional[Dict[str, Any]] = None,
) -> None:
    r3d = replay_3d or {}
    pred_raw = np.asarray(r3d.get("pred_pos_mm") or [], dtype=np.float32)
    gt_raw = np.asarray(r3d.get("gt_pos_mm") or [], dtype=np.float32)
    ctx_raw = np.asarray(
        r3d.get("ctx_pos_mm")
        or (((detail or {}).get("full_io_replay") or {}).get("inputs") or {}).get("ctx_pos_mm")
        or [],
        dtype=np.float32,
    )
    if len(pred_raw) == 0:
        st.info("No model output 3D coordinates found in this replay payload.")
        return

    n_anim = len(pred_raw)
    already_up = bool(r3d.get("upright_z_up", False))

    def _tf(arr: Any) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if already_up or not upright_z_up or a.size == 0:
            return a
        return apply_up_axis_transform(a, upright_z_up=True)

    pred_xyz = _tf(pred_raw[:n_anim])
    gt_xyz = _tf(gt_raw[:n_anim]) if len(gt_raw) >= n_anim else np.empty((0, 3), dtype=np.float32)
    ctx_xyz = _tf(ctx_raw) if len(ctx_raw) > 0 else np.empty((0, 3), dtype=np.float32)

    eye_raw = (
        r3d.get("eye_orig_mm")
        or r3d.get("eye_pos_mm")
        or r3d.get("eye_origin_mm")
    )
    if eye_raw is not None and len(eye_raw) > 0:
        eye_arr = np.asarray(eye_raw, dtype=np.float32)
        if len(eye_arr) < n_anim:
            eye_arr = np.vstack([eye_arr, np.repeat(eye_arr[-1:], n_anim - len(eye_arr), axis=0)])
        eye_xyz = _tf(eye_arr[:n_anim])
    else:
        eye_xyz = pred_xyz + np.array([0.0, -450.0, 220.0], dtype=np.float32)

    surf_raw = r3d.get("object_surface_mm")
    surf_xyz = _tf(surf_raw) if surf_raw else None

    mesh_dict = r3d.get("full_mesh") or {}
    m_verts_raw = np.asarray(mesh_dict.get("verts") or [], dtype=np.float32)
    m_verts = _tf(m_verts_raw) if len(m_verts_raw) > 0 else np.empty((0, 3), dtype=np.float32)
    m_faces = np.asarray(mesh_dict.get("faces") or [], dtype=np.int32) if len(m_verts) > 0 else np.empty((0, 3), dtype=np.int32)
    m_vcolors = mesh_dict.get("vertex_colors") or None

    hz = float(target_hz or 30.0)
    steps = steps or []
    prog_segs = r3d.get("progressive_segments") or []
    if len(steps) >= n_anim:
        ts_arr = np.asarray(
            [float(s.get("timestamp_sec", i / hz)) for i, s in enumerate(steps[:n_anim])],
            dtype=np.float32,
        )
    elif len(prog_segs) >= n_anim:
        ts_arr = np.asarray(
            [float(s.get("timestamp_sec", i / hz)) for i, s in enumerate(prog_segs[:n_anim])],
            dtype=np.float32,
        )
    else:
        t0 = 0.0
        if steps:
            t0 = float(steps[0].get("timestamp_sec", 0.0)) - float(steps[0].get("t_offset_sec", 0.0))
        ts_arr = (t0 + np.arange(n_anim, dtype=np.float32) / hz).astype(np.float32)

    pred_fix = np.asarray(r3d.get("pred_fix_prob") or [], dtype=np.float32)
    fixations = (pred_fix[:n_anim] >= 0.5).astype(int) if len(pred_fix) >= n_anim else np.ones(n_anim, dtype=int)
    speeds = np.zeros(n_anim, dtype=np.float32)
    if n_anim > 1:
        speeds[1:] = np.linalg.norm(np.diff(pred_xyz, axis=0), axis=1) * hz

    _render_input_to_output_flow_banner(
        detail=detail or {},
        replay_3d=r3d,
        pred_xyz=pred_xyz,
        gt_xyz=gt_xyz,
        ctx_xyz=ctx_xyz,
    )

    model_utts = _extract_model_utterances(detail, r3d)
    model_utt = model_utts[0] if model_utts else ""

    suffix = f"{key_salt}_{combo_id}" if key_salt else combo_id
    render_realtime_synced_player(
        verts=m_verts,
        faces=m_faces,
        vertex_colors=m_vcolors,
        # FIX: Pass pred_xyz as full_pts so the "trail" logic uses model output
        # Pass gt_xyz as surf_pts or ignore if not needed, but pred must be primary
        full_pts=pred_xyz, 
        eye_orig_pts=eye_xyz,
        timestamps=ts_arr,
        speeds=speeds,
        ang_vels=np.zeros(n_anim, dtype=np.float32),
        fixations=fixations,
        utterances=[], # Hide GT utterances for unconditioned view
        audio_path="", # FORCE SILENCE
        win_mode="Time Window (s)",
        win_sec=1.5,
        win_pts=5,
        follow_pov=False,
        show_eye_ray=True,
        start_idx=0,
        pred_pts=pred_xyz, # Redundant but safe
        surf_pts=surf_xyz,
        auto_play=False,
        compact_visitor_hud=False,
        player_key=f"prog_{suffix}",
        uv_tex_data=r3d.get("unrolled_mesh"),
        playback_speed=1.0,
        info_badge=f"Model Output: {combo_id} | {n_anim} steps @ {hz:.0f} Hz",
        model_utterance=model_utt,
        model_utterances=model_utts,
    )

    if utterances or model_utts:
        with st.expander(f"Utterance Cues ({len(utterances)})", expanded=False):
            render_utterance_timeline(
                utterances=utterances,
                current_t=None,
                chart_key=f"utt_tl_prog_{suffix}",
                model_utterance=model_utt,
                model_utterances=model_utts,
            )
            for idx, u in enumerate(utterances):
                u_s = float(u.get("start", 0.0))
                u_e = float(u.get("end", 0.0))
                u_txt = str(u.get("text", "")).strip()
                st.markdown(f"**U{u.get('id', idx)}** `[{u_s:.1f}s – {u_e:.1f}s]` — {u_txt}")

    snaps = snapshots_5s if snapshots_5s is not None else (r3d.get("snapshots_5s") or [])
    if snaps:
        with st.expander(f"Every-5s Output Checkpoints ({len(snaps)})", expanded=False):
            _render_5s_snapshot_viewer(snaps, combo_id=combo_id, key_salt=key_salt)


def render_full_replay_dashboard(replay_root: Path = Path("replay_bundles")) -> None:
    st.subheader("Model Output Replay")
    if not replay_root.exists():
        st.info(f"No replay bundles found at `{replay_root}`. Run `./scripts/run_all_train_eval_replay.sh` first.")
        return
    
    candidates = []
    for p in sorted(replay_root.iterdir(), reverse=True):
        if not p.is_dir():
            continue
        has_manifest = (p / "manifest.json").exists()
        n_replays = len(list((p / "replays").glob("*.json"))) if (p / "replays").is_dir() else 0
        if has_manifest or n_replays > 0 or (p / "summary_table.json").exists():
            candidates.append((p, has_manifest, n_replays))
            
    if not candidates:
        st.warning(f"No replay bundles found in `{replay_root}`.")
        return
        
    name_to_label = {
        p.name: f"{p.name}  ·  {'✅ complete' if hm else f'⏳ in progress ({nr} replays)'}"
        for p, hm, nr in candidates
    }
    names = list(name_to_label.keys())
    if st.session_state.get("replay_bundle_choice") not in names:
        st.session_state["replay_bundle_choice"] = names[0]
        
    c_sel, c_ref = st.columns([4, 1])
    with c_sel:
        chosen_name = st.selectbox(
            "Replay Bundle", names,
            format_func=lambda n: name_to_label[n],
            key="replay_bundle_choice",
        )
    with c_ref:
        st.write("")
        if st.button("🔄 Refresh", use_container_width=True, key="replay_refresh_btn"):
            st.cache_data.clear()
            st.rerun()
            
    run_dir, has_manifest, _ = next(c for c in candidates if c[0].name == chosen_name)
    manifest_meta = _read_json_fast(run_dir / "manifest.json", {})
    if not has_manifest:
        st.info("⏳ Run in progress — click **Refresh** to load newly written replays.")
        
    replay_files = sorted((run_dir / "replays").glob("*.json")) if (run_dir / "replays").is_dir() else []
    
    # Parse combos including item indices if present (e.g., model__drop__roll__item_00)
    available_items = []
    base_combos_set = set()
    for f in replay_files:
        stem = f.stem
        parts = stem.split("__")
        if len(parts) >= 3:
            available_items.append(stem)
            base_combos_set.add("__".join(parts[:3]))
            
    if not available_items:
        st.warning("No replay JSONs written yet.")
        return

    base_combos = sorted(list(base_combos_set))
    
    # Selectors
    sel1, sel2, sel3, sel4 = st.columns(4)
    
    with sel1:
        # Extract unique models
        models = sorted(set(c.split("__")[0] for c in base_combos))
        chosen_model = st.selectbox("Model", models, index=0, key="replay_model")
        
    with sel2:
        # Extract unique dropout modes for selected model
        drops = sorted(set(c.split("__")[1] for c in base_combos if c.startswith(chosen_model)))
        if not drops: drops = ["no_dropout"] # Fallback
        if st.session_state.get("replay_drop") not in drops:
            st.session_state["replay_drop"] = drops[0]
        chosen_drop = st.selectbox("Dropout Mode", drops, key="replay_drop")
        
    with sel3:
        # Extract unique rollout modes
        rolls = sorted(set(c.split("__")[2] for c in base_combos if c.startswith(f"{chosen_model}__{chosen_drop}")))
        if not rolls: rolls = ["autoregressive_rollout"] # Fallback
        if st.session_state.get("replay_roll") not in rolls:
            st.session_state["replay_roll"] = rolls[0]
        chosen_roll = st.selectbox("Rollout Mode", rolls, key="replay_roll")
        
    # Filter items for the selected base combo
    selected_base_combo = f"{chosen_model}__{chosen_drop}__{chosen_roll}"
    combo_items = [x for x in available_items if x.startswith(selected_base_combo)]
    combo_items.sort(key=lambda x: int(x.split("__item_")[-1]) if "__item_" in x else 0)
    
    with sel4:
        if not combo_items:
            st.warning("No items for this combination.")
            return
            
        sel_item = st.selectbox(
            "Select Object / Item", 
            combo_items, 
            format_func=lambda x: x.replace(f"{selected_base_combo}__", "Item: ") if "__item_" in x else "Primary Item",
            key="replay_item_select"
        )

    # Load the specific selected item
    detail = _read_json_fast(run_dir / "replays" / f"{sel_item}.json", {})
    if not detail:
        st.warning(f"Replay JSON not found for `{sel_item}`.")
        return
        
    # Use the specific item ID as the combo_id for downstream keys
    combo_id = sel_item 

    tab_3d, tab_io, tab_5s, tab_bench, tab_steps = st.tabs([
        "Model Output Replay", "Input → Output Inspector", "5s Snapshots",
        "Benchmark Table", "Step Telemetry",
    ])
    
    with tab_3d:
        mets = detail.get("metrics") or {}
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rollout Mode", str(detail.get("rollout_mode") or chosen_roll))
        m2.metric("FDE 0.50s (mm)", str(mets.get("fde_0.50s_mm", "N/A")))
        m3.metric("ADE 0.50s (mm)", str(mets.get("ade_0.50s_mm", "N/A")))
        m4.metric("Session", str(detail.get("session_key", "N/A")))

        # FIX: Force silence and hide GT utterances for unconditioned rollouts
        is_unconditioned = str(detail.get("conditioning", "")).startswith("unconditioned") \
                           or str(detail.get("rollout_mode", "")).endswith("rollout")
        
        if is_unconditioned:
            safe_audio_path = ""
            safe_utterances = []
        else:
            safe_audio_path = _resolve_replay_audio(
                str(detail.get("session_key", "")), str(manifest_meta.get("version", "v1"))
            )
            safe_utterances = detail.get("utterances") or []

        render_gaze_progressive_3d_replay(
            replay_3d=detail.get("replay_3d") or {},
            combo_id=combo_id,
            utterances=safe_utterances,
            steps=detail.get("steps") or [],
            snapshots_5s=detail.get("snapshots_5s"),
            target_hz=float(detail.get("target_hz", 30.0)),
            audio_path=safe_audio_path,
            upright_z_up=True,
            key_salt="replay",
            detail=detail,
        )
        
        with st.expander("Training & Model Metadata (Collapsed)", expanded=False):
            m_det = detail.get("model_details") or {}
            txt_head = detail.get("text_head") or {}
            st.json({
                "model_class": m_det.get("model_class", detail.get("model", "N/A")),
                "best_epoch": detail.get("best_epoch", "N/A"),
                "loss": detail.get("loss", "N/A"),
                "loss_components": detail.get("loss_components") or {},
                "weights_source": detail.get("weights_source", "N/A"),
                "predicted_text": txt_head.get("predicted_text", "N/A"),
                "generated_texts": txt_head.get("generated_texts") or [],
                "generated_texts_with_ts": txt_head.get("generated_texts_with_ts") or [],
                "text_cosine_similarity": txt_head.get("cosine_similarity"),
                "hparams": m_det.get("hparams") or {},
            })
            
    with tab_io:
        _render_full_io_inspector(detail=detail, combo_id=combo_id, key_salt="tab_io")
        
    with tab_5s:
        snaps = detail.get("snapshots_5s")
        if snaps is None:
            snaps = ((detail.get("replay_3d") or {}).get("snapshots_5s")) or []
        _render_5s_snapshot_viewer(snaps, combo_id=combo_id, key_salt="tab5s")
        
    with tab_bench:
        summary_rows = _read_json_fast(run_dir / "summary_table.json", [])
        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
        else:
            st.json(detail.get("metrics") or {})
            
    with tab_steps:
        steps = detail.get("steps") or []
        if steps:
            st.dataframe(pd.DataFrame(steps), use_container_width=True, height=300)
        else:
            st.info("No step telemetry in this replay.")