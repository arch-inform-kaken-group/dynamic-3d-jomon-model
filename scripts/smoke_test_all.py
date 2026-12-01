import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=".*LeafSpec.*")
warnings.filterwarnings("ignore", message=".*does not have many workers.*")

import numpy as np
import pandas as pd
import pytorch_lightning as pl
from scipy.spatial import cKDTree
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import KinematicsConfig
from models.sequence_dataset import (
    JomonGazeSequenceDataset,
    UtteranceEmbedder,
    build_utterance_presence_splits,
    collate_gaze_windows,
)
from models.trajectory_jepa import compute_trajectory_losses
from processing.geometry_align import (
    build_and_save_mesh_cache,
    load_triangle_mesh_o3d,
    project_trajectory_onto_mesh,
)
from processing.ingest_gaze import GAZE_COLUMNS, compute_kinematics, load_and_clean_gaze_tsv
from processing.metadata import (
    audit_session_folders,
    filter_sessions,
    parse_dynamic_session_path,
)
import processing.transcribe_audio as ta
from training.eval_horizons import compute_horizon_metrics
from training.train_jepa import GazeTrajectoryLightningModule


def apply_up_axis_transform(points_or_vec: Any, upright_z_up: bool = True) -> np.ndarray:
    arr = np.asarray(points_or_vec, dtype=np.float32)
    if arr.size == 0 or not upright_z_up:
        return arr
    out = arr.copy()
    if out.shape[-1] >= 3:
        y = out[..., 1].copy()
        z = out[..., 2].copy()
        out[..., 1] = -z
        out[..., 2] = y
    return out


def compute_sliding_vertex_heatmap(
    vertices: np.ndarray,
    gaze_points: np.ndarray,
    timestamps: np.ndarray,
    current_t: float,
    window_sec: float = 2.0,
    sigma_mm: float = 18.0,
) -> np.ndarray:
    verts = np.asarray(vertices, dtype=np.float32)
    if verts.ndim != 2 or verts.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    pts = np.asarray(gaze_points, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0 or len(ts) == 0:
        return np.zeros((verts.shape[0],), dtype=np.float32)

    mask = (ts <= float(current_t)) & (ts >= float(current_t) - float(window_sec))
    active_pts = pts[mask] if np.any(mask) else pts[-1:]
    diff = verts[:, None, :] - active_pts[None, :, :]
    dist_sq = np.sum(diff ** 2, axis=-1)
    weights = np.exp(-dist_sq / (2.0 * max(sigma_mm, 1e-3) ** 2))
    scores = weights.sum(axis=1)
    max_val = float(scores.max()) if scores.size > 0 else 0.0
    return (scores / max_val).astype(np.float32) if max_val > 1e-8 else np.zeros_like(scores)


def build_kinematics_timeline(
    df_traj: pd.DataFrame,
    current_t: float = 0.0,
    utterances: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if df_traj is None or df_traj.empty:
        return {"rows": 0, "current_t": float(current_t), "active_utterances": []}
    utts = utterances or []
    active = [
        u for u in utts
        if float(u.get("start", 0.0)) <= float(current_t) <= float(u.get("end", 0.0)) + 1.0
    ]
    return {
        "rows": int(len(df_traj)),
        "current_t": float(current_t),
        "active_utterances": active,
    }


def _normalize_utterance(raw_u: Dict[str, Any], idx: int = 0) -> Dict[str, Any]:
    start = float(raw_u.get("start", raw_u.get("start_sec", 0.0)))
    end = float(raw_u.get("end", raw_u.get("end_sec", start)))
    return {
        "id": raw_u.get("id", idx),
        "start": round(start, 3),
        "end": round(end, 3),
        "text": str(raw_u.get("text", raw_u.get("transcript", ""))).strip(),
        "raw_asr_text": str(raw_u.get("raw_asr_text", raw_u.get("text", ""))).strip(),
        "triage_status": str(raw_u.get("triage_status", "verified")),
        "confidence": float(raw_u.get("confidence", 1.0)),
    }


def _normalize_transcript_payload(
    payload: Dict[str, Any],
    session_key: str,
    manifest_row: Optional[pd.Series] = None,
    audio_path: str = "",
) -> Dict[str, Any]:
    raw_utts = payload.get("utterances") or []
    norm_utts = [_normalize_utterance(u, idx=i) for i, u in enumerate(raw_utts) if isinstance(u, dict)]
    meta_dict = manifest_row.to_dict() if isinstance(manifest_row, pd.Series) else {}
    return {
        "session_key": str(payload.get("session_key") or session_key),
        "session_folder": str(payload.get("session_folder") or meta_dict.get("session_folder", "")),
        "artifact_type": str(payload.get("artifact_type") or meta_dict.get("artifact_type", "")),
        "vessel_id": str(payload.get("vessel_id") or meta_dict.get("vessel_id", "")),
        "audio_path": str(payload.get("audio_path") or audio_path or meta_dict.get("raw_audio_path", "")),
        "language": str(payload.get("language") or meta_dict.get("language", "ja")),
        "asr_model": str(payload.get("asr_model", "")),
        "refiner_model": str(payload.get("refiner_model", "")),
        "utterances": norm_utts,
    }


class _FastSmokeEmbedder(UtteranceEmbedder):
    def __init__(self, embed_dim: int = 64, cache_dir: Path = Path("/tmp/jomon_smoke_emb")) -> None:
        super().__init__(
            model_name="intfloat/multilingual-e5-small",
            cache_dir=cache_dir,
            device="cpu",
            fallback_dim=embed_dim,
        )
        self.embed_dim = embed_dim

    def encode_texts(self, texts: List[str]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for t in sorted({x.strip() for x in texts if x and x.strip()}):
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            vec = rng.standard_normal(self.embed_dim).astype(np.float32)
            vec /= np.linalg.norm(vec) + 1e-8
            out[t] = vec
        return out


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device=device) if isinstance(v, torch.Tensor) else list(v) if isinstance(v, list) else v)
        for k, v in batch.items()
    }


def _make_version_cfg(version: str, processed_root: Optional[Path] = None) -> KinematicsConfig:
    kwargs: Dict[str, Any] = {"dataset_version": version}
    if processed_root is not None:
        kwargs["processed_root"] = processed_root
    return KinematicsConfig(**kwargs)


def _resolve_real_mesh_path(cfg: KinematicsConfig, meta: Dict[str, Any]) -> Optional[Path]:
    candidates: List[Path] = []
    vessel_id = str(meta.get("vessel_id", "")).strip()
    vessel_base_id = str(meta.get("vessel_base_id", "")).strip()

    mesh_roots = [cfg.raw_mesh_dir, ROOT_DIR / "models", Path("models")]
    names = [n for n in [vessel_id, vessel_base_id] if n and n.upper() != "UNKNOWN"]
    for m_root in mesh_roots:
        if not m_root:
            continue
        p_root = Path(m_root)
        for name in names:
            for ext in (".obj", ".ply", ".stl", ".glb"):
                candidates.append(p_root / f"{name}{ext}")
        if p_root.exists() and p_root.is_dir():
            for p in sorted(p_root.iterdir()):
                if p.suffix.lower() in {".obj", ".ply", ".stl", ".glb"}:
                    low = p.stem.lower()
                    if any(n.lower() in low for n in names):
                        candidates.append(p)

    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def _discover_any_mesh_files(cfg: KinematicsConfig) -> List[Path]:
    found: List[Path] = []
    for root in [cfg.raw_mesh_dir, ROOT_DIR / "models", Path("models")]:
        if root and Path(root).exists():
            for ext in ("*.obj", "*.ply", "*.stl", "*.glb"):
                found.extend(sorted(Path(root).rglob(ext)))
    return found


def _extract_upright_mesh_payload(mesh_path: Optional[Path], max_faces: int = 8000) -> Dict[str, Any]:
    if mesh_path is None or not Path(mesh_path).exists():
        return {"verts": [], "faces": [], "vertex_colors": []}

    mesh = load_triangle_mesh_o3d(Path(mesh_path))
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(
            target_number_of_triangles=max_faces,
            boundary_weight=10.0,
        )
    mesh.compute_vertex_normals()

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    vcolors: List[str] = []
    if mesh.has_vertex_colors() and len(verts) > 0:
        rgb = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
        vcolors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]

    verts_up = apply_up_axis_transform(verts, upright_z_up=True)
    return {
        "verts": np.round(verts_up, 2).tolist(),
        "faces": faces.tolist(),
        "vertex_colors": vcolors,
    }


def _load_real_transcript_if_exists(
    cfg: KinematicsConfig,
    session_key: str,
    meta: Dict[str, Any],
    gaze_tsv_path: Path,
) -> Tuple[Dict[str, Any], bool]:
    cand_paths = [
        cfg.processed_transcript_dir / f"{session_key}_transcript.json",
        gaze_tsv_path.parent / "transcript.json",
        gaze_tsv_path.parent / f"{session_key}_transcript.json",
    ]
    for tp in cand_paths:
        if tp.exists() and tp.is_file():
            try:
                with open(tp, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                payload.setdefault("session_key", session_key)
                payload.setdefault("session_folder", meta.get("session_folder", ""))
                payload.setdefault("artifact_type", meta.get("artifact_type", ""))
                payload.setdefault("vessel_id", meta.get("vessel_id", ""))
                payload.setdefault("utterances", [])
                return payload, True
            except Exception:
                pass

    return {
        "session_key": session_key,
        "session_folder": meta.get("session_folder", ""),
        "artifact_type": meta.get("artifact_type", ""),
        "vessel_id": meta.get("vessel_id", ""),
        "audio_path": "",
        "language": meta.get("language", "ja"),
        "asr_model": cfg.asr_model_id,
        "refiner_model": "",
        "utterances": [],
    }, False


def _select_real_instances(
    cfg: KinematicsConfig,
    tsv_files: List[Path],
    max_instances: int = 4,
) -> List[Dict[str, Any]]:
    raw_dir = cfg.active_raw_dir
    any_meshes = _discover_any_mesh_files(cfg)
    parsed: List[Dict[str, Any]] = []

    if cfg.manifest_path.exists():
        mdf = pd.read_parquet(cfg.manifest_path)
        for _, r in mdf.iterrows():
            pq_str = str(r.get("traj_parquet_path", ""))
            pq_path = Path(pq_str) if pq_str else (cfg.processed_traj_dir / f"{r.get('session_key', '')}.parquet")
            if not pq_path.exists():
                cand = cfg.processed_traj_dir / pq_path.name
                if cand.exists():
                    pq_path = cand
            if pq_path.exists():
                meta = {
                    "session_key": str(r.get("session_key", pq_path.stem)),
                    "session_folder": str(r.get("session_folder", "UNKNOWN")),
                    "artifact_type": str(r.get("artifact_type", "unknown")),
                    "vessel_id": str(r.get("vessel_id", "UNKNOWN")),
                    "vessel_base_id": str(r.get("vessel_base_id", "UNKNOWN")),
                    "language": str(r.get("language", cfg.asr_language)),
                }
                mesh_path = _resolve_real_mesh_path(cfg, meta)
                if mesh_path is None and any_meshes:
                    mesh_path = any_meshes[len(parsed) % len(any_meshes)]
                gaze_p = Path(str(r.get("raw_gaze_path", "")))
                parsed.append({
                    "tsv_path": gaze_p if gaze_p.exists() else pq_path,
                    "parquet_path": pq_path,
                    "meta": meta,
                    "mesh_path": mesh_path,
                })

    candidates = list(tsv_files)
    if not candidates and raw_dir.exists():
        for pat in ("*.tsv", "*.csv", "*.txt"):
            hits = [
                f for f in sorted(raw_dir.rglob(pat))
                if f.name.lower() not in {"filelist.txt", "readme.txt", "notes.txt"}
                and ("gaze" in f.name.lower() or f.suffix.lower() == ".tsv")
            ]
            if hits:
                candidates = hits
                break

    for p in candidates:
        meta = parse_dynamic_session_path(p, root_dir=raw_dir)
        mesh_path = _resolve_real_mesh_path(cfg, meta)
        if mesh_path is None and any_meshes:
            mesh_path = any_meshes[len(parsed) % len(any_meshes)]
        if mesh_path is not None:
            parsed.append({"tsv_path": p, "meta": meta, "mesh_path": mesh_path})

    if not parsed:
        raise RuntimeError(
            f"No real gaze sessions/meshes found. active_raw_dir={raw_dir} (exists={raw_dir.exists()}, "
            f"gaze_candidates={len(candidates)}), manifest_path={cfg.manifest_path} "
            f"(exists={cfg.manifest_path.exists()}), mesh_dir={cfg.raw_mesh_dir} "
            f"(exists={Path(cfg.raw_mesh_dir).exists()}, meshes_found={len(any_meshes)})."
        )

    chosen: List[Dict[str, Any]] = []
    seen_types = set()
    for item in parsed:
        atype = item["meta"].get("artifact_type", "")
        if atype not in seen_types:
            chosen.append(item)
            seen_types.add(atype)
        if len(chosen) >= max_instances:
            break

    for item in parsed:
        if item not in chosen:
            chosen.append(item)
        if len(chosen) >= max_instances:
            break

    return chosen


def _load_raw_mesh_points_mm(rec: Dict[str, Any], fallback_norm: np.ndarray, fallback_radius: float) -> np.ndarray:
    npz_p = rec.get("mesh_npz_path")
    if npz_p and Path(npz_p).exists():
        with np.load(npz_p) as d:
            if "points_mm" in d:
                return np.asarray(d["points_mm"], dtype=np.float32)
    return fallback_norm * fallback_radius


def _extract_real_30s_gt_from_traj(
    traj_df: Optional[pd.DataFrame],
    start_t: float,
    target_steps: int,
    target_hz: float,
    fallback_xyz: np.ndarray,
    fallback_fix: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if traj_df is None or traj_df.empty:
        tiles_xyz, tiles_fix = [], []
        while sum(len(a) for a in tiles_xyz) < target_steps:
            tiles_xyz.append(fallback_xyz)
            tiles_fix.append(fallback_fix)
        xyz = np.vstack(tiles_xyz)[:target_steps]
        fix = np.concatenate(tiles_fix)[:target_steps]
        ts_grid = start_t + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
        return xyz, fix, ts_grid

    x_c = "proj_x" if "proj_x" in traj_df.columns else "x_smooth" if "x_smooth" in traj_df.columns else "x"
    y_c = "proj_y" if "proj_y" in traj_df.columns else "y_smooth" if "y_smooth" in traj_df.columns else "y"
    z_c = "proj_z" if "proj_z" in traj_df.columns else "z_smooth" if "z_smooth" in traj_df.columns else "z"
    pts_all = traj_df[[x_c, y_c, z_c]].to_numpy(dtype=np.float32)
    fix_all = (
        traj_df["is_fixation"].to_numpy(dtype=np.float32)
        if "is_fixation" in traj_df.columns
        else np.zeros(len(pts_all), dtype=np.float32)
    )

    if "timestamp" in traj_df.columns and len(traj_df) > 0:
        ts_all = traj_df["timestamp"].to_numpy(dtype=np.float32)
        start_idx = int(np.argmin(np.abs(ts_all - start_t)))
        t_grid = ts_all[start_idx] + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
        idx_grid = np.clip(np.searchsorted(ts_all, t_grid), 0, len(pts_all) - 1)
        return pts_all[idx_grid], fix_all[idx_grid], t_grid

    idx_grid = np.clip(np.arange(1, target_steps + 1), 0, len(pts_all) - 1)
    ts_grid = start_t + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
    return pts_all[idx_grid], fix_all[idx_grid], ts_grid


def _build_progressive_step_segments(
    mesh_pts_up: np.ndarray,
    gaze_pts_up: np.ndarray,
    step_timestamps: np.ndarray,
    utterances: List[Dict[str, Any]],
    mesh_verts_up: np.ndarray,
    mesh_vcolors: List[str],
    k_neighbors: int = 80,
    subsample_stride: int = 5,
    fallback_color: str = "#d4a373",
) -> List[Dict[str, Any]]:
    if len(mesh_pts_up) == 0 or len(gaze_pts_up) == 0:
        return []

    has_vcolors = len(mesh_verts_up) > 0 and len(mesh_vcolors) == len(mesh_verts_up)
    color_tree = cKDTree(mesh_verts_up.astype(np.float32)) if has_vcolors else None

    progressive_steps: List[Dict[str, Any]] = []
    for s_idx in range(0, len(gaze_pts_up), max(1, subsample_stride)):
        g_pt = gaze_pts_up[s_idx]
        t_sec = float(step_timestamps[s_idx]) if s_idx < len(step_timestamps) else float(s_idx / 30.0)
        dists = np.linalg.norm(mesh_pts_up - g_pt, axis=-1)
        nn_idx = np.argsort(dists)[: min(k_neighbors, len(mesh_pts_up))]
        seg_pts = mesh_pts_up[nn_idx]

        if color_tree is not None and len(seg_pts) > 0:
            _, c_idx = color_tree.query(seg_pts.astype(np.float32), k=1)
            seg_colors = [mesh_vcolors[int(i)] for i in c_idx]
        else:
            seg_colors = [fallback_color] * len(seg_pts)

        related_utts = []
        for u in utterances:
            u_s = float(u.get("start", 0.0))
            u_e = float(u.get("end", u_s))
            if (u_s - 1.5) <= t_sec <= (u_e + 2.5):
                related_utts.append({
                    "id": u.get("id"),
                    "start": round(u_s, 2),
                    "end": round(u_e, 2),
                    "text": u.get("text", ""),
                    "relation": "coincides_with_gaze" if (u_s - 0.5) <= t_sec <= (u_e + 0.5) else "preceding_or_following_text",
                })

        progressive_steps.append({
            "step": int(s_idx + 1),
            "timestamp_sec": round(t_sec, 3),
            "gaze_pos_mm": np.round(g_pt, 2).tolist(),
            "segment_center_mm": np.round(seg_pts.mean(axis=0), 2).tolist(),
            "segment_points_mm": np.round(seg_pts, 2).tolist(),
            "segment_colors": seg_colors,
            "related_utterances": related_utts,
        })

    return progressive_steps


def _extract_window_segments_and_utterances(
    batch: Dict[str, Any],
    records: List[Dict[str, Any]],
    sample_idx: int = 0,
    max_surf_pts: int = 2400,
) -> Dict[str, Any]:
    s_key = batch["session_key"][sample_idx]
    radius_mm = (
        float(batch["vessel_radius_mm"][sample_idx].item())
        if "vessel_radius_mm" in batch
        else 100.0
    )
    rec_match = next((r for r in records if r.get("session_key") == s_key), {})

    if "mesh_points_norm" in batch:
        norm_pts = batch["mesh_points_norm"][sample_idx].detach().cpu().numpy()
    elif "mesh_points_mm" in batch:
        norm_pts = batch["mesh_points_mm"][sample_idx].detach().cpu().numpy() / max(radius_mm, 1e-3)
    else:
        norm_pts = np.zeros((1, 3), dtype=np.float32)

    mesh_pts_mm = _load_raw_mesh_points_mm(rec_match, norm_pts, radius_mm)

    if "ctx_pos_mm" in batch:
        ctx_pos_mm = batch["ctx_pos_mm"][sample_idx].detach().cpu().numpy()
    elif "ctx_pos_norm" in batch:
        ctx_pos_mm = batch["ctx_pos_norm"][sample_idx].detach().cpu().numpy() * radius_mm
    elif "ctx_x" in batch:
        ctx_pos_mm = batch["ctx_x"][sample_idx, :, :3].detach().cpu().numpy() * radius_mm
    else:
        ctx_pos_mm = np.zeros((1, 3), dtype=np.float32)

    if "fut_pos_mm" in batch:
        fut_pos_mm = batch["fut_pos_mm"][sample_idx].detach().cpu().numpy()
    elif "fut_pos_norm" in batch:
        fut_pos_mm = batch["fut_pos_norm"][sample_idx].detach().cpu().numpy() * radius_mm
    else:
        fut_pos_mm = np.zeros((1, 3), dtype=np.float32)

    gaze_anchors = np.vstack([ctx_pos_mm, fut_pos_mm])
    n_seg = min(5, len(gaze_anchors))
    seg_indices = (
        np.linspace(0, max(0, len(gaze_anchors) - 1), num=n_seg, dtype=int)
        if len(gaze_anchors) > 0
        else np.array([0])
    )
    fov_chunks: List[np.ndarray] = []
    gazed_segments: List[Dict[str, Any]] = []
    k_per_seg = max(32, 160 // max(1, len(seg_indices)))

    for seg_i, g_idx in enumerate(seg_indices):
        g_pt = gaze_anchors[g_idx]
        dists = np.linalg.norm(mesh_pts_mm - g_pt, axis=-1)
        nn_idx = np.argsort(dists)[: min(k_per_seg, len(mesh_pts_mm))]
        seg_pts = mesh_pts_mm[nn_idx]
        fov_chunks.append(seg_pts)
        gazed_segments.append({
            "segment_id": int(seg_i),
            "anchor_mm": np.round(apply_up_axis_transform(g_pt[None, :], upright_z_up=True)[0], 2).tolist(),
            "num_points": int(len(seg_pts)),
            "points_mm": np.round(apply_up_axis_transform(seg_pts, upright_z_up=True), 2).tolist(),
        })

    fov_pts_mm = np.vstack(fov_chunks) if fov_chunks else mesh_pts_mm[: min(128, len(mesh_pts_mm))]

    ctx_fix = (
        batch["ctx_fixation"][sample_idx].detach().cpu().numpy()
        if "ctx_fixation" in batch
        else batch["ctx_fix"][sample_idx].detach().cpu().numpy()
        if "ctx_fix" in batch
        else np.zeros(len(ctx_pos_mm), dtype=np.float32)
    )
    fut_fix = (
        batch["fut_fixation"][sample_idx].detach().cpu().numpy()
        if "fut_fixation" in batch
        else batch["fut_fix"][sample_idx].detach().cpu().numpy()
        if "fut_fix" in batch
        else np.zeros(len(fut_pos_mm), dtype=np.float32)
    )
    log_bias = (
        batch["log_gaze_bias"][sample_idx].detach().cpu().numpy()
        if "log_gaze_bias" in batch
        else batch["gaze_bias"][sample_idx].detach().cpu().numpy()
        if "gaze_bias" in batch
        else np.zeros(len(mesh_pts_mm), dtype=np.float32)
    )

    if len(mesh_pts_mm) > max_surf_pts:
        rng = np.random.default_rng(42)
        mesh_pts_mm = mesh_pts_mm[rng.choice(len(mesh_pts_mm), size=max_surf_pts, replace=False)]

    mesh_pts_up = apply_up_axis_transform(mesh_pts_mm, upright_z_up=True)
    fov_pts_up = apply_up_axis_transform(fov_pts_mm, upright_z_up=True)
    ctx_pos_up = apply_up_axis_transform(ctx_pos_mm, upright_z_up=True)
    fut_pos_up = apply_up_axis_transform(fut_pos_mm, upright_z_up=True)

    raw_utts = rec_match.get("utterances", [])
    t_center = float(batch["t_center"][sample_idx].item()) if "t_center" in batch else 0.0

    active_utts: List[Dict[str, Any]] = []
    all_utts: List[Dict[str, Any]] = []
    for u in raw_utts:
        u_start = float(u.get("start", 0.0))
        u_end = float(u.get("end", u_start))
        u_txt = str(u.get("text", "")).strip()
        item = {
            "id": u.get("id", len(all_utts)),
            "start": round(u_start, 3),
            "end": round(u_end, 3),
            "text": u_txt,
            "triage_status": u.get("triage_status", ""),
            "overlaps_window": bool((u_start - 2.0) <= t_center <= (u_end + 2.0)),
        }
        all_utts.append(item)
        if item["overlaps_window"]:
            active_utts.append(item)

    has_speech_in = (
        bool(batch["has_speech_input"][sample_idx].item() > 0.5)
        if "has_speech_input" in batch
        else False
    )
    has_speech_tgt = (
        bool(batch["has_speech_target"][sample_idx].item() > 0.5)
        if "has_speech_target" in batch
        else False
    )

    return {
        "session_key": s_key,
        "artifact_type": rec_match.get("artifact_type", ""),
        "vessel_id": rec_match.get("vessel_id", ""),
        "vessel_radius_mm": round(radius_mm, 3),
        "t_center_sec": round(t_center, 4),
        "has_speech_input": has_speech_in,
        "has_speech_target": has_speech_tgt,
        "gaze_only_training_supported": True,
        "window_utterances": active_utts,
        "session_utterances": all_utts,
        "object_surface_mm": np.round(mesh_pts_up, 2).tolist(),
        "foveal_point_cloud_mm": np.round(fov_pts_up, 2).tolist(),
        "gazed_segments": gazed_segments,
        "ctx_pos_mm": np.round(ctx_pos_up, 2).tolist(),
        "fut_pos_mm": np.round(fut_pos_up, 2).tolist(),
        "ctx_fixation": np.round(ctx_fix, 2).tolist(),
        "fut_fixation": np.round(fut_fix, 2).tolist(),
        "log_gaze_bias_stats": {
            "min": round(float(log_bias.min()), 4),
            "mean": round(float(log_bias.mean()), 4),
            "max": round(float(log_bias.max()), 4),
        },
    }


def _match_nearest_utterance(
    pred_speech_vec: Optional[torch.Tensor],
    utterance_texts: List[str],
    embedder: _FastSmokeEmbedder,
) -> Dict[str, Any]:
    if pred_speech_vec is None or not utterance_texts:
        return {
            "predicted_utterance": "[No speech target / silent window]",
            "similarity": None,
            "top_candidates": [],
        }

    p_np = pred_speech_vec.detach().cpu().numpy().astype(np.float32)
    p_norm = np.linalg.norm(p_np) + 1e-8
    p_unit = p_np / p_norm

    emb_map = embedder.encode_texts(utterance_texts)
    scored: List[Tuple[float, str]] = []
    for txt in utterance_texts:
        e = emb_map.get(txt)
        if e is None:
            continue
        sim = float(np.dot(p_unit, e / (np.linalg.norm(e) + 1e-8)))
        scored.append((round(sim, 4), txt))

    scored.sort(key=lambda x: x[0], reverse=True)
    top3 = [{"text": txt, "cosine_sim": sim} for sim, txt in scored[:3]]
    best_sim, best_txt = scored[0] if scored else (None, "[Unmatched]")
    return {
        "predicted_utterance": best_txt,
        "similarity": best_sim,
        "top_candidates": top3,
    }


def _rollout_to_duration(
    lit: GazeTrajectoryLightningModule,
    model_name: str,
    batch: Dict[str, Any],
    target_hz: float,
    rollout_sec: float = 30.0,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
    total_steps = max(1, int(round(rollout_sec * target_hz)))
    cur_batch = _move_batch_to_device(batch, lit.device)

    pos_chunks: List[torch.Tensor] = []
    fix_chunks: List[torch.Tensor] = []
    speech_chunks: List[torch.Tensor] = []
    first_loss: Optional[torch.Tensor] = None
    first_loss_comp: Optional[Dict[str, torch.Tensor]] = None

    while sum(c.shape[1] for c in pos_chunks) < total_steps:
        out = lit(cur_batch)
        if first_loss is None:
            first_loss, first_loss_comp = compute_trajectory_losses(model_name, out, cur_batch)

        step_pos = out["snapped_pos_norm"]
        step_fix = out["fix_logits"]
        pos_chunks.append(step_pos)
        fix_chunks.append(step_fix)
        if out.get("pred_speech_emb") is not None:
            sp = out["pred_speech_emb"]
            if sp.ndim == 2:
                speech_chunks.append(sp)
            elif sp.ndim == 3:
                speech_chunks.append(sp[:, -1, :])

        if "ctx_x" in cur_batch and isinstance(cur_batch["ctx_x"], torch.Tensor):
            ctx_x = cur_batch["ctx_x"]
            h_len = step_pos.shape[1]
            c_len = ctx_x.shape[1]
            if h_len >= c_len:
                next_pos = step_pos[:, -c_len:, :]
            else:
                next_pos = torch.cat([ctx_x[:, h_len:, :3], step_pos], dim=1)
            next_ctx = ctx_x.clone()
            next_ctx[:, :, :3] = next_pos
            cur_batch["ctx_x"] = next_ctx
        if "last_ctx_pos_norm" in cur_batch and isinstance(cur_batch["last_ctx_pos_norm"], torch.Tensor):
            cur_batch["last_ctx_pos_norm"] = step_pos[:, -1, :]

    full_pos = torch.cat(pos_chunks, dim=1)[:, :total_steps, :]
    full_fix = torch.cat(fix_chunks, dim=1)[:, :total_steps]
    full_speech = torch.stack(speech_chunks, dim=0) if speech_chunks else None
    return full_pos, full_fix, full_speech, first_loss, first_loss_comp


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run_and_save_smoke_bundle(
    bundle_dir: Path,
    version: str = "v1",
    with_cli_checks: bool = False,
    run_real_asr: bool = False,
    max_instances: int = 4,
    rollout_sec: float = 30.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = _make_version_cfg(version)
    raw_dir = base_cfg.active_raw_dir
    tsv_all = sorted(raw_dir.rglob("gaze.tsv")) if raw_dir.exists() else []
    selected = _select_real_instances(base_cfg, tsv_all, max_instances=max_instances)

    work_dir = bundle_dir / "_real_work"
    proc_cfg = _make_version_cfg(version, processed_root=work_dir / "processed")

    audit_df = audit_session_folders(raw_dir, expected_count=base_cfg.expected_artifacts_per_session)
    first_tsv = selected[0]["tsv_path"]
    first_raw_rows = load_and_clean_gaze_tsv(first_tsv).head(15).to_dict(orient="records") if first_tsv.suffix.lower() == ".tsv" else []

    _write_json(
        bundle_dir / "raw" / "raw_samples.json",
        {
            "is_real_data": True,
            "dataset_version": version,
            "raw_dataset_dir": str(raw_dir),
            "raw_mesh_dir": str(base_cfg.raw_mesh_dir),
            "configured_processed_root": str(base_cfg.processed_root),
            "total_discovered_gaze_files": len(tsv_all),
            "selected_real_instances": [
                {
                    "session_key": item["meta"]["session_key"],
                    "session_folder": item["meta"]["session_folder"],
                    "artifact_type": item["meta"]["artifact_type"],
                    "vessel_id": item["meta"]["vessel_id"],
                    "gaze_tsv_path": str(item["tsv_path"]),
                    "mesh_path": str(item["mesh_path"]),
                }
                for item in selected
            ],
            "raw_gaze_columns": GAZE_COLUMNS,
            "raw_gaze_head_rows": first_raw_rows,
            "folder_audit_rows": audit_df.head(40).to_dict(orient="records"),
        },
    )

    manifest_rows: List[Dict[str, Any]] = []
    processed_traj_samples: Dict[str, Any] = {}
    traj_df_by_session: Dict[str, pd.DataFrame] = {}
    mesh_cache_summary: Dict[str, Any] = {}
    transcripts_map: Dict[str, Any] = {}
    corpus_utterance_texts: List[str] = []
    mesh_by_session: Dict[str, Dict[str, Any]] = {}

    proc_cfg.processed_transcript_dir.mkdir(parents=True, exist_ok=True)
    df_proj_last: Optional[pd.DataFrame] = None
    last_payload: Optional[Dict[str, Any]] = None

    for item in selected:
        p = item["tsv_path"]
        meta = item["meta"]
        obj_path = item["mesh_path"]
        mesh_by_session[meta["session_key"]] = _extract_upright_mesh_payload(obj_path)

        pre_pq = item.get("parquet_path")
        if pre_pq is not None and Path(pre_pq).exists():
            df_proj = pd.read_parquet(pre_pq)
        else:
            df_clean = load_and_clean_gaze_tsv(p)
            df_kin = compute_kinematics(df_clean)
            if obj_path is not None:
                mesh_o3d = load_triangle_mesh_o3d(obj_path)
                df_proj = project_trajectory_onto_mesh(
                    df_kin, mesh_o3d, ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm
                )
            else:
                df_proj = df_kin

        df_proj_last = df_proj
        traj_df_by_session[meta["session_key"]] = df_proj

        existing_cache = base_cfg.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
        cache_npz = proc_cfg.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        if existing_cache.exists():
            shutil.copy2(existing_cache, cache_npz)
        elif not cache_npz.exists() and obj_path is not None:
            mesh_o3d_c = load_triangle_mesh_o3d(obj_path)
            build_and_save_mesh_cache(mesh_o3d_c, cache_npz, num_sample_points=base_cfg.mesh_cache_num_points)

        if cache_npz.exists():
            with np.load(cache_npz) as npz_data:
                mesh_cache_summary[meta["vessel_base_id"]] = {
                    "mesh_file": str(obj_path),
                    "cache_file": str(existing_cache if existing_cache.exists() else cache_npz),
                    "keys": list(npz_data.keys()),
                    "points_mm_shape": list(npz_data["points_mm"].shape),
                    "vessel_radius_mm": float(npz_data["vessel_radius_mm"]),
                    "sample_points_mm": np.round(npz_data["points_mm"][:16], 3).tolist(),
                }

        out_pq = proc_cfg.processed_traj_dir / f"{meta['session_key']}.parquet"
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        df_proj.to_parquet(out_pq, index=False)

        processed_traj_samples[meta["session_key"]] = {
            "vessel_id": meta["vessel_id"],
            "artifact_type": meta["artifact_type"],
            "mesh_path": str(obj_path),
            "num_rows": int(len(df_proj)),
            "columns": list(df_proj.columns),
            "dropout_frames": int(df_proj["is_dropout"].sum()) if "is_dropout" in df_proj.columns else 0,
            "ray_miss_frames": int(df_proj["is_ray_miss"].sum()) if "is_ray_miss" in df_proj.columns else 0,
            "rows_sample": df_proj.head(25).to_dict(orient="records"),
        }

        t_payload, found_real_t = _load_real_transcript_if_exists(base_cfg, meta["session_key"], meta, p)
        if run_real_asr and not found_real_t:
            try:
                t_payload = ta.transcribe_session_audio(
                    session_key=meta["session_key"],
                    meta=meta,
                    audio_path=None,
                    cfg=proc_cfg,
                )
            except Exception as exc:
                t_payload["asr_note"] = f"Real ASR skipped/failed in smoke test: {exc}"

        t_out_path = proc_cfg.processed_transcript_dir / f"{meta['session_key']}_transcript.json"
        if hasattr(ta, "write_validated_json"):
            ta.write_validated_json(t_out_path, t_payload)
        else:
            _write_json(t_out_path, t_payload)

        transcripts_map[meta["session_key"]] = t_payload
        last_payload = t_payload

        for u in t_payload.get("utterances", []):
            txt = str(u.get("text", "")).strip()
            if txt:
                corpus_utterance_texts.append(txt)

        manifest_rows.append({
            **meta,
            "mesh_path": str(obj_path),
            "raw_gaze_path": str(p),
            "raw_audio_path": "",
            "traj_parquet_path": str(out_pq),
            "num_frames": int(len(df_proj)),
            "duration_sec": float(df_proj["timestamp"].max()) if "timestamp" in df_proj.columns else 0.0,
            "fixation_ratio": float(df_proj["is_fixation"].mean()) if "is_fixation" in df_proj.columns else 0.0,
            "mean_speed_mm_s": float(df_proj["speed_mm_s"].mean()) if "speed_mm_s" in df_proj.columns else 0.0,
            "utterance_count": int(len(t_payload.get("utterances", []))),
        })

    manifest_df = pd.DataFrame(manifest_rows)
    proc_cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_parquet(proc_cfg.manifest_path, index=False)

    if len(manifest_df) >= 2:
        _ = filter_sessions(manifest_df)

    if last_payload is not None and df_proj_last is not None:
        if last_payload.get("utterances"):
            _ = _normalize_utterance(last_payload["utterances"][0], idx=0)
        _ = _normalize_transcript_payload(
            last_payload,
            manifest_rows[-1]["session_key"],
            manifest_df.iloc[-1],
            "",
        )
        _ = compute_sliding_vertex_heatmap(
            np.array([[0.0, 0.0, 0.0], [50.0, 50.0, 50.0]], dtype=np.float32),
            np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            current_t=1.0,
        )
        _ = build_kinematics_timeline(
            df_proj_last,
            current_t=float(df_proj_last["timestamp"].iloc[min(10, len(df_proj_last) - 1)]) if "timestamp" in df_proj_last.columns else 0.0,
            utterances=last_payload.get("utterances", []),
        )

    _write_json(
        bundle_dir / "processed" / "processed_samples.json",
        {
            "is_real_data": True,
            "manifest_rows": manifest_rows,
            "trajectories": processed_traj_samples,
            "mesh_caches": mesh_cache_summary,
            "transcripts": transcripts_map,
        },
    )

    splits = build_utterance_presence_splits(cfg=proc_cfg, val_spoken_ratio=0.0, seed=42, verbose=False)
    embedder = _FastSmokeEmbedder(embed_dim=64, cache_dir=work_dir / "emb_cache")

    all_records = splits["train"] + splits["val_spoken"] + splits["test"]
    spoken_records = splits["train"] if splits["train"] else all_records
    silent_records = splits["test"] if splits["test"] else all_records

    hz = float(base_cfg.target_hz)
    ds_with_drop = JomonGazeSequenceDataset(
        records=all_records,
        embedder=embedder,
        target_hz=hz,
        context_sec=1.0,
        horizon_sec=0.5,
        stride_sec=0.5,
        global_pts=128,
        foveal_pts=128,
        speech_dropout_prob=0.5,
        is_train=True,
    )
    ds_no_drop = JomonGazeSequenceDataset(
        records=all_records,
        embedder=embedder,
        target_hz=hz,
        context_sec=1.0,
        horizon_sec=0.5,
        stride_sec=0.5,
        global_pts=128,
        foveal_pts=128,
        speech_dropout_prob=0.0,
        is_train=False,
    )
    ds_silent = JomonGazeSequenceDataset(
        records=silent_records,
        embedder=embedder,
        target_hz=hz,
        context_sec=1.0,
        horizon_sec=0.5,
        stride_sec=0.5,
        global_pts=128,
        foveal_pts=128,
        speech_dropout_prob=0.0,
        is_train=False,
    )
    ds_spoken = JomonGazeSequenceDataset(
        records=spoken_records,
        embedder=embedder,
        target_hz=hz,
        context_sec=1.0,
        horizon_sec=0.5,
        stride_sec=0.5,
        global_pts=128,
        foveal_pts=128,
        speech_dropout_prob=0.0,
        is_train=False,
    )

    loaders_by_mode = {
        "all_gaze_partial_speech_dropout_0.5": (all_records, DataLoader(ds_with_drop, batch_size=2, shuffle=False, collate_fn=collate_gaze_windows)),
        "all_gaze_partial_speech_dropout_0.0": (all_records, DataLoader(ds_no_drop, batch_size=2, shuffle=False, collate_fn=collate_gaze_windows)),
        "silent_gaze_only_eval": (silent_records, DataLoader(ds_silent, batch_size=2, shuffle=False, collate_fn=collate_gaze_windows)),
        "spoken_gaze_only_eval": (spoken_records, DataLoader(ds_spoken, batch_size=2, shuffle=False, collate_fn=collate_gaze_windows)),
    }

    dataset_samples: Dict[str, Any] = {}
    for mode_label, (recs, ld) in loaders_by_mode.items():
        b0 = next(iter(ld))
        seg_info = _extract_window_segments_and_utterances(b0, recs, sample_idx=0)
        dataset_samples[mode_label] = {
            "num_windows": int(len(ld.dataset)),
            "tensor_shapes": {k: list(v.shape) for k, v in b0.items() if isinstance(v, torch.Tensor)},
            "session_keys": b0["session_key"],
            "has_speech_target_values": b0["has_speech_target"].tolist(),
            "sample_0_last_ctx_pos_norm": np.round(b0["last_ctx_pos_norm"][0].numpy(), 4).tolist(),
            "sample_0_log_gaze_bias_stats": seg_info["log_gaze_bias_stats"],
            "sample_0_fut_pos_mm": seg_info["fut_pos_mm"],
            "selected_segment": seg_info,
        }

    _write_json(bundle_dir / "dataset_dataloader" / "dataloader_samples.json", dataset_samples)

    val_loader = loaders_by_mode["all_gaze_partial_speech_dropout_0.0"][1]
    sample_batch = next(iter(val_loader))
    ctx_len = int(sample_batch["ctx_x"].shape[1])
    hor_len = int(sample_batch["fut_pos_norm"].shape[1])
    ctx_dim = int(sample_batch["ctx_x"].shape[-1])

    train_loaders_by_drop = {
        "with_dropout": DataLoader(ds_with_drop, batch_size=2, shuffle=False, collate_fn=collate_gaze_windows),
        "no_dropout": DataLoader(ds_no_drop, batch_size=2, shuffle=False, collate_fn=collate_gaze_windows),
    }
    batches_by_drop = {k: next(iter(v)) for k, v in train_loaders_by_drop.items()}

    corpus_utterance_texts = sorted(set(corpus_utterance_texts))
    combinations_summary: List[Dict[str, Any]] = []
    target_steps = max(1, int(round(rollout_sec * hz)))

    for m_name in ["jepa", "gru", "scanpathformer"]:
        for drop_flag, drop_val in [("with_dropout", 0.5), ("no_dropout", 0.0)]:
            ld_comb = train_loaders_by_drop[drop_flag]
            b_comb = batches_by_drop[drop_flag]

            lit = GazeTrajectoryLightningModule(
                model_name=m_name,
                ctx_input_dim=ctx_dim,
                speech_dim=ds_with_drop.speech_dim,
                context_len=ctx_len,
                horizon_len=hor_len,
                target_hz=hz,
                d_model=64,
                n_heads=4,
                dropout=0.1,
            )
            trainer = pl.Trainer(
                max_epochs=1,
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                devices=1,
                precision="32-true",
                logger=False,
                enable_checkpointing=False,
                enable_model_summary=False,
                default_root_dir=str(work_dir / "pl_tmp"),
            )
            trainer.fit(lit, train_dataloaders=ld_comb, val_dataloaders=val_loader)

            lit.eval()
            dev = lit.device
            gpu_b = _move_batch_to_device(b_comb, dev)
            with torch.no_grad():
                radius = (
                    gpu_b["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
                    if "vessel_radius_mm" in gpu_b
                    else torch.full((gpu_b["fut_pos_norm"].shape[0], 1, 1), 100.0, device=dev)
                )
                gt_pos_mm = gpu_b["fut_pos_mm"] if "fut_pos_mm" in gpu_b else (gpu_b["fut_pos_norm"] * radius)
                gt_fix = (
                    gpu_b["fut_fixation"] if "fut_fixation" in gpu_b
                    else gpu_b.get("fut_fix", torch.zeros(gt_pos_mm.shape[:2], device=dev))
                )
                gt_xyz_raw = gt_pos_mm[0].cpu().numpy()
                gt_fix_np = gt_fix[0].cpu().numpy()

                seg_data = _extract_window_segments_and_utterances(gpu_b, all_records, sample_idx=0)
                s_key0 = b_comb["session_key"][0]
                full_mesh_0 = mesh_by_session.get(s_key0, {"verts": [], "faces": [], "vertex_colors": []})
                m_verts0 = np.asarray(full_mesh_0.get("verts", []), dtype=np.float32)
                m_vcolors0 = full_mesh_0.get("vertex_colors") or []

                t_start_0 = float(gpu_b["t_center"][0].item()) if "t_center" in gpu_b else 0.0
                gt_xyz_roll_raw, gt_fix_roll, ts_roll = _extract_real_30s_gt_from_traj(
                    traj_df=traj_df_by_session.get(s_key0),
                    start_t=t_start_0,
                    target_steps=target_steps,
                    target_hz=hz,
                    fallback_xyz=gt_xyz_raw,
                    fallback_fix=gt_fix_np,
                )

                surf_up_arr = np.asarray(seg_data["object_surface_mm"], dtype=np.float32)

                for rollout_mode in ["horizon_rollout", "autoregressive_rollout"]:
                    roll_pos_norm, roll_fix_logits, roll_speech_emb, loss_t, loss_comp_t = _rollout_to_duration(
                        lit=lit,
                        model_name=m_name,
                        batch=gpu_b,
                        target_hz=hz,
                        rollout_sec=rollout_sec,
                    )
                    if rollout_mode == "autoregressive_rollout" and hasattr(lit.model, "rollout_autoregressive"):
                        try:
                            ar_out = lit.model.rollout_autoregressive(gpu_b)
                            if "pred_speech_emb" in ar_out and ar_out["pred_speech_emb"] is not None:
                                roll_speech_emb = ar_out["pred_speech_emb"]
                        except Exception:
                            pass

                    loss_val = round(float(loss_t.item()), 5) if loss_t is not None else None
                    loss_comp = {k: round(float(v.item()), 5) for k, v in (loss_comp_t or {}).items()}

                    pred_pos_mm = roll_pos_norm * radius
                    pred_fix_prob = torch.sigmoid(roll_fix_logits)

                    gt_roll_tensor = torch.from_numpy(gt_xyz_roll_raw).unsqueeze(0).to(pred_pos_mm.device).expand_as(pred_pos_mm)
                    gt_fix_roll_tensor = torch.from_numpy(gt_fix_roll).unsqueeze(0).to(pred_fix_prob.device).expand_as(pred_fix_prob)

                    h_metrics = compute_horizon_metrics(
                        pred_pos_mm=pred_pos_mm,
                        gt_pos_mm=gt_roll_tensor,
                        pred_fix_prob=pred_fix_prob,
                        gt_fix=gt_fix_roll_tensor,
                        target_hz=hz,
                    )

                    pred_xyz_roll_up = apply_up_axis_transform(pred_pos_mm[0].cpu().numpy(), upright_z_up=True)
                    gt_xyz_roll_up = apply_up_axis_transform(gt_xyz_roll_raw, upright_z_up=True)
                    pred_fix_np = pred_fix_prob[0].cpu().numpy()
                    step_err_np = np.linalg.norm(pred_xyz_roll_up - gt_xyz_roll_up, axis=-1)

                    progressive_segments = _build_progressive_step_segments(
                        mesh_pts_up=surf_up_arr,
                        gaze_pts_up=pred_xyz_roll_up,
                        step_timestamps=ts_roll,
                        utterances=seg_data["session_utterances"],
                        mesh_verts_up=m_verts0,
                        mesh_vcolors=m_vcolors0,
                        k_neighbors=90,
                        subsample_stride=6,
                    )

                    step_speech_vec = (
                        roll_speech_emb[-1, 0]
                        if (roll_speech_emb is not None and roll_speech_emb.ndim == 3)
                        else (roll_speech_emb[0] if roll_speech_emb is not None else None)
                    )
                    gen_utt_info = _match_nearest_utterance(
                        step_speech_vec,
                        corpus_utterance_texts,
                        embedder,
                    )
                    text_head_output = {
                        "has_speech_emb_head": bool(step_speech_vec is not None),
                        "speech_emb_shape": list(roll_speech_emb.shape) if roll_speech_emb is not None else None,
                        "speech_emb_norm": round(float(step_speech_vec.norm().item()), 4) if step_speech_vec is not None else None,
                        "predicted_text": gen_utt_info["predicted_utterance"],
                        "cosine_similarity": gen_utt_info["similarity"],
                        "top_candidates": gen_utt_info["top_candidates"],
                        "ground_truth_window_texts": [u["text"] for u in seg_data["window_utterances"] if u.get("text")],
                        "ground_truth_session_texts": [u["text"] for u in seg_data["session_utterances"] if u.get("text")],
                    }

                    rollout_rows = []
                    for s_idx in range(len(step_err_np)):
                        t_off = round(float((s_idx + 1) / hz), 4)
                        t_abs = round(float(ts_roll[s_idx]), 3) if s_idx < len(ts_roll) else t_off
                        coinciding = [
                            u.get("text", "")
                            for u in seg_data["session_utterances"]
                            if (float(u.get("start", 0.0)) - 1.0) <= t_abs <= (float(u.get("end", 0.0)) + 1.5)
                        ]
                        rollout_rows.append({
                            "step": int(s_idx + 1),
                            "t_offset_sec": t_off,
                            "timestamp_sec": t_abs,
                            "pred_x_mm": round(float(pred_xyz_roll_up[s_idx, 0]), 3),
                            "pred_y_mm": round(float(pred_xyz_roll_up[s_idx, 1]), 3),
                            "pred_z_mm": round(float(pred_xyz_roll_up[s_idx, 2]), 3),
                            "gt_x_mm": round(float(gt_xyz_roll_up[s_idx, 0]), 3),
                            "gt_y_mm": round(float(gt_xyz_roll_up[s_idx, 1]), 3),
                            "gt_z_mm": round(float(gt_xyz_roll_up[s_idx, 2]), 3),
                            "step_err_mm": round(float(step_err_np[s_idx]), 3),
                            "pred_fix_prob": round(float(pred_fix_np[s_idx]), 4),
                            "gt_fix": round(float(gt_fix_roll[s_idx]), 2),
                            "related_utterances": " | ".join(coinciding),
                        })

                    combo_id = f"{m_name}__{drop_flag}__{rollout_mode}"
                    combo_payload = {
                        "combo_id": combo_id,
                        "model": m_name,
                        "dropout_mode": drop_flag,
                        "rollout_mode": rollout_mode,
                        "rollout_sec": float(rollout_sec),
                        "num_rollout_steps": int(len(rollout_rows)),
                        "speech_dropout_prob": drop_val,
                        "loss": loss_val,
                        "loss_components": loss_comp,
                        "horizon_metrics": h_metrics,
                        "text_head_output": text_head_output,
                        "rollout_preview_rows": rollout_rows,
                        "utterances_comparison": {
                            "session_key": seg_data["session_key"],
                            "has_speech_input": seg_data["has_speech_input"],
                            "has_speech_target": seg_data["has_speech_target"],
                            "training_window_utterances": seg_data["window_utterances"],
                            "training_session_utterances": seg_data["session_utterances"],
                            "generated_or_predicted_utterance": gen_utt_info,
                        },
                        "sample_output": {
                            "session_keys": b_comb["session_key"],
                            "artifact_type": seg_data["artifact_type"],
                            "vessel_id": seg_data["vessel_id"],
                            "upright_z_up": True,
                            "object_surface_mm": seg_data["object_surface_mm"],
                            "foveal_point_cloud_mm": seg_data["foveal_point_cloud_mm"],
                            "gazed_segments": seg_data["gazed_segments"],
                            "progressive_step_segments": progressive_segments,
                            "full_mesh": full_mesh_0,
                            "ctx_pos_mm": seg_data["ctx_pos_mm"],
                            "pred_pos_mm": np.round(pred_xyz_roll_up, 3).tolist(),
                            "gt_pos_mm": np.round(gt_xyz_roll_up, 3).tolist(),
                            "step_err_mm": np.round(step_err_np, 3).tolist(),
                            "pred_fix_prob": np.round(pred_fix_np, 4).tolist(),
                            "gt_fix": np.round(gt_fix_roll, 2).tolist(),
                        },
                    }
                    _write_json(bundle_dir / "combinations" / f"{combo_id}.json", combo_payload)
                    combinations_summary.append({
                        "combo_id": combo_id,
                        "model": m_name,
                        "dropout_mode": drop_flag,
                        "rollout_mode": rollout_mode,
                        "rollout_sec": float(rollout_sec),
                        "loss": loss_val,
                        "generated_utterance": gen_utt_info["predicted_utterance"],
                        "text_head_cosine_sim": gen_utt_info["similarity"],
                        **h_metrics,
                    })

        _write_json(bundle_dir / "combinations" / "combinations_table.json", combinations_summary)

    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    cli_results: Dict[str, int] = {}
    if with_cli_checks:
        cli_cmds = [
            [sys.executable, "-m", "processing.ingest_gaze", "--help"],
            [sys.executable, "-m", "processing.geometry_align", "--help"],
            [sys.executable, "-m", "processing.transcribe_audio", "--help"],
            [sys.executable, "-m", "training.train_jepa", "--help"],
            [sys.executable, "-m", "training.eval_horizons", "--help"],
        ]
        for cmd in cli_cmds:
            res = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True)
            cli_results[" ".join(cmd[2:])] = res.returncode
            assert res.returncode == 0, f"CLI failed for {cmd}: {res.stderr}"

    elapsed = round(time.perf_counter() - t0, 2)
    run_meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "is_real_data": True,
        "version": version,
        "num_real_instances": len(selected),
        "rollout_sec": float(rollout_sec),
        "elapsed_sec": elapsed,
        "bundle_dir": str(bundle_dir),
        "num_combinations": len(combinations_summary),
        "cli_results": cli_results,
    }
    _write_json(bundle_dir / "manifest.json", run_meta)

    latest_dir = ROOT_DIR / "smoke_artifacts" / "latest"
    if bundle_dir.resolve() != latest_dir.resolve():
        if latest_dir.exists():
            shutil.rmtree(latest_dir)
        shutil.copytree(bundle_dir, latest_dir)

    return run_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run smoke test on real dataset instances & real 3D meshes.")
    parser.add_argument("--version", type=str, default="v1", choices=["raw", "v1", "v2"])
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=ROOT_DIR / "smoke_artifacts" / datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    parser.add_argument("--max_instances", type=int, default=4)
    parser.add_argument("--rollout_sec", type=float, default=30.0)
    parser.add_argument("--with_cli_checks", action="store_true")
    parser.add_argument("--run_real_asr", action="store_true")
    args = parser.parse_args()

    meta = run_and_save_smoke_bundle(
        bundle_dir=args.out_dir,
        version=args.version,
        with_cli_checks=args.with_cli_checks,
        run_real_asr=args.run_real_asr,
        max_instances=args.max_instances,
        rollout_sec=args.rollout_sec,
    )
    print("=== REAL-DATA SMOKE TEST BUNDLE SAVED ===")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()