import argparse
import copy
import json
import os
import shutil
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
from processing.ingest_gaze import compute_kinematics, load_and_clean_gaze_tsv
from processing.metadata import parse_dynamic_session_path
from training.eval_horizons import compute_horizon_metrics, evaluate_model_on_records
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


class _ReplayEmbedder(UtteranceEmbedder):
    def __init__(self, embed_dim: int = 64, cache_dir: Path = Path("/tmp/jomon_replay_emb")) -> None:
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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _discover_meshes(cfg: KinematicsConfig) -> List[Path]:
    found: List[Path] = []
    search_dirs: List[Path] = []
    for d in [
        cfg.raw_mesh_dir,
        cfg.active_raw_dir,
        cfg.processed_root / cfg.dataset_version,
        cfg.mesh_feature_dir,
        ROOT_DIR / "models",
        ROOT_DIR / "data",
        Path("models"),
    ]:
        if d and Path(d).exists() and Path(d) not in search_dirs:
            search_dirs.append(Path(d))

    for d in search_dirs:
        for ext in ("*.obj", "*.ply", "*.stl", ".glb"):
            found.extend(sorted(d.rglob(ext)))
    return found


def _resolve_mesh(cfg: KinematicsConfig, meta: Dict[str, Any], all_meshes: List[Path], idx: int) -> Optional[Path]:
    recorded = str(meta.get("mesh_path", "")).strip()
    if recorded and Path(recorded).exists() and Path(recorded).is_file():
        return Path(recorded)

    names = [str(meta.get("vessel_id", "")).strip(), str(meta.get("vessel_base_id", "")).strip()]
    names = [n for n in names if n and n.upper() != "UNKNOWN"]
    for n in names:
        n_low = n.lower()
        n_alnum = "".join(ch for ch in n_low if ch.isalnum())
        for m in all_meshes:
            stem_low = m.stem.lower()
            stem_alnum = "".join(ch for ch in stem_low if ch.isalnum())
            if n_low in stem_low or (n_alnum and n_alnum in stem_alnum):
                return m

    return all_meshes[idx % len(all_meshes)] if all_meshes else None


def _extract_upright_mesh(mesh_path: Optional[Path], max_faces: int = 8000) -> Dict[str, Any]:
    if mesh_path is None or not Path(mesh_path).exists():
        return {"verts": [], "faces": [], "vertex_colors": []}
    mesh = load_triangle_mesh_o3d(Path(mesh_path))
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_faces, boundary_weight=10.0)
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


def _load_transcript(cfg: KinematicsConfig, session_key: str, meta: Dict[str, Any], gaze_path: Path) -> Dict[str, Any]:
    candidates = [
        cfg.processed_transcript_dir / f"{session_key}_transcript.json",
        gaze_path.parent / "transcript.json",
        gaze_path.parent / f"{session_key}_transcript.json",
    ]
    for cp in candidates:
        if cp.exists() and cp.is_file():
            try:
                with open(cp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                data.setdefault("session_key", session_key)
                data.setdefault("utterances", [])
                return data
            except Exception:
                pass
    return {
        "session_key": session_key,
        "artifact_type": meta.get("artifact_type", ""),
        "vessel_id": meta.get("vessel_id", ""),
        "utterances": [],
    }


def _load_raw_mesh_points_mm(rec: Dict[str, Any], fallback_norm: np.ndarray, fallback_radius: float) -> np.ndarray:
    npz_p = rec.get("mesh_npz_path")
    if npz_p and Path(npz_p).exists():
        with np.load(npz_p) as d:
            if "points_mm" in d:
                return np.asarray(d["points_mm"], dtype=np.float32)
    return fallback_norm * fallback_radius


def _extract_gt_and_eye_rollout(
    traj_df: Optional[pd.DataFrame],
    start_t: float,
    target_steps: int,
    target_hz: float,
    fallback_xyz: np.ndarray,
    fallback_fix: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if traj_df is None or traj_df.empty:
        tiles_xyz, tiles_fix = [], []
        while sum(len(a) for a in tiles_xyz) < target_steps:
            tiles_xyz.append(fallback_xyz)
            tiles_fix.append(fallback_fix)
        xyz = np.vstack(tiles_xyz)[:target_steps]
        fix = np.concatenate(tiles_fix)[:target_steps]
        ts = start_t + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
        eye_xyz = np.tile(np.array([[0.0, -450.0, 220.0]], dtype=np.float32), (target_steps, 1))
        return xyz, fix, ts, eye_xyz

    x_c = "proj_x" if "proj_x" in traj_df.columns else "x_smooth" if "x_smooth" in traj_df.columns else "x"
    y_c = "proj_y" if "proj_y" in traj_df.columns else "y_smooth" if "y_smooth" in traj_df.columns else "y"
    z_c = "proj_z" if "proj_z" in traj_df.columns else "z_smooth" if "z_smooth" in traj_df.columns else "z"
    pts_all = traj_df[[x_c, y_c, z_c]].to_numpy(dtype=np.float32)
    fix_all = (
        traj_df["is_fixation"].to_numpy(dtype=np.float32)
        if "is_fixation" in traj_df.columns
        else np.zeros(len(pts_all), dtype=np.float32)
    )

    if {"localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"}.issubset(traj_df.columns):
        eye_all = traj_df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float32)
    else:
        eye_all = np.tile(np.array([[0.0, -450.0, 220.0]], dtype=np.float32), (len(pts_all), 1))

    if "timestamp" in traj_df.columns and len(traj_df) > 0:
        ts_all = traj_df["timestamp"].to_numpy(dtype=np.float32)
        start_idx = int(np.argmin(np.abs(ts_all - start_t)))
        t_grid = ts_all[start_idx] + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
        idx_grid = np.clip(np.searchsorted(ts_all, t_grid), 0, len(pts_all) - 1)
        return pts_all[idx_grid], fix_all[idx_grid], t_grid, eye_all[idx_grid]

    idx_grid = np.clip(np.arange(1, target_steps + 1), 0, len(pts_all) - 1)
    ts_grid = start_t + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
    return pts_all[idx_grid], fix_all[idx_grid], ts_grid, eye_all[idx_grid]


def _build_progressive_segments(
    mesh_pts_up: np.ndarray,
    gaze_pts_up: np.ndarray,
    step_ts: np.ndarray,
    utterances: List[Dict[str, Any]],
    k_neighbors: int = 90,
    stride: int = 5,
) -> List[Dict[str, Any]]:
    if len(mesh_pts_up) == 0 or len(gaze_pts_up) == 0:
        return []
    out: List[Dict[str, Any]] = []
    for s_idx in range(0, len(gaze_pts_up), max(1, stride)):
        g_pt = gaze_pts_up[s_idx]
        t_sec = float(step_ts[s_idx]) if s_idx < len(step_ts) else float(s_idx / 30.0)
        dists = np.linalg.norm(mesh_pts_up - g_pt, axis=-1)
        nn_idx = np.argsort(dists)[: min(k_neighbors, len(mesh_pts_up))]
        seg_pts = mesh_pts_up[nn_idx]

        related = []
        for u in utterances:
            u_s = float(u.get("start", 0.0))
            u_e = float(u.get("end", u_s))
            if (u_s - 2.0) <= t_sec <= (u_e + 2.0):
                related.append({
                    "id": u.get("id"),
                    "start": round(u_s, 2),
                    "end": round(u_e, 2),
                    "text": u.get("text", ""),
                    "relation": "coincides_with_gaze" if (u_s - 0.5) <= t_sec <= (u_e + 0.5) else "preceding_or_following_text",
                })

        out.append({
            "step": int(s_idx + 1),
            "timestamp_sec": round(t_sec, 3),
            "gaze_pos_mm": np.round(g_pt, 2).tolist(),
            "segment_center_mm": np.round(seg_pts.mean(axis=0), 2).tolist(),
            "segment_points_mm": np.round(seg_pts, 2).tolist(),
            "related_utterances": related,
        })
    return out


def _rollout_duration(
    lit: GazeTrajectoryLightningModule,
    model_name: str,
    batch: Dict[str, Any],
    target_hz: float,
    rollout_sec: float,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[float], Dict[str, float]]:
    total_steps = max(1, int(round(rollout_sec * target_hz)))
    cur = {k: (v.clone() if isinstance(v, torch.Tensor) else list(v) if isinstance(v, list) else v) for k, v in batch.items()}
    pos_chunks, fix_chunks, sp_chunks = [], [], []
    loss_val: Optional[float] = None
    loss_comp: Dict[str, float] = {}

    while sum(c.shape[1] for c in pos_chunks) < total_steps:
        out = lit(cur)
        if loss_val is None:
            l_tot, l_dict = compute_trajectory_losses(model_name, out, cur)
            loss_val = round(float(l_tot.item()), 5)
            loss_comp = {k: round(float(v.item()), 5) for k, v in l_dict.items()}

        step_pos = out["snapped_pos_norm"]
        step_fix = out["fix_logits"]
        pos_chunks.append(step_pos)
        fix_chunks.append(step_fix)
        if out.get("pred_speech_emb") is not None:
            sp = out["pred_speech_emb"]
            sp_chunks.append(sp if sp.ndim == 2 else sp[:, -1, :])

        if "ctx_x" in cur and isinstance(cur["ctx_x"], torch.Tensor):
            ctx_x = cur["ctx_x"]
            h_len, c_len = step_pos.shape[1], ctx_x.shape[1]
            next_pos = step_pos[:, -c_len:, :] if h_len >= c_len else torch.cat([ctx_x[:, h_len:, :3], step_pos], dim=1)
            next_ctx = ctx_x.clone()
            next_ctx[:, :, :3] = next_pos
            cur["ctx_x"] = next_ctx
        if "last_ctx_pos_norm" in cur and isinstance(cur["last_ctx_pos_norm"], torch.Tensor):
            cur["last_ctx_pos_norm"] = step_pos[:, -1, :]

    full_pos = torch.cat(pos_chunks, dim=1)[:, :total_steps, :]
    full_fix = torch.cat(fix_chunks, dim=1)[:, :total_steps]
    full_sp = torch.stack(sp_chunks, dim=0) if sp_chunks else None
    return full_pos, full_fix, full_sp, loss_val, loss_comp


def _eval_val_fde(
    lit: GazeTrajectoryLightningModule,
    loader: DataLoader,
    target_hz: float,
    device: torch.device,
) -> float:
    lit.eval()
    preds, gts, f_preds, f_gts = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            gpu_b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            out = lit(gpu_b)
            rad = (
                gpu_b["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
                if "vessel_radius_mm" in gpu_b
                else torch.full((gpu_b["fut_pos_norm"].shape[0], 1, 1), 100.0, device=device)
            )
            p_mm = out["snapped_pos_norm"] * rad
            g_mm = gpu_b["fut_pos_mm"] if "fut_pos_mm" in gpu_b else (gpu_b["fut_pos_norm"] * rad)
            pf = torch.sigmoid(out["fix_logits"])
            gf = gpu_b["fut_fixation"] if "fut_fixation" in gpu_b else torch.zeros(g_mm.shape[:2], device=device)
            preds.append(p_mm.cpu())
            gts.append(g_mm.cpu())
            f_preds.append(pf.cpu())
            f_gts.append(gf.cpu())
    if not preds:
        return float("inf")
    m = compute_horizon_metrics(
        pred_pos_mm=torch.cat(preds, dim=0),
        gt_pos_mm=torch.cat(gts, dim=0),
        pred_fix_prob=torch.cat(f_preds, dim=0),
        gt_fix=torch.cat(f_gts, dim=0),
        target_hz=target_hz,
    )
    return float(m.get("fde_1.00s_mm", m.get("fde_0.50s_mm", float("inf"))))


def _fit_and_select_best_weights(
    lit: GazeTrajectoryLightningModule,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    target_hz: float,
    work_dir: Path,
    ckpt_out_path: Path,
) -> Tuple[int, float]:
    best_fde = float("inf")
    best_epoch = 1
    lit.train()
    best_state_dict = copy.deepcopy({k: v.detach().cpu() for k, v in lit.state_dict().items()})

    for ep in range(1, max(1, epochs) + 1):
        lit.train()
        ep_trainer = pl.Trainer(
            max_epochs=ep,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            precision="32-true",
            logger=False,
            enable_checkpointing=False,
            enable_model_summary=False,
            default_root_dir=str(work_dir / "pl"),
        )
        ep_trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)
        val_fde = _eval_val_fde(lit, val_loader, target_hz=target_hz, device=lit.device)
        if val_fde <= best_fde:
            best_fde = val_fde
            best_epoch = ep
            best_state_dict = copy.deepcopy({k: v.detach().cpu() for k, v in lit.state_dict().items()})

    lit.load_state_dict({k: v.to(lit.device) for k, v in best_state_dict.items()})
    lit.train()
    ckpt_out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state_dict,
            "best_epoch": best_epoch,
            "best_val_fde_1.00s_mm": best_fde,
            "hyper_parameters": dict(lit.hparams),
        },
        str(ckpt_out_path),
    )
    return best_epoch, round(best_fde, 4)


def _match_utterance(
    pred_vec: Optional[torch.Tensor],
    utterance_texts: List[str],
    embedder: _ReplayEmbedder,
) -> Dict[str, Any]:
    if pred_vec is None or not utterance_texts:
        return {"predicted_text": "[No speech target / silent window]", "cosine_similarity": None, "top_candidates": []}
    p_np = pred_vec.detach().cpu().numpy().astype(np.float32)
    p_unit = p_np / (np.linalg.norm(p_np) + 1e-8)
    emb_map = embedder.encode_texts(utterance_texts)
    scored: List[Tuple[float, str]] = []
    for txt in utterance_texts:
        e = emb_map.get(txt)
        if e is not None:
            scored.append((round(float(np.dot(p_unit, e / (np.linalg.norm(e) + 1e-8))), 4), txt))
    scored.sort(key=lambda x: x[0], reverse=True)
    return {
        "predicted_text": scored[0][1] if scored else "[Unmatched]",
        "cosine_similarity": scored[0][0] if scored else None,
        "top_candidates": [{"text": txt, "cosine_sim": sim} for sim, txt in scored[:3]],
    }


def _collect_sessions_from_config(cfg: KinematicsConfig, max_instances: int = 0) -> List[Dict[str, Any]]:
    raw_dir = cfg.active_raw_dir
    all_meshes = _discover_meshes(cfg)
    selected: List[Dict[str, Any]] = []
    limit = None if (max_instances is None or max_instances <= 0) else int(max_instances)

    if cfg.manifest_path.exists():
        mdf = pd.read_parquet(cfg.manifest_path)
        for idx, row in mdf.iterrows():
            s_key = str(row.get("session_key") or f"session_{idx}")
            pq_candidate = Path(str(row.get("traj_parquet_path", ""))) if row.get("traj_parquet_path") else Path("")
            if not pq_candidate.exists():
                alt = cfg.processed_traj_dir / f"{s_key}.parquet"
                if alt.exists():
                    pq_candidate = alt

            meta = {
                "session_key": s_key,
                "session_folder": str(row.get("session_folder", "UNKNOWN")),
                "artifact_type": str(row.get("artifact_type", "unknown")),
                "vessel_id": str(row.get("vessel_id", "UNKNOWN")),
                "vessel_base_id": str(row.get("vessel_base_id", "UNKNOWN")),
                "language": str(row.get("language", cfg.asr_language)),
                "mesh_path": str(row.get("mesh_path", "")),
            }
            m_path = _resolve_mesh(cfg, meta, all_meshes, len(selected))
            gaze_p = Path(str(row.get("raw_gaze_path", "")))
            if pq_candidate.exists() or (gaze_p.exists() and gaze_p.is_file()):
                selected.append({
                    "tsv_path": gaze_p if gaze_p.exists() else pq_candidate,
                    "meta": meta,
                    "mesh_path": m_path,
                    "existing_parquet": pq_candidate if pq_candidate.exists() else None,
                })
            if limit is not None and len(selected) >= limit:
                return selected

    if raw_dir.exists():
        gaze_tsvs = sorted(raw_dir.rglob("gaze.tsv"))
        candidates = gaze_tsvs if gaze_tsvs else [
            p for p in sorted(raw_dir.rglob("*"))
            if p.is_file()
            and p.suffix.lower() in {".tsv", ".csv", ".txt"}
            and p.name.lower() not in {"filelist.txt", "readme.txt", "notes.txt"}
            and ("gaze" in p.name.lower() or p.suffix.lower() == ".tsv")
        ]
        for p in candidates:
            try:
                meta = parse_dynamic_session_path(p, root_dir=raw_dir)
            except Exception:
                meta = {
                    "session_key": p.stem,
                    "session_folder": p.parent.name,
                    "artifact_type": "unknown",
                    "vessel_id": "UNKNOWN",
                    "vessel_base_id": "UNKNOWN",
                    "language": cfg.asr_language,
                }
            m_path = _resolve_mesh(cfg, meta, all_meshes, len(selected))
            selected.append({"tsv_path": p, "meta": meta, "mesh_path": m_path, "existing_parquet": None})
            if limit is not None and len(selected) >= limit:
                return selected

    return selected

def _print_data_stats_before_start(
    version: str,
    cfg: KinematicsConfig,
    selected: List[Dict[str, Any]],
    manifest_rows: List[Dict[str, Any]],
    splits: Dict[str, List[Dict[str, Any]]],
    train_ds: JomonGazeSequenceDataset,
    eval_ds: JomonGazeSequenceDataset,
    batch_size: int,
    epochs: int,
    rollout_sec: float,
) -> None:
    mdf = pd.DataFrame(manifest_rows) if manifest_rows else pd.DataFrame()
    total_frames = int(mdf["num_frames"].sum()) if ("num_frames" in mdf.columns and not mdf.empty) else 0
    total_dur_sec = float(mdf["duration_sec"].sum()) if ("duration_sec" in mdf.columns and not mdf.empty) else 0.0
    total_utts = int(mdf["utterance_count"].sum()) if ("utterance_count" in mdf.columns and not mdf.empty) else 0

    by_type = (
        mdf.groupby("artifact_type").size().to_dict()
        if ("artifact_type" in mdf.columns and not mdf.empty)
        else {}
    )
    by_vessel = (
        mdf.groupby("vessel_id").size().to_dict()
        if ("vessel_id" in mdf.columns and not mdf.empty)
        else {}
    )
    by_session = (
        mdf.groupby("session_folder").size().to_dict()
        if ("session_folder" in mdf.columns and not mdf.empty)
        else {}
    )
    with_mesh = int((mdf["mesh_path"].fillna("").str.len() > 0).sum()) if ("mesh_path" in mdf.columns and not mdf.empty) else 0
    with_utts = int((mdf["utterance_count"].fillna(0) > 0).sum()) if ("utterance_count" in mdf.columns and not mdf.empty) else 0

    train_steps = (len(train_ds) + batch_size - 1) // batch_size if len(train_ds) > 0 else 0
    eval_steps = (len(eval_ds) + batch_size - 1) // batch_size if len(eval_ds) > 0 else 0

    print("\n" + "=" * 72)
    print(f"[DATA STATS BEFORE START] version={version} | epochs={epochs} | rollout_sec={rollout_sec} | batch_size={batch_size}")
    print(f"  Raw dir       : {cfg.active_raw_dir} (exists={cfg.active_raw_dir.exists()})")
    print(f"  Mesh dir      : {cfg.raw_mesh_dir} (exists={cfg.raw_mesh_dir.exists()})")
    print(f"  Selected items: {len(selected)} | Manifest rows: {len(mdf)}")
    print(f"  With mesh     : {with_mesh}/{len(mdf)} | With utterances: {with_utts}/{len(mdf)} (total utts={total_utts})")
    print(f"  Total frames  : {total_frames:,} | Total duration: {total_dur_sec:.2f}s ({total_dur_sec/60.0:.2f} min)")
    print(f"  By artifact   : {by_type}")
    print(f"  By session    : {len(by_session)} session folders -> {by_session}")
    print(f"  By vessel     : {by_vessel}")
    print(
        f"  Splits (recs) : train={len(splits.get('train', []))} | "
        f"val_spoken={len(splits.get('val_spoken', []))} | "
        f"silent_test={len(splits.get('test', []))}"
    )
    print(
        f"  Windows       : train_ds={len(train_ds)} ({train_steps} batches/ep) | "
        f"eval_ds={len(eval_ds)} ({eval_steps} batches) | "
        f"ctx_dim={train_ds[0]['ctx_x'].shape[-1] if len(train_ds) > 0 else 'N/A'} | "
        f"speech_dim={train_ds.speech_dim}"
    )
    print("=" * 72 + "\n", flush=True)

def run_train_eval_replay(
    bundle_dir: Path,
    version: str = "v1",
    epochs: int = 5,
    rollout_sec: float = 30.0,
    max_instances: int = 0,
    batch_size: int = 4,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = KinematicsConfig(dataset_version=version)
    work_dir = bundle_dir / "_work"
    proc_cfg = KinematicsConfig(
        dataset_version=version,
        dataset_roots=dict(base_cfg.dataset_roots),
        raw_mesh_dir=base_cfg.raw_mesh_dir,
        processed_root=work_dir / "processed",
        target_hz=base_cfg.target_hz,
        ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm,
        hololens_2_spatial_error_mm=base_cfg.hololens_2_spatial_error_mm,
        mesh_cache_num_points=base_cfg.mesh_cache_num_points,
        asr_language=base_cfg.asr_language,
        asr_model_id=base_cfg.asr_model_id,
    )

    selected = _collect_sessions_from_config(base_cfg, max_instances=max_instances)
    if not selected:
        raise RuntimeError(
            f"No sessions + meshes found using KinematicsConfig(version={version!r}): "
            f"active_raw_dir={base_cfg.active_raw_dir} (exists={base_cfg.active_raw_dir.exists()}), "
            f"raw_mesh_dir={base_cfg.raw_mesh_dir} (exists={base_cfg.raw_mesh_dir.exists()}), "
            f"manifest_path={base_cfg.manifest_path} (exists={base_cfg.manifest_path.exists()})."
        )

    manifest_rows: List[Dict[str, Any]] = []
    traj_by_session: Dict[str, pd.DataFrame] = {}
    mesh_by_session: Dict[str, Dict[str, Any]] = {}
    transcripts_by_session: Dict[str, List[Dict[str, Any]]] = {}
    all_texts: List[str] = []

    for item in selected:
        p = item["tsv_path"]
        meta = item["meta"]
        obj_path = item["mesh_path"]
        s_key = meta["session_key"]

        mesh_by_session[s_key] = _extract_upright_mesh(obj_path)
        mesh_o3d = load_triangle_mesh_o3d(obj_path) if obj_path is not None else None

        if item.get("existing_parquet") is not None and Path(item["existing_parquet"]).exists():
            df_proj = pd.read_parquet(item["existing_parquet"])
        else:
            df_clean = load_and_clean_gaze_tsv(p)
            df_kin = compute_kinematics(df_clean)
            if mesh_o3d is not None:
                df_proj = project_trajectory_onto_mesh(
                    df_kin, mesh_o3d, ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm
                )
            else:
                df_proj = df_kin
        traj_by_session[s_key] = df_proj

        out_pq = proc_cfg.processed_traj_dir / f"{s_key}.parquet"
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        df_proj.to_parquet(out_pq, index=False)

        existing_cache = base_cfg.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
        cache_npz = proc_cfg.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        if existing_cache.exists():
            shutil.copy2(existing_cache, cache_npz)
        elif mesh_o3d is not None:
            build_and_save_mesh_cache(mesh_o3d, cache_npz, num_sample_points=base_cfg.mesh_cache_num_points)

        t_payload = _load_transcript(base_cfg, s_key, meta, p)
        utts = t_payload.get("utterances", [])
        transcripts_by_session[s_key] = utts
        for u in utts:
            txt = str(u.get("text", "")).strip()
            if txt:
                all_texts.append(txt)

        manifest_rows.append({
            **meta,
            "mesh_path": str(obj_path) if obj_path else "",
            "raw_gaze_path": str(p),
            "raw_audio_path": "",
            "traj_parquet_path": str(out_pq),
            "num_frames": int(len(df_proj)),
            "duration_sec": float(df_proj["timestamp"].max()) if "timestamp" in df_proj.columns else 0.0,
            "fixation_ratio": float(df_proj["is_fixation"].mean()) if "is_fixation" in df_proj.columns else 0.0,
            "mean_speed_mm_s": float(df_proj["speed_mm_s"].mean()) if "speed_mm_s" in df_proj.columns else 0.0,
            "utterance_count": int(len(utts)),
        })

    proc_cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest_rows).to_parquet(proc_cfg.manifest_path, index=False)

    splits = build_utterance_presence_splits(cfg=proc_cfg, val_spoken_ratio=0.0, seed=42, verbose=False)
    all_records = splits["train"] + splits["val_spoken"] + splits["test"]
    silent_test_records = splits["test"] if splits["test"] else all_records
    embedder = _ReplayEmbedder(embed_dim=64, cache_dir=work_dir / "emb")

    hz = float(base_cfg.target_hz)
    train_ds = JomonGazeSequenceDataset(
        records=all_records, embedder=embedder, target_hz=hz,
        context_sec=1.0, horizon_sec=0.5, stride_sec=0.5,
        global_pts=128, foveal_pts=128, speech_dropout_prob=0.5, is_train=True,
    )
    eval_ds = JomonGazeSequenceDataset(
        records=all_records, embedder=embedder, target_hz=hz,
        context_sec=1.0, horizon_sec=0.5, stride_sec=0.5,
        global_pts=128, foveal_pts=128, speech_dropout_prob=0.0, is_train=False,
    )
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_gaze_windows)
    sample_batch = next(iter(eval_loader))

    ctx_len = int(sample_batch["ctx_x"].shape[1])
    hor_len = int(sample_batch["fut_pos_norm"].shape[1])
    ctx_dim = int(sample_batch["ctx_x"].shape[-1])
    target_steps = max(1, int(round(rollout_sec * hz)))
    all_texts = sorted(set(all_texts))

    _print_data_stats_before_start(
        version=version,
        cfg=base_cfg,
        selected=selected,
        manifest_rows=manifest_rows,
        splits=splits,
        train_ds=train_ds,
        eval_ds=eval_ds,
        batch_size=batch_size,
        epochs=epochs,
        rollout_sec=rollout_sec,
    )

    summary_rows: List[Dict[str, Any]] = []
    for m_name in ["jepa", "gru", "scanpathformer"]:
        for drop_flag, drop_val in [("with_dropout", 0.5), ("no_dropout", 0.0)]:
            ds_comb = JomonGazeSequenceDataset(
                records=all_records, embedder=embedder, target_hz=hz,
                context_sec=1.0, horizon_sec=0.5, stride_sec=0.5,
                global_pts=128, foveal_pts=128, speech_dropout_prob=drop_val, is_train=(drop_val > 0.0),
            )
            ld_comb = DataLoader(ds_comb, batch_size=batch_size, shuffle=True, collate_fn=collate_gaze_windows)

            lit = GazeTrajectoryLightningModule(
                model_name=m_name, ctx_input_dim=ctx_dim, speech_dim=train_ds.speech_dim,
                context_len=ctx_len, horizon_len=hor_len, target_hz=hz,
                d_model=64, n_heads=4, dropout=0.1,
            )
            ckpt_path = bundle_dir / "checkpoints" / f"{m_name}__{drop_flag}_best.pt"
            best_epoch, best_val_fde = _fit_and_select_best_weights(
                lit=lit,
                train_loader=ld_comb,
                val_loader=eval_loader,
                epochs=epochs,
                target_hz=hz,
                work_dir=work_dir,
                ckpt_out_path=ckpt_path,
            )

            silent_test_eval = evaluate_model_on_records(
                lit_module=lit,
                records=silent_test_records,
                embedder=embedder,
                target_hz=hz,
                context_sec=1.0,
                horizon_sec=0.5,
                spatial_sigma_mm=base_cfg.hololens_2_spatial_error_mm,
                batch_size=batch_size,
                num_workers=0,
            )
            silent_metrics = silent_test_eval.get("metrics", {})

            lit.eval()
            with torch.no_grad():
                radius = (
                    sample_batch["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
                    if "vessel_radius_mm" in sample_batch
                    else torch.full((sample_batch["fut_pos_norm"].shape[0], 1, 1), 100.0, device=sample_batch["fut_pos_norm"].device)
                )
                gt_pos_mm = sample_batch["fut_pos_mm"] if "fut_pos_mm" in sample_batch else (sample_batch["fut_pos_norm"] * radius)
                gt_fix = sample_batch["fut_fixation"] if "fut_fixation" in sample_batch else torch.zeros(gt_pos_mm.shape[:2], device=gt_pos_mm.device)

                s_key0 = sample_batch["session_key"][0]
                rec0 = next((r for r in all_records if r.get("session_key") == s_key0), {})
                norm_pts0 = sample_batch["mesh_points_norm"][0].cpu().numpy() if "mesh_points_norm" in sample_batch else np.zeros((1, 3), dtype=np.float32)
                mesh_pts0_mm = _load_raw_mesh_points_mm(rec0, norm_pts0, float(radius[0].item()))
                if len(mesh_pts0_mm) > 2400:
                    rng = np.random.default_rng(42)
                    mesh_pts0_mm = mesh_pts0_mm[rng.choice(len(mesh_pts0_mm), size=2400, replace=False)]
                surf_up = apply_up_axis_transform(mesh_pts0_mm, upright_z_up=True)

                ctx_raw = sample_batch["ctx_x"][0, :, :3].cpu().numpy() * float(radius[0].item())
                ctx_up = apply_up_axis_transform(ctx_raw, upright_z_up=True)
                t_start = float(sample_batch["t_center"][0].item()) if "t_center" in sample_batch else 0.0

                gt_roll_raw, gt_fix_roll, ts_roll, eye_roll_raw = _extract_gt_and_eye_rollout(
                    traj_df=traj_by_session.get(s_key0),
                    start_t=t_start,
                    target_steps=target_steps,
                    target_hz=hz,
                    fallback_xyz=gt_pos_mm[0].cpu().numpy(),
                    fallback_fix=gt_fix[0].cpu().numpy(),
                )
                gt_roll_up = apply_up_axis_transform(gt_roll_raw, upright_z_up=True)
                eye_roll_up = apply_up_axis_transform(eye_roll_raw, upright_z_up=True)
                sess_utts = transcripts_by_session.get(s_key0, [])

                for rollout_mode in ["horizon_rollout", "autoregressive_rollout"]:
                    roll_pos_norm, roll_fix_logits, roll_sp, loss_val, loss_comp = _rollout_duration(
                        lit=lit, model_name=m_name, batch=sample_batch, target_hz=hz, rollout_sec=rollout_sec
                    )
                    if rollout_mode == "autoregressive_rollout" and hasattr(lit.model, "rollout_autoregressive"):
                        try:
                            ar_out = lit.model.rollout_autoregressive(sample_batch)
                            if ar_out.get("snapped_pos_norm") is not None:
                                roll_pos_norm = ar_out["snapped_pos_norm"]
                            if ar_out.get("fix_logits") is not None:
                                roll_fix_logits = ar_out["fix_logits"]
                            if ar_out.get("pred_speech_emb") is not None:
                                roll_sp = ar_out["pred_speech_emb"]
                        except Exception:
                            pass

                    pred_pos_mm = roll_pos_norm * radius
                    pred_fix_prob = torch.sigmoid(roll_fix_logits)
                    gt_t = torch.from_numpy(gt_roll_raw).unsqueeze(0).to(pred_pos_mm.device).expand_as(pred_pos_mm)
                    gt_fix_t = torch.from_numpy(gt_fix_roll).unsqueeze(0).to(pred_fix_prob.device).expand_as(pred_fix_prob)

                    metrics = compute_horizon_metrics(
                        pred_pos_mm=pred_pos_mm, gt_pos_mm=gt_t,
                        pred_fix_prob=pred_fix_prob, gt_fix=gt_fix_t, target_hz=hz,
                    )

                    pred_roll_up = apply_up_axis_transform(pred_pos_mm[0].cpu().numpy(), upright_z_up=True)
                    pred_fix_np = pred_fix_prob[0].cpu().numpy()
                    err_np = np.linalg.norm(pred_roll_up - gt_roll_up, axis=-1)

                    prog_segs = _build_progressive_segments(
                        mesh_pts_up=surf_up,
                        gaze_pts_up=pred_roll_up,
                        step_ts=ts_roll,
                        utterances=sess_utts,
                        k_neighbors=90,
                        stride=5,
                    )

                    sp_vec = roll_sp[-1, 0] if (roll_sp is not None and roll_sp.ndim == 3) else (roll_sp[0] if roll_sp is not None else None)
                    utt_match = _match_utterance(sp_vec, all_texts, embedder)

                    steps_table = []
                    for i in range(len(err_np)):
                        t_abs = float(ts_roll[i]) if i < len(ts_roll) else float(t_start + (i + 1) / hz)
                        coinciding_txt = [
                            u.get("text", "") for u in sess_utts
                            if (float(u.get("start", 0.0)) - 1.5) <= t_abs <= (float(u.get("end", 0.0)) + 2.0)
                        ]
                        steps_table.append({
                            "step": int(i + 1),
                            "t_offset_sec": round(float((i + 1) / hz), 4),
                            "timestamp_sec": round(t_abs, 3),
                            "pred_x_mm": round(float(pred_roll_up[i, 0]), 3),
                            "pred_y_mm": round(float(pred_roll_up[i, 1]), 3),
                            "pred_z_mm": round(float(pred_roll_up[i, 2]), 3),
                            "gt_x_mm": round(float(gt_roll_up[i, 0]), 3),
                            "gt_y_mm": round(float(gt_roll_up[i, 1]), 3),
                            "gt_z_mm": round(float(gt_roll_up[i, 2]), 3),
                            "step_err_mm": round(float(err_np[i]), 3),
                            "pred_fix_prob": round(float(pred_fix_np[i]), 4),
                            "gt_fix": round(float(gt_fix_roll[i]), 2),
                            "preceding_or_coinciding_utterances": " | ".join(coinciding_txt),
                        })

                    combo_id = f"{m_name}__{drop_flag}__{rollout_mode}"
                    replay_payload = {
                        "combo_id": combo_id,
                        "model": m_name,
                        "dropout_mode": drop_flag,
                        "rollout_mode": rollout_mode,
                        "epochs": int(epochs),
                        "best_epoch": int(best_epoch),
                        "best_val_fde_1.00s_mm": best_val_fde,
                        "weights_source": "best_val_fde",
                        "silent_test_eval": silent_test_eval,
                        "rollout_sec": float(rollout_sec),
                        "target_hz": hz,
                        "session_key": s_key,
                        "vessel_id": rec0.get("vessel_id", ""),
                        "artifact_type": rec0.get("artifact_type", ""),
                        "loss": loss_val,
                        "loss_components": loss_comp,
                        "metrics": metrics,
                        "text_head": {
                            **utt_match,
                            "speech_emb_norm": round(float(sp_vec.norm().item()), 4) if sp_vec is not None else None,
                            "speech_emb_shape": list(roll_sp.shape) if roll_sp is not None else None,
                        },
                        "utterances": sess_utts,
                        "steps": steps_table,
                        "replay_3d": {
                            "upright_z_up": True,
                            "object_surface_mm": np.round(surf_up, 2).tolist(),
                            "full_mesh": mesh_by_session.get(s_key, {"verts": [], "faces": [], "vertex_colors": []}),
                            "ctx_pos_mm": np.round(ctx_up, 2).tolist(),
                            "pred_pos_mm": np.round(pred_roll_up, 3).tolist(),
                            "gt_pos_mm": np.round(gt_roll_up, 3).tolist(),
                            "eye_orig_mm": np.round(eye_roll_up, 3).tolist(),
                            "pred_fix_prob": np.round(pred_fix_np, 4).tolist(),
                            "gt_fix": np.round(gt_fix_roll, 2).tolist(),
                            "progressive_segments": prog_segs,
                        },
                    }
                    _write_json(bundle_dir / "replays" / f"{combo_id}.json", replay_payload)
                    summary_rows.append({
                        "combo_id": combo_id,
                        "model": m_name,
                        "dropout_mode": drop_flag,
                        "rollout_mode": rollout_mode,
                        "epochs": int(epochs),
                        "best_epoch": int(best_epoch),
                        "best_val_fde_1.00s_mm": best_val_fde,
                        "silent_test_fde_0.50s_mm": silent_metrics.get("fde_0.50s_mm"),
                        "silent_test_ade_0.50s_mm": silent_metrics.get("ade_0.50s_mm"),
                        "rollout_sec": float(rollout_sec),
                        "loss": loss_val,
                        "predicted_text": utt_match["predicted_text"],
                        "cosine_similarity": utt_match["cosine_similarity"],
                        **metrics,
                    })

    _write_json(bundle_dir / "summary_table.json", summary_rows)
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    meta_out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "version": version,
        "active_raw_dir": str(base_cfg.active_raw_dir),
        "raw_mesh_dir": str(base_cfg.raw_mesh_dir),
        "epochs": int(epochs),
        "weights_selection": "best_val_fde_1.00s_mm",
        "evaluated_on_silent_test": True,
        "rollout_sec": float(rollout_sec),
        "num_combinations": len(summary_rows),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bundle_dir": str(bundle_dir),
    }
    _write_json(bundle_dir / "manifest.json", meta_out)
    return meta_out


def main() -> None:
    cfg = KinematicsConfig()
    parser = argparse.ArgumentParser(description="Train & evaluate all combinations and export full replay bundle.")
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rollout_sec", type=float, default=30.0)
    parser.add_argument("--max_instances", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--out_dir", type=Path, default=ROOT_DIR / "replay_bundles" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    res = run_train_eval_replay(
        bundle_dir=args.out_dir,
        version=args.version,
        epochs=args.epochs,
        rollout_sec=args.rollout_sec,
        max_instances=args.max_instances,
        batch_size=args.batch_size,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()