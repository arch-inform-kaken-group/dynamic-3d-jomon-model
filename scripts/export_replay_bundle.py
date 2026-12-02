# # import argparse
# # import hashlib
# # import json
# # import os
# # import shutil
# # import sys
# # import time
# # import warnings
# # from datetime import datetime
# # from pathlib import Path
# # from typing import Any, Dict, List, Optional, Tuple

# # os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
# # warnings.filterwarnings("ignore", message=".*LeafSpec.*")
# # warnings.filterwarnings("ignore", message=".*does not have many workers.*")

# # import numpy as np
# # import pandas as pd
# # import pytorch_lightning as pl
# # import torch
# # from pytorch_lightning.callbacks import ModelCheckpoint
# # from torch.utils.data import DataLoader

# # ROOT_DIR = Path(__file__).resolve().parent.parent
# # if str(ROOT_DIR) not in sys.path:
# #     sys.path.insert(0, str(ROOT_DIR))

# # from config import KinematicsConfig
# # from models.baselines import _build_next_step_feature_vector
# # from models.sequence_dataset import (
# #     JomonGazeSequenceDataset,
# #     UtteranceEmbedder,
# #     build_dataset_splits,
# #     collate_gaze_windows,
# # )
# # from processing.geometry_align import (
# #     build_and_save_mesh_cache,
# #     load_triangle_mesh_o3d,
# #     project_trajectory_onto_mesh,
# # )
# # from processing.ingest_gaze import compute_kinematics, load_and_clean_gaze_tsv
# # from processing.metadata import parse_dynamic_session_path
# # from training.eval_horizons import compute_horizon_metrics, evaluate_model_on_records
# # from training.train_jepa import GazeTrajectoryLightningModule, compute_model_losses


# # def apply_up_axis_transform(points_or_vec: Any, upright_z_up: bool = True) -> np.ndarray:
# #     arr = np.asarray(points_or_vec, dtype=np.float32)
# #     if arr.size == 0 or not upright_z_up:
# #         return arr
# #     out = arr.copy()
# #     if out.shape[-1] >= 3:
# #         y = out[..., 1].copy()
# #         z = out[..., 2].copy()
# #         out[..., 1] = -z
# #         out[..., 2] = y
# #     return out


# # class _ReplayEmbedder(UtteranceEmbedder):
# #     def __init__(self, embed_dim: int = 64, cache_dir: Path = Path("/tmp/jomon_replay_emb")) -> None:
# #         super().__init__(
# #             model_name="intfloat/multilingual-e5-small",
# #             cache_dir=cache_dir,
# #             device="cpu",
# #             fallback_dim=embed_dim,
# #         )
# #         self.embed_dim = embed_dim

# #     def encode_texts(self, texts: List[str]) -> Dict[str, np.ndarray]:
# #         out: Dict[str, np.ndarray] = {}
# #         for t in sorted({x.strip() for x in texts if x and x.strip()}):
# #             seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest()[:8], 16)
# #             vec = np.random.default_rng(seed).standard_normal(self.embed_dim).astype(np.float32)
# #             vec /= np.linalg.norm(vec) + 1e-8
# #             out[t] = vec
# #         return out


# # def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
# #     return {
# #         k: (v.to(device) if isinstance(v, torch.Tensor) else (list(v) if isinstance(v, list) else v))
# #         for k, v in batch.items()
# #     }


# # def _write_json(path: Path, payload: Any) -> None:
# #     path.parent.mkdir(parents=True, exist_ok=True)
# #     with open(path, "w", encoding="utf-8") as f:
# #         json.dump(payload, f, ensure_ascii=False, indent=2)


# # def _discover_meshes(cfg: KinematicsConfig) -> List[Path]:
# #     found: List[Path] = []
# #     search_dirs: List[Path] = []
# #     for d in [
# #         cfg.raw_mesh_dir,
# #         cfg.active_raw_dir,
# #         cfg.processed_root / cfg.dataset_version,
# #         cfg.mesh_feature_dir,
# #         ROOT_DIR / "models",
# #         ROOT_DIR / "data",
# #         Path("models"),
# #     ]:
# #         if d and Path(d).exists() and Path(d) not in search_dirs:
# #             search_dirs.append(Path(d))
# #     for d in search_dirs:
# #         for ext in ("*.obj", "*.ply", "*.stl", "*.glb"):
# #             found.extend(sorted(d.rglob(ext)))
# #     return found


# # def _resolve_mesh(cfg: KinematicsConfig, meta: Dict[str, Any], all_meshes: List[Path], idx: int) -> Optional[Path]:
# #     recorded = str(meta.get("mesh_path", "")).strip()
# #     if recorded and Path(recorded).is_file():
# #         return Path(recorded)
# #     names = [
# #         n
# #         for n in (str(meta.get("vessel_id", "")).strip(), str(meta.get("vessel_base_id", "")).strip())
# #         if n and n.upper() != "UNKNOWN"
# #     ]
# #     for n in names:
# #         n_low = n.lower()
# #         n_alnum = "".join(ch for ch in n_low if ch.isalnum())
# #         for m in all_meshes:
# #             stem_low = m.stem.lower()
# #             stem_alnum = "".join(ch for ch in stem_low if ch.isalnum())
# #             if n_low in stem_low or (n_alnum and n_alnum in stem_alnum):
# #                 return m
# #     return all_meshes[idx % len(all_meshes)] if all_meshes else None


# # def _extract_upright_mesh(mesh_path: Optional[Path], max_faces: int = 8000) -> Dict[str, Any]:
# #     if mesh_path is None or not Path(mesh_path).exists():
# #         return {"verts": [], "faces": [], "vertex_colors": []}
# #     mesh = load_triangle_mesh_o3d(Path(mesh_path))
# #     if len(mesh.triangles) > max_faces:
# #         mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_faces, boundary_weight=10.0)
# #     mesh.compute_vertex_normals()
# #     verts = np.asarray(mesh.vertices, dtype=np.float32)
# #     faces = np.asarray(mesh.triangles, dtype=np.int32)
# #     vcolors: List[str] = []
# #     if mesh.has_vertex_colors() and len(verts) > 0:
# #         rgb = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
# #         vcolors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
# #     return {
# #         "verts": np.round(apply_up_axis_transform(verts), 2).tolist(),
# #         "faces": faces.tolist(),
# #         "vertex_colors": vcolors,
# #     }


# # def _load_and_sync_transcript(
# #     base_cfg: KinematicsConfig,
# #     proc_cfg: KinematicsConfig,
# #     session_key: str,
# #     meta: Dict[str, Any],
# #     gaze_path: Path,
# # ) -> Dict[str, Any]:
# #     dirs = [
# #         base_cfg.processed_transcript_dir.resolve(),
# #         (ROOT_DIR / "data" / "processed" / base_cfg.dataset_version / "transcripts").resolve(),
# #         (Path.cwd() / "data" / "processed" / base_cfg.dataset_version / "transcripts").resolve(),
# #     ]
# #     for ver in ("v1", "v2", "raw"):
# #         dirs.append((ROOT_DIR / "data" / "processed" / ver / "transcripts").resolve())
# #     candidates = [d / f"{session_key}_transcript.json" for d in dict.fromkeys(dirs)]
# #     candidates += [gaze_path.parent / "transcript.json", gaze_path.parent / f"{session_key}_transcript.json"]

# #     payload: Dict[str, Any] = {"session_key": session_key, "utterances": []}
# #     for cp in candidates:
# #         if cp.is_file():
# #             try:
# #                 data = json.loads(cp.read_text(encoding="utf-8"))
# #                 if isinstance(data.get("utterances"), list):
# #                     data.setdefault("session_key", session_key)
# #                     payload = data
# #                     break
# #             except Exception as e:
# #                 print(f"[transcript] parse error {cp}: {e}")

# #     _write_json(
# #         proc_cfg.processed_transcript_dir / f"{session_key}_transcript.json",
# #         {"session_key": session_key, "utterances": payload.get("utterances", [])},
# #     )
# #     return payload


# # def _load_raw_mesh_points_mm(rec: Dict[str, Any], fallback_norm: np.ndarray, fallback_radius: float) -> np.ndarray:
# #     npz_p = rec.get("mesh_npz_path")
# #     if npz_p and Path(npz_p).exists():
# #         with np.load(npz_p) as d:
# #             if "points_mm" in d:
# #                 return np.asarray(d["points_mm"], dtype=np.float32)
# #     return fallback_norm * fallback_radius


# # def _extract_gt_and_eye_rollout(
# #     traj_df: Optional[pd.DataFrame],
# #     start_t: float,
# #     target_steps: int,
# #     target_hz: float,
# #     fallback_xyz: np.ndarray,
# #     fallback_fix: np.ndarray,
# # ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
# #     if traj_df is None or traj_df.empty:
# #         tiles_xyz, tiles_fix = [], []
# #         while sum(len(a) for a in tiles_xyz) < target_steps:
# #             tiles_xyz.append(fallback_xyz)
# #             tiles_fix.append(fallback_fix)
# #         xyz = np.vstack(tiles_xyz)[:target_steps]
# #         fix = np.concatenate(tiles_fix)[:target_steps]
# #         ts = start_t + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
# #         eye = np.tile(np.array([[0.0, -450.0, 220.0]], dtype=np.float32), (target_steps, 1))
# #         return xyz, fix, ts, eye

# #     x_c = "proj_x" if "proj_x" in traj_df.columns else "x_smooth" if "x_smooth" in traj_df.columns else "x"
# #     y_c = "proj_y" if "proj_y" in traj_df.columns else "y_smooth" if "y_smooth" in traj_df.columns else "y"
# #     z_c = "proj_z" if "proj_z" in traj_df.columns else "z_smooth" if "z_smooth" in traj_df.columns else "z"
# #     pts_all = traj_df[[x_c, y_c, z_c]].to_numpy(dtype=np.float32)
# #     fix_all = (
# #         traj_df["is_fixation"].to_numpy(dtype=np.float32)
# #         if "is_fixation" in traj_df.columns
# #         else np.zeros(len(pts_all), dtype=np.float32)
# #     )
# #     if {"localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"}.issubset(traj_df.columns):
# #         eye_all = traj_df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float32)
# #     else:
# #         eye_all = np.tile(np.array([[0.0, -450.0, 220.0]], dtype=np.float32), (len(pts_all), 1))

# #     if "timestamp" in traj_df.columns and len(traj_df) > 0:
# #         ts_all = traj_df["timestamp"].to_numpy(dtype=np.float32)
# #         start_idx = int(np.argmin(np.abs(ts_all - start_t)))
# #         t_grid = ts_all[start_idx] + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
# #         idx_grid = np.clip(np.searchsorted(ts_all, t_grid), 0, len(pts_all) - 1)
# #         return pts_all[idx_grid], fix_all[idx_grid], t_grid, eye_all[idx_grid]

# #     idx_grid = np.clip(np.arange(1, target_steps + 1), 0, len(pts_all) - 1)
# #     ts_grid = start_t + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
# #     return pts_all[idx_grid], fix_all[idx_grid], ts_grid, eye_all[idx_grid]


# # def _build_progressive_segments(
# #     mesh_pts_up: np.ndarray,
# #     gaze_pts_up: np.ndarray,
# #     step_ts: np.ndarray,
# #     utterances: List[Dict[str, Any]],
# #     k_neighbors: int = 90,
# #     stride: int = 5,
# # ) -> List[Dict[str, Any]]:
# #     if len(mesh_pts_up) == 0 or len(gaze_pts_up) == 0:
# #         return []
# #     out: List[Dict[str, Any]] = []
# #     for s_idx in range(0, len(gaze_pts_up), max(1, stride)):
# #         g_pt = gaze_pts_up[s_idx]
# #         t_sec = float(step_ts[s_idx]) if s_idx < len(step_ts) else float(s_idx / 30.0)
# #         nn_idx = np.argsort(np.linalg.norm(mesh_pts_up - g_pt, axis=-1))[: min(k_neighbors, len(mesh_pts_up))]
# #         seg_pts = mesh_pts_up[nn_idx]
# #         related = []
# #         for u in utterances:
# #             u_s, u_e = float(u.get("start", 0.0)), float(u.get("end", u.get("start", 0.0)))
# #             if (u_s - 2.0) <= t_sec <= (u_e + 2.0):
# #                 related.append({
# #                     "id": u.get("id"),
# #                     "start": round(u_s, 2),
# #                     "end": round(u_e, 2),
# #                     "text": u.get("text", ""),
# #                     "relation": (
# #                         "coincides_with_gaze"
# #                         if (u_s - 0.5) <= t_sec <= (u_e + 0.5)
# #                         else "preceding_or_following_text"
# #                     ),
# #                 })
# #         out.append({
# #             "step": int(s_idx + 1),
# #             "timestamp_sec": round(t_sec, 3),
# #             "gaze_pos_mm": np.round(g_pt, 2).tolist(),
# #             "segment_center_mm": np.round(seg_pts.mean(axis=0), 2).tolist(),
# #             "segment_points_mm": np.round(seg_pts, 2).tolist(),
# #             "related_utterances": related,
# #         })
# #     return out


# # def _resolve_train_val_records(
# #     splits: Dict[str, List[Dict[str, Any]]],
# #     val_ratio: float,
# #     seed: int,
# # ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], str]:
# #     train, val, test = list(splits["train"]), list(splits["val_spoken"]), list(splits["test"])
# #     ratio = max(val_ratio, 0.1)
# #     rng = np.random.default_rng(seed)
# #     if train:
# #         source = "val_spoken"
# #         if not val and test:
# #             val, source = list(test), "test_split_fallback"
# #         if not val and len(train) >= 2:
# #             folders = sorted({r["session_folder"] for r in train})
# #             if len(folders) >= 2:
# #                 perm = rng.permutation(len(folders))
# #                 n_val = max(1, int(round(len(folders) * ratio)))
# #                 vf = {folders[i] for i in perm[:n_val]}
# #                 val = [r for r in train if r["session_folder"] in vf]
# #                 train = [r for r in train if r["session_folder"] not in vf]
# #             else:
# #                 n_val = min(max(1, int(round(len(train) * ratio))), len(train) - 1)
# #                 perm = rng.permutation(len(train))
# #                 vi = set(perm[:n_val].tolist())
# #                 val = [train[i] for i in sorted(vi)]
# #                 train = [r for i, r in enumerate(train) if i not in vi]
# #             source = "grouped_holdout_from_train"
# #         return train, val, test, source

# #     fallback_pool = list(splits["test"]) or list(splits["val_spoken"])
# #     if len(fallback_pool) < 3:
# #         raise RuntimeError(f"Only {len(fallback_pool)} usable records in split; cannot form train/val/test.")
# #     folders = sorted({r["session_folder"] for r in fallback_pool})
# #     if len(folders) >= 3:
# #         perm = rng.permutation(len(folders))
# #         n_val = min(max(1, int(round(len(folders) * ratio))), len(folders) - 2)
# #         n_test = min(max(1, int(round(len(folders) * ratio))), len(folders) - n_val - 1)
# #         vf = {folders[i] for i in perm[:n_val]}
# #         tf = {folders[i] for i in perm[n_val : n_val + n_test]}
# #         train = [r for r in fallback_pool if r["session_folder"] not in (vf | tf)]
# #         val = [r for r in fallback_pool if r["session_folder"] in vf]
# #         test = [r for r in fallback_pool if r["session_folder"] in tf]
# #     else:
# #         perm = rng.permutation(len(fallback_pool))
# #         n_val = min(max(1, int(round(len(fallback_pool) * ratio))), len(fallback_pool) - 2)
# #         n_test = min(max(1, int(round(len(fallback_pool) * ratio))), len(fallback_pool) - n_val - 1)
# #         vi, ti = set(perm[:n_val].tolist()), set(perm[n_val : n_val + n_test].tolist())
# #         train = [r for i, r in enumerate(fallback_pool) if i not in (vi | ti)]
# #         val = [fallback_pool[i] for i in sorted(vi)]
# #         test = [fallback_pool[i] for i in sorted(ti)]
# #     return train, val, test, "grouped_holdout_fallback"


# # def _advance_context_window(cur: Dict[str, Any], out: Dict[str, torch.Tensor], dt: float) -> None:
# #     ctx = cur["ctx_x"]
# #     step_pos, step_eye, step_head = out["snapped_pos_norm"], out["eye_dir"], out["head_fwd"]
# #     step_fix = torch.sigmoid(out["fix_logits"])
# #     cur_pos = cur["last_ctx_pos_norm"]
# #     cur_vel = ctx[:, -1, 6:9].clone()
# #     window = ctx
# #     for j in range(step_pos.shape[1]):
# #         nxt = _build_next_step_feature_vector(
# #             prev_step_feat=window[:, -1, :],
# #             snapped_pos_norm=step_pos[:, j, :],
# #             prev_pos_norm=cur_pos,
# #             prev_vel_norm=cur_vel,
# #             eye_dir=step_eye[:, j, :],
# #             head_fwd=step_head[:, j, :],
# #             fix_prob=step_fix[:, j],
# #             dt=dt,
# #         )
# #         window = torch.cat([window[:, 1:, :], nxt.unsqueeze(1)], dim=1)
# #         cur_vel = (step_pos[:, j, :] - cur_pos) / dt
# #         cur_pos = step_pos[:, j, :]
# #     cur["ctx_x"] = window
# #     cur["last_ctx_pos_norm"] = cur_pos


# # def _rollout_duration(
# #     lit: GazeTrajectoryLightningModule,
# #     model_name: str,
# #     batch: Dict[str, Any],
# #     target_hz: float,
# #     rollout_sec: float,
# # ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[float], Dict[str, float]]:
# #     total_steps = max(1, int(round(rollout_sec * target_hz)))
# #     dt = 1.0 / float(target_hz)
# #     dev = next(lit.parameters()).device
# #     cur = _move_batch_to_device(batch, dev)
# #     pos_chunks, fix_chunks, sp_chunks = [], [], []
# #     loss_val: Optional[float] = None
# #     loss_comp: Dict[str, float] = {}
# #     with torch.no_grad():
# #         while sum(c.shape[1] for c in pos_chunks) < total_steps:
# #             out = lit(cur)
# #             if loss_val is None:
# #                 l_tot, l_dict = compute_model_losses(model_name, out, cur)
# #                 loss_val = round(float(l_tot.item()), 5)
# #                 loss_comp = {k: round(float(v.item()), 5) for k, v in l_dict.items()}
# #             pos_chunks.append(out["snapped_pos_norm"])
# #             fix_chunks.append(out["fix_logits"])
# #             sp = out.get("pred_speech_emb")
# #             if sp is not None:
# #                 sp_chunks.append(sp if sp.ndim == 2 else sp[:, -1, :])
# #             _advance_context_window(cur, out, dt)
# #     full_pos = torch.cat(pos_chunks, dim=1)[:, :total_steps, :]
# #     full_fix = torch.cat(fix_chunks, dim=1)[:, :total_steps]
# #     full_sp = torch.stack(sp_chunks, dim=0) if sp_chunks else None
# #     return full_pos, full_fix, full_sp, loss_val, loss_comp


# # def _fit_and_select_best_weights(
# #     lit: GazeTrajectoryLightningModule,
# #     train_loader: DataLoader,
# #     val_loader: Optional[DataLoader],
# #     epochs: int,
# #     work_dir: Path,
# #     ckpt_out_path: Path,
# #     monitor_metric: str,
# # ) -> Tuple[int, float]:
# #     tmp_dir = ckpt_out_path.parent / f"{ckpt_out_path.stem}_lightning"
# #     ckpt_cb = ModelCheckpoint(
# #         dirpath=str(tmp_dir),
# #         filename="{epoch:02d}",
# #         monitor=monitor_metric,
# #         mode="min",
# #         save_top_k=1,
# #         save_last=False,
# #     )
# #     trainer = pl.Trainer(
# #         max_epochs=max(1, epochs),
# #         accelerator="gpu" if torch.cuda.is_available() else "cpu",
# #         devices=1,
# #         precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
# #         logger=False,
# #         enable_checkpointing=True,
# #         enable_model_summary=False,
# #         callbacks=[ckpt_cb],
# #         default_root_dir=str(work_dir / "pl"),
# #         gradient_clip_val=1.0,
# #         log_every_n_steps=50,
# #         num_sanity_val_steps=0,
# #     )
# #     trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)
# #     best_epoch, best_score = max(1, epochs), float("inf")
# #     if ckpt_cb.best_model_path:
# #         ckpt = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
# #         lit.load_state_dict(ckpt["state_dict"], strict=False)
# #         best_epoch = int(ckpt.get("epoch", max(1, epochs) - 1)) + 1
# #         if ckpt_cb.best_model_score is not None:
# #             best_score = float(ckpt_cb.best_model_score.item())
# #     lit.eval()
# #     ckpt_out_path.parent.mkdir(parents=True, exist_ok=True)
# #     torch.save(
# #         {
# #             "state_dict": {k: v.detach().cpu() for k, v in lit.state_dict().items()},
# #             "best_epoch": best_epoch,
# #             "val_monitor_metric": monitor_metric,
# #             "best_val_score": best_score,
# #             "best_val_fde_0.50s_mm": best_score,
# #             "hyper_parameters": dict(lit.hparams),
# #         },
# #         str(ckpt_out_path),
# #     )
# #     shutil.rmtree(tmp_dir, ignore_errors=True)
# #     return best_epoch, round(best_score, 4)


# # def _match_utterance(
# #     pred_vec: Optional[torch.Tensor],
# #     utterance_texts: List[str],
# #     embedder: _ReplayEmbedder,
# #     generated_texts: Optional[List[str]] = None,
# # ) -> Dict[str, Any]:
# #     if generated_texts and generated_texts[0].strip():
# #         return {
# #             "predicted_text": generated_texts[0].strip(),
# #             "generated_texts": generated_texts,
# #             "cosine_similarity": None,
# #             "top_candidates": [],
# #         }
# #     if pred_vec is None or not utterance_texts:
# #         return {
# #             "predicted_text": "[No speech target / silent window]",
# #             "generated_texts": generated_texts or [],
# #             "cosine_similarity": None,
# #             "top_candidates": [],
# #         }
# #     p_np = pred_vec.detach().cpu().numpy().astype(np.float32)
# #     p_unit = p_np / (np.linalg.norm(p_np) + 1e-8)
# #     emb_map = embedder.encode_texts(utterance_texts)
# #     scored = sorted(
# #         ((round(float(np.dot(p_unit, e / (np.linalg.norm(e) + 1e-8))), 4), txt) for txt, e in emb_map.items()),
# #         key=lambda x: x[0],
# #         reverse=True,
# #     )
# #     return {
# #         "predicted_text": scored[0][1] if scored else "[Unmatched]",
# #         "generated_texts": generated_texts or [],
# #         "cosine_similarity": scored[0][0] if scored else None,
# #         "top_candidates": [{"text": t, "cosine_sim": s} for s, t in scored[:3]],
# #     }


# # def _collect_sessions_from_config(cfg: KinematicsConfig, max_instances: int = 0) -> List[Dict[str, Any]]:
# #     raw_dir = cfg.active_raw_dir
# #     all_meshes = _discover_meshes(cfg)
# #     selected: List[Dict[str, Any]] = []
# #     limit = None if (max_instances is None or max_instances <= 0) else int(max_instances)

# #     if cfg.manifest_path.exists():
# #         mdf = pd.read_parquet(cfg.manifest_path)
# #         for idx, row in mdf.iterrows():
# #             s_key = str(row.get("session_key") or f"session_{idx}")
# #             pq = Path(str(row.get("traj_parquet_path", ""))) if row.get("traj_parquet_path") else Path("")
# #             if not pq.exists():
# #                 alt = cfg.processed_traj_dir / f"{s_key}.parquet"
# #                 if alt.exists():
# #                     pq = alt
# #             meta = {
# #                 "session_key": s_key,
# #                 "session_folder": str(row.get("session_folder", "UNKNOWN")),
# #                 "artifact_type": str(row.get("artifact_type", "unknown")),
# #                 "vessel_id": str(row.get("vessel_id", "UNKNOWN")),
# #                 "vessel_base_id": str(row.get("vessel_base_id", "UNKNOWN")),
# #                 "language": str(row.get("language", cfg.asr_language)),
# #                 "mesh_path": str(row.get("mesh_path", "")),
# #             }
# #             m_path = _resolve_mesh(cfg, meta, all_meshes, len(selected))
# #             gaze_p = Path(str(row.get("raw_gaze_path", "")))
# #             if pq.exists() or (gaze_p.is_file() and gaze_p.name.lower() != "filelist.txt"):
# #                 selected.append({
# #                     "tsv_path": gaze_p if gaze_p.exists() else pq,
# #                     "meta": meta,
# #                     "mesh_path": m_path,
# #                     "existing_parquet": pq if pq.exists() else None,
# #                 })
# #             if limit is not None and len(selected) >= limit:
# #                 return selected

# #     if raw_dir.exists():
# #         gaze_tsvs = sorted(raw_dir.rglob("gaze.tsv"))
# #         candidates = gaze_tsvs if gaze_tsvs else [
# #             p
# #             for p in sorted(raw_dir.rglob("*"))
# #             if p.is_file()
# #             and p.suffix.lower() in {".tsv", ".csv"}
# #             and p.name.lower() not in {"filelist.txt", "readme.txt", "notes.txt"}
# #             and ("gaze" in p.name.lower() or p.suffix.lower() == ".tsv")
# #         ]
# #         for p in candidates:
# #             try:
# #                 meta = parse_dynamic_session_path(p, root_dir=raw_dir)
# #             except Exception:
# #                 meta = {
# #                     "session_key": p.stem,
# #                     "session_folder": p.parent.name,
# #                     "artifact_type": "unknown",
# #                     "vessel_id": "UNKNOWN",
# #                     "vessel_base_id": "UNKNOWN",
# #                     "language": cfg.asr_language,
# #                 }
# #             selected.append({
# #                 "tsv_path": p,
# #                 "meta": meta,
# #                 "mesh_path": _resolve_mesh(cfg, meta, all_meshes, len(selected)),
# #                 "existing_parquet": None,
# #             })
# #             if limit is not None and len(selected) >= limit:
# #                 return selected
# #     return selected


# # def _print_data_stats_before_start(
# #     version: str,
# #     split_by: str,
# #     selected: List[Dict[str, Any]],
# #     manifest_rows: List[Dict[str, Any]],
# #     train_records: List[Dict[str, Any]],
# #     val_records: List[Dict[str, Any]],
# #     test_records: List[Dict[str, Any]],
# #     val_source: str,
# #     train_ds: JomonGazeSequenceDataset,
# #     val_ds: Optional[JomonGazeSequenceDataset],
# #     batch_size: int,
# #     epochs: int,
# #     rollout_sec: float,
# #     monitor_metric: str,
# # ) -> None:
# #     mdf = pd.DataFrame(manifest_rows) if manifest_rows else pd.DataFrame()
# #     total_utts = int(mdf["utterance_count"].sum()) if ("utterance_count" in mdf.columns and not mdf.empty) else 0
# #     with_utts = int((mdf["utterance_count"].fillna(0) > 0).sum()) if ("utterance_count" in mdf.columns and not mdf.empty) else 0
# #     by_session = mdf.groupby("session_folder").size().to_dict() if ("session_folder" in mdf.columns and not mdf.empty) else {}
# #     val_len = len(val_ds) if val_ds is not None else 0
# #     print("\n" + "=" * 72)
# #     print(f"[DATA STATS] version={version} | split_by={split_by} | epochs={epochs} | rollout_sec={rollout_sec} | batch_size={batch_size}")
# #     print(f"  Selected={len(selected)} | With utterances={with_utts}/{len(mdf)} (total utts={total_utts})")
# #     print(f"  Session folders: {len(by_session)}")
# #     print(f"  Splits (recs): train={len(train_records)} | val={len(val_records)} (source={val_source}) | test={len(test_records)}")
# #     print(f"  Windows: train_ds={len(train_ds)} | val_ds={val_len} | ctx_dim={train_ds[0]['ctx_x'].shape[-1] if len(train_ds) else 'N/A'} | speech_dim={train_ds.speech_dim}")
# #     print(f"  Best-weights monitor: {monitor_metric}")
# #     print("=" * 72 + "\n", flush=True)


# # def run_train_eval_replay(
# #     bundle_dir: Path,
# #     version: str = "v1",
# #     epochs: int = 8,
# #     rollout_sec: float = 30.0,
# #     max_instances: int = 0,
# #     batch_size: int = 4,
# #     val_spoken_ratio: float = 0.15,
# #     split_by: str = "utterance",
# #     val_object_ids: Optional[List[str]] = None,
# #     test_object_ids: Optional[List[str]] = None,
# #     val_object_ratio: float = 0.25,
# #     stride_sec: float = 0.5,
# #     num_workers: int = 0,
# #     models: Optional[List[str]] = None,
# #     slm_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
# # ) -> Dict[str, Any]:
# #     t0 = time.perf_counter()
# #     if torch.cuda.is_available():
# #         torch.set_float32_matmul_precision("high")
# #     pl.seed_everything(42, workers=True)
# #     if bundle_dir.exists():
# #         shutil.rmtree(bundle_dir)
# #     bundle_dir.mkdir(parents=True, exist_ok=True)

# #     base_cfg = KinematicsConfig(
# #         dataset_version=version,
# #         processed_root=(ROOT_DIR / "data" / "processed").resolve(),
# #     )
# #     work_dir = bundle_dir / "_work"
# #     proc_cfg = KinematicsConfig(
# #         dataset_version=version,
# #         dataset_roots=dict(base_cfg.dataset_roots),
# #         raw_mesh_dir=base_cfg.raw_mesh_dir,
# #         processed_root=work_dir / "processed",
# #         target_hz=base_cfg.target_hz,
# #         ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm,
# #         hololens_2_spatial_error_mm=base_cfg.hololens_2_spatial_error_mm,
# #         mesh_cache_num_points=base_cfg.mesh_cache_num_points,
# #         asr_language=base_cfg.asr_language,
# #         asr_model_id=base_cfg.asr_model_id,
# #     )

# #     selected = _collect_sessions_from_config(base_cfg, max_instances=max_instances)
# #     if not selected:
# #         raise RuntimeError(f"No sessions+meshes found for version={version!r}.")

# #     manifest_rows: List[Dict[str, Any]] = []
# #     traj_by_session: Dict[str, pd.DataFrame] = {}
# #     mesh_by_session: Dict[str, Dict[str, Any]] = {}
# #     transcripts_by_session: Dict[str, List[Dict[str, Any]]] = {}
# #     all_texts: List[str] = []
# #     n_with_utts = 0

# #     for item in selected:
# #         p, meta, obj_path = item["tsv_path"], item["meta"], item["mesh_path"]
# #         s_key = meta["session_key"]
# #         mesh_by_session[s_key] = _extract_upright_mesh(obj_path)
# #         mesh_o3d = load_triangle_mesh_o3d(obj_path) if obj_path is not None else None
# #         if item.get("existing_parquet") is not None and Path(item["existing_parquet"]).exists():
# #             df_proj = pd.read_parquet(item["existing_parquet"])
# #         else:
# #             df_kin = compute_kinematics(load_and_clean_gaze_tsv(p))
# #             df_proj = (
# #                 project_trajectory_onto_mesh(df_kin, mesh_o3d, ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm)
# #                 if mesh_o3d is not None
# #                 else df_kin
# #             )
# #         traj_by_session[s_key] = df_proj
# #         out_pq = proc_cfg.processed_traj_dir / f"{s_key}.parquet"
# #         out_pq.parent.mkdir(parents=True, exist_ok=True)
# #         df_proj.to_parquet(out_pq, index=False)

# #         existing_cache = base_cfg.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
# #         cache_npz = proc_cfg.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
# #         cache_npz.parent.mkdir(parents=True, exist_ok=True)
# #         if existing_cache.exists():
# #             shutil.copy2(existing_cache, cache_npz)
# #         elif mesh_o3d is not None:
# #             build_and_save_mesh_cache(mesh_o3d, cache_npz, num_sample_points=base_cfg.mesh_cache_num_points)

# #         t_payload = _load_and_sync_transcript(base_cfg, proc_cfg, s_key, meta, p)
# #         utts = t_payload.get("utterances", [])
# #         transcripts_by_session[s_key] = utts
# #         if utts:
# #             n_with_utts += 1
# #         for u in utts:
# #             txt = str(u.get("text", "")).strip()
# #             if txt:
# #                 all_texts.append(txt)

# #         manifest_rows.append({
# #             **meta,
# #             "mesh_path": str(obj_path) if obj_path else "",
# #             "raw_gaze_path": str(p),
# #             "raw_audio_path": "",
# #             "traj_parquet_path": str(out_pq),
# #             "num_frames": int(len(df_proj)),
# #             "duration_sec": float(df_proj["timestamp"].max()) if "timestamp" in df_proj.columns else 0.0,
# #             "fixation_ratio": float(df_proj["is_fixation"].mean()) if "is_fixation" in df_proj.columns else 0.0,
# #             "mean_speed_mm_s": float(df_proj["speed_mm_s"].mean()) if "speed_mm_s" in df_proj.columns else 0.0,
# #             "utterance_count": int(len(utts)),
# #         })

# #     print(f"[transcript-sync] {n_with_utts}/{len(selected)} sessions have utterances -> synced to {proc_cfg.processed_transcript_dir}")
# #     proc_cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
# #     pd.DataFrame(manifest_rows).to_parquet(proc_cfg.manifest_path, index=False)

# #     splits = build_dataset_splits(
# #         cfg=proc_cfg,
# #         split_by=split_by,
# #         val_spoken_ratio=val_spoken_ratio,
# #         val_object_ids=val_object_ids,
# #         test_object_ids=test_object_ids,
# #         val_object_ratio=val_object_ratio,
# #         seed=42,
# #         verbose=True,
# #     )
# #     train_records, val_records, test_records, val_source = _resolve_train_val_records(
# #         splits, val_ratio=val_spoken_ratio, seed=42
# #     )
# #     record_lookup = {r["session_key"]: r for r in (splits["train"] + splits["val_spoken"] + splits["test"])}
# #     if not train_records:
# #         raise RuntimeError("No training records after held-out split resolution.")

# #     embedder = _ReplayEmbedder(embed_dim=64, cache_dir=work_dir / "emb")
# #     hz = float(base_cfg.target_hz)
# #     ds_with_drop = JomonGazeSequenceDataset(
# #         records=train_records,
# #         embedder=embedder,
# #         target_hz=hz,
# #         context_sec=1.0,
# #         horizon_sec=0.5,
# #         stride_sec=stride_sec,
# #         global_pts=128,
# #         foveal_pts=128,
# #         speech_dropout_prob=0.5,
# #         is_train=True,
# #         seed=42,
# #     )
# #     ds_no_drop = JomonGazeSequenceDataset(
# #         records=train_records,
# #         embedder=embedder,
# #         target_hz=hz,
# #         context_sec=1.0,
# #         horizon_sec=0.5,
# #         stride_sec=stride_sec,
# #         global_pts=128,
# #         foveal_pts=128,
# #         speech_dropout_prob=0.0,
# #         is_train=True,
# #         seed=42,
# #     )
# #     val_ds = (
# #         JomonGazeSequenceDataset(
# #             records=val_records,
# #             embedder=embedder,
# #             target_hz=hz,
# #             context_sec=1.0,
# #             horizon_sec=0.5,
# #             stride_sec=stride_sec,
# #             global_pts=128,
# #             foveal_pts=128,
# #             speech_dropout_prob=0.0,
# #             is_train=False,
# #             seed=42,
# #         )
# #         if val_records
# #         else None
# #     )
# #     if len(ds_with_drop) == 0:
# #         raise RuntimeError("Training dataset has 0 windows.")

# #     lk = dict(
# #         batch_size=batch_size,
# #         num_workers=num_workers,
# #         pin_memory=torch.cuda.is_available(),
# #         collate_fn=collate_gaze_windows,
# #         persistent_workers=(num_workers > 0),
# #     )
# #     loaders_by_drop = {
# #         "with_dropout": DataLoader(ds_with_drop, shuffle=True, **lk),
# #         "no_dropout": DataLoader(ds_no_drop, shuffle=True, **lk),
# #     }
# #     val_loader = DataLoader(val_ds, shuffle=False, **lk) if (val_ds is not None and len(val_ds) > 0) else None
# #     sample_batch = next(iter(val_loader if val_loader is not None else loaders_by_drop["no_dropout"]))

# #     ctx_len = int(sample_batch["ctx_x"].shape[1])
# #     hor_len = int(sample_batch["fut_pos_norm"].shape[1])
# #     ctx_dim = int(sample_batch["ctx_x"].shape[-1])
# #     target_steps = max(1, int(round(rollout_sec * hz)))
# #     all_texts = sorted(set(all_texts))
# #     monitor_metric = f"val/fde_{min(1.0, hor_len / hz):.2f}s_mm" if val_loader is not None else "train/loss"

# #     _print_data_stats_before_start(
# #         version,
# #         split_by,
# #         selected,
# #         manifest_rows,
# #         train_records,
# #         val_records,
# #         test_records,
# #         val_source,
# #         ds_with_drop,
# #         val_ds,
# #         batch_size,
# #         epochs,
# #         rollout_sec,
# #         monitor_metric,
# #     )

# #     model_list = models or ["scanpathformer_text", "jepa_text"]
# #     summary_rows: List[Dict[str, Any]] = []

# #     for m_name in model_list:
# #         for drop_flag in ["with_dropout", "no_dropout"]:
# #             lit = GazeTrajectoryLightningModule(
# #                 model_name=m_name,
# #                 ctx_input_dim=ctx_dim,
# #                 speech_dim=ds_with_drop.speech_dim,
# #                 context_len=ctx_len,
# #                 horizon_len=hor_len,
# #                 target_hz=hz,
# #                 d_model=64,
# #                 n_heads=4,
# #                 dropout=0.1,
# #                 slm_model_name=slm_model,
# #             )
# #             ckpt_path = bundle_dir / "checkpoints" / f"{m_name}__{drop_flag}_best.pt"
# #             best_epoch, best_val_score = _fit_and_select_best_weights(
# #                 lit, loaders_by_drop[drop_flag], val_loader, epochs, work_dir, ckpt_path, monitor_metric
# #             )
# #             heldout_eval = evaluate_model_on_records(
# #                 lit_module=lit,
# #                 records=test_records,
# #                 embedder=embedder,
# #                 target_hz=hz,
# #                 context_sec=1.0,
# #                 horizon_sec=0.5,
# #                 spatial_sigma_mm=base_cfg.hololens_2_spatial_error_mm,
# #                 batch_size=batch_size,
# #                 num_workers=0,
# #             )
# #             heldout_metrics = heldout_eval.get("metrics", {})

# #             lit.eval()
# #             dev = next(lit.parameters()).device
# #             gpu_sample = _move_batch_to_device(sample_batch, dev)
# #             with torch.no_grad():
# #                 radius = (
# #                     gpu_sample["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
# #                     if "vessel_radius_mm" in gpu_sample
# #                     else torch.full((gpu_sample["fut_pos_norm"].shape[0], 1, 1), 100.0, device=dev)
# #                 )
# #                 gt_pos_mm = gpu_sample.get("fut_pos_mm", gpu_sample["fut_pos_norm"] * radius)
# #                 gt_fix = gpu_sample.get("fut_fixation", torch.zeros(gt_pos_mm.shape[:2], device=dev))
# #                 s_key = sample_batch["session_key"][0]
# #                 rec0 = record_lookup.get(s_key, {})
# #                 norm_pts0 = (
# #                     gpu_sample["mesh_points_norm"][0].cpu().numpy()
# #                     if "mesh_points_norm" in gpu_sample
# #                     else np.zeros((1, 3), dtype=np.float32)
# #                 )
# #                 mesh_pts0_mm = _load_raw_mesh_points_mm(rec0, norm_pts0, float(radius[0].item()))
# #                 if len(mesh_pts0_mm) > 2400:
# #                     mesh_pts0_mm = mesh_pts0_mm[np.random.default_rng(42).choice(len(mesh_pts0_mm), 2400, replace=False)]
# #                 surf_up = apply_up_axis_transform(mesh_pts0_mm)
# #                 ctx_up = apply_up_axis_transform(gpu_sample["ctx_x"][0, :, :3].cpu().numpy() * float(radius[0].item()))
# #                 t_start = float(gpu_sample["t_center"][0].item()) if "t_center" in gpu_sample else 0.0
# #                 gt_roll_raw, gt_fix_roll, ts_roll, eye_roll_raw = _extract_gt_and_eye_rollout(
# #                     traj_by_session.get(s_key),
# #                     t_start,
# #                     target_steps,
# #                     hz,
# #                     gt_pos_mm[0].cpu().numpy(),
# #                     gt_fix[0].cpu().numpy(),
# #                 )
# #                 gt_roll_up = apply_up_axis_transform(gt_roll_raw)
# #                 eye_roll_up = apply_up_axis_transform(eye_roll_raw)
# #                 sess_utts = transcripts_by_session.get(s_key, [])

# #                 for rollout_mode in ["horizon_rollout", "autoregressive_rollout"]:
# #                     gen_texts: Optional[List[str]] = None
# #                     if rollout_mode == "autoregressive_rollout" and hasattr(lit.model, "rollout_autoregressive"):
# #                         fwd = lit(gpu_sample)
# #                         l_tot, l_dict = compute_model_losses(m_name, fwd, gpu_sample)
# #                         loss_val = round(float(l_tot.item()), 5)
# #                         loss_comp = {k: round(float(v.item()), 5) for k, v in l_dict.items()}
# #                         ar = lit.model.rollout_autoregressive(gpu_sample, steps=target_steps, dt=1.0 / hz)
# #                         roll_pos_norm, roll_fix_logits, roll_sp = (
# #                             ar["snapped_pos_norm"],
# #                             ar["fix_logits"],
# #                             ar.get("pred_speech_emb"),
# #                         )
# #                         gen_texts = ar.get("predicted_texts")
# #                     else:
# #                         roll_pos_norm, roll_fix_logits, roll_sp, loss_val, loss_comp = _rollout_duration(
# #                             lit, m_name, gpu_sample, hz, rollout_sec
# #                         )
# #                         if hasattr(lit.model, "generate_predictions"):
# #                             gen_texts = lit.model.generate_predictions(gpu_sample, max_new_tokens=64)

# #                     pred_pos_mm = roll_pos_norm * radius
# #                     pred_fix_prob = torch.sigmoid(roll_fix_logits)
# #                     gt_t = torch.from_numpy(gt_roll_raw).unsqueeze(0).to(pred_pos_mm.device).expand_as(pred_pos_mm)
# #                     gt_fix_t = torch.from_numpy(gt_fix_roll).unsqueeze(0).to(pred_fix_prob.device).expand_as(pred_fix_prob)
# #                     metrics = compute_horizon_metrics(pred_pos_mm, gt_t, pred_fix_prob, gt_fix_t, target_hz=hz)
# #                     pred_roll_up = apply_up_axis_transform(pred_pos_mm[0].cpu().numpy())
# #                     pred_fix_np = pred_fix_prob[0].cpu().numpy()
# #                     err_np = np.linalg.norm(pred_roll_up - gt_roll_up, axis=-1)
# #                     prog_segs = _build_progressive_segments(surf_up, pred_roll_up, ts_roll, sess_utts, 90, 5)
# #                     sp_vec = (
# #                         roll_sp[-1, 0]
# #                         if (roll_sp is not None and roll_sp.ndim == 3)
# #                         else (roll_sp[0] if roll_sp is not None else None)
# #                     )
# #                     utt_match = _match_utterance(sp_vec, all_texts, embedder, generated_texts=gen_texts)

# #                     steps_table = []
# #                     for i in range(len(err_np)):
# #                         t_abs = float(ts_roll[i]) if i < len(ts_roll) else float(t_start + (i + 1) / hz)
# #                         coinciding = [
# #                             u.get("text", "")
# #                             for u in sess_utts
# #                             if (float(u.get("start", 0.0)) - 1.5) <= t_abs <= (float(u.get("end", 0.0)) + 2.0)
# #                         ]
# #                         steps_table.append({
# #                             "step": int(i + 1),
# #                             "t_offset_sec": round(float((i + 1) / hz), 4),
# #                             "timestamp_sec": round(t_abs, 3),
# #                             "pred_x_mm": round(float(pred_roll_up[i, 0]), 3),
# #                             "pred_y_mm": round(float(pred_roll_up[i, 1]), 3),
# #                             "pred_z_mm": round(float(pred_roll_up[i, 2]), 3),
# #                             "gt_x_mm": round(float(gt_roll_up[i, 0]), 3),
# #                             "gt_y_mm": round(float(gt_roll_up[i, 1]), 3),
# #                             "gt_z_mm": round(float(gt_roll_up[i, 2]), 3),
# #                             "step_err_mm": round(float(err_np[i]), 3),
# #                             "pred_fix_prob": round(float(pred_fix_np[i]), 4),
# #                             "gt_fix": round(float(gt_fix_roll[i]), 2),
# #                             "preceding_or_coinciding_utterances": " | ".join(coinciding),
# #                         })

# #                     combo_id = f"{m_name}__{drop_flag}__{rollout_mode}"
# #                     _write_json(
# #                         bundle_dir / "replays" / f"{combo_id}.json",
# #                         {
# #                             "combo_id": combo_id,
# #                             "model": m_name,
# #                             "dropout_mode": drop_flag,
# #                             "rollout_mode": rollout_mode,
# #                             "split_by": split_by,
# #                             "epochs": int(epochs),
# #                             "best_epoch": int(best_epoch),
# #                             "val_monitor_metric": monitor_metric,
# #                             "val_source": val_source,
# #                             "best_val_score": best_val_score,
# #                             "best_val_fde_0.50s_mm": best_val_score,
# #                             "weights_source": f"best_{monitor_metric}",
# #                             "silent_test_eval": heldout_eval,
# #                             "heldout_test_eval": heldout_eval,
# #                             "rollout_sec": float(rollout_sec),
# #                             "target_hz": hz,
# #                             "session_key": s_key,
# #                             "vessel_id": rec0.get("vessel_id", ""),
# #                             "artifact_type": rec0.get("artifact_type", ""),
# #                             "loss": loss_val,
# #                             "loss_components": loss_comp,
# #                             "metrics": metrics,
# #                             "text_head": {
# #                                 **utt_match,
# #                                 "speech_emb_norm": round(float(sp_vec.norm().item()), 4) if sp_vec is not None else None,
# #                                 "speech_emb_shape": list(roll_sp.shape) if roll_sp is not None else None,
# #                             },
# #                             "utterances": sess_utts,
# #                             "steps": steps_table,
# #                             "replay_3d": {
# #                                 "upright_z_up": True,
# #                                 "object_surface_mm": np.round(surf_up, 2).tolist(),
# #                                 "full_mesh": mesh_by_session.get(s_key, {"verts": [], "faces": [], "vertex_colors": []}),
# #                                 "ctx_pos_mm": np.round(ctx_up, 2).tolist(),
# #                                 "pred_pos_mm": np.round(pred_roll_up, 3).tolist(),
# #                                 "gt_pos_mm": np.round(gt_roll_up, 3).tolist(),
# #                                 "eye_orig_mm": np.round(eye_roll_up, 3).tolist(),
# #                                 "pred_fix_prob": np.round(pred_fix_np, 4).tolist(),
# #                                 "gt_fix": np.round(gt_fix_roll, 2).tolist(),
# #                                 "progressive_segments": prog_segs,
# #                             },
# #                         },
# #                     )
# #                     summary_rows.append({
# #                         "combo_id": combo_id,
# #                         "model": m_name,
# #                         "dropout_mode": drop_flag,
# #                         "rollout_mode": rollout_mode,
# #                         "split_by": split_by,
# #                         "epochs": int(epochs),
# #                         "best_epoch": int(best_epoch),
# #                         "val_monitor_metric": monitor_metric,
# #                         "best_val_score": best_val_score,
# #                         "best_val_fde_0.50s_mm": best_val_score,
# #                         "silent_test_fde_0.50s_mm": heldout_metrics.get("fde_0.50s_mm"),
# #                         "silent_test_ade_0.50s_mm": heldout_metrics.get("ade_0.50s_mm"),
# #                         "rollout_sec": float(rollout_sec),
# #                         "loss": loss_val,
# #                         "predicted_text": utt_match["predicted_text"],
# #                         "cosine_similarity": utt_match["cosine_similarity"],
# #                         **metrics,
# #                     })

# #     _write_json(bundle_dir / "summary_table.json", summary_rows)
# #     if work_dir.exists():
# #         shutil.rmtree(work_dir, ignore_errors=True)
# #     meta_out = {
# #         "created_at": datetime.now().isoformat(timespec="seconds"),
# #         "version": version,
# #         "split_by": split_by,
# #         "val_object_ids": val_object_ids if val_object_ids is not None else base_cfg.val_vessel_ids,
# #         "test_object_ids": test_object_ids if test_object_ids is not None else base_cfg.val_vessel_ids,
# #         "active_raw_dir": str(base_cfg.active_raw_dir),
# #         "raw_mesh_dir": str(base_cfg.raw_mesh_dir),
# #         "epochs": int(epochs),
# #         "weights_selection": monitor_metric,
# #         "val_source": val_source,
# #         "val_windows": len(val_ds) if val_ds is not None else 0,
# #         "train_windows": len(ds_with_drop),
# #         "evaluated_on_silent_test": True,
# #         "rollout_sec": float(rollout_sec),
# #         "num_combinations": len(summary_rows),
# #         "elapsed_sec": round(time.perf_counter() - t0, 2),
# #         "bundle_dir": str(bundle_dir),
# #     }
# #     _write_json(bundle_dir / "manifest.json", meta_out)
# #     return meta_out


# # def main() -> None:
# #     cfg = KinematicsConfig()
# #     parser = argparse.ArgumentParser(description="Train & evaluate models and export replay bundle.")
# #     parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
# #     parser.add_argument(
# #         "--split_by",
# #         type=str,
# #         default="utterance",
# #         choices=["utterance", "object"],
# #         help="Split dataset by 'utterance' presence or by 'object' ID (vessel_id).",
# #     )
# #     parser.add_argument(
# #         "--val_object_ids",
# #         nargs="*",
# #         default=None,
# #         help="Object IDs held out for validation when --split_by object (defaults to cfg.val_vessel_ids).",
# #     )
# #     parser.add_argument(
# #         "--test_object_ids",
# #         nargs="*",
# #         default=None,
# #         help="Object IDs held out for test when --split_by object (defaults to val_object_ids if omitted).",
# #     )
# #     parser.add_argument("--val_object_ratio", type=float, default=0.25)
# #     parser.add_argument("--epochs", type=int, default=8)
# #     parser.add_argument("--rollout_sec", type=float, default=30.0)
# #     parser.add_argument("--max_instances", type=int, default=0)
# #     parser.add_argument("--batch_size", type=int, default=4)
# #     parser.add_argument("--val_spoken_ratio", type=float, default=0.15)
# #     parser.add_argument("--stride_sec", type=float, default=0.5)
# #     parser.add_argument("--num_workers", type=int, default=0)
# #     parser.add_argument("--models", nargs="+", default=["scanpathformer_text", "jepa_text"])
# #     parser.add_argument("--slm_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
# #     parser.add_argument("--out_dir", type=Path, default=None)
# #     args = parser.parse_args()

# #     out_dir = args.out_dir or (ROOT_DIR / "replay_bundles" / datetime.now().strftime("%Y%m%d_%H%M%S"))
# #     print(
# #         json.dumps(
# #             run_train_eval_replay(
# #                 bundle_dir=out_dir,
# #                 version=args.version,
# #                 epochs=args.epochs,
# #                 rollout_sec=args.rollout_sec,
# #                 max_instances=args.max_instances,
# #                 batch_size=args.batch_size,
# #                 val_spoken_ratio=args.val_spoken_ratio,
# #                 split_by=args.split_by,
# #                 val_object_ids=args.val_object_ids,
# #                 test_object_ids=args.test_object_ids,
# #                 val_object_ratio=args.val_object_ratio,
# #                 stride_sec=args.stride_sec,
# #                 num_workers=args.num_workers,
# #                 models=args.models,
# #                 slm_model=args.slm_model,
# #             ),
# #             ensure_ascii=False,
# #             indent=2,
# #         )
# #     )


# # if __name__ == "__main__":
# #     main()



# import argparse
# import hashlib
# import json
# import os
# import shutil
# import sys
# import time
# import warnings
# from datetime import datetime
# from pathlib import Path
# from typing import Any, Dict, List, Optional, Tuple

# os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
# warnings.filterwarnings("ignore", message=".*LeafSpec.*")
# warnings.filterwarnings("ignore", message=".*does not have many workers.*")

# import numpy as np
# import pandas as pd
# import pytorch_lightning as pl
# import torch
# from pytorch_lightning.callbacks import ModelCheckpoint
# from torch.utils.data import DataLoader

# ROOT_DIR = Path(__file__).resolve().parent.parent
# if str(ROOT_DIR) not in sys.path:
#     sys.path.insert(0, str(ROOT_DIR))

# from config import KinematicsConfig
# from models.baselines import _build_next_step_feature_vector
# from models.sequence_dataset import (
#     JomonGazeSequenceDataset,
#     UtteranceEmbedder,
#     build_dataset_splits,
#     collate_gaze_windows,
# )
# from processing.geometry_align import (
#     build_and_save_mesh_cache,
#     load_triangle_mesh_o3d,
#     project_trajectory_onto_mesh,
# )
# from processing.ingest_gaze import compute_kinematics, load_and_clean_gaze_tsv
# from processing.metadata import parse_dynamic_session_path
# from training.eval_horizons import compute_horizon_metrics, evaluate_model_on_records
# from training.train_jepa import GazeTrajectoryLightningModule, compute_model_losses


# def apply_up_axis_transform(points_or_vec: Any, upright_z_up: bool = True) -> np.ndarray:
#     arr = np.asarray(points_or_vec, dtype=np.float32)
#     if arr.size == 0 or not upright_z_up:
#         return arr
#     out = arr.copy()
#     if out.shape[-1] >= 3:
#         y = out[..., 1].copy()
#         z = out[..., 2].copy()
#         out[..., 1] = -z
#         out[..., 2] = y
#     return out


# class _ReplayEmbedder(UtteranceEmbedder):
#     def __init__(self, embed_dim: int = 64, cache_dir: Path = Path("/tmp/jomon_replay_emb")) -> None:
#         super().__init__(
#             model_name="intfloat/multilingual-e5-small",
#             cache_dir=cache_dir,
#             device="cpu",
#             fallback_dim=embed_dim,
#         )
#         self.embed_dim = embed_dim

#     def encode_texts(self, texts: List[str]) -> Dict[str, np.ndarray]:
#         out: Dict[str, np.ndarray] = {}
#         for t in sorted({x.strip() for x in texts if x and x.strip()}):
#             seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest()[:8], 16)
#             vec = np.random.default_rng(seed).standard_normal(self.embed_dim).astype(np.float32)
#             vec /= np.linalg.norm(vec) + 1e-8
#             out[t] = vec
#         return out


# def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
#     return {
#         k: (v.to(device) if isinstance(v, torch.Tensor) else (list(v) if isinstance(v, list) else v))
#         for k, v in batch.items()
#     }


# def _write_json(path: Path, payload: Any) -> None:
#     path.parent.mkdir(parents=True, exist_ok=True)
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump(payload, f, ensure_ascii=False, indent=2)


# def _discover_meshes(cfg: KinematicsConfig) -> List[Path]:
#     found: List[Path] = []
#     search_dirs: List[Path] = []
#     for d in [
#         cfg.raw_mesh_dir,
#         cfg.active_raw_dir,
#         cfg.processed_root / cfg.dataset_version,
#         cfg.mesh_feature_dir,
#         ROOT_DIR / "models",
#         ROOT_DIR / "data",
#         Path("models"),
#     ]:
#         if d and Path(d).exists() and Path(d) not in search_dirs:
#             search_dirs.append(Path(d))
#     for d in search_dirs:
#         for ext in ("*.obj", "*.ply", "*.stl", "*.glb"):
#             found.extend(sorted(d.rglob(ext)))
#     return found


# def _resolve_mesh(cfg: KinematicsConfig, meta: Dict[str, Any], all_meshes: List[Path], idx: int) -> Optional[Path]:
#     recorded = str(meta.get("mesh_path", "")).strip()
#     if recorded and Path(recorded).is_file():
#         return Path(recorded)
#     names = [
#         n
#         for n in (str(meta.get("vessel_id", "")).strip(), str(meta.get("vessel_base_id", "")).strip())
#         if n and n.upper() != "UNKNOWN"
#     ]
#     for n in names:
#         n_low = n.lower()
#         n_alnum = "".join(ch for ch in n_low if ch.isalnum())
#         for m in all_meshes:
#             stem_low = m.stem.lower()
#             stem_alnum = "".join(ch for ch in stem_low if ch.isalnum())
#             if n_low in stem_low or (n_alnum and n_alnum in stem_alnum):
#                 return m
#     return all_meshes[idx % len(all_meshes)] if all_meshes else None


# def _extract_upright_mesh(mesh_path: Optional[Path], max_faces: int = 8000) -> Dict[str, Any]:
#     if mesh_path is None or not Path(mesh_path).exists():
#         return {"verts": [], "faces": [], "vertex_colors": []}
#     mesh = load_triangle_mesh_o3d(Path(mesh_path))
#     if len(mesh.triangles) > max_faces:
#         mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_faces, boundary_weight=10.0)
#     mesh.compute_vertex_normals()
#     verts = np.asarray(mesh.vertices, dtype=np.float32)
#     faces = np.asarray(mesh.triangles, dtype=np.int32)
#     vcolors: List[str] = []
#     if mesh.has_vertex_colors() and len(verts) > 0:
#         rgb = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
#         vcolors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
#     return {
#         "verts": np.round(apply_up_axis_transform(verts), 2).tolist(),
#         "faces": faces.tolist(),
#         "vertex_colors": vcolors,
#     }


# def _load_and_sync_transcript(
#     base_cfg: KinematicsConfig,
#     proc_cfg: KinematicsConfig,
#     session_key: str,
#     meta: Dict[str, Any],
#     gaze_path: Path,
# ) -> Dict[str, Any]:
#     dirs = [
#         base_cfg.processed_transcript_dir.resolve(),
#         (ROOT_DIR / "data" / "processed" / base_cfg.dataset_version / "transcripts").resolve(),
#         (Path.cwd() / "data" / "processed" / base_cfg.dataset_version / "transcripts").resolve(),
#     ]
#     for ver in ("v1", "v2", "raw"):
#         dirs.append((ROOT_DIR / "data" / "processed" / ver / "transcripts").resolve())
#     candidates = [d / f"{session_key}_transcript.json" for d in dict.fromkeys(dirs)]
#     candidates += [gaze_path.parent / "transcript.json", gaze_path.parent / f"{session_key}_transcript.json"]

#     payload: Dict[str, Any] = {"session_key": session_key, "utterances": []}
#     for cp in candidates:
#         if cp.is_file():
#             try:
#                 data = json.loads(cp.read_text(encoding="utf-8"))
#                 if isinstance(data.get("utterances"), list):
#                     data.setdefault("session_key", session_key)
#                     payload = data
#                     break
#             except Exception as e:
#                 print(f"[transcript] parse error {cp}: {e}")

#     _write_json(
#         proc_cfg.processed_transcript_dir / f"{session_key}_transcript.json",
#         {"session_key": session_key, "utterances": payload.get("utterances", [])},
#     )
#     return payload


# def _load_raw_mesh_points_mm(rec: Dict[str, Any], fallback_norm: np.ndarray, fallback_radius: float) -> np.ndarray:
#     npz_p = rec.get("mesh_npz_path")
#     if npz_p and Path(npz_p).exists():
#         with np.load(npz_p) as d:
#             if "points_mm" in d:
#                 return np.asarray(d["points_mm"], dtype=np.float32)
#     return fallback_norm * fallback_radius


# def _extract_gt_and_eye_rollout(
#     traj_df: Optional[pd.DataFrame],
#     start_t: float,
#     target_steps: int,
#     target_hz: float,
#     fallback_xyz: np.ndarray,
#     fallback_fix: np.ndarray,
# ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
#     if traj_df is None or traj_df.empty:
#         tiles_xyz, tiles_fix = [], []
#         while sum(len(a) for a in tiles_xyz) < target_steps:
#             tiles_xyz.append(fallback_xyz)
#             tiles_fix.append(fallback_fix)
#         xyz = np.vstack(tiles_xyz)[:target_steps]
#         fix = np.concatenate(tiles_fix)[:target_steps]
#         ts = start_t + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
#         eye = np.tile(np.array([[0.0, -450.0, 220.0]], dtype=np.float32), (target_steps, 1))
#         return xyz, fix, ts, eye

#     x_c = "proj_x" if "proj_x" in traj_df.columns else "x_smooth" if "x_smooth" in traj_df.columns else "x"
#     y_c = "proj_y" if "proj_y" in traj_df.columns else "y_smooth" if "y_smooth" in traj_df.columns else "y"
#     z_c = "proj_z" if "proj_z" in traj_df.columns else "z_smooth" if "z_smooth" in traj_df.columns else "z"
#     pts_all = traj_df[[x_c, y_c, z_c]].to_numpy(dtype=np.float32)
#     fix_all = (
#         traj_df["is_fixation"].to_numpy(dtype=np.float32)
#         if "is_fixation" in traj_df.columns
#         else np.zeros(len(pts_all), dtype=np.float32)
#     )
#     if {"localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"}.issubset(traj_df.columns):
#         eye_all = traj_df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float32)
#     else:
#         eye_all = np.tile(np.array([[0.0, -450.0, 220.0]], dtype=np.float32), (len(pts_all), 1))

#     if "timestamp" in traj_df.columns and len(traj_df) > 0:
#         ts_all = traj_df["timestamp"].to_numpy(dtype=np.float32)
#         start_idx = int(np.argmin(np.abs(ts_all - start_t)))
#         t_grid = ts_all[start_idx] + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
#         idx_grid = np.clip(np.searchsorted(ts_all, t_grid), 0, len(pts_all) - 1)
#         return pts_all[idx_grid], fix_all[idx_grid], t_grid, eye_all[idx_grid]

#     idx_grid = np.clip(np.arange(1, target_steps + 1), 0, len(pts_all) - 1)
#     ts_grid = start_t + np.arange(1, target_steps + 1, dtype=np.float32) / float(target_hz)
#     return pts_all[idx_grid], fix_all[idx_grid], ts_grid, eye_all[idx_grid]


# def _build_progressive_segments(
#     mesh_pts_up: np.ndarray,
#     gaze_pts_up: np.ndarray,
#     step_ts: np.ndarray,
#     utterances: List[Dict[str, Any]],
#     k_neighbors: int = 90,
#     stride: int = 5,
# ) -> List[Dict[str, Any]]:
#     if len(mesh_pts_up) == 0 or len(gaze_pts_up) == 0:
#         return []
#     out: List[Dict[str, Any]] = []
#     for s_idx in range(0, len(gaze_pts_up), max(1, stride)):
#         g_pt = gaze_pts_up[s_idx]
#         t_sec = float(step_ts[s_idx]) if s_idx < len(step_ts) else float(s_idx / 30.0)
#         nn_idx = np.argsort(np.linalg.norm(mesh_pts_up - g_pt, axis=-1))[: min(k_neighbors, len(mesh_pts_up))]
#         seg_pts = mesh_pts_up[nn_idx]
#         related = []
#         for u in utterances:
#             u_s, u_e = float(u.get("start", 0.0)), float(u.get("end", u.get("start", 0.0)))
#             if (u_s - 2.0) <= t_sec <= (u_e + 2.0):
#                 related.append({
#                     "id": u.get("id"),
#                     "start": round(u_s, 2),
#                     "end": round(u_e, 2),
#                     "text": u.get("text", ""),
#                     "relation": (
#                         "coincides_with_gaze"
#                         if (u_s - 0.5) <= t_sec <= (u_e + 0.5)
#                         else "preceding_or_following_text"
#                     ),
#                 })
#         out.append({
#             "step": int(s_idx + 1),
#             "timestamp_sec": round(t_sec, 3),
#             "gaze_pos_mm": np.round(g_pt, 2).tolist(),
#             "segment_center_mm": np.round(seg_pts.mean(axis=0), 2).tolist(),
#             "segment_points_mm": np.round(seg_pts, 2).tolist(),
#             "related_utterances": related,
#         })
#     return out


# def _resolve_train_val_records(
#     splits: Dict[str, List[Dict[str, Any]]],
#     val_ratio: float,
#     seed: int,
# ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], str]:
#     train, val, test = list(splits["train"]), list(splits["val_spoken"]), list(splits["test"])
#     ratio = max(val_ratio, 0.1)
#     rng = np.random.default_rng(seed)
#     if train:
#         source = "val_spoken"
#         if not val and test:
#             val, source = list(test), "test_split_fallback"
#         if not val and len(train) >= 2:
#             folders = sorted({r["session_folder"] for r in train})
#             if len(folders) >= 2:
#                 perm = rng.permutation(len(folders))
#                 n_val = max(1, int(round(len(folders) * ratio)))
#                 vf = {folders[i] for i in perm[:n_val]}
#                 val = [r for r in train if r["session_folder"] in vf]
#                 train = [r for r in train if r["session_folder"] not in vf]
#             else:
#                 n_val = min(max(1, int(round(len(train) * ratio))), len(train) - 1)
#                 perm = rng.permutation(len(train))
#                 vi = set(perm[:n_val].tolist())
#                 val = [train[i] for i in sorted(vi)]
#                 train = [r for i, r in enumerate(train) if i not in vi]
#             source = "grouped_holdout_from_train"
#         return train, val, test, source

#     fallback_pool = list(splits["test"]) or list(splits["val_spoken"])
#     if len(fallback_pool) < 3:
#         raise RuntimeError(f"Only {len(fallback_pool)} usable records in split; cannot form train/val/test.")
#     folders = sorted({r["session_folder"] for r in fallback_pool})
#     if len(folders) >= 3:
#         perm = rng.permutation(len(folders))
#         n_val = min(max(1, int(round(len(folders) * ratio))), len(folders) - 2)
#         n_test = min(max(1, int(round(len(folders) * ratio))), len(folders) - n_val - 1)
#         vf = {folders[i] for i in perm[:n_val]}
#         tf = {folders[i] for i in perm[n_val : n_val + n_test]}
#         train = [r for r in fallback_pool if r["session_folder"] not in (vf | tf)]
#         val = [r for r in fallback_pool if r["session_folder"] in vf]
#         test = [r for r in fallback_pool if r["session_folder"] in tf]
#     else:
#         perm = rng.permutation(len(fallback_pool))
#         n_val = min(max(1, int(round(len(fallback_pool) * ratio))), len(fallback_pool) - 2)
#         n_test = min(max(1, int(round(len(fallback_pool) * ratio))), len(fallback_pool) - n_val - 1)
#         vi, ti = set(perm[:n_val].tolist()), set(perm[n_val : n_val + n_test].tolist())
#         train = [r for i, r in enumerate(fallback_pool) if i not in (vi | ti)]
#         val = [fallback_pool[i] for i in sorted(vi)]
#         test = [fallback_pool[i] for i in sorted(ti)]
#     return train, val, test, "grouped_holdout_fallback"


# def _advance_context_window(cur: Dict[str, Any], out: Dict[str, torch.Tensor], dt: float) -> None:
#     ctx = cur["ctx_x"]
#     step_pos, step_eye, step_head = out["snapped_pos_norm"], out["eye_dir"], out["head_fwd"]
#     step_fix = torch.sigmoid(out["fix_logits"])
#     cur_pos = cur["last_ctx_pos_norm"]
#     cur_vel = ctx[:, -1, 6:9].clone()
#     window = ctx
#     for j in range(step_pos.shape[1]):
#         nxt = _build_next_step_feature_vector(
#             prev_step_feat=window[:, -1, :],
#             snapped_pos_norm=step_pos[:, j, :],
#             prev_pos_norm=cur_pos,
#             prev_vel_norm=cur_vel,
#             eye_dir=step_eye[:, j, :],
#             head_fwd=step_head[:, j, :],
#             fix_prob=step_fix[:, j],
#             dt=dt,
#         )
#         window = torch.cat([window[:, 1:, :], nxt.unsqueeze(1)], dim=1)
#         cur_vel = (step_pos[:, j, :] - cur_pos) / dt
#         cur_pos = step_pos[:, j, :]
#     cur["ctx_x"] = window
#     cur["last_ctx_pos_norm"] = cur_pos


# def _rollout_duration(
#     lit: GazeTrajectoryLightningModule,
#     model_name: str,
#     batch: Dict[str, Any],
#     target_hz: float,
#     rollout_sec: float,
# ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[float], Dict[str, float]]:
#     total_steps = max(1, int(round(rollout_sec * target_hz)))
#     dt = 1.0 / float(target_hz)
#     dev = next(lit.parameters()).device
#     cur = _move_batch_to_device(batch, dev)
#     pos_chunks, fix_chunks, sp_chunks = [], [], []
#     loss_val: Optional[float] = None
#     loss_comp: Dict[str, float] = {}
#     with torch.no_grad():
#         while sum(c.shape[1] for c in pos_chunks) < total_steps:
#             out = lit(cur)
#             if loss_val is None:
#                 l_tot, l_dict = compute_model_losses(model_name, out, cur)
#                 loss_val = round(float(l_tot.item()), 5)
#                 loss_comp = {k: round(float(v.item()), 5) for k, v in l_dict.items()}
#             pos_chunks.append(out["snapped_pos_norm"])
#             fix_chunks.append(out["fix_logits"])
#             sp = out.get("pred_speech_emb")
#             if sp is not None:
#                 sp_chunks.append(sp if sp.ndim == 2 else sp[:, -1, :])
#             _advance_context_window(cur, out, dt)
#     full_pos = torch.cat(pos_chunks, dim=1)[:, :total_steps, :]
#     full_fix = torch.cat(fix_chunks, dim=1)[:, :total_steps]
#     full_sp = torch.stack(sp_chunks, dim=0) if sp_chunks else None
#     return full_pos, full_fix, full_sp, loss_val, loss_comp


# def _fit_and_select_best_weights(
#     lit: GazeTrajectoryLightningModule,
#     train_loader: DataLoader,
#     val_loader: Optional[DataLoader],
#     epochs: int,
#     work_dir: Path,
#     ckpt_out_path: Path,
#     monitor_metric: str,
# ) -> Tuple[int, float]:
#     tmp_dir = ckpt_out_path.parent / f"{ckpt_out_path.stem}_lightning"
#     ckpt_cb = ModelCheckpoint(
#         dirpath=str(tmp_dir),
#         filename="{epoch:02d}",
#         monitor=monitor_metric,
#         mode="min",
#         save_top_k=1,
#         save_last=False,
#     )
#     trainer = pl.Trainer(
#         max_epochs=max(1, epochs),
#         accelerator="gpu" if torch.cuda.is_available() else "cpu",
#         devices=1,
#         precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
#         logger=False,
#         enable_checkpointing=True,
#         enable_model_summary=False,
#         callbacks=[ckpt_cb],
#         default_root_dir=str(work_dir / "pl"),
#         gradient_clip_val=1.0,
#         log_every_n_steps=50,
#         num_sanity_val_steps=0,
#     )
#     trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)
#     best_epoch, best_score = max(1, epochs), float("inf")
#     if ckpt_cb.best_model_path:
#         ckpt = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
#         lit.load_state_dict(ckpt["state_dict"], strict=False)
#         best_epoch = int(ckpt.get("epoch", max(1, epochs) - 1)) + 1
#         if ckpt_cb.best_model_score is not None:
#             best_score = float(ckpt_cb.best_model_score.item())
#     lit.eval()
#     ckpt_out_path.parent.mkdir(parents=True, exist_ok=True)
#     torch.save(
#         {
#             "state_dict": {k: v.detach().cpu() for k, v in lit.state_dict().items()},
#             "best_epoch": best_epoch,
#             "val_monitor_metric": monitor_metric,
#             "best_val_score": best_score,
#             "best_val_fde_0.50s_mm": best_score,
#             "hyper_parameters": dict(lit.hparams),
#         },
#         str(ckpt_out_path),
#     )
#     shutil.rmtree(tmp_dir, ignore_errors=True)
#     return best_epoch, round(best_score, 4)


# def _match_utterance(
#     pred_vec: Optional[torch.Tensor],
#     utterance_texts: List[str],
#     embedder: _ReplayEmbedder,
#     generated_texts: Optional[List[str]] = None,
# ) -> Dict[str, Any]:
#     if generated_texts and generated_texts[0].strip():
#         return {
#             "predicted_text": generated_texts[0].strip(),
#             "generated_texts": generated_texts,
#             "cosine_similarity": None,
#             "top_candidates": [],
#         }
#     if pred_vec is None or not utterance_texts:
#         return {
#             "predicted_text": "[No speech target / silent window]",
#             "generated_texts": generated_texts or [],
#             "cosine_similarity": None,
#             "top_candidates": [],
#         }
#     p_np = pred_vec.detach().cpu().numpy().astype(np.float32)
#     p_unit = p_np / (np.linalg.norm(p_np) + 1e-8)
#     emb_map = embedder.encode_texts(utterance_texts)
#     scored = sorted(
#         ((round(float(np.dot(p_unit, e / (np.linalg.norm(e) + 1e-8))), 4), txt) for txt, e in emb_map.items()),
#         key=lambda x: x[0],
#         reverse=True,
#     )
#     return {
#         "predicted_text": scored[0][1] if scored else "[Unmatched]",
#         "generated_texts": generated_texts or [],
#         "cosine_similarity": scored[0][0] if scored else None,
#         "top_candidates": [{"text": t, "cosine_sim": s} for s, t in scored[:3]],
#     }


# def _collect_sessions_from_config(cfg: KinematicsConfig, max_instances: int = 0) -> List[Dict[str, Any]]:
#     raw_dir = cfg.active_raw_dir
#     all_meshes = _discover_meshes(cfg)
#     selected: List[Dict[str, Any]] = []
#     limit = None if (max_instances is None or max_instances <= 0) else int(max_instances)

#     if cfg.manifest_path.exists():
#         mdf = pd.read_parquet(cfg.manifest_path)
#         for idx, row in mdf.iterrows():
#             s_key = str(row.get("session_key") or f"session_{idx}")
#             pq = Path(str(row.get("traj_parquet_path", ""))) if row.get("traj_parquet_path") else Path("")
#             if not pq.exists():
#                 alt = cfg.processed_traj_dir / f"{s_key}.parquet"
#                 if alt.exists():
#                     pq = alt
#             meta = {
#                 "session_key": s_key,
#                 "session_folder": str(row.get("session_folder", "UNKNOWN")),
#                 "artifact_type": str(row.get("artifact_type", "unknown")),
#                 "vessel_id": str(row.get("vessel_id", "UNKNOWN")),
#                 "vessel_base_id": str(row.get("vessel_base_id", "UNKNOWN")),
#                 "language": str(row.get("language", cfg.asr_language)),
#                 "mesh_path": str(row.get("mesh_path", "")),
#             }
#             m_path = _resolve_mesh(cfg, meta, all_meshes, len(selected))
#             gaze_p = Path(str(row.get("raw_gaze_path", "")))
#             if pq.exists() or (gaze_p.is_file() and gaze_p.name.lower() != "filelist.txt"):
#                 selected.append({
#                     "tsv_path": gaze_p if gaze_p.exists() else pq,
#                     "meta": meta,
#                     "mesh_path": m_path,
#                     "existing_parquet": pq if pq.exists() else None,
#                 })
#             if limit is not None and len(selected) >= limit:
#                 return selected

#     if raw_dir.exists():
#         gaze_tsvs = sorted(raw_dir.rglob("gaze.tsv"))
#         candidates = gaze_tsvs if gaze_tsvs else [
#             p
#             for p in sorted(raw_dir.rglob("*"))
#             if p.is_file()
#             and p.suffix.lower() in {".tsv", ".csv"}
#             and p.name.lower() not in {"filelist.txt", "readme.txt", "notes.txt"}
#             and ("gaze" in p.name.lower() or p.suffix.lower() == ".tsv")
#         ]
#         for p in candidates:
#             try:
#                 meta = parse_dynamic_session_path(p, root_dir=raw_dir)
#             except Exception:
#                 meta = {
#                     "session_key": p.stem,
#                     "session_folder": p.parent.name,
#                     "artifact_type": "unknown",
#                     "vessel_id": "UNKNOWN",
#                     "vessel_base_id": "UNKNOWN",
#                     "language": cfg.asr_language,
#                 }
#             selected.append({
#                 "tsv_path": p,
#                 "meta": meta,
#                 "mesh_path": _resolve_mesh(cfg, meta, all_meshes, len(selected)),
#                 "existing_parquet": None,
#             })
#             if limit is not None and len(selected) >= limit:
#                 return selected
#     return selected


# def _print_data_stats_before_start(
#     version: str,
#     split_by: str,
#     selected: List[Dict[str, Any]],
#     manifest_rows: List[Dict[str, Any]],
#     train_records: List[Dict[str, Any]],
#     val_records: List[Dict[str, Any]],
#     test_records: List[Dict[str, Any]],
#     val_source: str,
#     train_ds: JomonGazeSequenceDataset,
#     val_ds: Optional[JomonGazeSequenceDataset],
#     batch_size: int,
#     epochs: int,
#     rollout_sec: float,
#     monitor_metric: str,
# ) -> None:
#     mdf = pd.DataFrame(manifest_rows) if manifest_rows else pd.DataFrame()
#     total_utts = int(mdf["utterance_count"].sum()) if ("utterance_count" in mdf.columns and not mdf.empty) else 0
#     with_utts = int((mdf["utterance_count"].fillna(0) > 0).sum()) if ("utterance_count" in mdf.columns and not mdf.empty) else 0
#     by_session = mdf.groupby("session_folder").size().to_dict() if ("session_folder" in mdf.columns and not mdf.empty) else {}
#     val_len = len(val_ds) if val_ds is not None else 0
#     print("\n" + "=" * 72)
#     print(f"[DATA STATS] version={version} | split_by={split_by} | epochs={epochs} | rollout_sec={rollout_sec} | batch_size={batch_size}")
#     print(f"  Selected={len(selected)} | With utterances={with_utts}/{len(mdf)} (total utts={total_utts})")
#     print(f"  Session folders: {len(by_session)}")
#     print(f"  Splits (recs): train={len(train_records)} | val={len(val_records)} (source={val_source}) | test={len(test_records)}")
#     print(f"  Windows: train_ds={len(train_ds)} | val_ds={val_len} | ctx_dim={train_ds[0]['ctx_x'].shape[-1] if len(train_ds) else 'N/A'} | speech_dim={train_ds.speech_dim}")
#     print(f"  Best-weights monitor: {monitor_metric}")
#     print("=" * 72 + "\n", flush=True)


# def run_train_eval_replay(
#     bundle_dir: Path,
#     version: str = "v1",
#     epochs: int = 8,
#     rollout_sec: float = 30.0,
#     max_instances: int = 0,
#     batch_size: int = 4,
#     val_spoken_ratio: float = 0.15,
#     split_by: str = "utterance",
#     val_object_ids: Optional[List[str]] = None,
#     test_object_ids: Optional[List[str]] = None,
#     val_object_ratio: float = 0.25,
#     stride_sec: float = 0.5,
#     num_workers: int = 0,
#     models: Optional[List[str]] = None,
#     ptv3_backbone: str = "ptv3_sonata",
#     slm_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
# ) -> Dict[str, Any]:
#     t0 = time.perf_counter()
#     if torch.cuda.is_available():
#         torch.set_float32_matmul_precision("high")
#     pl.seed_everything(42, workers=True)
#     if bundle_dir.exists():
#         shutil.rmtree(bundle_dir)
#     bundle_dir.mkdir(parents=True, exist_ok=True)

#     base_cfg = KinematicsConfig(
#         dataset_version=version,
#         processed_root=(ROOT_DIR / "data" / "processed").resolve(),
#     )
#     work_dir = bundle_dir / "_work"
#     proc_cfg = KinematicsConfig(
#         dataset_version=version,
#         dataset_roots=dict(base_cfg.dataset_roots),
#         raw_mesh_dir=base_cfg.raw_mesh_dir,
#         processed_root=work_dir / "processed",
#         target_hz=base_cfg.target_hz,
#         ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm,
#         hololens_2_spatial_error_mm=base_cfg.hololens_2_spatial_error_mm,
#         mesh_cache_num_points=base_cfg.mesh_cache_num_points,
#         asr_language=base_cfg.asr_language,
#         asr_model_id=base_cfg.asr_model_id,
#     )

#     selected = _collect_sessions_from_config(base_cfg, max_instances=max_instances)
#     if not selected:
#         raise RuntimeError(f"No sessions+meshes found for version={version!r}.")

#     manifest_rows: List[Dict[str, Any]] = []
#     traj_by_session: Dict[str, pd.DataFrame] = {}
#     mesh_by_session: Dict[str, Dict[str, Any]] = {}
#     transcripts_by_session: Dict[str, List[Dict[str, Any]]] = {}
#     all_texts: List[str] = []
#     n_with_utts = 0

#     for item in selected:
#         p, meta, obj_path = item["tsv_path"], item["meta"], item["mesh_path"]
#         s_key = meta["session_key"]
#         mesh_by_session[s_key] = _extract_upright_mesh(obj_path)
#         mesh_o3d = load_triangle_mesh_o3d(obj_path) if obj_path is not None else None
#         if item.get("existing_parquet") is not None and Path(item["existing_parquet"]).exists():
#             df_proj = pd.read_parquet(item["existing_parquet"])
#         else:
#             df_kin = compute_kinematics(load_and_clean_gaze_tsv(p))
#             df_proj = (
#                 project_trajectory_onto_mesh(df_kin, mesh_o3d, ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm)
#                 if mesh_o3d is not None
#                 else df_kin
#             )
#         traj_by_session[s_key] = df_proj
#         out_pq = proc_cfg.processed_traj_dir / f"{s_key}.parquet"
#         out_pq.parent.mkdir(parents=True, exist_ok=True)
#         df_proj.to_parquet(out_pq, index=False)

#         existing_cache = base_cfg.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
#         cache_npz = proc_cfg.mesh_feature_dir / f"{meta['vessel_base_id']}.npz"
#         cache_npz.parent.mkdir(parents=True, exist_ok=True)
#         if existing_cache.exists():
#             shutil.copy2(existing_cache, cache_npz)
#         elif mesh_o3d is not None:
#             build_and_save_mesh_cache(mesh_o3d, cache_npz, num_sample_points=base_cfg.mesh_cache_num_points)

#         t_payload = _load_and_sync_transcript(base_cfg, proc_cfg, s_key, meta, p)
#         utts = t_payload.get("utterances", [])
#         transcripts_by_session[s_key] = utts
#         if utts:
#             n_with_utts += 1
#         for u in utts:
#             txt = str(u.get("text", "")).strip()
#             if txt:
#                 all_texts.append(txt)

#         manifest_rows.append({
#             **meta,
#             "mesh_path": str(obj_path) if obj_path else "",
#             "raw_gaze_path": str(p),
#             "raw_audio_path": "",
#             "traj_parquet_path": str(out_pq),
#             "num_frames": int(len(df_proj)),
#             "duration_sec": float(df_proj["timestamp"].max()) if "timestamp" in df_proj.columns else 0.0,
#             "fixation_ratio": float(df_proj["is_fixation"].mean()) if "is_fixation" in df_proj.columns else 0.0,
#             "mean_speed_mm_s": float(df_proj["speed_mm_s"].mean()) if "speed_mm_s" in df_proj.columns else 0.0,
#             "utterance_count": int(len(utts)),
#         })

#     print(f"[transcript-sync] {n_with_utts}/{len(selected)} sessions have utterances -> synced to {proc_cfg.processed_transcript_dir}")
#     proc_cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
#     pd.DataFrame(manifest_rows).to_parquet(proc_cfg.manifest_path, index=False)

#     splits = build_dataset_splits(
#         cfg=proc_cfg,
#         split_by=split_by,
#         val_spoken_ratio=val_spoken_ratio,
#         val_object_ids=val_object_ids,
#         test_object_ids=test_object_ids,
#         val_object_ratio=val_object_ratio,
#         seed=42,
#         verbose=True,
#     )
#     train_records, val_records, test_records, val_source = _resolve_train_val_records(
#         splits, val_ratio=val_spoken_ratio, seed=42
#     )
#     record_lookup = {r["session_key"]: r for r in (splits["train"] + splits["val_spoken"] + splits["test"])}
#     if not train_records:
#         raise RuntimeError("No training records after held-out split resolution.")

#     embedder = _ReplayEmbedder(embed_dim=64, cache_dir=work_dir / "emb")
#     hz = float(base_cfg.target_hz)
#     ds_with_drop = JomonGazeSequenceDataset(
#         records=train_records,
#         embedder=embedder,
#         target_hz=hz,
#         context_sec=1.0,
#         horizon_sec=0.5,
#         stride_sec=stride_sec,
#         global_pts=128,
#         foveal_pts=128,
#         speech_dropout_prob=0.5,
#         is_train=True,
#         seed=42,
#     )
#     ds_no_drop = JomonGazeSequenceDataset(
#         records=train_records,
#         embedder=embedder,
#         target_hz=hz,
#         context_sec=1.0,
#         horizon_sec=0.5,
#         stride_sec=stride_sec,
#         global_pts=128,
#         foveal_pts=128,
#         speech_dropout_prob=0.0,
#         is_train=True,
#         seed=42,
#     )
#     val_ds = (
#         JomonGazeSequenceDataset(
#             records=val_records,
#             embedder=embedder,
#             target_hz=hz,
#             context_sec=1.0,
#             horizon_sec=0.5,
#             stride_sec=stride_sec,
#             global_pts=128,
#             foveal_pts=128,
#             speech_dropout_prob=0.0,
#             is_train=False,
#             seed=42,
#         )
#         if val_records
#         else None
#     )
#     if len(ds_with_drop) == 0:
#         raise RuntimeError("Training dataset has 0 windows.")

#     lk = dict(
#         batch_size=batch_size,
#         num_workers=num_workers,
#         pin_memory=torch.cuda.is_available(),
#         collate_fn=collate_gaze_windows,
#         persistent_workers=(num_workers > 0),
#     )
#     loaders_by_drop = {
#         "with_dropout": DataLoader(ds_with_drop, shuffle=True, **lk),
#         "no_dropout": DataLoader(ds_no_drop, shuffle=True, **lk),
#     }
#     val_loader = DataLoader(val_ds, shuffle=False, **lk) if (val_ds is not None and len(val_ds) > 0) else None
#     sample_batch = next(iter(val_loader if val_loader is not None else loaders_by_drop["no_dropout"]))

#     ctx_len = int(sample_batch["ctx_x"].shape[1])
#     hor_len = int(sample_batch["fut_pos_norm"].shape[1])
#     ctx_dim = int(sample_batch["ctx_x"].shape[-1])
#     target_steps = max(1, int(round(rollout_sec * hz)))
#     all_texts = sorted(set(all_texts))
#     monitor_metric = f"val/fde_{min(1.0, hor_len / hz):.2f}s_mm" if val_loader is not None else "train/loss"

#     _print_data_stats_before_start(
#         version,
#         split_by,
#         selected,
#         manifest_rows,
#         train_records,
#         val_records,
#         test_records,
#         val_source,
#         ds_with_drop,
#         val_ds,
#         batch_size,
#         epochs,
#         rollout_sec,
#         monitor_metric,
#     )

#     model_list = models or ["jepa_text"]
#     summary_rows: List[Dict[str, Any]] = []

#     for m_name in model_list:
#         for drop_flag in ["with_dropout", "no_dropout"]:
#             lit = GazeTrajectoryLightningModule(
#                 model_name=m_name,
#                 ctx_input_dim=ctx_dim,
#                 speech_dim=ds_with_drop.speech_dim,
#                 context_len=ctx_len,
#                 horizon_len=hor_len,
#                 target_hz=hz,
#                 d_model=64,
#                 n_heads=4,
#                 dropout=0.1,
#                 ptv3_backbone=ptv3_backbone,
#                 use_ptv3=True,
#                 slm_model_name=slm_model,
#             )
#             ckpt_path = bundle_dir / "checkpoints" / f"{m_name}__{drop_flag}_best.pt"
#             best_epoch, best_val_score = _fit_and_select_best_weights(
#                 lit, loaders_by_drop[drop_flag], val_loader, epochs, work_dir, ckpt_path, monitor_metric
#             )
#             heldout_eval = evaluate_model_on_records(
#                 lit_module=lit,
#                 records=test_records,
#                 embedder=embedder,
#                 target_hz=hz,
#                 context_sec=1.0,
#                 horizon_sec=0.5,
#                 spatial_sigma_mm=base_cfg.hololens_2_spatial_error_mm,
#                 batch_size=batch_size,
#                 num_workers=0,
#             )
#             heldout_metrics = heldout_eval.get("metrics", {})

#             lit.eval()
#             dev = next(lit.parameters()).device
#             gpu_sample = _move_batch_to_device(sample_batch, dev)
#             with torch.no_grad():
#                 radius = (
#                     gpu_sample["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
#                     if "vessel_radius_mm" in gpu_sample
#                     else torch.full((gpu_sample["fut_pos_norm"].shape[0], 1, 1), 100.0, device=dev)
#                 )
#                 gt_pos_mm = gpu_sample.get("fut_pos_mm", gpu_sample["fut_pos_norm"] * radius)
#                 gt_fix = gpu_sample.get("fut_fixation", torch.zeros(gt_pos_mm.shape[:2], device=dev))
#                 s_key = sample_batch["session_key"][0]
#                 rec0 = record_lookup.get(s_key, {})
#                 norm_pts0 = (
#                     gpu_sample["mesh_points_norm"][0].cpu().numpy()
#                     if "mesh_points_norm" in gpu_sample
#                     else np.zeros((1, 3), dtype=np.float32)
#                 )
#                 mesh_pts0_mm = _load_raw_mesh_points_mm(rec0, norm_pts0, float(radius[0].item()))
#                 if len(mesh_pts0_mm) > 2400:
#                     mesh_pts0_mm = mesh_pts0_mm[np.random.default_rng(42).choice(len(mesh_pts0_mm), 2400, replace=False)]
#                 surf_up = apply_up_axis_transform(mesh_pts0_mm)
#                 ctx_up = apply_up_axis_transform(gpu_sample["ctx_x"][0, :, :3].cpu().numpy() * float(radius[0].item()))
#                 t_start = float(gpu_sample["t_center"][0].item()) if "t_center" in gpu_sample else 0.0
#                 gt_roll_raw, gt_fix_roll, ts_roll, eye_roll_raw = _extract_gt_and_eye_rollout(
#                     traj_by_session.get(s_key),
#                     t_start,
#                     target_steps,
#                     hz,
#                     gt_pos_mm[0].cpu().numpy(),
#                     gt_fix[0].cpu().numpy(),
#                 )
#                 gt_roll_up = apply_up_axis_transform(gt_roll_raw)
#                 eye_roll_up = apply_up_axis_transform(eye_roll_raw)
#                 sess_utts = transcripts_by_session.get(s_key, [])

#                 for rollout_mode in ["horizon_rollout", "autoregressive_rollout"]:
#                     gen_texts: Optional[List[str]] = None
#                     if rollout_mode == "autoregressive_rollout" and hasattr(lit.model, "rollout_autoregressive"):
#                         fwd = lit(gpu_sample)
#                         l_tot, l_dict = compute_model_losses(m_name, fwd, gpu_sample)
#                         loss_val = round(float(l_tot.item()), 5)
#                         loss_comp = {k: round(float(v.item()), 5) for k, v in l_dict.items()}
#                         ar = lit.model.rollout_autoregressive(gpu_sample, steps=target_steps, dt=1.0 / hz)
#                         roll_pos_norm, roll_fix_logits, roll_sp = (
#                             ar["snapped_pos_norm"],
#                             ar["fix_logits"],
#                             ar.get("pred_speech_emb"),
#                         )
#                         gen_texts = ar.get("predicted_texts")
#                     else:
#                         roll_pos_norm, roll_fix_logits, roll_sp, loss_val, loss_comp = _rollout_duration(
#                             lit, m_name, gpu_sample, hz, rollout_sec
#                         )
#                         if hasattr(lit.model, "generate_predictions"):
#                             gen_texts = lit.model.generate_predictions(gpu_sample, max_new_tokens=64)

#                     pred_pos_mm = roll_pos_norm * radius
#                     pred_fix_prob = torch.sigmoid(roll_fix_logits)
#                     gt_t = torch.from_numpy(gt_roll_raw).unsqueeze(0).to(pred_pos_mm.device).expand_as(pred_pos_mm)
#                     gt_fix_t = torch.from_numpy(gt_fix_roll).unsqueeze(0).to(pred_fix_prob.device).expand_as(pred_fix_prob)
#                     metrics = compute_horizon_metrics(pred_pos_mm, gt_t, pred_fix_prob, gt_fix_t, target_hz=hz)
#                     pred_roll_up = apply_up_axis_transform(pred_pos_mm[0].cpu().numpy())
#                     pred_fix_np = pred_fix_prob[0].cpu().numpy()
#                     err_np = np.linalg.norm(pred_roll_up - gt_roll_up, axis=-1)
#                     prog_segs = _build_progressive_segments(surf_up, pred_roll_up, ts_roll, sess_utts, 90, 5)
#                     sp_vec = (
#                         roll_sp[-1, 0]
#                         if (roll_sp is not None and roll_sp.ndim == 3)
#                         else (roll_sp[0] if roll_sp is not None else None)
#                     )
#                     utt_match = _match_utterance(sp_vec, all_texts, embedder, generated_texts=gen_texts)

#                     steps_table = []
#                     for i in range(len(err_np)):
#                         t_abs = float(ts_roll[i]) if i < len(ts_roll) else float(t_start + (i + 1) / hz)
#                         coinciding = [
#                             u.get("text", "")
#                             for u in sess_utts
#                             if (float(u.get("start", 0.0)) - 1.5) <= t_abs <= (float(u.get("end", 0.0)) + 2.0)
#                         ]
#                         steps_table.append({
#                             "step": int(i + 1),
#                             "t_offset_sec": round(float((i + 1) / hz), 4),
#                             "timestamp_sec": round(t_abs, 3),
#                             "pred_x_mm": round(float(pred_roll_up[i, 0]), 3),
#                             "pred_y_mm": round(float(pred_roll_up[i, 1]), 3),
#                             "pred_z_mm": round(float(pred_roll_up[i, 2]), 3),
#                             "gt_x_mm": round(float(gt_roll_up[i, 0]), 3),
#                             "gt_y_mm": round(float(gt_roll_up[i, 1]), 3),
#                             "gt_z_mm": round(float(gt_roll_up[i, 2]), 3),
#                             "step_err_mm": round(float(err_np[i]), 3),
#                             "pred_fix_prob": round(float(pred_fix_np[i]), 4),
#                             "gt_fix": round(float(gt_fix_roll[i]), 2),
#                             "preceding_or_coinciding_utterances": " | ".join(coinciding),
#                         })

#                     combo_id = f"{m_name}__{drop_flag}__{rollout_mode}"
#                     _write_json(
#                         bundle_dir / "replays" / f"{combo_id}.json",
#                         {
#                             "combo_id": combo_id,
#                             "model": m_name,
#                             "ptv3_backbone": ptv3_backbone,
#                             "slm_model": slm_model,
#                             "dropout_mode": drop_flag,
#                             "rollout_mode": rollout_mode,
#                             "split_by": split_by,
#                             "epochs": int(epochs),
#                             "best_epoch": int(best_epoch),
#                             "val_monitor_metric": monitor_metric,
#                             "val_source": val_source,
#                             "best_val_score": best_val_score,
#                             "best_val_fde_0.50s_mm": best_val_score,
#                             "weights_source": f"best_{monitor_metric}",
#                             "silent_test_eval": heldout_eval,
#                             "heldout_test_eval": heldout_eval,
#                             "rollout_sec": float(rollout_sec),
#                             "target_hz": hz,
#                             "session_key": s_key,
#                             "vessel_id": rec0.get("vessel_id", ""),
#                             "artifact_type": rec0.get("artifact_type", ""),
#                             "loss": loss_val,
#                             "loss_components": loss_comp,
#                             "metrics": metrics,
#                             "text_head": {
#                                 **utt_match,
#                                 "speech_emb_norm": round(float(sp_vec.norm().item()), 4) if sp_vec is not None else None,
#                                 "speech_emb_shape": list(roll_sp.shape) if roll_sp is not None else None,
#                             },
#                             "utterances": sess_utts,
#                             "steps": steps_table,
#                             "replay_3d": {
#                                 "upright_z_up": True,
#                                 "object_surface_mm": np.round(surf_up, 2).tolist(),
#                                 "full_mesh": mesh_by_session.get(s_key, {"verts": [], "faces": [], "vertex_colors": []}),
#                                 "ctx_pos_mm": np.round(ctx_up, 2).tolist(),
#                                 "pred_pos_mm": np.round(pred_roll_up, 3).tolist(),
#                                 "gt_pos_mm": np.round(gt_roll_up, 3).tolist(),
#                                 "eye_orig_mm": np.round(eye_roll_up, 3).tolist(),
#                                 "pred_fix_prob": np.round(pred_fix_np, 4).tolist(),
#                                 "gt_fix": np.round(gt_fix_roll, 2).tolist(),
#                                 "progressive_segments": prog_segs,
#                             },
#                         },
#                     )
#                     summary_rows.append({
#                         "combo_id": combo_id,
#                         "model": m_name,
#                         "ptv3_backbone": ptv3_backbone,
#                         "dropout_mode": drop_flag,
#                         "rollout_mode": rollout_mode,
#                         "split_by": split_by,
#                         "epochs": int(epochs),
#                         "best_epoch": int(best_epoch),
#                         "val_monitor_metric": monitor_metric,
#                         "best_val_score": best_val_score,
#                         "best_val_fde_0.50s_mm": best_val_score,
#                         "silent_test_fde_0.50s_mm": heldout_metrics.get("fde_0.50s_mm"),
#                         "silent_test_ade_0.50s_mm": heldout_metrics.get("ade_0.50s_mm"),
#                         "rollout_sec": float(rollout_sec),
#                         "loss": loss_val,
#                         "predicted_text": utt_match["predicted_text"],
#                         "cosine_similarity": utt_match["cosine_similarity"],
#                         **metrics,
#                     })

#     _write_json(bundle_dir / "summary_table.json", summary_rows)
#     if work_dir.exists():
#         shutil.rmtree(work_dir, ignore_errors=True)
#     meta_out = {
#         "created_at": datetime.now().isoformat(timespec="seconds"),
#         "version": version,
#         "selected_model": model_list[0],
#         "ptv3_backbone": ptv3_backbone,
#         "slm_model": slm_model,
#         "split_by": split_by,
#         "val_object_ids": val_object_ids if val_object_ids is not None else base_cfg.val_vessel_ids,
#         "test_object_ids": test_object_ids if test_object_ids is not None else base_cfg.val_vessel_ids,
#         "active_raw_dir": str(base_cfg.active_raw_dir),
#         "raw_mesh_dir": str(base_cfg.raw_mesh_dir),
#         "epochs": int(epochs),
#         "weights_selection": monitor_metric,
#         "val_source": val_source,
#         "val_windows": len(val_ds) if val_ds is not None else 0,
#         "train_windows": len(ds_with_drop),
#         "evaluated_on_silent_test": True,
#         "rollout_sec": float(rollout_sec),
#         "num_combinations": len(summary_rows),
#         "elapsed_sec": round(time.perf_counter() - t0, 2),
#         "bundle_dir": str(bundle_dir),
#     }
#     _write_json(bundle_dir / "manifest.json", meta_out)
#     return meta_out


# def main() -> None:
#     cfg = KinematicsConfig()
#     parser = argparse.ArgumentParser(description="Train & evaluate selected jepa_text model and export replay bundle.")
#     parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
#     parser.add_argument("--split_by", type=str, default="utterance", choices=["utterance", "object"])
#     parser.add_argument("--val_object_ids", nargs="*", default=None)
#     parser.add_argument("--test_object_ids", nargs="*", default=None)
#     parser.add_argument("--val_object_ratio", type=float, default=0.25)
#     parser.add_argument("--epochs", type=int, default=8)
#     parser.add_argument("--rollout_sec", type=float, default=30.0)
#     parser.add_argument("--max_instances", type=int, default=0)
#     parser.add_argument("--batch_size", type=int, default=4)
#     parser.add_argument("--val_spoken_ratio", type=float, default=0.15)
#     parser.add_argument("--stride_sec", type=float, default=0.5)
#     parser.add_argument("--num_workers", type=int, default=0)
#     parser.add_argument("--models", nargs="+", default=["jepa_text"])
#     parser.add_argument("--ptv3_backbone", type=str, default="ptv3_sonata", choices=["ptv3_sonata", "ptv3_concerto", "ptv3_utonia"])
#     parser.add_argument("--slm_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
#     parser.add_argument("--out_dir", type=Path, default=None)
#     args = parser.parse_args()

#     out_dir = args.out_dir or (ROOT_DIR / "replay_bundles" / datetime.now().strftime("%Y%m%d_%H%M%S"))
#     print(
#         json.dumps(
#             run_train_eval_replay(
#                 bundle_dir=out_dir,
#                 version=args.version,
#                 epochs=args.epochs,
#                 rollout_sec=args.rollout_sec,
#                 max_instances=args.max_instances,
#                 batch_size=args.batch_size,
#                 val_spoken_ratio=args.val_spoken_ratio,
#                 split_by=args.split_by,
#                 val_object_ids=args.val_object_ids,
#                 test_object_ids=args.test_object_ids,
#                 val_object_ratio=args.val_object_ratio,
#                 stride_sec=args.stride_sec,
#                 num_workers=args.num_workers,
#                 models=args.models,
#                 ptv3_backbone=args.ptv3_backbone,
#                 slm_model=args.slm_model,
#             ),
#             ensure_ascii=False,
#             indent=2,
#         )
#     )


# if __name__ == "__main__":
#     main()

import argparse
import hashlib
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
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import KinematicsConfig
from models.baselines import _build_next_step_feature_vector
from models.sequence_dataset import (
    JomonGazeSequenceDataset,
    UtteranceEmbedder,
    build_dataset_splits,
    collate_gaze_windows,
)
from processing.geometry_align import (
    build_and_save_mesh_cache,
    load_triangle_mesh_o3d,
    project_trajectory_onto_mesh,
)
from processing.ingest_gaze import compute_kinematics, load_and_clean_gaze_tsv
from processing.metadata import parse_dynamic_session_path
from training.eval_horizons import compute_horizon_metrics, evaluate_model_on_records
from training.train_jepa import GazeTrajectoryLightningModule, compute_model_losses


def log(msg: str) -> None:
    print(msg, flush=True)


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


class _UnconditionedReplayEmbedder(UtteranceEmbedder):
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
            out[t] = np.zeros(self.embed_dim, dtype=np.float32)
        return out


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device) if isinstance(v, torch.Tensor) else (list(v) if isinstance(v, list) else v))
        for k, v in batch.items()
    }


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
        for ext in ("*.obj", "*.ply", "*.stl", "*.glb"):
            found.extend(sorted(d.rglob(ext)))
    return found


def _resolve_mesh(cfg: KinematicsConfig, meta: Dict[str, Any], all_meshes: List[Path], idx: int) -> Optional[Path]:
    recorded = str(meta.get("mesh_path", "")).strip()
    if recorded and Path(recorded).is_file():
        return Path(recorded)
    names = [
        n
        for n in (str(meta.get("vessel_id", "")).strip(), str(meta.get("vessel_base_id", "")).strip())
        if n and n.upper() != "UNKNOWN"
    ]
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
    return {
        "verts": np.round(apply_up_axis_transform(verts), 2).tolist(),
        "faces": faces.tolist(),
        "vertex_colors": vcolors,
    }


def _load_and_sync_transcript(
    base_cfg: KinematicsConfig,
    proc_cfg: KinematicsConfig,
    session_key: str,
    meta: Dict[str, Any],
    gaze_path: Path,
) -> Dict[str, Any]:
    dirs = [
        base_cfg.processed_transcript_dir.resolve(),
        (ROOT_DIR / "data" / "processed" / base_cfg.dataset_version / "transcripts").resolve(),
        (Path.cwd() / "data" / "processed" / base_cfg.dataset_version / "transcripts").resolve(),
    ]
    for ver in ("v1", "v2", "raw"):
        dirs.append((ROOT_DIR / "data" / "processed" / ver / "transcripts").resolve())
    candidates = [d / f"{session_key}_transcript.json" for d in dict.fromkeys(dirs)]
    candidates += [gaze_path.parent / "transcript.json", gaze_path.parent / f"{session_key}_transcript.json"]

    payload: Dict[str, Any] = {"session_key": session_key, "utterances": []}
    for cp in candidates:
        if cp.is_file():
            try:
                data = json.loads(cp.read_text(encoding="utf-8"))
                if isinstance(data.get("utterances"), list):
                    data.setdefault("session_key", session_key)
                    payload = data
                    break
            except Exception as e:
                log(f"[transcript] parse error {cp}: {e}")

    _write_json(
        proc_cfg.processed_transcript_dir / f"{session_key}_transcript.json",
        {"session_key": session_key, "utterances": payload.get("utterances", [])},
    )
    return payload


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
        eye = np.tile(np.array([[0.0, -450.0, 220.0]], dtype=np.float32), (target_steps, 1))
        return xyz, fix, ts, eye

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


def _advance_context_window(cur: Dict[str, Any], out: Dict[str, torch.Tensor], dt: float) -> None:
    ctx = cur["ctx_x"]
    step_pos, step_eye, step_head = out["snapped_pos_norm"], out["eye_dir"], out["head_fwd"]
    step_fix = torch.sigmoid(out["fix_logits"])
    cur_pos = cur["last_ctx_pos_norm"]
    cur_vel = ctx[:, -1, 6:9].clone()
    window = ctx
    for j in range(step_pos.shape[1]):
        nxt = _build_next_step_feature_vector(
            prev_step_feat=window[:, -1, :],
            snapped_pos_norm=step_pos[:, j, :],
            prev_pos_norm=cur_pos,
            prev_vel_norm=cur_vel,
            eye_dir=step_eye[:, j, :],
            head_fwd=step_head[:, j, :],
            fix_prob=step_fix[:, j],
            dt=dt,
        )
        window = torch.cat([window[:, 1:, :], nxt.unsqueeze(1)], dim=1)
        cur_vel = (step_pos[:, j, :] - cur_pos) / dt
        cur_pos = step_pos[:, j, :]
    cur["ctx_x"] = window
    cur["last_ctx_pos_norm"] = cur_pos


def _rollout_model_trajectory(
    lit: GazeTrajectoryLightningModule,
    model_name: str,
    rollout_mode: str,
    batch: Dict[str, Any],
    target_hz: float,
    rollout_sec: float,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[List[str]], Optional[float], Dict[str, float], List[Dict[str, Any]]]:
    """
    Produces a true unrolled model trajectory over `rollout_sec` at `target_hz`.
    In `autoregressive_rollout`, feeds each predicted step back into the context window.
    In `horizon_rollout`, steps the context window forward across horizon chunks using model predictions.
    """
    total_steps = max(1, int(round(rollout_sec * target_hz)))
    dt = 1.0 / float(target_hz)
    dev = next(lit.parameters()).device
    cur = _move_batch_to_device(batch, dev)
    loss_val: Optional[float] = None
    loss_comp: Dict[str, float] = {}
    gen_texts: Optional[List[str]] = None

    with torch.no_grad():
        fwd = lit(cur)
        l_tot, l_dict = compute_model_losses(model_name, fwd, cur)
        loss_val = round(float(l_tot.item()), 5)
        loss_comp = {k: round(float(v.item()), 5) for k, v in l_dict.items()}

        if rollout_mode == "autoregressive_rollout" and hasattr(lit.model, "rollout_autoregressive"):
            ar = lit.model.rollout_autoregressive(cur, steps=total_steps, dt=dt)
            full_pos = ar["snapped_pos_norm"][:, :total_steps, :]
            full_fix = ar["fix_logits"][:, :total_steps]
            full_sp = ar.get("pred_speech_emb")
            gen_texts = ar.get("predicted_texts")
            chunks_meta = [{
                "chunk_index": 0,
                "mode": "autoregressive_rollout",
                "steps": int(full_pos.shape[1]),
                "pred_pos_norm": np.round(full_pos[0].detach().cpu().numpy(), 4).tolist(),
            }]
            return full_pos, full_fix, full_sp, gen_texts, loss_val, loss_comp, chunks_meta

        pos_chunks, fix_chunks, sp_chunks, chunks_meta = [], [], [], []
        chunk_idx = 0
        while sum(c.shape[1] for c in pos_chunks) < total_steps:
            out = lit(cur) if chunk_idx > 0 else fwd
            s_pos = out["snapped_pos_norm"]
            s_fix = out["fix_logits"]
            pos_chunks.append(s_pos)
            fix_chunks.append(s_fix)
            sp = out.get("pred_speech_emb")
            if sp is not None:
                sp_chunks.append(sp if sp.ndim == 2 else sp[:, -1, :])
            chunks_meta.append({
                "chunk_index": chunk_idx,
                "mode": "horizon_rollout",
                "steps": int(s_pos.shape[1]),
                "pred_pos_norm": np.round(s_pos[0].detach().cpu().numpy(), 4).tolist(),
            })
            chunk_idx += 1
            _advance_context_window(cur, out, dt)

        if hasattr(lit.model, "generate_predictions"):
            gen_texts = lit.model.generate_predictions(cur, max_new_tokens=64)

        full_pos = torch.cat(pos_chunks, dim=1)[:, :total_steps, :]
        full_fix = torch.cat(fix_chunks, dim=1)[:, :total_steps]
        full_sp = torch.stack(sp_chunks, dim=0) if sp_chunks else None
        return full_pos, full_fix, full_sp, gen_texts, loss_val, loss_comp, chunks_meta


def _build_5s_input_and_state_snapshots(
    surf_up: np.ndarray,
    ctx_up: np.ndarray,
    pred_roll_up: np.ndarray,
    gt_roll_up: np.ndarray,
    eye_roll_up: np.ndarray,
    ts_roll: np.ndarray,
    pred_fix_np: np.ndarray,
    gt_fix_np: np.ndarray,
    utterances: List[Dict[str, Any]],
    loss_val: Optional[float],
    loss_comp: Dict[str, float],
    interval_sec: float = 5.0,
    cloud_sample_cap: int = 512,
) -> List[Dict[str, Any]]:
    n_steps = min(len(pred_roll_up), len(gt_roll_up))
    if n_steps == 0:
        return []

    if len(surf_up) > cloud_sample_cap:
        idx_c = np.linspace(0, len(surf_up) - 1, cloud_sample_cap, dtype=int)
        pc_sub = surf_up[idx_c]
    else:
        pc_sub = surf_up

    t0_sec = float(ts_roll[0]) if len(ts_roll) > 0 else 0.0
    t_end_sec = float(ts_roll[n_steps - 1]) if len(ts_roll) > 0 else float(n_steps / 30.0)
    total_dur = max(0.0, t_end_sec - t0_sec)

    sample_times: List[float] = []
    cur_t = 0.0
    while cur_t <= total_dur + 1e-6:
        sample_times.append(round(cur_t, 3))
        cur_t += interval_sec
    if not sample_times:
        sample_times = [0.0]

    snapshots: List[Dict[str, Any]] = []
    for s_idx_bucket, rel_t in enumerate(sample_times):
        abs_t = t0_sec + rel_t
        if len(ts_roll) > 0:
            step_i = int(np.argmin(np.abs(ts_roll - abs_t)))
        else:
            step_i = min(n_steps - 1, int(round(rel_t * 30.0)))
        step_i = int(np.clip(step_i, 0, n_steps - 1))

        win_start_i = (
            max(0, int(np.searchsorted(ts_roll, abs_t - interval_sec)))
            if len(ts_roll) > 0
            else max(0, step_i - 150)
        )
        win_end_i = min(n_steps, step_i + 1)

        pred_gaze = pred_roll_up[step_i]
        gt_gaze = gt_roll_up[step_i]
        eye_pt = eye_roll_up[step_i] if step_i < len(eye_roll_up) else np.zeros(3, dtype=np.float32)
        ray_vec = pred_gaze - eye_pt
        ray_norm = float(np.linalg.norm(ray_vec))
        ray_dir = (ray_vec / max(ray_norm, 1e-6)).tolist()

        gaze_bucket_items = []
        for k in range(win_start_i, win_end_i):
            gaze_bucket_items.append({
                "step": int(k + 1),
                "timestamp_sec": round(float(ts_roll[k]) if k < len(ts_roll) else float(k / 30.0), 3),
                "pred_gaze_mm": np.round(pred_roll_up[k], 2).tolist(),
                "gt_gaze_mm": np.round(gt_roll_up[k], 2).tolist(),
                "eye_origin_mm": np.round(eye_roll_up[k] if k < len(eye_roll_up) else eye_pt, 2).tolist(),
                "pred_fix_prob": round(float(pred_fix_np[k]) if k < len(pred_fix_np) else 0.0, 4),
                "gt_fix": round(float(gt_fix_np[k]) if k < len(gt_fix_np) else 0.0, 2),
            })

        active_utts = [
            {
                "id": u.get("id"),
                "start": float(u.get("start", 0.0)),
                "end": float(u.get("end", 0.0)),
                "text": str(u.get("text", "")),
            }
            for u in utterances
            if float(u.get("start", 0.0)) <= (abs_t + 1.0) and float(u.get("end", 0.0)) >= (abs_t - interval_sec)
        ]

        step_err = float(np.linalg.norm(pred_gaze - gt_gaze))
        snapshots.append({
            "bucket_index": int(s_idx_bucket),
            "interval_sec": float(interval_sec),
            "elapsed_sec": round(float(rel_t), 2),
            "timestamp_sec": round(float(abs_t), 3),
            "step": int(step_i + 1),
            "point_cloud_mm": np.round(pc_sub, 2).tolist(),
            "point_cloud_count": int(len(pc_sub)),
            "context_input_mm": np.round(ctx_up, 2).tolist(),
            "gazes_mm": {
                "active_pred_gaze_mm": np.round(pred_gaze, 2).tolist(),
                "active_gt_gaze_mm": np.round(gt_gaze, 2).tolist(),
                "eye_origin_mm": np.round(eye_pt, 2).tolist(),
                "ray_dir_unit": [round(float(x), 4) for x in ray_dir],
                "ray_length_mm": round(ray_norm, 2),
                "pred_fix_prob": round(float(pred_fix_np[step_i]) if step_i < len(pred_fix_np) else 0.0, 4),
                "gt_fix": round(float(gt_fix_np[step_i]) if step_i < len(gt_fix_np) else 0.0, 2),
                "window_samples": gaze_bucket_items,
            },
            "trajectory_lines_mm": {
                "pred_line_mm": np.round(pred_roll_up[: step_i + 1], 2).tolist(),
                "gt_line_mm": np.round(gt_roll_up[: step_i + 1], 2).tolist(),
                "point_count": int(step_i + 1),
            },
            "loss_details": {
                "total_loss": loss_val,
                "components": loss_comp,
                "instant_pos_err_mm": round(step_err, 3),
            },
            "utterances": active_utts,
        })
    return snapshots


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
        nn_idx = np.argsort(np.linalg.norm(mesh_pts_up - g_pt, axis=-1))[: min(k_neighbors, len(mesh_pts_up))]
        seg_pts = mesh_pts_up[nn_idx]
        related = []
        for u in utterances:
            u_s, u_e = float(u.get("start", 0.0)), float(u.get("end", u.get("start", 0.0)))
            if (u_s - 2.0) <= t_sec <= (u_e + 2.0):
                related.append({
                    "id": u.get("id"),
                    "start": round(u_s, 2),
                    "end": round(u_e, 2),
                    "text": u.get("text", ""),
                    "relation": (
                        "coincides_with_gaze"
                        if (u_s - 0.5) <= t_sec <= (u_e + 0.5)
                        else "preceding_or_following_text"
                    ),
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


def _resolve_train_val_records(
    splits: Dict[str, List[Dict[str, Any]]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], str]:
    train, val, test = list(splits["train"]), list(splits["val_spoken"]), list(splits["test"])
    ratio = max(val_ratio, 0.1)
    rng = np.random.default_rng(seed)
    if train:
        source = "val_spoken"
        if not val and test:
            val, source = list(test), "test_split_fallback"
        if not val and len(train) >= 2:
            folders = sorted({r["session_folder"] for r in train})
            if len(folders) >= 2:
                perm = rng.permutation(len(folders))
                n_val = max(1, int(round(len(folders) * ratio)))
                vf = {folders[i] for i in perm[:n_val]}
                val = [r for r in train if r["session_folder"] in vf]
                train = [r for r in train if r["session_folder"] not in vf]
            else:
                n_val = min(max(1, int(round(len(train) * ratio))), len(train) - 1)
                perm = rng.permutation(len(train))
                vi = set(perm[:n_val].tolist())
                val = [train[i] for i in sorted(vi)]
                train = [r for i, r in enumerate(train) if i not in vi]
            source = "grouped_holdout_from_train"
        return train, val, test, source

    fallback_pool = list(splits["test"]) or list(splits["val_spoken"])
    if len(fallback_pool) < 3:
        raise RuntimeError(f"Only {len(fallback_pool)} usable records in split; cannot form train/val/test.")
    folders = sorted({r["session_folder"] for r in fallback_pool})
    if len(folders) >= 3:
        perm = rng.permutation(len(folders))
        n_val = min(max(1, int(round(len(folders) * ratio))), len(folders) - 2)
        n_test = min(max(1, int(round(len(folders) * ratio))), len(folders) - n_val - 1)
        vf = {folders[i] for i in perm[:n_val]}
        tf = {folders[i] for i in perm[n_val : n_val + n_test]}
        train = [r for r in fallback_pool if r["session_folder"] not in (vf | tf)]
        val = [r for r in fallback_pool if r["session_folder"] in vf]
        test = [r for r in fallback_pool if r["session_folder"] in tf]
    else:
        perm = rng.permutation(len(fallback_pool))
        n_val = min(max(1, int(round(len(fallback_pool) * ratio))), len(fallback_pool) - 2)
        n_test = min(max(1, int(round(len(fallback_pool) * ratio))), len(fallback_pool) - n_val - 1)
        vi, ti = set(perm[:n_val].tolist()), set(perm[n_val : n_val + n_test].tolist())
        train = [r for i, r in enumerate(fallback_pool) if i not in (vi | ti)]
        val = [fallback_pool[i] for i in sorted(vi)]
        test = [fallback_pool[i] for i in sorted(ti)]
    return train, val, test, "grouped_holdout_fallback"


def _fit_and_select_best_weights(
    lit: GazeTrajectoryLightningModule,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    epochs: int,
    work_dir: Path,
    ckpt_out_path: Path,
    monitor_metric: str,
) -> Tuple[int, float]:
    tmp_dir = ckpt_out_path.parent / f"{ckpt_out_path.stem}_lightning"
    ckpt_cb = ModelCheckpoint(
        dirpath=str(tmp_dir),
        filename="{epoch:02d}",
        monitor=monitor_metric,
        mode="min",
        save_top_k=1,
        save_last=False,
    )
    trainer = pl.Trainer(
        max_epochs=max(1, epochs),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        logger=False,
        enable_checkpointing=True,
        enable_model_summary=False,
        callbacks=[ckpt_cb],
        default_root_dir=str(work_dir / "pl"),
        gradient_clip_val=1.0,
        log_every_n_steps=50,
        num_sanity_val_steps=0,
    )
    trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)
    best_epoch, best_score = max(1, epochs), float("inf")
    if ckpt_cb.best_model_path:
        ckpt = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
        lit.load_state_dict(ckpt["state_dict"], strict=False)
        best_epoch = int(ckpt.get("epoch", max(1, epochs) - 1)) + 1
        if ckpt_cb.best_model_score is not None:
            best_score = float(ckpt_cb.best_model_score.item())
    lit.eval()
    ckpt_out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in lit.state_dict().items()},
            "best_epoch": best_epoch,
            "val_monitor_metric": monitor_metric,
            "best_val_score": best_score,
            "best_val_fde_0.50s_mm": best_score,
            "hyper_parameters": dict(lit.hparams),
        },
        str(ckpt_out_path),
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return best_epoch, round(best_score, 4)


def _match_utterance(
    pred_vec: Optional[torch.Tensor],
    utterance_texts: List[str],
    embedder: _UnconditionedReplayEmbedder,
    generated_texts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if generated_texts and generated_texts[0].strip():
        return {
            "predicted_text": generated_texts[0].strip(),
            "generated_texts": generated_texts,
            "cosine_similarity": None,
            "top_candidates": [],
        }
    if pred_vec is None or not utterance_texts:
        return {
            "predicted_text": "[No speech target / unconditioned rollout]",
            "generated_texts": generated_texts or [],
            "cosine_similarity": None,
            "top_candidates": [],
        }
    p_np = pred_vec.detach().cpu().numpy().astype(np.float32)
    p_unit = p_np / (np.linalg.norm(p_np) + 1e-8)
    emb_map = embedder.encode_texts(utterance_texts)
    scored = sorted(
        ((round(float(np.dot(p_unit, e / (np.linalg.norm(e) + 1e-8))), 4), txt) for txt, e in emb_map.items()),
        key=lambda x: x[0],
        reverse=True,
    )
    return {
        "predicted_text": scored[0][1] if scored else "[Unmatched]",
        "generated_texts": generated_texts or [],
        "cosine_similarity": scored[0][0] if scored else None,
        "top_candidates": [{"text": t, "cosine_sim": s} for s, t in scored[:3]],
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
            pq = Path(str(row.get("traj_parquet_path", ""))) if row.get("traj_parquet_path") else Path("")
            if not pq.exists():
                alt = cfg.processed_traj_dir / f"{s_key}.parquet"
                if alt.exists():
                    pq = alt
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
            if pq.exists() or (gaze_p.is_file() and gaze_p.name.lower() != "filelist.txt"):
                selected.append({
                    "tsv_path": gaze_p if gaze_p.exists() else pq,
                    "meta": meta,
                    "mesh_path": m_path,
                    "existing_parquet": pq if pq.exists() else None,
                })
            if limit is not None and len(selected) >= limit:
                return selected

    if raw_dir.exists():
        gaze_tsvs = sorted(raw_dir.rglob("gaze.tsv"))
        candidates = gaze_tsvs if gaze_tsvs else [
            p
            for p in sorted(raw_dir.rglob("*"))
            if p.is_file()
            and p.suffix.lower() in {".tsv", ".csv"}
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
            selected.append({
                "tsv_path": p,
                "meta": meta,
                "mesh_path": _resolve_mesh(cfg, meta, all_meshes, len(selected)),
                "existing_parquet": None,
            })
            if limit is not None and len(selected) >= limit:
                return selected
    return selected


def _print_data_stats_before_start(
    version: str,
    split_by: str,
    selected: List[Dict[str, Any]],
    manifest_rows: List[Dict[str, Any]],
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    val_source: str,
    train_ds: JomonGazeSequenceDataset,
    val_ds: Optional[JomonGazeSequenceDataset],
    batch_size: int,
    epochs: int,
    rollout_sec: float,
    monitor_metric: str,
) -> None:
    mdf = pd.DataFrame(manifest_rows) if manifest_rows else pd.DataFrame()
    total_utts = int(mdf["utterance_count"].sum()) if ("utterance_count" in mdf.columns and not mdf.empty) else 0
    with_utts = int((mdf["utterance_count"].fillna(0) > 0).sum()) if ("utterance_count" in mdf.columns and not mdf.empty) else 0
    by_session = mdf.groupby("session_folder").size().to_dict() if ("session_folder" in mdf.columns and not mdf.empty) else {}
    val_len = len(val_ds) if val_ds is not None else 0
    log("\n" + "=" * 72)
    log(f"[DATA STATS] version={version} | split_by={split_by} | epochs={epochs} | rollout_sec={rollout_sec} | batch_size={batch_size}")
    log(f"  Selected={len(selected)} | With utterances={with_utts}/{len(mdf)} (total utts={total_utts})")
    log(f"  Session folders: {len(by_session)}")
    log(f"  Splits (recs): train={len(train_records)} | val={len(val_records)} (source={val_source}) | test={len(test_records)}")
    log(f"  Windows: train_ds={len(train_ds)} | val_ds={val_len} | ctx_dim={train_ds[0]['ctx_x'].shape[-1] if len(train_ds) else 'N/A'} | speech_dim={train_ds.speech_dim}")
    log(f"  Best-weights monitor: {monitor_metric}")
    log("=" * 72 + "\n")


def run_train_eval_replay(
    bundle_dir: Path,
    version: str = "v1",
    epochs: int = 8,
    rollout_sec: float = 30.0,
    max_instances: int = 0,
    batch_size: int = 4,
    val_spoken_ratio: float = 0.15,
    split_by: str = "utterance",
    val_object_ids: Optional[List[str]] = None,
    test_object_ids: Optional[List[str]] = None,
    val_object_ratio: float = 0.25,
    stride_sec: float = 0.5,
    num_workers: int = 0,
    models: Optional[List[str]] = None,
    ptv3_backbone: str = "ptv3_sonata",
    slm_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    pl.seed_everything(42, workers=True)
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = KinematicsConfig(
        dataset_version=version,
        processed_root=(ROOT_DIR / "data" / "processed").resolve(),
    )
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
        raise RuntimeError(f"No sessions+meshes found for version={version!r}.")

    manifest_rows: List[Dict[str, Any]] = []
    traj_by_session: Dict[str, pd.DataFrame] = {}
    mesh_by_session: Dict[str, Dict[str, Any]] = {}
    transcripts_by_session: Dict[str, List[Dict[str, Any]]] = {}
    all_texts: List[str] = []
    n_with_utts = 0

    for item in selected:
        p, meta, obj_path = item["tsv_path"], item["meta"], item["mesh_path"]
        s_key = meta["session_key"]
        mesh_by_session[s_key] = _extract_upright_mesh(obj_path)
        mesh_o3d = load_triangle_mesh_o3d(obj_path) if obj_path is not None else None
        if item.get("existing_parquet") is not None and Path(item["existing_parquet"]).exists():
            df_proj = pd.read_parquet(item["existing_parquet"])
        else:
            df_kin = compute_kinematics(load_and_clean_gaze_tsv(p))
            df_proj = (
                project_trajectory_onto_mesh(df_kin, mesh_o3d, ray_miss_threshold_mm=base_cfg.ray_miss_threshold_mm)
                if mesh_o3d is not None
                else df_kin
            )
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

        t_payload = _load_and_sync_transcript(base_cfg, proc_cfg, s_key, meta, p)
        utts = t_payload.get("utterances", [])
        transcripts_by_session[s_key] = utts
        if utts:
            n_with_utts += 1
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

    log(f"[transcript-sync] {n_with_utts}/{len(selected)} sessions have utterances -> synced to {proc_cfg.processed_transcript_dir}")
    proc_cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest_rows).to_parquet(proc_cfg.manifest_path, index=False)

    splits = build_dataset_splits(
        cfg=proc_cfg,
        split_by=split_by,
        val_spoken_ratio=val_spoken_ratio,
        val_object_ids=val_object_ids,
        test_object_ids=test_object_ids,
        val_object_ratio=val_object_ratio,
        seed=42,
        verbose=True,
    )
    train_records, val_records, test_records, val_source = _resolve_train_val_records(
        splits, val_ratio=val_spoken_ratio, seed=42
    )
    record_lookup = {r["session_key"]: r for r in (splits["train"] + splits["val_spoken"] + splits["test"])}
    if not train_records:
        raise RuntimeError("No training records after held-out split resolution.")

    embedder = _UnconditionedReplayEmbedder(embed_dim=64, cache_dir=work_dir / "emb")
    hz = float(base_cfg.target_hz)
    ds_with_drop = JomonGazeSequenceDataset(
        records=train_records,
        embedder=embedder,
        target_hz=hz,
        context_sec=1.0,
        horizon_sec=0.5,
        stride_sec=stride_sec,
        global_pts=128,
        foveal_pts=128,
        speech_dropout_prob=0.5,
        is_train=True,
        seed=42,
    )
    ds_no_drop = JomonGazeSequenceDataset(
        records=train_records,
        embedder=embedder,
        target_hz=hz,
        context_sec=1.0,
        horizon_sec=0.5,
        stride_sec=stride_sec,
        global_pts=128,
        foveal_pts=128,
        speech_dropout_prob=0.0,
        is_train=True,
        seed=42,
    )
    val_ds = (
        JomonGazeSequenceDataset(
            records=val_records,
            embedder=embedder,
            target_hz=hz,
            context_sec=1.0,
            horizon_sec=0.5,
            stride_sec=stride_sec,
            global_pts=128,
            foveal_pts=128,
            speech_dropout_prob=0.0,
            is_train=False,
            seed=42,
        )
        if val_records
        else None
    )
    if len(ds_with_drop) == 0:
        raise RuntimeError("Training dataset has 0 windows.")

    lk = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_gaze_windows,
        persistent_workers=(num_workers > 0),
    )
    loaders_by_drop = {
        "with_dropout": DataLoader(ds_with_drop, shuffle=True, **lk),
        "no_dropout": DataLoader(ds_no_drop, shuffle=True, **lk),
    }
    val_loader = DataLoader(val_ds, shuffle=False, **lk) if (val_ds is not None and len(val_ds) > 0) else None
    sample_batch = next(iter(val_loader if val_loader is not None else loaders_by_drop["no_dropout"]))

    ctx_len = int(sample_batch["ctx_x"].shape[1])
    hor_len = int(sample_batch["fut_pos_norm"].shape[1])
    ctx_dim = int(sample_batch["ctx_x"].shape[-1])
    target_steps = max(1, int(round(rollout_sec * hz)))
    all_texts = sorted(set(all_texts))
    monitor_metric = f"val/fde_{min(1.0, hor_len / hz):.2f}s_mm" if val_loader is not None else "train/loss"

    _print_data_stats_before_start(
        version,
        split_by,
        selected,
        manifest_rows,
        train_records,
        val_records,
        test_records,
        val_source,
        ds_with_drop,
        val_ds,
        batch_size,
        epochs,
        rollout_sec,
        monitor_metric,
    )

    model_list = models or ["jepa_text"]
    summary_rows: List[Dict[str, Any]] = []

    for m_name in model_list:
        for drop_flag in ["with_dropout", "no_dropout"]:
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
                ptv3_backbone=ptv3_backbone,
                use_ptv3=True,
                slm_model_name=slm_model,
            )
            ckpt_path = bundle_dir / "checkpoints" / f"{m_name}__{drop_flag}_best.pt"
            best_epoch, best_val_score = _fit_and_select_best_weights(
                lit, loaders_by_drop[drop_flag], val_loader, epochs, work_dir, ckpt_path, monitor_metric
            )
            heldout_eval = evaluate_model_on_records(
                lit_module=lit,
                records=test_records,
                embedder=embedder,
                target_hz=hz,
                context_sec=1.0,
                horizon_sec=0.5,
                spatial_sigma_mm=base_cfg.hololens_2_spatial_error_mm,
                batch_size=batch_size,
                num_workers=0,
            )
            heldout_metrics = heldout_eval.get("metrics", {})

            lit.eval()
            dev = next(lit.parameters()).device
            gpu_sample = _move_batch_to_device(sample_batch, dev)
            with torch.no_grad():
                radius_scalar = float(gpu_sample["vessel_radius_mm"][0].item()) if "vessel_radius_mm" in gpu_sample else 100.0
                radius = (
                    gpu_sample["vessel_radius_mm"].unsqueeze(-1).unsqueeze(-1)
                    if "vessel_radius_mm" in gpu_sample
                    else torch.full((gpu_sample["fut_pos_norm"].shape[0], 1, 1), radius_scalar, device=dev)
                )
                gt_pos_mm = gpu_sample.get("fut_pos_mm", gpu_sample["fut_pos_norm"] * radius)
                gt_fix = gpu_sample.get("fut_fixation", torch.zeros(gt_pos_mm.shape[:2], device=dev))
                s_key = sample_batch["session_key"][0]
                rec0 = record_lookup.get(s_key, {})
                norm_pts0 = (
                    gpu_sample["mesh_points_norm"][0].cpu().numpy()
                    if "mesh_points_norm" in gpu_sample
                    else np.zeros((1, 3), dtype=np.float32)
                )
                mesh_pts0_mm = _load_raw_mesh_points_mm(rec0, norm_pts0, radius_scalar)
                if len(mesh_pts0_mm) > 2400:
                    mesh_pts0_mm = mesh_pts0_mm[np.random.default_rng(42).choice(len(mesh_pts0_mm), 2400, replace=False)]
                surf_up = apply_up_axis_transform(mesh_pts0_mm)
                ctx_up = apply_up_axis_transform(gpu_sample["ctx_x"][0, :, :3].cpu().numpy() * radius_scalar)
                t_start = float(gpu_sample["t_center"][0].item()) if "t_center" in gpu_sample else 0.0
                gt_roll_raw, gt_fix_roll, ts_roll, eye_roll_raw = _extract_gt_and_eye_rollout(
                    traj_by_session.get(s_key),
                    t_start,
                    target_steps,
                    hz,
                    gt_pos_mm[0].cpu().numpy(),
                    gt_fix[0].cpu().numpy(),
                )
                gt_roll_up = apply_up_axis_transform(gt_roll_raw)
                eye_roll_up = apply_up_axis_transform(eye_roll_raw)
                sess_utts = transcripts_by_session.get(s_key, [])

                total_params = sum(p.numel() for p in lit.parameters())
                trainable_params = sum(p.numel() for p in lit.parameters() if p.requires_grad)

                for rollout_mode in ["horizon_rollout", "autoregressive_rollout"]:
                    roll_pos_norm, roll_fix_logits, roll_sp, gen_texts, loss_val, loss_comp, chunks_meta = _rollout_model_trajectory(
                        lit=lit,
                        model_name=m_name,
                        rollout_mode=rollout_mode,
                        batch=gpu_sample,
                        target_hz=hz,
                        rollout_sec=rollout_sec,
                    )
                    pred_pos_mm = roll_pos_norm * radius
                    pred_fix_prob = torch.sigmoid(roll_fix_logits)
                    gt_t = torch.from_numpy(gt_roll_raw).unsqueeze(0).to(pred_pos_mm.device).expand_as(pred_pos_mm)
                    gt_fix_t = torch.from_numpy(gt_fix_roll).unsqueeze(0).to(pred_fix_prob.device).expand_as(pred_fix_prob)
                    metrics = compute_horizon_metrics(pred_pos_mm, gt_t, pred_fix_prob, gt_fix_t, target_hz=hz)

                    pred_roll_up = apply_up_axis_transform(pred_pos_mm[0].cpu().numpy())
                    pred_fix_np = pred_fix_prob[0].cpu().numpy()
                    err_np = np.linalg.norm(pred_roll_up - gt_roll_up, axis=-1)
                    prog_segs = _build_progressive_segments(surf_up, pred_roll_up, ts_roll, sess_utts, 90, 5)
                    snapshots_5s = _build_5s_input_and_state_snapshots(
                        surf_up=surf_up,
                        ctx_up=ctx_up,
                        pred_roll_up=pred_roll_up,
                        gt_roll_up=gt_roll_up,
                        eye_roll_up=eye_roll_up,
                        ts_roll=ts_roll,
                        pred_fix_np=pred_fix_np,
                        gt_fix_np=gt_fix_roll,
                        utterances=sess_utts,
                        loss_val=loss_val,
                        loss_comp=loss_comp,
                        interval_sec=5.0,
                        cloud_sample_cap=512,
                    )
                    sp_vec = (
                        roll_sp[-1, 0]
                        if (roll_sp is not None and roll_sp.ndim == 3)
                        else (roll_sp[0] if roll_sp is not None else None)
                    )
                    utt_match = _match_utterance(sp_vec, all_texts, embedder, generated_texts=gen_texts)

                    steps_table = []
                    for i in range(len(err_np)):
                        t_abs = float(ts_roll[i]) if i < len(ts_roll) else float(t_start + (i + 1) / hz)
                        coinciding = [
                            u.get("text", "")
                            for u in sess_utts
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
                            "preceding_or_coinciding_utterances": " | ".join(coinciding),
                        })

                    combo_id = f"{m_name}__{drop_flag}__{rollout_mode}"
                    replay_3d_obj = {
                        "upright_z_up": True,
                        "source": "unrolled_model",
                        "object_surface_mm": np.round(surf_up, 2).tolist(),
                        "full_mesh": mesh_by_session.get(s_key, {"verts": [], "faces": [], "vertex_colors": []}),
                        "ctx_pos_mm": np.round(ctx_up, 2).tolist(),
                        "pred_pos_mm": np.round(pred_roll_up, 3).tolist(),
                        "gt_pos_mm": np.round(gt_roll_up, 3).tolist(),
                        "eye_orig_mm": np.round(eye_roll_up, 3).tolist(),
                        "pred_fix_prob": np.round(pred_fix_np, 4).tolist(),
                        "gt_fix": np.round(gt_fix_roll, 2).tolist(),
                        "progressive_segments": prog_segs,
                        "snapshots_5s": snapshots_5s,
                    }

                    _write_json(
                        bundle_dir / "replays" / f"{combo_id}.json",
                        {
                            "combo_id": combo_id,
                            "model": m_name,
                            "ptv3_backbone": ptv3_backbone,
                            "slm_model": slm_model,
                            "conditioning": "unconditioned_rollout",
                            "dropout_mode": drop_flag,
                            "rollout_mode": rollout_mode,
                            "split_by": split_by,
                            "epochs": int(epochs),
                            "best_epoch": int(best_epoch),
                            "val_monitor_metric": monitor_metric,
                            "val_source": val_source,
                            "best_val_score": best_val_score,
                            "best_val_fde_0.50s_mm": best_val_score,
                            "weights_source": f"best_{monitor_metric}",
                            "silent_test_eval": heldout_eval,
                            "heldout_test_eval": heldout_eval,
                            "rollout_sec": float(rollout_sec),
                            "target_hz": hz,
                            "session_key": s_key,
                            "vessel_id": rec0.get("vessel_id", ""),
                            "artifact_type": rec0.get("artifact_type", ""),
                            "loss": loss_val,
                            "loss_components": loss_comp,
                            "metrics": metrics,
                            "model_details": {
                                "model_class": type(lit.model).__name__,
                                "ptv3_backbone": ptv3_backbone,
                                "slm_model": slm_model,
                                "total_params": int(total_params),
                                "trainable_params": int(trainable_params),
                                "frozen_params": int(total_params - trainable_params),
                                "hparams": {
                                    "d_model": 64,
                                    "n_heads": 4,
                                    "context_len": ctx_len,
                                    "horizon_len": hor_len,
                                    "rollout_steps": target_steps,
                                },
                            },
                            "full_io_replay": {
                                "inputs": {
                                    "ctx_pos_mm": np.round(ctx_up, 3).tolist(),
                                    "ctx_feature_dim": ctx_dim,
                                    "eye_orig_mm": np.round(eye_roll_up, 3).tolist(),
                                    "surface_cloud_mm": np.round(surf_up, 2).tolist(),
                                    "vessel_radius_mm": round(radius_scalar, 3),
                                },
                                "outputs": {
                                    "pred_pos_mm": np.round(pred_roll_up, 3).tolist(),
                                    "gt_pos_mm": np.round(gt_roll_up, 3).tolist(),
                                    "pred_fix_prob": np.round(pred_fix_np, 4).tolist(),
                                    "rollout_chunks": chunks_meta,
                                },
                            },
                            "snapshots_5s": snapshots_5s,
                            "text_head": {
                                **utt_match,
                                "speech_emb_norm": round(float(sp_vec.norm().item()), 4) if sp_vec is not None else None,
                                "speech_emb_shape": list(roll_sp.shape) if roll_sp is not None else None,
                            },
                            "utterances": sess_utts,
                            "steps": steps_table,
                            "replay_3d": replay_3d_obj,
                        },
                    )
                    summary_rows.append({
                        "combo_id": combo_id,
                        "model": m_name,
                        "ptv3_backbone": ptv3_backbone,
                        "dropout_mode": drop_flag,
                        "rollout_mode": rollout_mode,
                        "split_by": split_by,
                        "epochs": int(epochs),
                        "best_epoch": int(best_epoch),
                        "val_monitor_metric": monitor_metric,
                        "best_val_score": best_val_score,
                        "best_val_fde_0.50s_mm": best_val_score,
                        "silent_test_fde_0.50s_mm": heldout_metrics.get("fde_0.50s_mm"),
                        "silent_test_ade_0.50s_mm": heldout_metrics.get("ade_0.50s_mm"),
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
        "selected_model": model_list[0],
        "ptv3_backbone": ptv3_backbone,
        "slm_model": slm_model,
        "conditioning": "unconditioned_rollout",
        "split_by": split_by,
        "val_object_ids": val_object_ids if val_object_ids is not None else base_cfg.val_vessel_ids,
        "test_object_ids": test_object_ids if test_object_ids is not None else base_cfg.val_vessel_ids,
        "active_raw_dir": str(base_cfg.active_raw_dir),
        "raw_mesh_dir": str(base_cfg.raw_mesh_dir),
        "epochs": int(epochs),
        "weights_selection": monitor_metric,
        "val_source": val_source,
        "val_windows": len(val_ds) if val_ds is not None else 0,
        "train_windows": len(ds_with_drop),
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
    parser = argparse.ArgumentParser(description="Train & evaluate selected model and export unrolled replay bundle.")
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--split_by", type=str, default="utterance", choices=["utterance", "object"])
    parser.add_argument("--val_object_ids", nargs="*", default=None)
    parser.add_argument("--test_object_ids", nargs="*", default=None)
    parser.add_argument("--val_object_ratio", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--rollout_sec", type=float, default=30.0)
    parser.add_argument("--max_instances", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--val_spoken_ratio", type=float, default=0.15)
    parser.add_argument("--stride_sec", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=["jepa_text"])
    parser.add_argument("--ptv3_backbone", type=str, default="ptv3_sonata", choices=["ptv3_sonata", "ptv3_concerto", "ptv3_utonia"])
    parser.add_argument("--slm_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (ROOT_DIR / "replay_bundles" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    log(
        json.dumps(
            run_train_eval_replay(
                bundle_dir=out_dir,
                version=args.version,
                epochs=args.epochs,
                rollout_sec=args.rollout_sec,
                max_instances=args.max_instances,
                batch_size=args.batch_size,
                val_spoken_ratio=args.val_spoken_ratio,
                split_by=args.split_by,
                val_object_ids=args.val_object_ids,
                test_object_ids=args.test_object_ids,
                val_object_ratio=args.val_object_ratio,
                stride_sec=args.stride_sec,
                num_workers=args.num_workers,
                models=args.models,
                ptv3_backbone=args.ptv3_backbone,
                slm_model=args.slm_model,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()