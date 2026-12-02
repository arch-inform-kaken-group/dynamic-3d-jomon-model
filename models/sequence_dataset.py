# import hashlib
# import json
# import math
# from collections import OrderedDict
# from pathlib import Path
# from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# import numpy as np
# import pandas as pd
# import torch
# from scipy.spatial import cKDTree
# from torch.utils.data import Dataset

# from config import KinematicsConfig
# from processing.metadata import normalize_vessel_id

# COUNTRY_TO_ID = {"japan": 0, "malaysia": 1, "unknown": 2}
# ARTIFACT_TYPE_TO_ID = {"pottery": 0, "dogu": 1, "unknown": 2}


# def _validate_transcript_utterances(payload: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
#     """
#     Validates utterances for the utterance-presence split:
#     every utterance must have non-empty text and monotonic 0 <= start <= end.
#     """
#     raw_utts = payload.get("utterances")
#     if not isinstance(raw_utts, list) or len(raw_utts) == 0:
#         return False, []

#     valid_utts: List[Dict[str, Any]] = []
#     prev_start = 0.0
#     for u in raw_utts:
#         if not isinstance(u, dict):
#             return False, []
#         txt = str(u.get("text", "")).strip()
#         if not txt:
#             return False, []
#         try:
#             s = float(u.get("start", -1.0))
#             e = float(u.get("end", -1.0))
#         except (TypeError, ValueError):
#             return False, []
#         if not (math.isfinite(s) and math.isfinite(e)):
#             return False, []
#         if s < 0.0 or e < s or s < prev_start - 1e-4:
#             return False, []
#         prev_start = s
#         valid_utts.append({
#             "id": int(u.get("id", len(valid_utts))),
#             "start": s,
#             "end": e,
#             "text": txt,
#             "needs_review": bool(u.get("needs_review", False)),
#             "verified": bool(u.get("verified", False)),
#         })

#     return len(valid_utts) > 0, valid_utts


# def _infer_country(row: pd.Series) -> str:
#     if "country" in row and pd.notna(row["country"]):
#         c = str(row["country"]).strip().lower()
#         if c in COUNTRY_TO_ID:
#             return c
#     raw_path = f"{row.get('raw_gaze_path', '')} {row.get('session_folder', '')}".lower()
#     if "malaysia" in raw_path or "utp" in raw_path:
#         return "malaysia"
#     if "japan" in raw_path or "nuis" in raw_path:
#         return "japan"
#     return "japan"


# def _load_all_valid_records(cfg: KinematicsConfig) -> Tuple[List[Dict[str, Any]], int, int]:
#     """Loads all manifest rows that have existing trajectory parquet and cached mesh .npz files."""
#     if not cfg.manifest_path.exists():
#         raise FileNotFoundError(f"Manifest not found at {cfg.manifest_path}. Run ingest_gaze.py first.")

#     manifest_df = pd.read_parquet(cfg.manifest_path)
#     records: List[Dict[str, Any]] = []
#     missing_transcript = 0
#     invalid_transcript = 0

#     for _, row in manifest_df.iterrows():
#         session_key = str(row["session_key"])
#         traj_path = Path(str(row["traj_parquet_path"]))
#         if not traj_path.exists():
#             continue

#         raw_vessel_id = str(row.get("vessel_id", "")).strip()
#         vessel_base = normalize_vessel_id(str(row.get("vessel_base_id", raw_vessel_id)))
#         mesh_npz = cfg.mesh_feature_dir / f"{vessel_base}.npz"
#         if not mesh_npz.exists():
#             continue

#         t_json = cfg.processed_transcript_dir / f"{session_key}_transcript.json"
#         if not t_json.exists():
#             missing_transcript += 1
#             payload: Dict[str, Any] = {"utterances": []}
#         else:
#             with open(t_json, "r", encoding="utf-8") as f:
#                 payload = json.load(f)

#         has_valid_utts, valid_utts = _validate_transcript_utterances(payload)
#         if isinstance(payload.get("utterances"), list) and len(payload["utterances"]) > 0 and not has_valid_utts:
#             invalid_transcript += 1

#         records.append({
#             "session_key": session_key,
#             "session_folder": str(row.get("session_folder", "")),
#             "vessel_id": raw_vessel_id,
#             "vessel_base_id": vessel_base,
#             "artifact_type": str(row.get("artifact_type", "pottery")).lower(),
#             "country": _infer_country(row),
#             "traj_parquet_path": str(traj_path),
#             "mesh_npz_path": str(mesh_npz),
#             "transcript_json_path": str(t_json),
#             "utterances": valid_utts if has_valid_utts else [],
#             "num_utterances": len(valid_utts) if has_valid_utts else 0,
#             "has_utterances": bool(has_valid_utts),
#         })

#     return records, missing_transcript, invalid_transcript


# def _normalize_id_set(ids: Optional[Iterable[str]]) -> Set[str]:
#     out: Set[str] = set()
#     if not ids:
#         return out
#     for raw_id in ids:
#         s = str(raw_id).strip()
#         if not s:
#             continue
#         out.add(s.lower())
#         out.add(normalize_vessel_id(s).lower())
#     return out


# def _record_matches_object_ids(rec: Dict[str, Any], id_set: Set[str]) -> bool:
#     if not id_set:
#         return False
#     candidates = {
#         str(rec.get("vessel_id", "")).strip().lower(),
#         normalize_vessel_id(str(rec.get("vessel_id", ""))).lower(),
#         str(rec.get("vessel_base_id", "")).strip().lower(),
#         normalize_vessel_id(str(rec.get("vessel_base_id", ""))).lower(),
#     }
#     candidates.discard("")
#     return bool(candidates & id_set)


# def build_utterance_presence_splits(
#     cfg: KinematicsConfig,
#     val_spoken_ratio: float = 0.15,
#     seed: int = 42,
#     verbose: bool = True,
# ) -> Dict[str, List[Dict[str, Any]]]:
#     """
#     Partitions dataset instances strictly by transcript utterance presence:
#       - train / val_spoken: len(utterances) > 0 (spoken trials; optionally holds out a participant-grouped
#         validation fold from spoken trials for speech-coupled validation)
#       - test: len(utterances) == 0 (silent observation trials)
#     """
#     all_records, missing_transcript, invalid_transcript = _load_all_valid_records(cfg)
#     spoken_records = [r for r in all_records if r["has_utterances"]]
#     silent_records = [r for r in all_records if not r["has_utterances"]]

#     train_records = list(spoken_records)
#     val_spoken_records: List[Dict[str, Any]] = []
#     if val_spoken_ratio > 0.0 and len(spoken_records) >= 5:
#         folders = sorted({r["session_folder"] for r in spoken_records})
#         rng = np.random.default_rng(seed)
#         perm = rng.permutation(len(folders))
#         n_val_folders = max(1, int(round(len(folders) * val_spoken_ratio)))
#         val_folder_set = {folders[i] for i in perm[:n_val_folders]}
#         train_records = [r for r in spoken_records if r["session_folder"] not in val_folder_set]
#         val_spoken_records = [r for r in spoken_records if r["session_folder"] in val_folder_set]

#     if verbose:
#         print("=== Stage 5 Utterance-Presence Split Audit ===")
#         print(f"Total valid mesh+traj instances : {len(all_records)}")
#         print(f"Spoken instances (len(utts)>0)  : {len(spoken_records)} -> train={len(train_records)}, val_spoken={len(val_spoken_records)}")
#         print(f"Silent test instances (==0)     : {len(silent_records)}")
#         print(f"Missing transcript JSONs        : {missing_transcript} | Invalid utterance payloads: {invalid_transcript}")

#     return {
#         "train": train_records,
#         "val_spoken": val_spoken_records,
#         "test": silent_records,
#     }


# def build_object_splits(
#     cfg: KinematicsConfig,
#     val_object_ids: Optional[List[str]] = None,
#     test_object_ids: Optional[List[str]] = None,
#     val_object_ratio: float = 0.25,
#     seed: int = 42,
#     verbose: bool = True,
# ) -> Dict[str, List[Dict[str, Any]]]:
#     """
#     Partitions dataset instances strictly by object ID (vessel_id / vessel_base_id)
#     with zero object overlap across train, val_spoken, and test.

#     Behavior:
#       - If `test_object_ids` is provided: held-out test objects are `test_object_ids`; validation objects
#         are `val_object_ids` (if provided) or a deterministic subset of remaining objects; remaining objects
#         go to `train`.
#       - If only `val_object_ids` is provided (defaulting to `cfg.val_vessel_ids` when None):
#         those objects form `val_spoken` (and `test` mirrors `val_spoken` when no separate `test_object_ids`
#         is given, so evaluation on held-out objects works seamlessly), while all other objects form `train`.
#       - If both `val_object_ids` and `test_object_ids` are explicitly passed as empty lists `[]`,
#         objects are partitioned deterministically using `val_object_ratio` and `seed`.
#     """
#     all_records, missing_transcript, invalid_transcript = _load_all_valid_records(cfg)
#     if not all_records:
#         return {"train": [], "val_spoken": [], "test": []}

#     available_objects = sorted({
#         r["vessel_id"] or r["vessel_base_id"]
#         for r in all_records
#         if (r["vessel_id"] or r["vessel_base_id"])
#     })

#     explicit_val = val_object_ids is not None
#     explicit_test = test_object_ids is not None

#     if not explicit_val and not explicit_test:
#         val_set = _normalize_id_set(cfg.val_vessel_ids)
#         test_set = set(val_set)
#     else:
#         val_set = _normalize_id_set(val_object_ids)
#         test_set = _normalize_id_set(test_object_ids)
#         if not val_set and not test_set and len(available_objects) >= 2:
#             rng = np.random.default_rng(seed)
#             perm = rng.permutation(len(available_objects))
#             n_val = max(1, min(len(available_objects) - 1, int(round(len(available_objects) * val_object_ratio))))
#             val_set = _normalize_id_set([available_objects[i] for i in perm[:n_val]])
#             test_set = set(val_set)

#     # Ensure disjoint test vs train, and disjoint val vs train
#     train_records = [
#         r for r in all_records
#         if not _record_matches_object_ids(r, val_set | test_set)
#     ]
#     val_records = [
#         r for r in all_records
#         if _record_matches_object_ids(r, val_set)
#     ]
#     test_records = [
#         r for r in all_records
#         if _record_matches_object_ids(r, test_set)
#     ]

#     if verbose:
#         train_objs = sorted({r["vessel_id"] or r["vessel_base_id"] for r in train_records})
#         val_objs = sorted({r["vessel_id"] or r["vessel_base_id"] for r in val_records})
#         test_objs = sorted({r["vessel_id"] or r["vessel_base_id"] for r in test_records})
#         print("=== Stage 5 Object-ID Split Audit ===")
#         print(f"Total valid mesh+traj instances : {len(all_records)} across {len(available_objects)} objects")
#         print(f"Train instances ({len(train_records)})          : objects={train_objs}")
#         print(f"Val instances   ({len(val_records)})          : objects={val_objs}")
#         print(f"Test instances  ({len(test_records)})          : objects={test_objs}")
#         print(f"Missing transcript JSONs        : {missing_transcript} | Invalid utterance payloads: {invalid_transcript}")

#     return {
#         "train": train_records,
#         "val_spoken": val_records,
#         "test": test_records,
#     }


# def build_dataset_splits(
#     cfg: KinematicsConfig,
#     split_by: str = "utterance",
#     val_spoken_ratio: float = 0.15,
#     val_object_ids: Optional[List[str]] = None,
#     test_object_ids: Optional[List[str]] = None,
#     val_object_ratio: float = 0.25,
#     seed: int = 42,
#     verbose: bool = True,
# ) -> Dict[str, List[Dict[str, Any]]]:
#     """Unified split entry point supporting 'utterance' and 'object' (object ID) splits."""
#     mode = (split_by or "utterance").strip().lower()
#     if mode in ("object", "object_id", "vessel", "vessel_id"):
#         return build_object_splits(
#             cfg=cfg,
#             val_object_ids=val_object_ids,
#             test_object_ids=test_object_ids,
#             val_object_ratio=val_object_ratio,
#             seed=seed,
#             verbose=verbose,
#         )
#     if mode in ("utterance", "utterance_presence", "speech"):
#         return build_utterance_presence_splits(
#             cfg=cfg,
#             val_spoken_ratio=val_spoken_ratio,
#             seed=seed,
#             verbose=verbose,
#         )
#     raise ValueError(f"Unsupported split_by={split_by!r}. Choose 'utterance' or 'object'.")


# class UtteranceEmbedder:
#     """
#     Encodes Japanese transcript utterances into dense L2-normalized vectors and caches them
#     on disk so PyTorch DataLoaders never block on Transformer forward passes.
#     """

#     def __init__(
#         self,
#         model_name: str = "intfloat/multilingual-e5-large",
#         cache_dir: Path = Path("data/processed/utterance_emb_cache"),
#         device: Optional[str] = None,
#         fallback_dim: int = 1024,
#     ) -> None:
#         self.model_name = model_name
#         self.cache_dir = Path(cache_dir)
#         self.cache_dir.mkdir(parents=True, exist_ok=True)
#         self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#         self.fallback_dim = fallback_dim
#         self._st_model = None
#         self.embed_dim = self._infer_dim()

#     def _infer_dim(self) -> int:
#         name_l = self.model_name.lower()
#         if "base" in name_l:
#             return 768
#         if "small" in name_l:
#             return 384
#         return self.fallback_dim

#     def _get_model(self):
#         if self._st_model is None:
#             from sentence_transformers import SentenceTransformer
#             self._st_model = SentenceTransformer(self.model_name, device=self.device)
#             dim = self._st_model.get_sentence_embedding_dimension()
#             if dim is not None:
#                 self.embed_dim = int(dim)
#         return self._st_model

#     def _cache_key(self, text: str) -> str:
#         raw = f"{self.model_name}::{text}".encode("utf-8")
#         return hashlib.sha256(raw).hexdigest()[:24]

#     def encode_texts(self, texts: List[str]) -> Dict[str, np.ndarray]:
#         unique_texts = sorted({t.strip() for t in texts if t and t.strip()})
#         out: Dict[str, np.ndarray] = {}
#         missing_texts: List[str] = []

#         for t in unique_texts:
#             c_path = self.cache_dir / f"{self._cache_key(t)}.npy"
#             if c_path.exists():
#                 vec = np.load(c_path).astype(np.float32)
#                 self.embed_dim = int(vec.shape[-1])
#                 out[t] = vec
#             else:
#                 missing_texts.append(t)

#         if missing_texts:
#             model = self._get_model()
#             prefixed = [
#                 f"passage: {t}" if "e5" in self.model_name.lower() else t
#                 for t in missing_texts
#             ]
#             embs = model.encode(
#                 prefixed,
#                 batch_size=32,
#                 show_progress_bar=False,
#                 convert_to_numpy=True,
#                 normalize_embeddings=True,
#             ).astype(np.float32)
#             self.embed_dim = int(embs.shape[-1])
#             for t, vec in zip(missing_texts, embs):
#                 c_path = self.cache_dir / f"{self._cache_key(t)}.npy"
#                 np.save(c_path, vec)
#                 out[t] = vec

#         return out


# def _farthest_point_sampling(points: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
#     """Deterministic greedy Farthest-Point Sampling (FPS) on 3D points."""
#     n_pts = len(points)
#     if n_pts <= n_samples:
#         rng = np.random.default_rng(seed)
#         return rng.choice(n_pts, size=n_samples, replace=True)

#     rng = np.random.default_rng(seed)
#     selected = np.zeros(n_samples, dtype=np.int64)
#     start_idx = int(rng.integers(0, n_pts))
#     selected[0] = start_idx
#     min_sq_dist = np.sum((points - points[start_idx]) ** 2, axis=1)

#     for i in range(1, n_samples):
#         farthest = int(np.argmax(min_sq_dist))
#         selected[i] = farthest
#         dist_sq = np.sum((points - points[farthest]) ** 2, axis=1)
#         min_sq_dist = np.minimum(min_sq_dist, dist_sq)

#     return selected


# def _resample_session_30hz(
#     df: pd.DataFrame,
#     target_hz: float = 30.0,
# ) -> Dict[str, np.ndarray]:
#     """
#     Resamples an irregular HoloLens 2 trajectory onto a uniform 30 Hz grid
#     while preserving dropout masks, unit ray directions, and surface normals.
#     """
#     ts_raw = df["timestamp"].to_numpy(dtype=np.float64)
#     t_start = float(ts_raw[0])
#     t_end = float(ts_raw[-1])
#     dt = 1.0 / target_hz
#     n_steps = max(2, int(math.floor((t_end - t_start) * target_hz)) + 1)
#     ts_grid = t_start + np.arange(n_steps, dtype=np.float64) * dt

#     x_col = "proj_x" if "proj_x" in df.columns else "x_smooth"
#     y_col = "proj_y" if "proj_y" in df.columns else "y_smooth"
#     z_col = "proj_z" if "proj_z" in df.columns else "z_smooth"

#     pos_raw = df[[x_col, y_col, z_col]].to_numpy(dtype=np.float64)
#     if {"surf_nx", "surf_ny", "surf_nz"}.issubset(df.columns):
#         norm_raw = df[["surf_nx", "surf_ny", "surf_nz"]].to_numpy(dtype=np.float64)
#     else:
#         norm_raw = np.zeros_like(pos_raw)
#         norm_raw[:, 2] = 1.0

#     eye_orig_raw = df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float64)
#     eye_dir_raw = df[["localEyeDirX", "localEyeDirY", "localEyeDirZ"]].to_numpy(dtype=np.float64)
#     head_pos_raw = df[["localHeadX", "localHeadY", "localHeadZ"]].to_numpy(dtype=np.float64)
#     head_fwd_raw = df[["localHeadForwardX", "localHeadForwardY", "localHeadForwardZ"]].to_numpy(dtype=np.float64)

#     ang_vel_raw = df["ang_vel_deg_s"].to_numpy(dtype=np.float64) if "ang_vel_deg_s" in df.columns else np.zeros(len(df))
#     inc_raw = df["incidence_deg"].to_numpy(dtype=np.float64) if "incidence_deg" in df.columns else np.zeros(len(df))
#     fix_raw = df["is_fixation"].to_numpy(dtype=np.float64) if "is_fixation" in df.columns else np.zeros(len(df))
#     drop_raw = df["is_dropout"].to_numpy(dtype=np.float64) if "is_dropout" in df.columns else np.zeros(len(df))

#     def _interp_cols(arr: np.ndarray) -> np.ndarray:
#         cols = [np.interp(ts_grid, ts_raw, arr[:, c]) for c in range(arr.shape[1])]
#         return np.stack(cols, axis=1)

#     pos_mm = _interp_cols(pos_raw)
#     normals = _interp_cols(norm_raw)
#     normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8

#     eye_orig_mm = _interp_cols(eye_orig_raw)
#     eye_dir = _interp_cols(eye_dir_raw)
#     eye_dir /= np.linalg.norm(eye_dir, axis=1, keepdims=True) + 1e-8

#     head_pos_mm = _interp_cols(head_pos_raw)
#     head_fwd = _interp_cols(head_fwd_raw)
#     head_fwd /= np.linalg.norm(head_fwd, axis=1, keepdims=True) + 1e-8

#     nn_idx = np.clip(np.searchsorted(ts_raw, ts_grid, side="left"), 0, len(ts_raw) - 1)
#     prev_idx = np.clip(nn_idx - 1, 0, len(ts_raw) - 1)
#     choose_prev = np.abs(ts_grid - ts_raw[prev_idx]) < np.abs(ts_raw[nn_idx] - ts_grid)
#     nearest_raw_idx = np.where(choose_prev, prev_idx, nn_idx)

#     ang_vel = np.interp(ts_grid, ts_raw, ang_vel_raw)
#     incidence_rad = np.radians(np.interp(ts_grid, ts_raw, inc_raw))
#     is_fixation = fix_raw[nearest_raw_idx] >= 0.5
#     is_dropout = drop_raw[nearest_raw_idx] >= 0.5

#     return {
#         "timestamp": ts_grid.astype(np.float32),
#         "pos_mm": pos_mm.astype(np.float32),
#         "normals": normals.astype(np.float32),
#         "eye_orig_mm": eye_orig_mm.astype(np.float32),
#         "eye_dir": eye_dir.astype(np.float32),
#         "head_pos_mm": head_pos_mm.astype(np.float32),
#         "head_fwd": head_fwd.astype(np.float32),
#         "ang_vel_deg_s": ang_vel.astype(np.float32),
#         "incidence_rad": incidence_rad.astype(np.float32),
#         "is_fixation": is_fixation.astype(np.float32),
#         "is_dropout": is_dropout.astype(bool),
#     }


# class JomonGazeSequenceDataset(Dataset):
#     """
#     Serves 30 Hz context windows (W = 2.0s -> 60 frames) and future horizons (H = 1.0s -> 30 frames)
#     with vessel-canonical normalization, speech modality dropout, and 4,096-point foveated
#     dual-resolution surface point clouds with log(I_i + eps) gaze-bias weights.
#     """

#     def __init__(
#         self,
#         records: List[Dict[str, Any]],
#         embedder: Optional[UtteranceEmbedder] = None,
#         target_hz: float = 30.0,
#         context_sec: float = 2.0,
#         horizon_sec: float = 1.0,
#         stride_sec: float = 0.5,
#         global_pts: int = 2048,
#         foveal_pts: int = 2048,
#         foveal_radius_mm: float = 30.0,
#         spatial_sigma_mm: float = 1.5,
#         decay_tau_sec: float = 1.0,
#         speech_dropout_prob: float = 0.4,
#         is_train: bool = True,
#         seed: int = 42,
#         cloud_cache_size: int = 2048,
#     ) -> None:
#         self.records = records
#         self.target_hz = target_hz
#         self.dt = 1.0 / target_hz
#         self.ctx_len = int(round(context_sec * target_hz))
#         self.fut_len = int(round(horizon_sec * target_hz))
#         self.stride_frames = max(1, int(round(stride_sec * target_hz)))
#         self.global_pts = global_pts
#         self.foveal_pts = foveal_pts
#         self.foveal_radius_mm = foveal_radius_mm
#         self.spatial_sigma_mm = spatial_sigma_mm
#         self.decay_tau_sec = decay_tau_sec
#         self.speech_dropout_prob = speech_dropout_prob if is_train else 0.0
#         self.is_train = is_train
#         self.rng = np.random.default_rng(seed)
#         self.cloud_cache_size = int(cloud_cache_size)
#         self._cloud_cache: "OrderedDict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]" = OrderedDict()

#         all_texts: List[str] = []
#         for r in records:
#             for u in r.get("utterances", []):
#                 all_texts.append(u["text"])

#         if embedder is not None and all_texts:
#             self.text_to_emb = embedder.encode_texts(all_texts)
#             self.speech_dim = embedder.embed_dim
#         else:
#             self.text_to_emb = {}
#             self.speech_dim = embedder.embed_dim if embedder is not None else 1024

#         self.mesh_bank: Dict[str, Dict[str, Any]] = {}
#         self.sessions: List[Dict[str, Any]] = []
#         self.window_index: List[Tuple[int, int]] = []

#         self._prepare_all()

#     def _load_mesh_entry(self, vessel_base_id: str, mesh_npz_path: str) -> Dict[str, Any]:
#         if vessel_base_id in self.mesh_bank:
#             return self.mesh_bank[vessel_base_id]

#         with np.load(mesh_npz_path) as data:
#             points_mm = data["points_mm"].astype(np.float32)
#             points_norm = data["points_norm"].astype(np.float32)
#             normals = data["normals"].astype(np.float32)
#             colors = data["colors"].astype(np.float32)
#             bbox_center = data["bbox_center"].astype(np.float32)
#             vessel_radius_mm = float(data["vessel_radius_mm"])

#         fps_idx = _farthest_point_sampling(points_norm, n_samples=self.global_pts, seed=0)
#         kdtree_mm = cKDTree(points_mm)

#         entry = {
#             "points_mm": points_mm,
#             "points_norm": points_norm,
#             "normals": normals,
#             "colors": colors,
#             "bbox_center": bbox_center,
#             "vessel_radius_mm": max(vessel_radius_mm, 1e-3),
#             "fps_idx": fps_idx,
#             "kdtree_mm": kdtree_mm,
#         }
#         self.mesh_bank[vessel_base_id] = entry
#         return entry

#     def _prepare_all(self) -> None:
#         total_len = self.ctx_len + self.fut_len
#         for rec in self.records:
#             mesh_entry = self._load_mesh_entry(rec["vessel_base_id"], rec["mesh_npz_path"])
#             df = pd.read_parquet(rec["traj_parquet_path"])
#             if len(df) < 5:
#                 continue

#             seq = _resample_session_30hz(df, target_hz=self.target_hz)
#             n_frames = len(seq["timestamp"])
#             if n_frames < total_len:
#                 continue

#             center = mesh_entry["bbox_center"]
#             radius = mesh_entry["vessel_radius_mm"]

#             pos_norm = (seq["pos_mm"] - center[None, :]) / radius
#             eye_orig_norm = (seq["eye_orig_mm"] - center[None, :]) / radius
#             head_pos_norm = (seq["head_pos_mm"] - center[None, :]) / radius

#             vel_norm = np.diff(pos_norm, axis=0, prepend=pos_norm[[0]]) / self.dt
#             vel_norm[0] = 0.0
#             acc_norm = np.diff(vel_norm, axis=0, prepend=vel_norm[[0]]) / self.dt
#             acc_norm[0] = 0.0

#             ts = seq["timestamp"]
#             n_t = len(ts)
#             speech_emb_seq = np.zeros((n_t, self.speech_dim), dtype=np.float32)
#             speaking_mask = np.zeros((n_t, 1), dtype=np.float32)
#             time_since_onset = np.zeros((n_t, 1), dtype=np.float32)

#             for u in rec.get("utterances", []):
#                 u_s = float(u["start"])
#                 u_e = float(u["end"])
#                 vec = self.text_to_emb.get(u["text"])
#                 if vec is None:
#                     continue
#                 mask = (ts >= u_s) & (ts <= u_e)
#                 if np.any(mask):
#                     speech_emb_seq[mask] = vec[None, :]
#                     speaking_mask[mask, 0] = 1.0
#                     dur = max(u_e - u_s, 0.1)
#                     time_since_onset[mask, 0] = np.clip((ts[mask] - u_s) / dur, 0.0, 1.0)

#             sess_idx = len(self.sessions)
#             self.sessions.append({
#                 "session_key": rec["session_key"],
#                 "vessel_base_id": rec["vessel_base_id"],
#                 "country_id": COUNTRY_TO_ID.get(rec["country"], 2),
#                 "artifact_type_id": ARTIFACT_TYPE_TO_ID.get(rec["artifact_type"], 2),
#                 "vessel_radius_mm": np.float32(radius),
#                 "timestamp": ts,
#                 "pos_mm": seq["pos_mm"],
#                 "pos_norm": pos_norm.astype(np.float32),
#                 "normals": seq["normals"],
#                 "vel_norm": vel_norm.astype(np.float32),
#                 "acc_norm": acc_norm.astype(np.float32),
#                 "eye_orig_norm": eye_orig_norm.astype(np.float32),
#                 "eye_dir": seq["eye_dir"],
#                 "head_pos_norm": head_pos_norm.astype(np.float32),
#                 "head_fwd": seq["head_fwd"],
#                 "ang_vel_norm": (seq["ang_vel_deg_s"] / 180.0)[:, None].astype(np.float32),
#                 "incidence_rad": seq["incidence_rad"][:, None].astype(np.float32),
#                 "is_fixation": seq["is_fixation"][:, None].astype(np.float32),
#                 "is_dropout": seq["is_dropout"],
#                 "speech_emb": speech_emb_seq,
#                 "speaking_mask": speaking_mask,
#                 "time_since_onset": time_since_onset,
#             })

#             dropouts = seq["is_dropout"]
#             for start_f in range(0, n_frames - total_len + 1, self.stride_frames):
#                 end_f = start_f + total_len
#                 if np.mean(dropouts[start_f:end_f]) > 0.25:
#                     continue
#                 self.window_index.append((sess_idx, start_f))

#     def __len__(self) -> int:
#         return len(self.window_index)

#     def _build_foveated_cloud(
#         self,
#         mesh_entry: Dict[str, Any],
#         ctx_pos_mm: np.ndarray,
#         ctx_ts: np.ndarray,
#     ) -> Tuple[np.ndarray, np.ndarray]:
#         """
#         Builds a 4,096-point dual-resolution point cloud (2,048 global FPS + 2,048 foveal <= 30mm)
#         and computes log(I_i(t_0) + eps) gaze dwell intensity bias per point.
#         """
#         points_mm = mesh_entry["points_mm"]
#         points_norm = mesh_entry["points_norm"]
#         normals = mesh_entry["normals"]
#         colors = mesh_entry["colors"]
#         kdtree: cKDTree = mesh_entry["kdtree_mm"]

#         global_idx = mesh_entry["fps_idx"]

#         stride_q = max(1, len(ctx_pos_mm) // 15)
#         query_pts = ctx_pos_mm[::stride_q]
#         neighbor_lists = kdtree.query_ball_point(query_pts, r=self.foveal_radius_mm)
#         cand_set = set()
#         for lst in neighbor_lists:
#             cand_set.update(lst)

#         if len(cand_set) >= self.foveal_pts:
#             cand_arr = np.fromiter(cand_set, dtype=np.int64, count=len(cand_set))
#             foveal_idx = self.rng.choice(cand_arr, size=self.foveal_pts, replace=False)
#         elif len(cand_set) > 0:
#             cand_arr = np.fromiter(cand_set, dtype=np.int64, count=len(cand_set))
#             extra = self.rng.choice(cand_arr, size=self.foveal_pts - len(cand_arr), replace=True)
#             foveal_idx = np.concatenate([cand_arr, extra])
#         else:
#             _, nn_idx = kdtree.query(ctx_pos_mm[-1], k=min(self.foveal_pts, len(points_mm)))
#             nn_idx = np.atleast_1d(nn_idx).astype(np.int64)
#             foveal_idx = self.rng.choice(nn_idx, size=self.foveal_pts, replace=len(nn_idx) < self.foveal_pts)

#         comb_idx = np.concatenate([global_idx, foveal_idx])
#         is_foveal = np.concatenate([
#             np.zeros((self.global_pts, 1), dtype=np.float32),
#             np.ones((self.foveal_pts, 1), dtype=np.float32),
#         ], axis=0)

#         cloud_feats = np.concatenate([
#             points_norm[comb_idx],
#             normals[comb_idx],
#             colors[comb_idx],
#             is_foveal,
#         ], axis=1).astype(np.float32)

#         sel_pts_mm = points_mm[comb_idx]
#         t0 = float(ctx_ts[-1])
#         temporal_w = np.exp(-np.maximum(t0 - ctx_ts, 0.0) / max(self.decay_tau_sec, 1e-4)).astype(np.float32)
#         diff = sel_pts_mm[:, None, :] - ctx_pos_mm[None, :, :]
#         sq_dist = np.sum(diff ** 2, axis=-1)
#         spatial_w = np.exp(-sq_dist / (2.0 * (self.spatial_sigma_mm ** 2)))
#         intensity = spatial_w @ temporal_w
#         log_gaze_bias = np.log(intensity + 1e-6).astype(np.float32)

#         return cloud_feats, log_gaze_bias

#     def __getitem__(self, idx: int) -> Dict[str, Any]:
#         sess_idx, start_f = self.window_index[idx]
#         sess = self.sessions[sess_idx]
#         mesh_entry = self.mesh_bank[sess["vessel_base_id"]]

#         mid_f = start_f + self.ctx_len
#         end_f = mid_f + self.fut_len

#         ctx_slice = slice(start_f, mid_f)
#         fut_slice = slice(mid_f, end_f)

#         drop_speech = self.is_train and (self.rng.random() < self.speech_dropout_prob)
#         if drop_speech:
#             speech_ctx = np.zeros_like(sess["speech_emb"][ctx_slice])
#             speak_mask_ctx = np.zeros_like(sess["speaking_mask"][ctx_slice])
#             onset_ctx = np.zeros_like(sess["time_since_onset"][ctx_slice])
#         else:
#             speech_ctx = sess["speech_emb"][ctx_slice]
#             speak_mask_ctx = sess["speaking_mask"][ctx_slice]
#             onset_ctx = sess["time_since_onset"][ctx_slice]

#         ctx_kin = np.concatenate([
#             sess["pos_norm"][ctx_slice],
#             sess["normals"][ctx_slice],
#             sess["vel_norm"][ctx_slice],
#             sess["acc_norm"][ctx_slice],
#             sess["eye_orig_norm"][ctx_slice],
#             sess["eye_dir"][ctx_slice],
#             sess["head_pos_norm"][ctx_slice],
#             sess["head_fwd"][ctx_slice],
#             sess["ang_vel_norm"][ctx_slice],
#             sess["incidence_rad"][ctx_slice],
#             sess["is_fixation"][ctx_slice],
#         ], axis=1).astype(np.float32)

#         fut_kin = np.concatenate([
#             sess["pos_norm"][fut_slice],
#             sess["normals"][fut_slice],
#             sess["vel_norm"][fut_slice],
#             sess["acc_norm"][fut_slice],
#             sess["eye_orig_norm"][fut_slice],
#             sess["eye_dir"][fut_slice],
#             sess["head_pos_norm"][fut_slice],
#             sess["head_fwd"][fut_slice],
#             sess["ang_vel_norm"][fut_slice],
#             sess["incidence_rad"][fut_slice],
#             sess["is_fixation"][fut_slice],
#         ], axis=1).astype(np.float32)

#         ctx_x = np.concatenate([ctx_kin, speech_ctx, speak_mask_ctx, onset_ctx], axis=1).astype(np.float32)

#         cache_key = (sess_idx, start_f)
#         use_cache = (not self.is_train) and self.cloud_cache_size > 0
#         if use_cache and cache_key in self._cloud_cache:
#             cloud_feats, log_gaze_bias = self._cloud_cache[cache_key]
#             self._cloud_cache.move_to_end(cache_key)
#         else:
#             cloud_feats, log_gaze_bias = self._build_foveated_cloud(
#                 mesh_entry=mesh_entry,
#                 ctx_pos_mm=sess["pos_mm"][ctx_slice],
#                 ctx_ts=sess["timestamp"][ctx_slice],
#             )
#             if use_cache:
#                 self._cloud_cache[cache_key] = (cloud_feats, log_gaze_bias)
#                 self._cloud_cache.move_to_end(cache_key)
#                 while len(self._cloud_cache) > self.cloud_cache_size:
#                     self._cloud_cache.popitem(last=False)

#         fut_has_speech = float(np.max(sess["speaking_mask"][fut_slice]) > 0.5) and (not drop_speech)
#         if fut_has_speech:
#             active_idx = np.where(sess["speaking_mask"][fut_slice, 0] > 0.5)[0][0]
#             target_speech_emb = sess["speech_emb"][fut_slice][active_idx].astype(np.float32)
#         else:
#             target_speech_emb = np.zeros((self.speech_dim,), dtype=np.float32)

#         return {
#             "ctx_x": torch.from_numpy(ctx_x),
#             "ctx_kin": torch.from_numpy(ctx_kin),
#             "fut_kin": torch.from_numpy(fut_kin),
#             "fut_pos_norm": torch.from_numpy(sess["pos_norm"][fut_slice]),
#             "fut_pos_mm": torch.from_numpy(sess["pos_mm"][fut_slice]),
#             "fut_eye_dir": torch.from_numpy(sess["eye_dir"][fut_slice]),
#             "fut_head_fwd": torch.from_numpy(sess["head_fwd"][fut_slice]),
#             "fut_fixation": torch.from_numpy(sess["is_fixation"][fut_slice, 0]),
#             "last_ctx_pos_norm": torch.from_numpy(sess["pos_norm"][mid_f - 1]),
#             "cloud_feats": torch.from_numpy(cloud_feats),
#             "log_gaze_bias": torch.from_numpy(log_gaze_bias),
#             "mesh_points_norm": torch.from_numpy(mesh_entry["points_norm"]),
#             "vessel_radius_mm": torch.tensor(sess["vessel_radius_mm"], dtype=torch.float32),
#             "country_id": torch.tensor(sess["country_id"], dtype=torch.long),
#             "artifact_type_id": torch.tensor(sess["artifact_type_id"], dtype=torch.long),
#             "has_speech_target": torch.tensor(float(fut_has_speech), dtype=torch.float32),
#             "target_speech_emb": torch.from_numpy(target_speech_emb),
#             "session_key": sess["session_key"],
#             "vessel_base_id": sess["vessel_base_id"],
#         }


# def collate_gaze_windows(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
#     out: Dict[str, Any] = {}
#     tensor_keys = [
#         "ctx_x", "ctx_kin", "fut_kin", "fut_pos_norm", "fut_pos_mm",
#         "fut_eye_dir", "fut_head_fwd", "fut_fixation", "last_ctx_pos_norm",
#         "cloud_feats", "log_gaze_bias", "mesh_points_norm",
#         "vessel_radius_mm", "country_id", "artifact_type_id",
#         "has_speech_target", "target_speech_emb",
#     ]
#     for k in tensor_keys:
#         out[k] = torch.stack([b[k] for b in batch], dim=0)
#     out["session_key"] = [b["session_key"] for b in batch]
#     out["vessel_base_id"] = [b["vessel_base_id"] for b in batch]
#     return out



import hashlib
import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from config import KinematicsConfig
from processing.metadata import normalize_vessel_id


def _validate_transcript_utterances(payload: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    Validates utterances for the utterance-presence split:
    every utterance must have non-empty text and monotonic 0 <= start <= end.
    """
    raw_utts = payload.get("utterances")
    if not isinstance(raw_utts, list) or len(raw_utts) == 0:
        return False, []

    valid_utts: List[Dict[str, Any]] = []
    prev_start = 0.0
    for u in raw_utts:
        if not isinstance(u, dict):
            return False, []
        txt = str(u.get("text", "")).strip()
        if not txt:
            return False, []
        try:
            s = float(u.get("start", -1.0))
            e = float(u.get("end", -1.0))
        except (TypeError, ValueError):
            return False, []
        if not (math.isfinite(s) and math.isfinite(e)):
            return False, []
        if s < 0.0 or e < s or s < prev_start - 1e-4:
            return False, []
        prev_start = s
        valid_utts.append({
            "id": int(u.get("id", len(valid_utts))),
            "start": s,
            "end": e,
            "text": txt,
            "needs_review": bool(u.get("needs_review", False)),
            "verified": bool(u.get("verified", False)),
        })

    return len(valid_utts) > 0, valid_utts


def _load_all_valid_records(cfg: KinematicsConfig) -> Tuple[List[Dict[str, Any]], int, int]:
    """Loads all manifest rows that have existing trajectory parquet and cached mesh .npz files."""
    if not cfg.manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {cfg.manifest_path}. Run ingest_gaze.py first.")

    manifest_df = pd.read_parquet(cfg.manifest_path)
    records: List[Dict[str, Any]] = []
    missing_transcript = 0
    invalid_transcript = 0

    for _, row in manifest_df.iterrows():
        session_key = str(row["session_key"])
        traj_path = Path(str(row["traj_parquet_path"]))
        if not traj_path.exists():
            continue

        raw_vessel_id = str(row.get("vessel_id", "")).strip()
        vessel_base = normalize_vessel_id(str(row.get("vessel_base_id", raw_vessel_id)))
        mesh_npz = cfg.mesh_feature_dir / f"{vessel_base}.npz"
        if not mesh_npz.exists():
            continue

        t_json = cfg.processed_transcript_dir / f"{session_key}_transcript.json"
        if not t_json.exists():
            missing_transcript += 1
            payload: Dict[str, Any] = {"utterances": []}
        else:
            with open(t_json, "r", encoding="utf-8") as f:
                payload = json.load(f)

        has_valid_utts, valid_utts = _validate_transcript_utterances(payload)
        if isinstance(payload.get("utterances"), list) and len(payload["utterances"]) > 0 and not has_valid_utts:
            invalid_transcript += 1

        records.append({
            "session_key": session_key,
            "session_folder": str(row.get("session_folder", "")),
            "vessel_id": raw_vessel_id,
            "vessel_base_id": vessel_base,
            "traj_parquet_path": str(traj_path),
            "mesh_npz_path": str(mesh_npz),
            "transcript_json_path": str(t_json),
            "utterances": valid_utts if has_valid_utts else [],
            "num_utterances": len(valid_utts) if has_valid_utts else 0,
            "has_utterances": bool(has_valid_utts),
        })

    return records, missing_transcript, invalid_transcript


def _normalize_id_set(ids: Optional[Iterable[str]]) -> Set[str]:
    out: Set[str] = set()
    if not ids:
        return out
    for raw_id in ids:
        s = str(raw_id).strip()
        if not s:
            continue
        out.add(s.lower())
        out.add(normalize_vessel_id(s).lower())
    return out


def _record_matches_object_ids(rec: Dict[str, Any], id_set: Set[str]) -> bool:
    if not id_set:
        return False
    candidates = {
        str(rec.get("vessel_id", "")).strip().lower(),
        normalize_vessel_id(str(rec.get("vessel_id", ""))).lower(),
        str(rec.get("vessel_base_id", "")).strip().lower(),
        normalize_vessel_id(str(rec.get("vessel_base_id", ""))).lower(),
    }
    candidates.discard("")
    return bool(candidates & id_set)


def build_utterance_presence_splits(
    cfg: KinematicsConfig,
    val_spoken_ratio: float = 0.15,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Partitions dataset instances strictly by transcript utterance presence:
      - train / val_spoken: len(utterances) > 0
      - test: len(utterances) == 0
    """
    all_records, missing_transcript, invalid_transcript = _load_all_valid_records(cfg)
    spoken_records = [r for r in all_records if r["has_utterances"]]
    silent_records = [r for r in all_records if not r["has_utterances"]]

    train_records = list(spoken_records)
    val_spoken_records: List[Dict[str, Any]] = []
    if val_spoken_ratio > 0.0 and len(spoken_records) >= 5:
        folders = sorted({r["session_folder"] for r in spoken_records})
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(folders))
        n_val_folders = max(1, int(round(len(folders) * val_spoken_ratio)))
        val_folder_set = {folders[i] for i in perm[:n_val_folders]}
        train_records = [r for r in spoken_records if r["session_folder"] not in val_folder_set]
        val_spoken_records = [r for r in spoken_records if r["session_folder"] in val_folder_set]

    if verbose:
        print("=== Stage 5 Utterance-Presence Split Audit ===")
        print(f"Total valid mesh+traj instances : {len(all_records)}")
        print(f"Spoken instances (len(utts)>0)  : {len(spoken_records)} -> train={len(train_records)}, val_spoken={len(val_spoken_records)}")
        print(f"Silent test instances (==0)     : {len(silent_records)}")
        print(f"Missing transcript JSONs        : {missing_transcript} | Invalid utterance payloads: {invalid_transcript}")

    return {
        "train": train_records,
        "val_spoken": val_spoken_records,
        "test": silent_records,
    }


def build_object_splits(
    cfg: KinematicsConfig,
    val_object_ids: Optional[List[str]] = None,
    test_object_ids: Optional[List[str]] = None,
    val_object_ratio: float = 0.25,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Partitions dataset instances strictly by object ID (vessel_id / vessel_base_id)
    with zero object overlap across train, val_spoken, and test.
    """
    all_records, missing_transcript, invalid_transcript = _load_all_valid_records(cfg)
    if not all_records:
        return {"train": [], "val_spoken": [], "test": []}

    available_objects = sorted({
        r["vessel_id"] or r["vessel_base_id"]
        for r in all_records
        if (r["vessel_id"] or r["vessel_base_id"])
    })

    explicit_val = val_object_ids is not None
    explicit_test = test_object_ids is not None

    if not explicit_val and not explicit_test:
        val_set = _normalize_id_set(cfg.val_vessel_ids)
        test_set = set(val_set)
    else:
        val_set = _normalize_id_set(val_object_ids)
        test_set = _normalize_id_set(test_object_ids)
        if not val_set and not test_set and len(available_objects) >= 2:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(available_objects))
            n_val = max(1, min(len(available_objects) - 1, int(round(len(available_objects) * val_object_ratio))))
            val_set = _normalize_id_set([available_objects[i] for i in perm[:n_val]])
            test_set = set(val_set)

    train_records = [
        r for r in all_records
        if not _record_matches_object_ids(r, val_set | test_set)
    ]
    val_records = [
        r for r in all_records
        if _record_matches_object_ids(r, val_set)
    ]
    test_records = [
        r for r in all_records
        if _record_matches_object_ids(r, test_set)
    ]

    if verbose:
        train_objs = sorted({r["vessel_id"] or r["vessel_base_id"] for r in train_records})
        val_objs = sorted({r["vessel_id"] or r["vessel_base_id"] for r in val_records})
        test_objs = sorted({r["vessel_id"] or r["vessel_base_id"] for r in test_records})
        print("=== Stage 5 Object-ID Split Audit ===")
        print(f"Total valid mesh+traj instances : {len(all_records)} across {len(available_objects)} objects")
        print(f"Train instances ({len(train_records)})          : objects={train_objs}")
        print(f"Val instances   ({len(val_records)})          : objects={val_objs}")
        print(f"Test instances  ({len(test_records)})          : objects={test_objs}")
        print(f"Missing transcript JSONs        : {missing_transcript} | Invalid utterance payloads: {invalid_transcript}")

    return {
        "train": train_records,
        "val_spoken": val_records,
        "test": test_records,
    }


def build_dataset_splits(
    cfg: KinematicsConfig,
    split_by: str = "utterance",
    val_spoken_ratio: float = 0.15,
    val_object_ids: Optional[List[str]] = None,
    test_object_ids: Optional[List[str]] = None,
    val_object_ratio: float = 0.25,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """Unified split entry point supporting 'utterance' and 'object' (object ID) splits."""
    mode = (split_by or "utterance").strip().lower()
    if mode in ("object", "object_id", "vessel", "vessel_id"):
        return build_object_splits(
            cfg=cfg,
            val_object_ids=val_object_ids,
            test_object_ids=test_object_ids,
            val_object_ratio=val_object_ratio,
            seed=seed,
            verbose=verbose,
        )
    if mode in ("utterance", "utterance_presence", "speech"):
        return build_utterance_presence_splits(
            cfg=cfg,
            val_spoken_ratio=val_spoken_ratio,
            seed=seed,
            verbose=verbose,
        )
    raise ValueError(f"Unsupported split_by={split_by!r}. Choose 'utterance' or 'object'.")


class UtteranceEmbedder:
    """
    Encodes Japanese transcript utterances into dense L2-normalized vectors and caches them
    on disk so PyTorch DataLoaders never block on Transformer forward passes.
    """

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-large",
        cache_dir: Path = Path("data/processed/utterance_emb_cache"),
        device: Optional[str] = None,
        fallback_dim: int = 1024,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fallback_dim = fallback_dim
        self._st_model = None
        self.embed_dim = self._infer_dim()

    def _infer_dim(self) -> int:
        name_l = self.model_name.lower()
        if "base" in name_l:
            return 768
        if "small" in name_l:
            return 384
        return self.fallback_dim

    def _get_model(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(self.model_name, device=self.device)
            dim = self._st_model.get_sentence_embedding_dimension()
            if dim is not None:
                self.embed_dim = int(dim)
        return self._st_model

    def _cache_key(self, text: str) -> str:
        raw = f"{self.model_name}::{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def encode_texts(self, texts: List[str]) -> Dict[str, np.ndarray]:
        unique_texts = sorted({t.strip() for t in texts if t and t.strip()})
        out: Dict[str, np.ndarray] = {}
        missing_texts: List[str] = []

        for t in unique_texts:
            c_path = self.cache_dir / f"{self._cache_key(t)}.npy"
            if c_path.exists():
                vec = np.load(c_path).astype(np.float32)
                self.embed_dim = int(vec.shape[-1])
                out[t] = vec
            else:
                missing_texts.append(t)

        if missing_texts:
            model = self._get_model()
            prefixed = [
                f"passage: {t}" if "e5" in self.model_name.lower() else t
                for t in missing_texts
            ]
            embs = model.encode(
                prefixed,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32)
            self.embed_dim = int(embs.shape[-1])
            for t, vec in zip(missing_texts, embs):
                c_path = self.cache_dir / f"{self._cache_key(t)}.npy"
                np.save(c_path, vec)
                out[t] = vec

        return out


def _farthest_point_sampling(points: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    """Deterministic greedy Farthest-Point Sampling (FPS) on 3D points."""
    n_pts = len(points)
    if n_pts <= n_samples:
        rng = np.random.default_rng(seed)
        return rng.choice(n_pts, size=n_samples, replace=True)

    rng = np.random.default_rng(seed)
    selected = np.zeros(n_samples, dtype=np.int64)
    start_idx = int(rng.integers(0, n_pts))
    selected[0] = start_idx
    min_sq_dist = np.sum((points - points[start_idx]) ** 2, axis=1)

    for i in range(1, n_samples):
        farthest = int(np.argmax(min_sq_dist))
        selected[i] = farthest
        dist_sq = np.sum((points - points[farthest]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, dist_sq)

    return selected


def _resample_session_30hz(
    df: pd.DataFrame,
    target_hz: float = 30.0,
) -> Dict[str, np.ndarray]:
    """
    Resamples an irregular HoloLens 2 trajectory onto a uniform 30 Hz grid
    while preserving dropout masks, unit ray directions, and surface normals.
    """
    ts_raw = df["timestamp"].to_numpy(dtype=np.float64)
    t_start = float(ts_raw[0])
    t_end = float(ts_raw[-1])
    dt = 1.0 / target_hz
    n_steps = max(2, int(math.floor((t_end - t_start) * target_hz)) + 1)
    ts_grid = t_start + np.arange(n_steps, dtype=np.float64) * dt

    x_col = "proj_x" if "proj_x" in df.columns else "x_smooth"
    y_col = "proj_y" if "proj_y" in df.columns else "y_smooth"
    z_col = "proj_z" if "proj_z" in df.columns else "z_smooth"

    pos_raw = df[[x_col, y_col, z_col]].to_numpy(dtype=np.float64)
    if {"surf_nx", "surf_ny", "surf_nz"}.issubset(df.columns):
        norm_raw = df[["surf_nx", "surf_ny", "surf_nz"]].to_numpy(dtype=np.float64)
    else:
        norm_raw = np.zeros_like(pos_raw)
        norm_raw[:, 2] = 1.0

    eye_orig_raw = df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float64)
    eye_dir_raw = df[["localEyeDirX", "localEyeDirY", "localEyeDirZ"]].to_numpy(dtype=np.float64)
    head_pos_raw = df[["localHeadX", "localHeadY", "localHeadZ"]].to_numpy(dtype=np.float64)
    head_fwd_raw = df[["localHeadForwardX", "localHeadForwardY", "localHeadForwardZ"]].to_numpy(dtype=np.float64)

    ang_vel_raw = df["ang_vel_deg_s"].to_numpy(dtype=np.float64) if "ang_vel_deg_s" in df.columns else np.zeros(len(df))
    inc_raw = df["incidence_deg"].to_numpy(dtype=np.float64) if "incidence_deg" in df.columns else np.zeros(len(df))
    fix_raw = df["is_fixation"].to_numpy(dtype=np.float64) if "is_fixation" in df.columns else np.zeros(len(df))
    drop_raw = df["is_dropout"].to_numpy(dtype=np.float64) if "is_dropout" in df.columns else np.zeros(len(df))

    def _interp_cols(arr: np.ndarray) -> np.ndarray:
        cols = [np.interp(ts_grid, ts_raw, arr[:, c]) for c in range(arr.shape[1])]
        return np.stack(cols, axis=1)

    pos_mm = _interp_cols(pos_raw)
    normals = _interp_cols(norm_raw)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8

    eye_orig_mm = _interp_cols(eye_orig_raw)
    eye_dir = _interp_cols(eye_dir_raw)
    eye_dir /= np.linalg.norm(eye_dir, axis=1, keepdims=True) + 1e-8

    head_pos_mm = _interp_cols(head_pos_raw)
    head_fwd = _interp_cols(head_fwd_raw)
    head_fwd /= np.linalg.norm(head_fwd, axis=1, keepdims=True) + 1e-8

    nn_idx = np.clip(np.searchsorted(ts_raw, ts_grid, side="left"), 0, len(ts_raw) - 1)
    prev_idx = np.clip(nn_idx - 1, 0, len(ts_raw) - 1)
    choose_prev = np.abs(ts_grid - ts_raw[prev_idx]) < np.abs(ts_raw[nn_idx] - ts_grid)
    nearest_raw_idx = np.where(choose_prev, prev_idx, nn_idx)

    ang_vel = np.interp(ts_grid, ts_raw, ang_vel_raw)
    incidence_rad = np.radians(np.interp(ts_grid, ts_raw, inc_raw))
    is_fixation = fix_raw[nearest_raw_idx] >= 0.5
    is_dropout = drop_raw[nearest_raw_idx] >= 0.5

    return {
        "timestamp": ts_grid.astype(np.float32),
        "pos_mm": pos_mm.astype(np.float32),
        "normals": normals.astype(np.float32),
        "eye_orig_mm": eye_orig_mm.astype(np.float32),
        "eye_dir": eye_dir.astype(np.float32),
        "head_pos_mm": head_pos_mm.astype(np.float32),
        "head_fwd": head_fwd.astype(np.float32),
        "ang_vel_deg_s": ang_vel.astype(np.float32),
        "incidence_rad": incidence_rad.astype(np.float32),
        "is_fixation": is_fixation.astype(np.float32),
        "is_dropout": is_dropout.astype(bool),
    }


class JomonGazeSequenceDataset(Dataset):
    """
    Serves 30 Hz context windows (W = 2.0s -> 60 frames) and future horizons (H = 1.0s -> 30 frames)
    with vessel-canonical normalization, speech modality dropout, and 4,096-point foveated
    dual-resolution surface point clouds with log(I_i + eps) gaze-bias weights.
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        embedder: Optional[UtteranceEmbedder] = None,
        target_hz: float = 30.0,
        context_sec: float = 2.0,
        horizon_sec: float = 1.0,
        stride_sec: float = 0.5,
        global_pts: int = 2048,
        foveal_pts: int = 2048,
        foveal_radius_mm: float = 30.0,
        spatial_sigma_mm: float = 1.5,
        decay_tau_sec: float = 1.0,
        speech_dropout_prob: float = 0.4,
        is_train: bool = True,
        seed: int = 42,
        cloud_cache_size: int = 2048,
    ) -> None:
        self.records = records
        self.target_hz = target_hz
        self.dt = 1.0 / target_hz
        self.ctx_len = int(round(context_sec * target_hz))
        self.fut_len = int(round(horizon_sec * target_hz))
        self.stride_frames = max(1, int(round(stride_sec * target_hz)))
        self.global_pts = global_pts
        self.foveal_pts = foveal_pts
        self.foveal_radius_mm = foveal_radius_mm
        self.spatial_sigma_mm = spatial_sigma_mm
        self.decay_tau_sec = decay_tau_sec
        self.speech_dropout_prob = speech_dropout_prob if is_train else 0.0
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self.cloud_cache_size = int(cloud_cache_size)
        self._cloud_cache: "OrderedDict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]" = OrderedDict()

        all_texts: List[str] = []
        for r in records:
            for u in r.get("utterances", []):
                all_texts.append(u["text"])

        if embedder is not None and all_texts:
            self.text_to_emb = embedder.encode_texts(all_texts)
            self.speech_dim = embedder.embed_dim
        else:
            self.text_to_emb = {}
            self.speech_dim = embedder.embed_dim if embedder is not None else 1024

        self.mesh_bank: Dict[str, Dict[str, Any]] = {}
        self.sessions: List[Dict[str, Any]] = []
        self.window_index: List[Tuple[int, int]] = []

        self._prepare_all()

    def _load_mesh_entry(self, vessel_base_id: str, mesh_npz_path: str) -> Dict[str, Any]:
        if vessel_base_id in self.mesh_bank:
            return self.mesh_bank[vessel_base_id]

        with np.load(mesh_npz_path) as data:
            points_mm = data["points_mm"].astype(np.float32)
            points_norm = data["points_norm"].astype(np.float32)
            normals = data["normals"].astype(np.float32)
            colors = data["colors"].astype(np.float32)
            bbox_center = data["bbox_center"].astype(np.float32)
            vessel_radius_mm = float(data["vessel_radius_mm"])

        fps_idx = _farthest_point_sampling(points_norm, n_samples=self.global_pts, seed=0)
        kdtree_mm = cKDTree(points_mm)

        entry = {
            "points_mm": points_mm,
            "points_norm": points_norm,
            "normals": normals,
            "colors": colors,
            "bbox_center": bbox_center,
            "vessel_radius_mm": max(vessel_radius_mm, 1e-3),
            "fps_idx": fps_idx,
            "kdtree_mm": kdtree_mm,
        }
        self.mesh_bank[vessel_base_id] = entry
        return entry

    def _prepare_all(self) -> None:
        total_len = self.ctx_len + self.fut_len
        for rec in self.records:
            mesh_entry = self._load_mesh_entry(rec["vessel_base_id"], rec["mesh_npz_path"])
            df = pd.read_parquet(rec["traj_parquet_path"])
            if len(df) < 5:
                continue

            seq = _resample_session_30hz(df, target_hz=self.target_hz)
            n_frames = len(seq["timestamp"])
            if n_frames < total_len:
                continue

            center = mesh_entry["bbox_center"]
            radius = mesh_entry["vessel_radius_mm"]

            pos_norm = (seq["pos_mm"] - center[None, :]) / radius
            eye_orig_norm = (seq["eye_orig_mm"] - center[None, :]) / radius
            head_pos_norm = (seq["head_pos_mm"] - center[None, :]) / radius

            vel_norm = np.diff(pos_norm, axis=0, prepend=pos_norm[[0]]) / self.dt
            vel_norm[0] = 0.0
            acc_norm = np.diff(vel_norm, axis=0, prepend=vel_norm[[0]]) / self.dt
            acc_norm[0] = 0.0

            ts = seq["timestamp"]
            n_t = len(ts)
            speech_emb_seq = np.zeros((n_t, self.speech_dim), dtype=np.float32)
            speaking_mask = np.zeros((n_t, 1), dtype=np.float32)
            time_since_onset = np.zeros((n_t, 1), dtype=np.float32)

            valid_utts = rec.get("utterances", [])
            for u in valid_utts:
                u_s = float(u["start"])
                u_e = float(u["end"])
                vec = self.text_to_emb.get(u["text"])
                if vec is None:
                    continue
                mask = (ts >= u_s) & (ts <= u_e)
                if np.any(mask):
                    speech_emb_seq[mask] = vec[None, :]
                    speaking_mask[mask, 0] = 1.0
                    dur = max(u_e - u_s, 0.1)
                    time_since_onset[mask, 0] = np.clip((ts[mask] - u_s) / dur, 0.0, 1.0)

            sess_idx = len(self.sessions)
            self.sessions.append({
                "session_key": rec["session_key"],
                "vessel_base_id": rec["vessel_base_id"],
                "vessel_radius_mm": np.float32(radius),
                "utterances": valid_utts,
                "timestamp": ts,
                "pos_mm": seq["pos_mm"],
                "pos_norm": pos_norm.astype(np.float32),
                "normals": seq["normals"],
                "vel_norm": vel_norm.astype(np.float32),
                "acc_norm": acc_norm.astype(np.float32),
                "eye_orig_norm": eye_orig_norm.astype(np.float32),
                "eye_dir": seq["eye_dir"],
                "head_pos_norm": head_pos_norm.astype(np.float32),
                "head_fwd": seq["head_fwd"],
                "ang_vel_norm": (seq["ang_vel_deg_s"] / 180.0)[:, None].astype(np.float32),
                "incidence_rad": seq["incidence_rad"][:, None].astype(np.float32),
                "is_fixation": seq["is_fixation"][:, None].astype(np.float32),
                "is_dropout": seq["is_dropout"],
                "speech_emb": speech_emb_seq,
                "speaking_mask": speaking_mask,
                "time_since_onset": time_since_onset,
            })

            dropouts = seq["is_dropout"]
            for start_f in range(0, n_frames - total_len + 1, self.stride_frames):
                end_f = start_f + total_len
                if np.mean(dropouts[start_f:end_f]) > 0.25:
                    continue
                self.window_index.append((sess_idx, start_f))

    def __len__(self) -> int:
        return len(self.window_index)

    def _build_foveated_cloud(
        self,
        mesh_entry: Dict[str, Any],
        ctx_pos_mm: np.ndarray,
        ctx_ts: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Builds a 4,096-point dual-resolution point cloud (2,048 global FPS + 2,048 foveal <= 30mm)
        and computes log(I_i(t_0) + eps) gaze dwell intensity bias per point.
        """
        points_mm = mesh_entry["points_mm"]
        points_norm = mesh_entry["points_norm"]
        normals = mesh_entry["normals"]
        colors = mesh_entry["colors"]
        kdtree: cKDTree = mesh_entry["kdtree_mm"]

        global_idx = mesh_entry["fps_idx"]

        stride_q = max(1, len(ctx_pos_mm) // 15)
        query_pts = ctx_pos_mm[::stride_q]
        neighbor_lists = kdtree.query_ball_point(query_pts, r=self.foveal_radius_mm)
        cand_set = set()
        for lst in neighbor_lists:
            cand_set.update(lst)

        if len(cand_set) >= self.foveal_pts:
            cand_arr = np.fromiter(cand_set, dtype=np.int64, count=len(cand_set))
            foveal_idx = self.rng.choice(cand_arr, size=self.foveal_pts, replace=False)
        elif len(cand_set) > 0:
            cand_arr = np.fromiter(cand_set, dtype=np.int64, count=len(cand_set))
            extra = self.rng.choice(cand_arr, size=self.foveal_pts - len(cand_arr), replace=True)
            foveal_idx = np.concatenate([cand_arr, extra])
        else:
            _, nn_idx = kdtree.query(ctx_pos_mm[-1], k=min(self.foveal_pts, len(points_mm)))
            nn_idx = np.atleast_1d(nn_idx).astype(np.int64)
            foveal_idx = self.rng.choice(nn_idx, size=self.foveal_pts, replace=len(nn_idx) < self.foveal_pts)

        comb_idx = np.concatenate([global_idx, foveal_idx])
        is_foveal = np.concatenate([
            np.zeros((self.global_pts, 1), dtype=np.float32),
            np.ones((self.foveal_pts, 1), dtype=np.float32),
        ], axis=0)

        cloud_feats = np.concatenate([
            points_norm[comb_idx],
            normals[comb_idx],
            colors[comb_idx],
            is_foveal,
        ], axis=1).astype(np.float32)

        sel_pts_mm = points_mm[comb_idx]
        t0 = float(ctx_ts[-1])
        temporal_w = np.exp(-np.maximum(t0 - ctx_ts, 0.0) / max(self.decay_tau_sec, 1e-4)).astype(np.float32)
        diff = sel_pts_mm[:, None, :] - ctx_pos_mm[None, :, :]
        sq_dist = np.sum(diff ** 2, axis=-1)
        spatial_w = np.exp(-sq_dist / (2.0 * (self.spatial_sigma_mm ** 2)))
        intensity = spatial_w @ temporal_w
        log_gaze_bias = np.log(intensity + 1e-6).astype(np.float32)

        return cloud_feats, log_gaze_bias

    def _extract_window_utterance_text(self, sess: Dict[str, Any], fut_slice: slice) -> str:
        fut_ts = sess["timestamp"][fut_slice]
        if len(fut_ts) == 0:
            return ""
        t_lo, t_hi = float(fut_ts[0]), float(fut_ts[-1])
        win_texts: List[str] = []
        for u in sess.get("utterances", []):
            u_s = float(u.get("start", 0.0))
            u_e = float(u.get("end", u_s))
            if u_e >= t_lo and u_s <= t_hi:
                txt = str(u.get("text", "")).strip()
                if txt and txt not in win_texts:
                    win_texts.append(txt)
        return " / ".join(win_texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sess_idx, start_f = self.window_index[idx]
        sess = self.sessions[sess_idx]
        mesh_entry = self.mesh_bank[sess["vessel_base_id"]]

        mid_f = start_f + self.ctx_len
        end_f = mid_f + self.fut_len

        ctx_slice = slice(start_f, mid_f)
        fut_slice = slice(mid_f, end_f)

        drop_speech = self.is_train and (self.rng.random() < self.speech_dropout_prob)
        if drop_speech:
            speech_ctx = np.zeros_like(sess["speech_emb"][ctx_slice])
            speak_mask_ctx = np.zeros_like(sess["speaking_mask"][ctx_slice])
            onset_ctx = np.zeros_like(sess["time_since_onset"][ctx_slice])
        else:
            speech_ctx = sess["speech_emb"][ctx_slice]
            speak_mask_ctx = sess["speaking_mask"][ctx_slice]
            onset_ctx = sess["time_since_onset"][ctx_slice]

        ctx_kin = np.concatenate([
            sess["pos_norm"][ctx_slice],
            sess["normals"][ctx_slice],
            sess["vel_norm"][ctx_slice],
            sess["acc_norm"][ctx_slice],
            sess["eye_orig_norm"][ctx_slice],
            sess["eye_dir"][ctx_slice],
            sess["head_pos_norm"][ctx_slice],
            sess["head_fwd"][ctx_slice],
            sess["ang_vel_norm"][ctx_slice],
            sess["incidence_rad"][ctx_slice],
            sess["is_fixation"][ctx_slice],
        ], axis=1).astype(np.float32)

        fut_kin = np.concatenate([
            sess["pos_norm"][fut_slice],
            sess["normals"][fut_slice],
            sess["vel_norm"][fut_slice],
            sess["acc_norm"][fut_slice],
            sess["eye_orig_norm"][fut_slice],
            sess["eye_dir"][fut_slice],
            sess["head_pos_norm"][fut_slice],
            sess["head_fwd"][fut_slice],
            sess["ang_vel_norm"][fut_slice],
            sess["incidence_rad"][fut_slice],
            sess["is_fixation"][fut_slice],
        ], axis=1).astype(np.float32)

        ctx_x = np.concatenate([ctx_kin, speech_ctx, speak_mask_ctx, onset_ctx], axis=1).astype(np.float32)

        cache_key = (sess_idx, start_f)
        use_cache = (not self.is_train) and self.cloud_cache_size > 0
        if use_cache and cache_key in self._cloud_cache:
            cloud_feats, log_gaze_bias = self._cloud_cache[cache_key]
            self._cloud_cache.move_to_end(cache_key)
        else:
            cloud_feats, log_gaze_bias = self._build_foveated_cloud(
                mesh_entry=mesh_entry,
                ctx_pos_mm=sess["pos_mm"][ctx_slice],
                ctx_ts=sess["timestamp"][ctx_slice],
            )
            if use_cache:
                self._cloud_cache[cache_key] = (cloud_feats, log_gaze_bias)
                self._cloud_cache.move_to_end(cache_key)
                while len(self._cloud_cache) > self.cloud_cache_size:
                    self._cloud_cache.popitem(last=False)

        utterance_text = self._extract_window_utterance_text(sess, fut_slice)
        has_mask_speech = bool(np.max(sess["speaking_mask"][fut_slice]) > 0.5)
        fut_has_speech = float(bool(utterance_text) or has_mask_speech)

        if has_mask_speech:
            active_idx = int(np.where(sess["speaking_mask"][fut_slice, 0] > 0.5)[0][0])
            target_speech_emb = sess["speech_emb"][fut_slice][active_idx].astype(np.float32)
        else:
            target_speech_emb = np.zeros((self.speech_dim,), dtype=np.float32)

        return {
            "ctx_x": torch.from_numpy(ctx_x),
            "ctx_kin": torch.from_numpy(ctx_kin),
            "fut_kin": torch.from_numpy(fut_kin),
            "fut_pos_norm": torch.from_numpy(sess["pos_norm"][fut_slice]),
            "fut_pos_mm": torch.from_numpy(sess["pos_mm"][fut_slice]),
            "fut_eye_dir": torch.from_numpy(sess["eye_dir"][fut_slice]),
            "fut_head_fwd": torch.from_numpy(sess["head_fwd"][fut_slice]),
            "fut_fixation": torch.from_numpy(sess["is_fixation"][fut_slice, 0]),
            "last_ctx_pos_norm": torch.from_numpy(sess["pos_norm"][mid_f - 1]),
            "cloud_feats": torch.from_numpy(cloud_feats),
            "log_gaze_bias": torch.from_numpy(log_gaze_bias),
            "mesh_points_norm": torch.from_numpy(mesh_entry["points_norm"]),
            "vessel_radius_mm": torch.tensor(sess["vessel_radius_mm"], dtype=torch.float32),
            "has_speech_target": torch.tensor(fut_has_speech, dtype=torch.float32),
            "target_speech_emb": torch.from_numpy(target_speech_emb),
            "utterance_text": utterance_text,
            "session_key": sess["session_key"],
            "vessel_base_id": sess["vessel_base_id"],
        }


def collate_gaze_windows(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    tensor_keys = [
        "ctx_x", "ctx_kin", "fut_kin", "fut_pos_norm", "fut_pos_mm",
        "fut_eye_dir", "fut_head_fwd", "fut_fixation", "last_ctx_pos_norm",
        "cloud_feats", "log_gaze_bias", "mesh_points_norm",
        "vessel_radius_mm", "has_speech_target", "target_speech_emb",
    ]
    for k in tensor_keys:
        if k in batch[0]:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    utt_texts = [str(b.get("utterance_text", b.get("utterance_texts", "")) or "").strip() for b in batch]
    out["utterance_text"] = utt_texts
    out["utterance_texts"] = utt_texts
    out["session_key"] = [b["session_key"] for b in batch]
    out["vessel_base_id"] = [b["vessel_base_id"] for b in batch]
    return out