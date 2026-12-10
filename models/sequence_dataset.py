"""Strict Jōmon gaze dataset v2.

Cloud = 12288 global FPS + 4096 foveal (adaptive radius) = 16384 x 10.
mesh_points_norm / mesh_normals = 16384-pt RAYCAST PROXY (never the dense mesh).
Two window builders:
  mode="trajectory" : 5 s futures @30 Hz, per-frame utterance-onset labels (Phase A/C)
  mode="utterance"  : 3-8 s pre + 0.5-2 s post @8 Hz, onset-triggered text (Phase B)
No fallbacks: missing cache keys, embeddings or transcripts raise.
"""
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

KIN_DIM = 27
GLOBAL_PTS = 12288
FOVEAL_PTS = 4096
CLOUD_PTS = GLOBAL_PTS + FOVEAL_PTS
RAY_PTS = 16384
GLOBAL_ANCHORS = 384
FOVEA_TARGET_PTS = 256
ONSET_BAND_SEC = 0.4
DEFAULT_E5_MODEL = "intfloat/multilingual-e5-large"
REQUIRED_MESH_KEYS = ("points_mm", "points_norm", "normals", "colors", "bbox_center",
                      "vessel_radius_mm", "fps_idx_12288", "pool_anchor_idx_384", "ray_idx_16384")


# --------------------------------------------------------------------- transcripts
def _validate_transcript_utterances(payload: Dict[str, Any], session_key: str) -> List[Dict[str, Any]]:
    raw = payload.get("utterances")
    if not isinstance(raw, list):
        raise ValueError(f"[{session_key}] transcript 'utterances' must be a list")
    out: List[Dict[str, Any]] = []
    prev = 0.0
    for u in raw:
        if not isinstance(u, dict):
            raise ValueError(f"[{session_key}] utterance entry is not a dict: {u!r}")
        txt = str(u.get("text", "")).strip()
        s, e = float(u.get("start", -1.0)), float(u.get("end", -1.0))
        if not txt or not (math.isfinite(s) and math.isfinite(e)) or s < 0.0 or e < s or s < prev - 1e-4:
            raise ValueError(f"[{session_key}] invalid utterance: {u}")
        prev = s
        out.append({"id": int(u.get("id", len(out))), "start": s, "end": e, "text": txt,
                    "needs_review": bool(u.get("needs_review", False)),
                    "verified": bool(u.get("verified", False))})
    return out


def _infer_country(row: pd.Series) -> str:
    if "country" in row and pd.notna(row["country"]):
        c = str(row["country"]).strip().lower()
        if c in ("japan", "malaysia", "unknown"):
            return c
    p = f"{row.get('raw_gaze_path', '')} {row.get('session_folder', '')}".lower()
    return "malaysia" if ("malaysia" in p or "utp" in p) else "japan"


def _load_all_valid_records(cfg: KinematicsConfig) -> List[Dict[str, Any]]:
    if not cfg.manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {cfg.manifest_path}")
    mdf = pd.read_parquet(cfg.manifest_path)
    records: List[Dict[str, Any]] = []
    for _, row in mdf.iterrows():
        sk = str(row["session_key"])
        tp = Path(str(row["traj_parquet_path"]))
        if not tp.exists():
            raise FileNotFoundError(f"[{sk}] trajectory parquet missing: {tp}")
        vessel_id = str(row.get("vessel_id", "")).strip()
        base = normalize_vessel_id(str(row.get("vessel_base_id", vessel_id)))
        npz = cfg.mesh_feature_dir / f"{base}.npz"
        if not npz.exists():
            raise FileNotFoundError(f"[{sk}] mesh cache missing: {npz}")
        tj = cfg.processed_transcript_dir / f"{sk}_transcript.json"
        if not tj.exists():
            raise FileNotFoundError(f"[{sk}] transcript missing: {tj} (run transcript sync first)")
        utts = _validate_transcript_utterances(json.loads(tj.read_text(encoding="utf-8")), sk)
        records.append({
            "session_key": sk, "session_folder": str(row.get("session_folder", "")),
            "vessel_id": vessel_id, "vessel_base_id": base,
            "artifact_type": str(row.get("artifact_type", "pottery")).lower(),
            "country": _infer_country(row),
            "traj_parquet_path": str(tp), "mesh_npz_path": str(npz),
            "transcript_json_path": str(tj), "utterances": utts,
            "num_utterances": len(utts), "has_utterances": bool(utts),
        })
    print(f"[dataset] Loaded ALL {len(records)} manifest records (strict, no skips).", flush=True)
    return records


def _normalize_id_set(ids: Optional[Iterable[str]]) -> Set[str]:
    out: Set[str] = set()
    for i in ids or []:
        s = str(i).strip()
        if s:
            out.add(s.lower())
            out.add(normalize_vessel_id(s).lower())
    return out


def _record_matches(rec: Dict[str, Any], ids: Set[str]) -> bool:
    cand = {str(rec.get("vessel_id", "")).lower(),
            normalize_vessel_id(str(rec.get("vessel_id", ""))).lower(),
            str(rec.get("vessel_base_id", "")).lower(),
            normalize_vessel_id(str(rec.get("vessel_base_id", ""))).lower()}
    cand.discard("")
    return bool(cand & ids)


def build_utterance_presence_splits(cfg, val_spoken_ratio=0.15, seed=42, verbose=True):
    recs = _load_all_valid_records(cfg)
    spoken = [r for r in recs if r["has_utterances"]]
    silent = [r for r in recs if not r["has_utterances"]]
    train, val = list(spoken), []
    if val_spoken_ratio > 0.0 and len(spoken) >= 5:
        folders = sorted({r["session_folder"] for r in spoken})
        perm = np.random.default_rng(seed).permutation(len(folders))
        nv = max(1, int(round(len(folders) * val_spoken_ratio)))
        vf = {folders[i] for i in perm[:nv]}
        train = [r for r in spoken if r["session_folder"] not in vf]
        val = [r for r in spoken if r["session_folder"] in vf]
    if verbose:
        print(f"=== Utterance-Presence Split === total={len(recs)} spoken={len(spoken)} "
              f"(train={len(train)}, val={len(val)}) silent_test={len(silent)}", flush=True)
    return {"train": train, "val_spoken": val, "test": silent}


def build_object_splits(cfg, val_object_ids=None, test_object_ids=None,
                        val_object_ratio=0.25, seed=42, verbose=True):
    recs = _load_all_valid_records(cfg)
    objs = sorted({r["vessel_id"] or r["vessel_base_id"] for r in recs
                   if r["vessel_id"] or r["vessel_base_id"]})
    ev, et = val_object_ids is not None, test_object_ids is not None
    if not ev and not et:
        vs = _normalize_id_set(cfg.val_vessel_ids)
        ts = set(vs)
    else:
        vs, ts = _normalize_id_set(val_object_ids), _normalize_id_set(test_object_ids)
    if not vs and not ts and len(objs) >= 2:
        perm = np.random.default_rng(seed).permutation(len(objs))
        nv = max(1, min(len(objs) - 1, int(round(len(objs) * val_object_ratio))))
        vs = _normalize_id_set([objs[i] for i in perm[:nv]])
        ts = set(vs)
    train = [r for r in recs if not _record_matches(r, vs | ts)]
    val = [r for r in recs if _record_matches(r, vs)]
    test = [r for r in recs if _record_matches(r, ts)]
    if verbose:
        print(f"=== Object-ID Split === total={len(recs)} objects={len(objs)} "
              f"train={len(train)} val={len(val)} test={len(test)}", flush=True)
    return {"train": train, "val_spoken": val, "test": test}


def build_dataset_splits(cfg, split_by="utterance", val_spoken_ratio=0.15, val_object_ids=None,
                         test_object_ids=None, val_object_ratio=0.25, seed=42, verbose=True):
    mode = (split_by or "utterance").strip().lower()
    if mode in ("object", "object_id", "vessel", "vessel_id"):
        return build_object_splits(cfg, val_object_ids, test_object_ids, val_object_ratio, seed, verbose)
    if mode in ("utterance", "utterance_presence", "speech"):
        return build_utterance_presence_splits(cfg, val_spoken_ratio, seed, verbose)
    raise ValueError(f"Unsupported split_by={split_by!r}. Choose 'utterance' or 'object'.")


# ------------------------------------------------------------------------ e5
class UtteranceEmbedder:
    """e5 sentence embeddings, disk-cached. No hash / random / zero fallback."""

    def __init__(self, model_name: str = DEFAULT_E5_MODEL,
                 cache_dir: Path = Path("data/processed/utterance_emb_cache"),
                 device: Optional[str] = None) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._st = None
        self.embed_dim = self._infer_dim()

    def _infer_dim(self) -> int:
        n = self.model_name.lower()
        if "large" in n:
            return 1024
        if "base" in n:
            return 768
        if "small" in n:
            return 384
        raise ValueError(f"Cannot infer embedding dim for {self.model_name!r}; use an e5 variant.")

    def _get_model(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(self.model_name, device=self.device)
            self.embed_dim = int(self._st.get_sentence_embedding_dimension())
        return self._st

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}::{text}".encode("utf-8")).hexdigest()[:24]

    def encode_texts(self, texts: List[str]) -> Dict[str, np.ndarray]:
        uniq = sorted({t.strip() for t in texts if t and t.strip()})
        out: Dict[str, np.ndarray] = {}
        missing: List[str] = []
        for t in uniq:
            cp = self.cache_dir / f"{self._key(t)}.npy"
            if cp.exists():
                v = np.load(cp).astype(np.float32)
                if v.shape[-1] != self.embed_dim:
                    raise ValueError(f"Cached dim {v.shape[-1]} != {self.embed_dim}")
                out[t] = v
            else:
                missing.append(t)
        if missing:
            model = self._get_model()
            pref = [f"passage: {t}" if "e5" in self.model_name.lower() else t for t in missing]
            emb = model.encode(pref, batch_size=32, show_progress_bar=False,
                               convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
            self.embed_dim = int(emb.shape[-1])
            for t, v in zip(missing, emb):
                np.save(self.cache_dir / f"{self._key(t)}.npy", v)
                out[t] = v
        return out


def load_embedder_for_checkpoint(hparams: Dict[str, Any], cache_dir: Path) -> UtteranceEmbedder:
    name = str(hparams.get("embedder_model", "") or "").strip()
    dim = int(hparams.get("speech_dim", 0) or 0)
    if not name:
        raise KeyError(f"Checkpoint lacks 'embedder_model' (speech_dim={dim}). Retrain or stamp it.")
    if dim <= 0:
        raise KeyError("Checkpoint lacks 'speech_dim'.")
    emb = UtteranceEmbedder(model_name=name, cache_dir=Path(cache_dir))
    if emb.embed_dim != dim:
        raise ValueError(f"e5 space mismatch: ckpt {name!r} dim={dim}, resolved {emb.embed_dim}.")
    return emb


def strip_speech_conditioning(batch: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(batch)
    for k in ("ctx_x", "pre_x", "post_x", "onset_ctx_x"):
        if k in out:
            v = out[k].clone()
            if v.size(-1) > KIN_DIM:
                v[..., KIN_DIM:] = 0.0
            out[k] = v
    n = out["ctx_x"].size(0)
    out["utterance_text"] = [""] * n
    out["utterance_texts"] = [""] * n
    return out


# ------------------------------------------------------------------ resampling
def _farthest_point_sampling(points: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if len(points) <= n:
        return rng.choice(len(points), size=n, replace=True)
    sel = np.zeros(n, dtype=np.int64)
    sel[0] = int(rng.integers(0, len(points)))
    md = ((points - points[sel[0]]) ** 2).sum(1)
    for i in range(1, n):
        sel[i] = int(np.argmax(md))
        md = np.minimum(md, ((points - points[sel[i]]) ** 2).sum(1))
    return sel


def _resample_session_30hz(df: pd.DataFrame, target_hz: float = 30.0) -> Dict[str, np.ndarray]:
    required = ["timestamp", "localEyeOriginX", "localEyeOriginY", "localEyeOriginZ",
                "localEyeDirX", "localEyeDirY", "localEyeDirZ",
                "localHeadX", "localHeadY", "localHeadZ",
                "localHeadForwardX", "localHeadForwardY", "localHeadForwardZ"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise KeyError(f"trajectory parquet missing columns: {miss}")
    for a, b in [("proj_x", "x_smooth"), ("proj_y", "y_smooth"), ("proj_z", "z_smooth")]:
        if a not in df.columns and b not in df.columns:
            raise KeyError(f"trajectory needs '{a}' or '{b}'")
    ts = df["timestamp"].to_numpy(np.float64)
    dt = 1.0 / target_hz
    n = max(2, int(math.floor((ts[-1] - ts[0]) * target_hz)) + 1)
    grid = ts[0] + np.arange(n, dtype=np.float64) * dt

    def col(a, b):
        return a if a in df.columns else b

    pos = df[[col("proj_x", "x_smooth"), col("proj_y", "y_smooth"), col("proj_z", "z_smooth")]].to_numpy(np.float64)
    nrm = (df[["surf_nx", "surf_ny", "surf_nz"]].to_numpy(np.float64)
           if {"surf_nx", "surf_ny", "surf_nz"}.issubset(df.columns)
           else np.tile([0.0, 0.0, 1.0], (len(df), 1)))
    eye_o = df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(np.float64)
    eye_d = df[["localEyeDirX", "localEyeDirY", "localEyeDirZ"]].to_numpy(np.float64)
    head_p = df[["localHeadX", "localHeadY", "localHeadZ"]].to_numpy(np.float64)
    head_f = df[["localHeadForwardX", "localHeadForwardY", "localHeadForwardZ"]].to_numpy(np.float64)

    def interp(a):
        return np.stack([np.interp(grid, ts, a[:, c]) for c in range(a.shape[1])], 1)

    def unit(a):
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)

    nn = np.clip(np.searchsorted(ts, grid, "left"), 0, len(ts) - 1)
    pv = np.clip(nn - 1, 0, len(ts) - 1)
    near = np.where(np.abs(grid - ts[pv]) < np.abs(ts[nn] - grid), pv, nn)

    def opt(c):
        return df[c].to_numpy(np.float64) if c in df.columns else np.zeros(len(df))

    return {
        "timestamp": grid.astype(np.float32),
        "pos_mm": interp(pos).astype(np.float32),
        "normals": unit(interp(nrm)).astype(np.float32),
        "eye_orig_mm": interp(eye_o).astype(np.float32),
        "eye_dir": unit(interp(eye_d)).astype(np.float32),
        "head_pos_mm": interp(head_p).astype(np.float32),
        "head_fwd": unit(interp(head_f)).astype(np.float32),
        "ang_vel_deg_s": np.interp(grid, ts, opt("ang_vel_deg_s")).astype(np.float32),
        "incidence_rad": np.radians(np.interp(grid, ts, opt("incidence_deg"))).astype(np.float32),
        "is_fixation": (opt("is_fixation")[near] >= 0.5).astype(np.float32),
        "is_dropout": (opt("is_dropout")[near] >= 0.5),
        "is_ray_miss": (opt("is_ray_miss")[near] >= 0.5),
    }


def _trim_sentence(t: str, max_chars: int) -> str:
    t = str(t).strip()
    i = t.find("。")
    if i >= 0:
        t = t[:i + 1]
    return t[:max_chars].strip()

import random as _pyrandom

def _yaw_matrix(k: int, steps: int) -> np.ndarray:
    a = 2.0 * math.pi * float(k) / float(steps)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], np.float32)

def _yaw_triples(mat: np.ndarray, R: np.ndarray) -> np.ndarray:
    """[T,24] interpreted as 8 three-vectors, rotated in place of a loop."""
    t = mat.shape[0]
    return (mat.reshape(t, 8, 3) @ R.T).reshape(t, 24).astype(np.float32)

def _yaw_pts(pts: np.ndarray, R: np.ndarray) -> np.ndarray:
    return (pts @ R.T).astype(np.float32)

def collate_variable_horizon(batch: List[Dict[str, Any]], horizons=(2.0, 3.0, 5.0, 8.0),
                             hz: float = 30.0, ctx_choices=(), ctx_min_frames: int = 0
                             ) -> Dict[str, Any]:
    """Stack, then draw ONE horizon and ONE context length per batch.
    Future keys are truncated from the LEFT (future starts at the anchor);
    context keys are truncated from the RIGHT so the most-recent frame
    (the flow/ head anchor) is always preserved. All per-item augmentation
    (yaw, jitter, dropout, foveal sampling) already happened in __getitem__."""
    out = collate_gaze_windows(batch)
    Tmax = out["fut_kin"].size(1)
    H = min(Tmax, max(15, int(round(float(_pyrandom.choice(list(horizons))) * hz))))
    for k in ("fut_kin", "fut_pos_norm", "fut_pos_mm", "fut_eye_dir",
              "fut_head_fwd", "fut_fixation", "onset_labels"):
        if k in out and out[k].size(1) >= H:
            out[k] = out[k][:, :H]
    out["horizon_frames"] = H
    if ctx_choices:
        Cmax = out["ctx_x"].size(1)
        cands = [c for c in ctx_choices if ctx_min_frames <= c <= Cmax]
        L = int(_pyrandom.choice(cands)) if cands else Cmax
        for k in ("ctx_x", "ctx_kin", "onset_ctx_x"):
            if k in out:
                out[k] = out[k][:, -L:]          # keep the RIGHT end (anchor frame)
        out["context_frames"] = L
    return out

# -------------------------------------------------------------------- dataset
class JomonGazeSequenceDataset(Dataset):
    def __init__(self, records, embedder, target_hz=30.0, mode="trajectory",
                 context_sec=1.0, horizon_sec=5.0, stride_sec=1.0,
                 global_pts=GLOBAL_PTS, foveal_pts=FOVEAL_PTS,
                 foveal_radius_mm=30.0, foveal_radius_max_mm=60.0,
                 spatial_sigma_mm=8.0, decay_tau_sec=1.0,
                 speech_dropout_prob=0.5, is_train=True, seed=42,
                 cloud_cache_size=1024, cand_cache_size=4096,
                 pre_sec_range=(3.0, 8.0), post_sec_range=(0.5, 2.0),
                 pre_frames=64, post_frames=16, neg_ratio=1.0,
                 onset_band_sec: float = ONSET_BAND_SEC, max_text_chars: int = 48,
                 window_jitter: bool = True, yaw_prob: float = 0.5, yaw_steps: int = 24,
                 max_horizon_sec: float = 0.0,
                 context_sec_range: Tuple[float, float] = (0.0, 0.0)) -> None:
        if not records:
            raise ValueError("JomonGazeSequenceDataset requires non-empty records")
        if embedder is None:
            raise ValueError("An e5 UtteranceEmbedder is required (no null-embedder path).")
        mode = str(mode).lower()
        if mode not in ("trajectory", "utterance"):
            raise ValueError(f"mode must be 'trajectory' or 'utterance', got {mode!r}")
        if global_pts != GLOBAL_PTS or foveal_pts != FOVEAL_PTS:
            raise ValueError(f"cloud v2 requires {GLOBAL_PTS}/{FOVEAL_PTS}; got {global_pts}/{foveal_pts}")
        self.mode = mode
        self.records = records
        self.embedder_model = embedder.model_name
        self.target_hz = target_hz
        self.dt = 1.0 / target_hz
        self.context_sec_range = (float(context_sec_range[0]), float(context_sec_range[1]))
        if self.context_sec_range[1] > self.context_sec_range[0] > 0.0:
            # index at the MAX context; collate truncates to a per-batch length
            self.ctx_len = int(round(self.context_sec_range[1] * target_hz))
            self.ctx_min_frames = int(round(self.context_sec_range[0] * target_hz))
        else:
            self.ctx_len = int(round(context_sec * target_hz))
            self.ctx_min_frames = self.ctx_len
        self.fut_len = 15 if mode == "utterance" else int(round(horizon_sec * target_hz))
        self.window_jitter = bool(window_jitter)
        self.yaw_prob = float(yaw_prob) if is_train else 0.0
        self.yaw_steps = int(yaw_steps)
        self.max_horizon_sec = float(max_horizon_sec)
        if mode == "trajectory" and self.max_horizon_sec > 0:
            self.fut_len = int(round(self.max_horizon_sec * target_hz))
        self.stride_frames = max(1, int(round(stride_sec * target_hz)))
        self.global_pts, self.foveal_pts = global_pts, foveal_pts
        self.foveal_radius_mm = float(foveal_radius_mm)
        self.foveal_radius_max_mm = float(foveal_radius_max_mm)
        self.spatial_sigma_mm = float(spatial_sigma_mm)
        self.decay_tau_sec = float(decay_tau_sec)
        self.speech_dropout_prob = speech_dropout_prob if is_train else 0.0
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self.cloud_cache_size, self.cand_cache_size = int(cloud_cache_size), int(cand_cache_size)
        self._cloud_cache: "OrderedDict[Tuple, Tuple[np.ndarray, np.ndarray, float, float]]" = OrderedDict()
        self._cand_cache: "OrderedDict[Tuple, Tuple[np.ndarray, float]]" = OrderedDict()
        self.pre_sec_range, self.post_sec_range = pre_sec_range, post_sec_range
        self.pre_frames, self.post_frames = int(pre_frames), int(post_frames)
        self.neg_ratio = float(neg_ratio)
        self.band_frames = max(1, int(round(onset_band_sec * target_hz)))
        self.max_text_chars = int(max_text_chars)

        texts = [u["text"] for r in records for u in r.get("utterances", [])]
        self.text_to_emb = embedder.encode_texts(texts) if texts else {}
        self.speech_dim = int(embedder.embed_dim)
        self.mesh_bank: Dict[str, Dict[str, Any]] = {}
        self.sessions: List[Dict[str, Any]] = []
        self.window_index: List[Tuple] = []
        self.num_dropout_skipped = 0
        self.num_raymiss_skipped = 0
        self.num_too_short = 0                                   # <-- ADD
        self.too_short_sessions: List[Tuple[str, int]] = []      # <-- ADD
        self.session_frames: List[int] = []                      # <-- ADD
        self._prepare_all()

    # ------------------------------------------------------------------ mesh
    def _load_mesh(self, base: str, path: str) -> Dict[str, Any]:
        if base in self.mesh_bank:
            return self.mesh_bank[base]
        with np.load(path) as d:
            missing = [k for k in REQUIRED_MESH_KEYS if k not in d]
            if missing:
                raise KeyError(
                    f"mesh npz {path} missing {missing}. Run: "
                    f"uv run scripts/rebuild_mesh_cache.py --mesh-dir {Path(path).parent} "
                    f"--source-dir <raw meshes> --num-points 262144")
            e = {k: d[k] for k in ("points_mm", "points_norm", "normals", "colors")}
            e = {k: v.astype(np.float32) for k, v in e.items()}
            e["bbox_center"] = d["bbox_center"].astype(np.float32)
            e["vessel_radius_mm"] = max(float(d["vessel_radius_mm"]), 1e-3)
            e["fps_idx"] = d["fps_idx_12288"].astype(np.int64)
            e["pool_anchor_idx"] = d["pool_anchor_idx_384"].astype(np.int64)
            e["ray_idx"] = d["ray_idx_16384"].astype(np.int64)
        if len(e["fps_idx"]) != self.global_pts:
            raise ValueError(f"{path}: fps_idx_12288 has {len(e['fps_idx'])} entries")
        if e["pool_anchor_idx"].max() >= self.global_pts:
            raise ValueError(f"{path}: pool_anchor_idx_384 must be LOCAL indices 0..{self.global_pts-1}")
        e["ray_pts"] = e["points_norm"][e["ray_idx"]]
        e["ray_nrm"] = e["normals"][e["ray_idx"]]
        e["kdtree_mm"] = cKDTree(e["points_mm"])
        self.mesh_bank[base] = e
        return e

    # -------------------------------------------------------------- sessions
    def _prepare_all(self) -> None:
        total = self.ctx_len + self.fut_len
        for rec in self.records:
            seq = _resample_session_30hz(pd.read_parquet(rec["traj_parquet_path"]), self.target_hz)
            n = len(seq["timestamp"])
            self.session_frames.append(n)
            if n < total:
                # Curriculum windows can exceed a session; that session yields no window.
                self.num_too_short += 1
                self.too_short_sessions.append((rec["session_key"], n))
                continue
            mesh = self._load_mesh(rec["vessel_base_id"], rec["mesh_npz_path"])
            c, r = mesh["bbox_center"], mesh["vessel_radius_mm"]
            pos_norm = (seq["pos_mm"] - c) / r
            vel = np.diff(pos_norm, axis=0, prepend=pos_norm[[0]]) / self.dt
            vel[0] = 0.0
            acc = np.diff(vel, axis=0, prepend=vel[[0]]) / self.dt
            acc[0] = 0.0
            ts = seq["timestamp"]
            sp = np.zeros((n, self.speech_dim), np.float32)
            sm = np.zeros((n, 1), np.float32)
            on = np.zeros((n, 1), np.float32)
            onset_frames: List[int] = []
            for u in rec["utterances"]:
                v = self.text_to_emb.get(u["text"])
                if v is None:
                    raise KeyError(f"[{rec['session_key']}] missing e5 embedding for {u['text'][:40]!r}")
                m = (ts >= u["start"]) & (ts <= u["end"])
                if m.any():
                    sp[m] = v
                    sm[m, 0] = 1.0
                    on[m, 0] = np.clip((ts[m] - u["start"]) / max(u["end"] - u["start"], 0.1), 0.0, 1.0)
                onset_frames.append(int(np.searchsorted(ts, u["start"], "left")))
            kin = np.concatenate([
                pos_norm, seq["normals"], vel, acc,
                (seq["eye_orig_mm"] - c) / r, seq["eye_dir"],
                (seq["head_pos_mm"] - c) / r, seq["head_fwd"],
                (seq["ang_vel_deg_s"] / 180.0)[:, None], seq["incidence_rad"][:, None],
                seq["is_fixation"][:, None],
            ], 1).astype(np.float32)
            if kin.shape[1] != KIN_DIM:
                raise RuntimeError(f"kin dim {kin.shape[1]} != {KIN_DIM}")
            si = len(self.sessions)
            self.sessions.append({
                "session_key": rec["session_key"], "vessel_base_id": rec["vessel_base_id"],
                "vessel_radius_mm": np.float32(r), "bbox_center": c,
                "utterances": rec["utterances"], "onset_frames": np.asarray(onset_frames, np.int64),
                "timestamp": ts, "pos_mm": seq["pos_mm"], "pos_norm": pos_norm.astype(np.float32),
                "eye_dir": seq["eye_dir"], "head_fwd": seq["head_fwd"],
                "is_fixation": seq["is_fixation"][:, None], "kin_full": kin,
                "speech_emb": sp, "speaking_mask": sm, "time_since_onset": on, "n": n,
            })
            if self.mode == "trajectory":
                self._index_trajectory(si, seq, n, total)
            else:
                self._index_utterance(si, n)

        need_s = total / self.target_hz
        if not self.window_index:
            longest = max(self.session_frames) if self.session_frames else 0
            raise RuntimeError(
                f"{self.mode} mode produced 0 windows across {len(self.records)} records: "
                f"window needs {total} frames ({need_s:.1f}s = ctx {self.ctx_len/self.target_hz:.1f}s "
                f"+ horizon {self.fut_len/self.target_hz:.1f}s), longest session is {longest} frames "
                f"({longest/self.target_hz:.1f}s). Reduce the stage window or the context range.")
        print(f"[dataset:{self.mode}] sessions={len(self.sessions)}/{len(self.records)} "
              f"windows={len(self.window_index)} dropout_skipped={self.num_dropout_skipped} "
              f"raymiss_skipped={self.num_raymiss_skipped} too_short={self.num_too_short} "
              f"(need {need_s:.1f}s)", flush=True)

    def _index_trajectory(self, si: int, seq: Dict[str, np.ndarray], n: int, total: int) -> None:
        jr = np.random.default_rng(777 + si)
        seen = set()
        for s in range(0, n - total + 1, self.stride_frames):
            off = int(jr.integers(0, max(1, self.stride_frames))) if self.window_jitter else 0
            s0 = min(s + off, max(0, n - total))
            if s0 in seen:
                continue
            if np.mean(seq["is_dropout"][s0:s0 + total]) > 0.25:
                self.num_dropout_skipped += 1
                continue
            if np.mean(seq["is_ray_miss"][s0:s0 + total]) > 0.10:
                self.num_raymiss_skipped += 1
                continue
            seen.add(s0)
            self.window_index.append((si, s0))

    def _index_utterance(self, si: int, n: int) -> None:
        sess = self.sessions[si]
        onsets = sess["onset_frames"]
        pre_min = int(round(self.pre_sec_range[0] * self.target_hz))
        post_max = int(round(self.post_sec_range[1] * self.target_hz))
        rng = np.random.default_rng(1234 + si)
        n_pos = 0
        for j, of in enumerate(onsets.tolist()):
            if of < pre_min + self.ctx_len or of + post_max >= n:
                continue
            for jitter in (0, 5, 10):
                s = of - jitter - self.ctx_len
                if s < 0 or s + self.ctx_len + self.fut_len > n:
                    continue
                self.window_index.append((si, "pos", s, j))
                n_pos += 1
        n_neg = int(round(n_pos * self.neg_ratio))
        tries = 0
        while n_neg > 0 and tries < n_neg * 40:
            tries += 1
            s = int(rng.integers(0, max(1, n - self.ctx_len - self.fut_len)))
            f0, f1 = s + self.ctx_len, s + self.ctx_len + self.fut_len + self.band_frames
            if onsets.size and np.any((onsets >= f0 - self.band_frames) & (onsets < f1)):
                continue
            if s < pre_min:
                continue
            self.window_index.append((si, "neg", s, -1))
            n_neg -= 1

    def __len__(self) -> int:
        return len(self.window_index)

    # ------------------------------------------------------------------ cloud
    def _candidates(self, mesh, anchors_mm: np.ndarray, key: Tuple) -> Tuple[np.ndarray, float]:
        if key in self._cand_cache:
            self._cand_cache.move_to_end(key)
            return self._cand_cache[key]
        kd: cKDTree = mesh["kdtree_mm"]
        probes = anchors_mm[::max(1, len(anchors_mm) // 15)]
        r = self.foveal_radius_mm
        while True:
            lists = kd.query_ball_point(probes, r=r)
            parts = [np.asarray(l, np.int64) for l in lists if len(l)]
            cand = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
            if len(cand) >= self.foveal_pts or r >= self.foveal_radius_max_mm - 1e-6:
                break
            r = min(r * 1.25, self.foveal_radius_max_mm)
        self._cand_cache[key] = (cand, float(r))
        while len(self._cand_cache) > self.cand_cache_size:
            self._cand_cache.popitem(last=False)
        return cand, float(r)

    def _cloud(self, mesh, anchors_mm: np.ndarray, anchors_ts: np.ndarray, key: Tuple):
        if not self.is_train and key in self._cloud_cache:
            self._cloud_cache.move_to_end(key)
            return self._cloud_cache[key]
        cand, radius = self._candidates(mesh, anchors_mm, key)
        if len(cand) >= self.foveal_pts:
            fi = self.rng.choice(cand, self.foveal_pts, replace=False)
            uniq = 1.0
        elif len(cand) > 0:
            extra = self.rng.choice(cand, self.foveal_pts - len(cand), replace=True)
            fi = np.concatenate([cand, extra])
            uniq = float(len(cand)) / float(self.foveal_pts)
        else:
            _, nn = kd_nn = mesh["kdtree_mm"].query(anchors_mm[-1], k=self.foveal_pts)
            fi = np.atleast_1d(nn).astype(np.int64)
            uniq = float(len(np.unique(fi))) / float(self.foveal_pts)
        idx = np.concatenate([mesh["fps_idx"], fi])
        flags = np.concatenate([np.zeros((self.global_pts, 1)), np.ones((self.foveal_pts, 1))])
        feats = np.concatenate([mesh["points_norm"][idx], mesh["normals"][idx],
                                mesh["colors"][idx], flags], 1).astype(np.float32)
        pts = mesh["points_mm"][idx]
        tw = np.exp(-np.maximum(anchors_ts[-1] - anchors_ts, 0.0) / max(self.decay_tau_sec, 1e-4)).astype(np.float32)
        sw = np.exp(-((pts[:, None, :] - anchors_mm[None]) ** 2).sum(-1)
                    / (2 * self.spatial_sigma_mm ** 2))
        bias = np.log(sw @ tw + 1e-6).astype(np.float32)
        out = (feats, bias, float(radius), float(uniq))
        if not self.is_train:
            self._cloud_cache[key] = out
            while len(self._cloud_cache) > self.cloud_cache_size:
                self._cloud_cache.popitem(last=False)
        return out

    def _future_foveal_pos(self, mesh, fut_pos_mm: np.ndarray, n: int = FOVEA_TARGET_PTS) -> np.ndarray:
        lists = mesh["kdtree_mm"].query_ball_point(
            fut_pos_mm[::max(1, len(fut_pos_mm) // 8)], r=self.foveal_radius_max_mm)
        parts = [np.asarray(l, np.int64) for l in lists if len(l)]
        cand = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
        if len(cand) >= n:
            idx = self.rng.choice(cand, n, replace=False)
        elif len(cand):
            idx = np.concatenate([cand, self.rng.choice(cand, n - len(cand), replace=True)])
        else:
            _, nn = mesh["kdtree_mm"].query(fut_pos_mm[-1], k=n)
            idx = np.atleast_1d(nn).astype(np.int64)
        return mesh["points_norm"][idx].astype(np.float32)

    # ------------------------------------------------------------------ helpers
    def _x_at(self, sess, idx: np.ndarray, drop: bool) -> np.ndarray:
        idx = np.clip(np.rint(idx).astype(np.int64), 0, sess["n"] - 1)
        sp = sess["speech_emb"][idx]
        sm = sess["speaking_mask"][idx]
        on = sess["time_since_onset"][idx]
        if drop:
            sp, sm, on = np.zeros_like(sp), np.zeros_like(sm), np.zeros_like(on)
        return np.concatenate([sess["kin_full"][idx], sp, sm, on], 1).astype(np.float32)

    def _onset_labels(self, sess, f0: int, length: int) -> np.ndarray:
        onsets = sess["onset_frames"]
        if onsets.size == 0:
            return np.zeros(length, np.float32)
        f = np.arange(f0, f0 + length, dtype=np.int64)[:, None]
        hit = ((onsets[None, :] >= f) & (onsets[None, :] < f + self.band_frames)).any(1)
        return hit.astype(np.float32)

    def _window_text(self, sess, lo: float, hi: float) -> str:
        seen: List[str] = []
        for u in sess["utterances"]:
            if u["end"] >= lo and u["start"] <= hi and u["text"] not in seen:
                seen.append(u["text"])
        return " / ".join(seen)

    def _common(self, sess, mesh, cloud, bias, radius, uniq):
        return {
            "cloud_feats": torch.from_numpy(cloud),
            "log_gaze_bias": torch.from_numpy(bias),
            "global_anchor_idx": torch.from_numpy(mesh["pool_anchor_idx"]),
            "mesh_points_norm": torch.from_numpy(mesh["ray_pts"]),
            "mesh_normals": torch.from_numpy(mesh["ray_nrm"]),
            "vessel_radius_mm": torch.tensor(sess["vessel_radius_mm"], dtype=torch.float32),
            "bbox_center": torch.from_numpy(sess["bbox_center"]),
            "foveal_radius_mm": torch.tensor(radius, dtype=torch.float32),
            "foveal_unique_frac": torch.tensor(uniq, dtype=torch.float32),
            "session_key": sess["session_key"],
            "vessel_base_id": sess["vessel_base_id"],
        }

    # ------------------------------------------------------------------ items
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.mode == "trajectory":
            return self._item_trajectory(idx)
        return self._item_utterance(idx)

    def _item_trajectory(self, idx: int) -> Dict[str, Any]:
        si, s = self.window_index[idx]
        sess = self.sessions[si]
        mesh = self.mesh_bank[sess["vessel_base_id"]]
        mid, end = s + self.ctx_len, s + self.ctx_len + self.fut_len
        cs, fs = slice(s, mid), slice(mid, end)
        drop = self.is_train and (self.rng.random() < self.speech_dropout_prob)
        ck = sess["kin_full"][cs].copy()
        fk = sess["kin_full"][fs].copy()
        ctx_x = self._x_at(sess, np.arange(s, mid), drop)
        cloud, bias, rad, uniq = self._cloud(mesh, sess["pos_mm"][cs], sess["timestamp"][cs], (si, s))
        cloud = cloud.copy()
        pos_f = sess["pos_norm"][fs]
        eye_f = sess["eye_dir"][fs]
        hf_f = sess["head_fwd"][fs]
        last_p = sess["pos_norm"][mid - 1]
        foveal = self._future_foveal_pos(mesh, sess["pos_mm"][fs])
        ray_pts, ray_nrm = mesh["ray_pts"], mesh["ray_nrm"]
        meshv = mesh

        if self.yaw_prob > 0.0 and self.rng.random() < self.yaw_prob:
            R = _yaw_matrix(int(self.rng.integers(1, self.yaw_steps)), self.yaw_steps)
            ck = np.concatenate([_yaw_triples(ck[:, :24], R), ck[:, 24:]], 1)
            fk = np.concatenate([_yaw_triples(fk[:, :24], R), fk[:, 24:]], 1)
            ctx_x = np.concatenate([_yaw_triples(ctx_x[:, :24], R), ctx_x[:, 24:]], 1)
            pos_f, eye_f, hf_f = _yaw_pts(pos_f, R), _yaw_pts(eye_f, R), _yaw_pts(hf_f, R)
            last_p = _yaw_pts(last_p[None], R)[0]
            foveal = _yaw_pts(foveal, R)
            cloud[:, 0:3] = _yaw_pts(cloud[:, 0:3], R)
            cloud[:, 3:6] = _yaw_pts(cloud[:, 3:6], R)
            ray_pts, ray_nrm = _yaw_pts(ray_pts, R), _yaw_pts(ray_nrm, R)
            meshv = dict(mesh); meshv["ray_pts"] = ray_pts; meshv["ray_nrm"] = ray_nrm
            # log_gaze_bias is rotation-invariant (pairwise distances), left untouched

        ft = sess["timestamp"][fs]
        utt = self._window_text(sess, float(ft[0]), float(ft[-1]))
        has_mask = bool(np.max(sess["speaking_mask"][fs]) > 0.5)
        tgt = (sess["speech_emb"][fs][int(np.where(sess["speaking_mask"][fs, 0] > 0.5)[0][0])]
               if has_mask else np.zeros(self.speech_dim, np.float32))
        out = self._common(sess, meshv, cloud, bias, rad, uniq)
        out.update({
            "ctx_x": torch.from_numpy(ctx_x),
            "ctx_kin": torch.from_numpy(ck),
            "fut_kin": torch.from_numpy(fk),
            "fut_pos_norm": torch.from_numpy(pos_f.astype(np.float32)),
            "fut_pos_mm": torch.from_numpy((pos_f * sess["vessel_radius_mm"]).astype(np.float32)),
            "fut_eye_dir": torch.from_numpy(eye_f.astype(np.float32)),
            "fut_head_fwd": torch.from_numpy(hf_f.astype(np.float32)),
            "fut_fixation": torch.from_numpy(sess["is_fixation"][fs, 0]),
            "onset_labels": torch.from_numpy(self._onset_labels(sess, mid, self.fut_len)),
            "last_ctx_pos_norm": torch.from_numpy(last_p.astype(np.float32)),
            "fut_foveal_pos_norm": torch.from_numpy(foveal.astype(np.float32)),
            "has_speech_target": torch.tensor(float(bool(utt) or has_mask), dtype=torch.float32),
            "target_speech_emb": torch.from_numpy(np.asarray(tgt, np.float32)),
            "utterance_text": utt,
        })
        return out

    def _item_utterance(self, idx: int) -> Dict[str, Any]:
        si, kind, s, uidx = self.window_index[idx]
        sess = self.sessions[si]
        mesh = self.mesh_bank[sess["vessel_base_id"]]
        mid, end = s + self.ctx_len, s + self.ctx_len + self.fut_len
        anchor = mid                                   # pseudo-onset for negatives
        if kind == "pos":
            anchor = int(sess["onset_frames"][uidx])
        pre_sec = float(self.rng.uniform(*self.pre_sec_range))
        post_sec = float(self.rng.uniform(*self.post_sec_range))
        pre_start = max(0, anchor - int(round(pre_sec * self.target_hz)))
        post_end = min(sess["n"] - 1, anchor + int(round(post_sec * self.target_hz)))
        pre_idx = np.linspace(pre_start, max(pre_start, anchor - 1), self.pre_frames)
        post_idx = np.linspace(anchor, max(anchor, post_end), self.post_frames)
        drop = self.is_train and (self.rng.random() < self.speech_dropout_prob)
        pre_x = self._x_at(sess, pre_idx, drop)
        post_x = self._x_at(sess, post_idx, False)     # post context is always observed
        ctx_x = self._x_at(sess, np.arange(s, mid), drop)
        aidx = np.clip(np.rint(pre_idx).astype(np.int64), 0, sess["n"] - 1)
        cloud, bias, rad, uniq = self._cloud(
            mesh, sess["pos_mm"][aidx], sess["timestamp"][aidx], (si, int(aidx[0]), int(aidx[-1])))
        text = _trim_sentence(sess["utterances"][uidx]["text"], self.max_text_chars) if kind == "pos" else ""
        fs = slice(mid, end)
        has_mask = bool(text)
        tgt = (self.text_to_emb[sess["utterances"][uidx]["text"]] if kind == "pos"
               else np.zeros(self.speech_dim, np.float32))
        out = self._common(sess, mesh, cloud, bias, rad, uniq)
        out.update({
            "ctx_x": torch.from_numpy(ctx_x),
            "ctx_kin": torch.from_numpy(sess["kin_full"][s:mid]),
            "onset_ctx_x": torch.from_numpy(ctx_x),
            "pre_x": torch.from_numpy(pre_x),
            "post_x": torch.from_numpy(post_x),
            "fut_kin": torch.from_numpy(sess["kin_full"][fs]),
            "fut_pos_norm": torch.from_numpy(sess["pos_norm"][fs]),
            "fut_pos_mm": torch.from_numpy(sess["pos_mm"][fs]),
            "fut_eye_dir": torch.from_numpy(sess["eye_dir"][fs]),
            "fut_head_fwd": torch.from_numpy(sess["head_fwd"][fs]),
            "fut_fixation": torch.from_numpy(sess["is_fixation"][fs, 0]),
            "onset_labels": torch.from_numpy(self._onset_labels(sess, mid, self.fut_len)),
            "last_ctx_pos_norm": torch.from_numpy(sess["pos_norm"][mid - 1]),
            "fut_foveal_pos_norm": torch.from_numpy(self._future_foveal_pos(mesh, sess["pos_mm"][fs])),
            "has_speech_target": torch.tensor(float(has_mask), dtype=torch.float32),
            "target_speech_emb": torch.from_numpy(np.asarray(tgt, np.float32)),
            "utterance_text": text,
            "pre_sec": torch.tensor(pre_sec, dtype=torch.float32),
            "post_sec": torch.tensor(post_sec, dtype=torch.float32),
        })
        return out


def collate_gaze_windows(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not batch:
        raise ValueError("collate received an empty batch")
    keys = set(batch[0].keys())
    for b in batch[1:]:
        if set(b.keys()) != keys:
            raise KeyError(f"collate key mismatch: {set(b.keys()) ^ keys}")
    out: Dict[str, Any] = {}
    for k in sorted(keys):
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            shapes = {tuple(v.shape) for v in vals}
            if len(shapes) != 1:
                raise ValueError(f"collate '{k}' shape mismatch: {shapes}")
            out[k] = torch.stack(vals, 0)
        elif isinstance(vals[0], str):
            out[k] = [str(v).strip() for v in vals]
        else:
            out[k] = vals
    if "utterance_text" in out:
        out["utterance_texts"] = out["utterance_text"]
    return out