"""Strict Jōmon gaze dataset: e5 speech conditioning, 1024-pt foveated clouds
(128 global FPS + 896 foveal), canonical normalization, plus a NEXT-window foveal
point-cloud target for the Gaussian foveation objective. No fallbacks."""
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
GLOBAL_PTS = 128
FOVEAL_PTS = 896
FOVEA_TARGET_PTS = 256          # samples of the NEXT foveated cloud used as NLL targets
DEFAULT_E5_MODEL = "intfloat/multilingual-e5-large"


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
                    raise ValueError(f"Cached dim {v.shape[-1]} != {self.embed_dim} for {self.model_name}")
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
    ctx = out["ctx_x"].clone()
    if ctx.size(-1) > KIN_DIM:
        ctx[..., KIN_DIM:] = 0.0
    out["ctx_x"] = ctx
    n = ctx.size(0)
    out["utterance_text"] = [""] * n
    out["utterance_texts"] = [""] * n
    return out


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
    }


class JomonGazeSequenceDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]], embedder: UtteranceEmbedder,
                 target_hz: float = 30.0, context_sec: float = 1.0, horizon_sec: float = 0.5,
                 stride_sec: float = 0.5, global_pts: int = GLOBAL_PTS, foveal_pts: int = FOVEAL_PTS,
                 foveal_radius_mm: float = 30.0, spatial_sigma_mm: float = 1.5,
                 decay_tau_sec: float = 1.0, speech_dropout_prob: float = 0.5,
                 is_train: bool = True, seed: int = 42, cloud_cache_size: int = 2048) -> None:
        if not records:
            raise ValueError("JomonGazeSequenceDataset requires non-empty records")
        if embedder is None:
            raise ValueError("An e5 UtteranceEmbedder is required (no null-embedder path).")
        self.records = records
        self.embedder_model = embedder.model_name
        self.target_hz = target_hz
        self.dt = 1.0 / target_hz
        self.ctx_len = int(round(context_sec * target_hz))
        self.fut_len = int(round(horizon_sec * target_hz))
        self.stride_frames = max(1, int(round(stride_sec * target_hz)))
        self.global_pts, self.foveal_pts = global_pts, foveal_pts
        self.foveal_radius_mm = foveal_radius_mm
        self.spatial_sigma_mm = spatial_sigma_mm
        self.decay_tau_sec = decay_tau_sec
        self.speech_dropout_prob = speech_dropout_prob if is_train else 0.0
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)
        self.cloud_cache_size = int(cloud_cache_size)
        self._cloud_cache: "OrderedDict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]" = OrderedDict()

        texts = [u["text"] for r in records for u in r.get("utterances", [])]
        self.text_to_emb = embedder.encode_texts(texts) if texts else {}
        self.speech_dim = int(embedder.embed_dim)

        self.mesh_bank: Dict[str, Dict[str, Any]] = {}
        self.sessions: List[Dict[str, Any]] = []
        self.window_index: List[Tuple[int, int]] = []
        self.num_dropout_skipped = 0
        self._prepare_all()

    def _load_mesh(self, base: str, path: str) -> Dict[str, Any]:
        if base in self.mesh_bank:
            return self.mesh_bank[base]
        with np.load(path) as d:
            for k in ("points_mm", "points_norm", "normals", "colors", "bbox_center", "vessel_radius_mm"):
                if k not in d:
                    raise KeyError(f"mesh npz {path} missing '{k}'")
            entry = {
                "points_mm": d["points_mm"].astype(np.float32),
                "points_norm": d["points_norm"].astype(np.float32),
                "normals": d["normals"].astype(np.float32),
                "colors": d["colors"].astype(np.float32),
                "bbox_center": d["bbox_center"].astype(np.float32),
                "vessel_radius_mm": max(float(d["vessel_radius_mm"]), 1e-3),
            }
        entry["fps_idx"] = _farthest_point_sampling(entry["points_norm"], self.global_pts, 0)
        entry["kdtree_mm"] = cKDTree(entry["points_mm"])
        self.mesh_bank[base] = entry
        return entry

    def _prepare_all(self) -> None:
        total = self.ctx_len + self.fut_len
        for rec in self.records:
            mesh = self._load_mesh(rec["vessel_base_id"], rec["mesh_npz_path"])
            df = pd.read_parquet(rec["traj_parquet_path"])
            seq = _resample_session_30hz(df, self.target_hz)
            n = len(seq["timestamp"])
            if n < total:
                raise RuntimeError(f"[{rec['session_key']}] {n} frames < required {total}")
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
            for u in rec["utterances"]:
                v = self.text_to_emb.get(u["text"])
                if v is None:
                    raise KeyError(f"[{rec['session_key']}] missing e5 embedding for {u['text'][:40]!r}")
                m = (ts >= u["start"]) & (ts <= u["end"])
                if m.any():
                    sp[m] = v
                    sm[m, 0] = 1.0
                    on[m, 0] = np.clip((ts[m] - u["start"]) / max(u["end"] - u["start"], 0.1), 0.0, 1.0)
            si = len(self.sessions)
            self.sessions.append({
                "session_key": rec["session_key"], "vessel_base_id": rec["vessel_base_id"],
                "vessel_radius_mm": np.float32(r), "bbox_center": c, "utterances": rec["utterances"],
                "timestamp": ts, "pos_mm": seq["pos_mm"], "pos_norm": pos_norm.astype(np.float32),
                "normals": seq["normals"], "vel_norm": vel.astype(np.float32), "acc_norm": acc.astype(np.float32),
                "eye_orig_norm": ((seq["eye_orig_mm"] - c) / r).astype(np.float32), "eye_dir": seq["eye_dir"],
                "head_pos_norm": ((seq["head_pos_mm"] - c) / r).astype(np.float32), "head_fwd": seq["head_fwd"],
                "ang_vel_norm": (seq["ang_vel_deg_s"] / 180.0)[:, None].astype(np.float32),
                "incidence_rad": seq["incidence_rad"][:, None], "is_fixation": seq["is_fixation"][:, None],
                "speech_emb": sp, "speaking_mask": sm, "time_since_onset": on,
            })
            before = len(self.window_index)
            for s in range(0, n - total + 1, self.stride_frames):
                if np.mean(seq["is_dropout"][s:s + total]) > 0.25:
                    self.num_dropout_skipped += 1
                    continue
                self.window_index.append((si, s))
            if len(self.window_index) == before:
                raise RuntimeError(f"[{rec['session_key']}] produced 0 usable windows (all dropout)")

    def __len__(self) -> int:
        return len(self.window_index)

    def _foveated_cloud(self, mesh, ctx_pos_mm, ctx_ts):
        kd: cKDTree = mesh["kdtree_mm"]
        cand: Set[int] = set()
        for lst in kd.query_ball_point(ctx_pos_mm[:: max(1, len(ctx_pos_mm) // 15)], r=self.foveal_radius_mm):
            cand.update(lst)
        if len(cand) >= self.foveal_pts:
            fi = self.rng.choice(np.fromiter(cand, np.int64, len(cand)), self.foveal_pts, replace=False)
        elif cand:
            ca = np.fromiter(cand, np.int64, len(cand))
            fi = np.concatenate([ca, self.rng.choice(ca, self.foveal_pts - len(ca), replace=True)])
        else:
            _, nn = kd.query(ctx_pos_mm[-1], k=min(self.foveal_pts, len(mesh["points_mm"])))
            nn = np.atleast_1d(nn).astype(np.int64)
            fi = self.rng.choice(nn, self.foveal_pts, replace=len(nn) < self.foveal_pts)
        idx = np.concatenate([mesh["fps_idx"], fi])
        flags = np.concatenate([np.zeros((self.global_pts, 1)), np.ones((self.foveal_pts, 1))])
        feats = np.concatenate([mesh["points_norm"][idx], mesh["normals"][idx],
                                mesh["colors"][idx], flags], 1).astype(np.float32)
        pts = mesh["points_mm"][idx]
        tw = np.exp(-np.maximum(ctx_ts[-1] - ctx_ts, 0.0) / max(self.decay_tau_sec, 1e-4)).astype(np.float32)
        sw = np.exp(-((pts[:, None, :] - ctx_pos_mm[None]) ** 2).sum(-1) / (2 * self.spatial_sigma_mm ** 2))
        return feats, np.log(sw @ tw + 1e-6).astype(np.float32)

    def _future_foveal_pos(self, mesh, fut_pos_mm, n: int = FOVEA_TARGET_PTS) -> np.ndarray:
        """Samples of the NEXT foveated cloud: surface points around the FUTURE gaze anchors."""
        kd: cKDTree = mesh["kdtree_mm"]
        cand: Set[int] = set()
        for lst in kd.query_ball_point(fut_pos_mm[:: max(1, len(fut_pos_mm) // 8)], r=self.foveal_radius_mm):
            cand.update(lst)
        if len(cand) >= n:
            idx = self.rng.choice(np.fromiter(cand, np.int64, len(cand)), n, replace=False)
        elif cand:
            ca = np.fromiter(cand, np.int64, len(cand))
            idx = np.concatenate([ca, self.rng.choice(ca, n - len(ca), replace=True)])
        else:
            _, nn = kd.query(fut_pos_mm[-1], k=min(n, len(mesh["points_mm"])))
            nn = np.atleast_1d(nn).astype(np.int64)
            idx = self.rng.choice(nn, n, replace=len(nn) < n)
        return mesh["points_norm"][idx].astype(np.float32)

    def _window_text(self, sess, fut_slice) -> str:
        ft = sess["timestamp"][fut_slice]
        lo, hi = float(ft[0]), float(ft[-1])
        seen: List[str] = []
        for u in sess["utterances"]:
            if u["end"] >= lo and u["start"] <= hi and u["text"] not in seen:
                seen.append(u["text"])
        return " / ".join(seen)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        si, s = self.window_index[idx]
        sess = self.sessions[si]
        mesh = self.mesh_bank[sess["vessel_base_id"]]
        mid, end = s + self.ctx_len, s + self.ctx_len + self.fut_len
        cs, fs = slice(s, mid), slice(mid, end)

        drop = self.is_train and (self.rng.random() < self.speech_dropout_prob)
        sp = np.zeros_like(sess["speech_emb"][cs]) if drop else sess["speech_emb"][cs]
        sm = np.zeros_like(sess["speaking_mask"][cs]) if drop else sess["speaking_mask"][cs]
        on = np.zeros_like(sess["time_since_onset"][cs]) if drop else sess["time_since_onset"][cs]

        def kin(sl):
            return np.concatenate([
                sess["pos_norm"][sl], sess["normals"][sl], sess["vel_norm"][sl], sess["acc_norm"][sl],
                sess["eye_orig_norm"][sl], sess["eye_dir"][sl], sess["head_pos_norm"][sl], sess["head_fwd"][sl],
                sess["ang_vel_norm"][sl], sess["incidence_rad"][sl], sess["is_fixation"][sl],
            ], 1).astype(np.float32)

        ck, fk = kin(cs), kin(fs)
        key = (si, s)
        if not self.is_train and key in self._cloud_cache:
            cloud, bias = self._cloud_cache[key]
            self._cloud_cache.move_to_end(key)
        else:
            cloud, bias = self._foveated_cloud(mesh, sess["pos_mm"][cs], sess["timestamp"][cs])
            if not self.is_train:
                self._cloud_cache[key] = (cloud, bias)
                while len(self._cloud_cache) > self.cloud_cache_size:
                    self._cloud_cache.popitem(last=False)

        fut_foveal = self._future_foveal_pos(mesh, sess["pos_mm"][fs])
        utt = self._window_text(sess, fs)
        has_mask = bool(np.max(sess["speaking_mask"][fs]) > 0.5)
        tgt = (sess["speech_emb"][fs][int(np.where(sess["speaking_mask"][fs, 0] > 0.5)[0][0])]
               if has_mask else np.zeros(self.speech_dim, np.float32))

        return {
            "ctx_x": torch.from_numpy(np.concatenate([ck, sp, sm, on], 1).astype(np.float32)),
            "ctx_kin": torch.from_numpy(ck),
            "fut_kin": torch.from_numpy(fk),
            "fut_pos_norm": torch.from_numpy(sess["pos_norm"][fs]),
            "fut_pos_mm": torch.from_numpy(sess["pos_mm"][fs]),
            "fut_eye_dir": torch.from_numpy(sess["eye_dir"][fs]),
            "fut_head_fwd": torch.from_numpy(sess["head_fwd"][fs]),
            "fut_fixation": torch.from_numpy(sess["is_fixation"][fs, 0]),
            "last_ctx_pos_norm": torch.from_numpy(sess["pos_norm"][mid - 1]),
            "cloud_feats": torch.from_numpy(cloud),
            "log_gaze_bias": torch.from_numpy(bias),
            "mesh_points_norm": torch.from_numpy(mesh["points_norm"]),
            "mesh_normals": torch.from_numpy(mesh["normals"]),
            "fut_foveal_pos_norm": torch.from_numpy(fut_foveal),
            "vessel_radius_mm": torch.tensor(sess["vessel_radius_mm"], dtype=torch.float32),
            "bbox_center": torch.from_numpy(sess["bbox_center"]),
            "has_speech_target": torch.tensor(float(bool(utt) or has_mask), dtype=torch.float32),
            "target_speech_emb": torch.from_numpy(np.asarray(tgt, np.float32)),
            "utterance_text": utt,
            "session_key": sess["session_key"],
            "vessel_base_id": sess["vessel_base_id"],
        }


def collate_gaze_windows(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = ["ctx_x", "ctx_kin", "fut_kin", "fut_pos_norm", "fut_pos_mm", "fut_eye_dir", "fut_head_fwd",
            "fut_fixation", "last_ctx_pos_norm", "cloud_feats", "log_gaze_bias", "mesh_points_norm",
            "mesh_normals", "fut_foveal_pos_norm",
            "vessel_radius_mm", "bbox_center", "has_speech_target", "target_speech_emb"]
    out: Dict[str, Any] = {}
    for k in keys:
        if k not in batch[0]:
            raise KeyError(f"collate: sample missing '{k}'")
        out[k] = torch.stack([b[k] for b in batch], 0)
    texts = [str(b["utterance_text"]).strip() for b in batch]
    out["utterance_text"] = texts
    out["utterance_texts"] = texts
    out["session_key"] = [b["session_key"] for b in batch]
    out["vessel_base_id"] = [b["vessel_base_id"] for b in batch]
    return out