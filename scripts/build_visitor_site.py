import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd

from config import KinematicsConfig
from dashboard.geometry_view import apply_up_axis_transform
from dashboard.visitor_view import MCADAMS_COEF, anonymize_voice_mcadams
from processing.geometry_align import resolve_mesh_path
from processing.metadata import parse_dynamic_session_path

FULL_MESH_FACE_CAP = 100_000_000


def _srgb_hex_to_linear_rgb_flat(hex_colors: List[str], n_verts: int) -> List[float]:
    """Converts per-vertex sRGB #rrggbb hex strings into a flat linear RGB float list."""
    if n_verts <= 0:
        return []
    if not hex_colors or len(hex_colors) != n_verts:
        c_lin = ((np.array([0xA8, 0x95, 0x7E], dtype=np.float32) / 255.0 + 0.055) / 1.055) ** 2.4
        return np.tile(np.round(c_lin, 4), n_verts).tolist()

    arr = np.empty((n_verts, 3), dtype=np.float32)
    for i, h in enumerate(hex_colors):
        s = h.lstrip("#")
        if len(s) == 6:
            arr[i, 0] = int(s[0:2], 16)
            arr[i, 1] = int(s[2:4], 16)
            arr[i, 2] = int(s[4:6], 16)
        else:
            arr[i] = [0xA8, 0x95, 0x7E]

    srgb = arr / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )
    return np.round(linear, 4).ravel().tolist()


def _compute_audio_peaks(audio_path: str, max_bins: int = 300) -> List[float]:
    """Computes normalized peak amplitudes across time bins for waveform display."""
    if not audio_path:
        return []
    p = Path(audio_path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    try:
        import soundfile as sf

        data, _ = sf.read(str(p), always_2d=False)
        samples = np.asarray(data, dtype=np.float32)
        if samples.ndim > 1:
            samples = np.mean(np.abs(samples), axis=1)
        else:
            samples = np.abs(samples)
        if samples.size == 0:
            return []
        bins = min(max_bins, samples.size)
        trimmed = samples[: (samples.size // bins) * bins] if samples.size >= bins else samples
        chunks = np.array_split(trimmed, bins)
        peaks = np.array([float(np.max(c)) if c.size > 0 else 0.0 for c in chunks], dtype=np.float32)
        max_p = float(np.max(peaks))
        if max_p > 1e-8:
            peaks = peaks / max_p
        return np.round(peaks, 3).tolist()
    except Exception:
        return []


def _mesh_colors_to_hex(mesh_obj: Any, n_verts: int) -> List[str]:
    """Extracts per-vertex sRGB hex colors from a trimesh object if present."""
    default_hex = ["#a8957e"] * n_verts
    if n_verts == 0 or mesh_obj is None or not hasattr(mesh_obj, "visual"):
        return default_hex

    vis = mesh_obj.visual
    try:
        if getattr(vis, "kind", None) == "vertex" and hasattr(vis, "vertex_colors") and len(vis.vertex_colors) == n_verts:
            rgba = np.asarray(vis.vertex_colors, dtype=np.uint8)[:, :3]
            return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgba]
        if getattr(vis, "kind", None) == "texture" and hasattr(vis, "to_color"):
            color_vis = vis.to_color()
            if hasattr(color_vis, "vertex_colors") and len(color_vis.vertex_colors) == n_verts:
                rgba = np.asarray(color_vis.vertex_colors, dtype=np.uint8)[:, :3]
                return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgba]
    except Exception:
        pass
    return default_hex


def _wav_to_ogg(wav_path: Path, out_dir: Path, stem: str) -> str:
    """Converts an anonymized WAV file directly to 48 kHz OGG Opus (with WAV fallback)."""
    ogg_path = out_dir / f"{stem}.ogg"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(wav_path),
            "-ar", "48000", "-ac", "1", "-c:a", "libopus", "-b:a", "64k",
            str(ogg_path),
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and ogg_path.exists() and ogg_path.stat().st_size > 0:
            return f"audio/{ogg_path.name}"

    fallback_wav = out_dir / f"{stem}.wav"
    if wav_path.resolve() != fallback_wav.resolve():
        shutil.copy2(wav_path, fallback_wav)
    return f"audio/{fallback_wav.name}"


def _process_one_audio(task: tuple[str, str, str, str]) -> tuple[str, str, List[float]]:
    session_key, raw_audio_str, tmp_wav_str, audio_out_dir_str = task
    in_p = Path(raw_audio_str)
    if not raw_audio_str or not in_p.exists():
        return session_key, "", []

    tmp_wav = Path(tmp_wav_str)
    if not tmp_wav.exists():
        anonymize_voice_mcadams(in_p, tmp_wav, mcadams=MCADAMS_COEF)

    rel_audio = _wav_to_ogg(tmp_wav, Path(audio_out_dir_str), f"{session_key}_anon")
    peaks = _compute_audio_peaks(str(tmp_wav), max_bins=300)
    return session_key, rel_audio, peaks


def _export_vessel_mesh(mesh_path: Path, out_path: Path) -> Dict[str, Any]:
    """Exports the full-resolution mesh (and unrolled texture if present) without Streamlit context."""
    import trimesh
    from dashboard.replay_view import extract_unrolled_textured_mesh

    loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        mesh_obj = trimesh.util.concatenate(meshes) if meshes else trimesh.Trimesh()
    else:
        mesh_obj = loaded

    verts = np.asarray(getattr(mesh_obj, "vertices", []), dtype=np.float32)
    faces = np.asarray(getattr(mesh_obj, "faces", []), dtype=np.int32)
    vcolors = _mesh_colors_to_hex(mesh_obj, len(verts))

    verts = apply_up_axis_transform(verts, upright_z_up=True)

    if len(verts) > 0:
        center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
        radius = max(float(np.linalg.norm(verts - center, axis=1).max()), 1.0)
        v_rel = verts - center
    else:
        center = np.zeros(3, dtype=np.float32)
        radius = 50.0
        v_rel = verts

    unrolled = extract_unrolled_textured_mesh(str(mesh_path), upright_z_up=True, max_faces=None)
    unrolled_pos_rel = []
    unrolled_uv = []
    tex_png_b64 = ""
    if unrolled and unrolled.get("unrolledPos") and unrolled.get("unrolledUv") and unrolled.get("texPngB64"):
        u_arr = np.asarray(unrolled["unrolledPos"], dtype=np.float32) - center
        unrolled_pos_rel = np.round(u_arr, 2).tolist()
        unrolled_uv = unrolled["unrolledUv"]
        tex_png_b64 = str(unrolled["texPngB64"])

    payload = {
        "meshCenter": np.round(center, 2).tolist(),
        "meshRadius": round(radius, 2),
        "verts": np.round(v_rel, 2).tolist(),
        "faces": faces.tolist() if len(faces) > 0 else [],
        "linRgbFlat": _srgb_hex_to_linear_rgb_flat(vcolors, len(v_rel)),
        "unrolledPos": unrolled_pos_rel,
        "unrolledUv": unrolled_uv,
        "texPngB64": tex_png_b64,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return {"meshCenter": payload["meshCenter"], "meshRadius": payload["meshRadius"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute full-size static visitor gallery bundle.")
    parser.add_argument("--version", default="v1", choices=["v1", "v2", "raw"])
    parser.add_argument("--out_dir", default="visitor_site")
    parser.add_argument("--target_hz", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verified_only", action="store_true")
    args = parser.parse_args()

    cfg = KinematicsConfig(dataset_version=args.version)
    out_dir = Path(args.out_dir)
    meshes_dir = out_dir / "meshes"
    sessions_dir = out_dir / "sessions"
    audio_dir = out_dir / "audio"
    tmp_wav_dir = cfg.processed_root / "anon_visitor_audio"
    for d in (out_dir, meshes_dir, sessions_dir, audio_dir, tmp_wav_dir):
        d.mkdir(parents=True, exist_ok=True)

    if cfg.manifest_path.exists():
        manifest_df = pd.read_parquet(cfg.manifest_path)
    else:
        rows = [
            {**parse_dynamic_session_path(p, root_dir=cfg.processed_traj_dir), "traj_parquet_path": str(p)}
            for p in sorted(cfg.processed_traj_dir.glob("*.parquet"))
        ]
        manifest_df = pd.DataFrame(rows)

    if manifest_df.empty:
        print("No sessions found.")
        return

    vessel_meta: Dict[str, Dict[str, Any]] = {}
    for vessel_id, grp in manifest_df.groupby("vessel_id"):
        row0 = grp.iloc[0]
        m_path = resolve_mesh_path(
            cfg.raw_mesh_dir,
            str(vessel_id),
            str(row0.get("vessel_base_id", str(vessel_id).split("(")[0])),
            raw_gaze_path=str(row0.get("raw_gaze_path", "")),
        )
        safe_vid = "".join(ch if ch.isalnum() else "_" for ch in str(vessel_id))
        if m_path and m_path.exists():
            info = _export_vessel_mesh(m_path, meshes_dir / f"{safe_vid}.json")
            vessel_meta[str(vessel_id)] = {
                "meshFile": f"meshes/{safe_vid}.json",
                "meshCenter": info["meshCenter"],
                "meshRadius": info["meshRadius"],
                "artifactType": str(row0.get("artifact_type", "pottery")),
            }
        else:
            vessel_meta[str(vessel_id)] = {
                "meshFile": "",
                "meshCenter": [0.0, 0.0, 0.0],
                "meshRadius": 50.0,
                "artifactType": str(row0.get("artifact_type", "pottery")),
            }

    audio_tasks = []
    for _, row in manifest_df.iterrows():
        s_key = str(row["session_key"])
        raw_ap = str(row.get("raw_audio_path", "") or "")
        tmp_wav = tmp_wav_dir / f"{s_key}_anon_mcadams.wav"
        audio_tasks.append((s_key, raw_ap, str(tmp_wav), str(audio_dir)))

    audio_results: Dict[str, tuple[str, List[float]]] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_process_one_audio, t) for t in audio_tasks]
        for fut in as_completed(futs):
            s_key, rel_audio, peaks = fut.result()
            audio_results[s_key] = (rel_audio, peaks)

    manifest_entries = []
    for _, row in manifest_df.iterrows():
        s_key = str(row["session_key"])
        v_id = str(row["vessel_id"])
        tx_path = cfg.processed_transcript_dir / f"{s_key}_transcript.json"
        utts: List[Dict[str, Any]] = []
        if tx_path.exists():
            with open(tx_path, "r", encoding="utf-8") as f:
                tx = json.load(f)
            raw_utts = tx.get("utterances", [])
            if args.verified_only and (not raw_utts or not all(bool(u.get("verified", False)) for u in raw_utts)):
                continue
            utts = [
                {"start": round(float(u["start"]), 2), "end": round(float(u["end"]), 2), "text": str(u.get("text", ""))}
                for u in raw_utts
            ]
        elif args.verified_only:
            continue

        traj_path = Path(str(row["traj_parquet_path"]))
        if not traj_path.exists():
            continue
        df = pd.read_parquet(traj_path)
        if len(df) == 0:
            continue

        step = max(1, int(round(90.0 / args.target_hz)))
        df_sub = df.iloc[::step].reset_index(drop=True)

        x_col = "proj_x" if "proj_x" in df_sub.columns else "x_smooth"
        y_col = "proj_y" if "proj_y" in df_sub.columns else "y_smooth"
        z_col = "proj_z" if "proj_z" in df_sub.columns else "z_smooth"

        pts = apply_up_axis_transform(df_sub[[x_col, y_col, z_col]].to_numpy(dtype=np.float32), True)
        eye = apply_up_axis_transform(
            df_sub[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float32),
            True,
        )
        m_info = vessel_meta[v_id]
        m_center = np.asarray(m_info["meshCenter"], dtype=np.float32)
        m_r = float(m_info["meshRadius"])

        pts_rel = pts - m_center
        eye_rel = eye - m_center
        r_pts = float(np.linalg.norm(pts_rel, axis=1).max()) if len(pts_rel) > 0 else 0.0
        box_r = round(max(max(m_r, min(r_pts, m_r * 1.6)) * 1.2, 20.0), 2)

        rel_audio, peaks = audio_results.get(s_key, ("", []))
        sess_payload = {
            "sessionKey": s_key,
            "vesselId": v_id,
            "boxR": box_r,
            "pts": np.round(pts_rel, 2).tolist(),
            "eyeOrig": np.round(eye_rel, 2).tolist(),
            "ts": np.round(df_sub["timestamp"].to_numpy(dtype=np.float32), 3).tolist(),
            "utterances": utts,
            "audioUrl": rel_audio,
            "waveformPeaks": peaks,
        }
        with open(sessions_dir / f"{s_key}.json", "w", encoding="utf-8") as f:
            json.dump(sess_payload, f, ensure_ascii=False, separators=(",", ":"))

        manifest_entries.append({
            "sessionKey": s_key,
            "sessionFolder": str(row["session_folder"]),
            "vesselId": v_id,
            "artifactType": m_info["artifactType"],
            "durationSec": round(float(row.get("duration_sec", 0.0)), 1),
            "numUtterances": len(utts),
            "sessionFile": f"sessions/{s_key}.json",
        })

    index_payload = {
        "version": args.version,
        "vessels": vessel_meta,
        "sessions": manifest_entries,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(index_payload, f, ensure_ascii=False, indent=2)

    print(f"Exported {len(vessel_meta)} full-size meshes and {len(manifest_entries)} visitor sessions to {out_dir}/")


if __name__ == "__main__":
    main()