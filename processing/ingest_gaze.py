import argparse
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from config import KinematicsConfig
from processing.metadata import (
    audit_session_folders,
    filter_sessions,
    parse_dynamic_session_path,
)
from utils.crash_logger import setup_crash_logger

GAZE_COLUMNS = [
    "x", "y", "z", "timestamp",
    "globalX", "globalY", "globalZ",
    "headX", "headY", "headZ",
    "headForwardX", "headForwardY", "headForwardZ",
    "eyeOriginX", "eyeOriginY", "eyeOriginZ",
    "eyeDirectionX", "eyeDirectionY", "eyeDirectionZ",
    "localHeadX", "localHeadY", "localHeadZ",
    "localHeadForwardX", "localHeadForwardY", "localHeadForwardZ",
    "localEyeOriginX", "localEyeOriginY", "localEyeOriginZ",
    "localEyeDirX", "localEyeDirY", "localEyeDirZ",
]


def load_and_clean_gaze_tsv(tsv_path: Path) -> pd.DataFrame:
    if tsv_path.stat().st_size == 0:
        return pd.DataFrame(columns=GAZE_COLUMNS)

    df = pd.read_csv(tsv_path, sep=None, engine="python")
    missing = [c for c in GAZE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{tsv_path.name} missing columns: {missing}")

    df = df.dropna(subset=["x", "y", "z", "timestamp"]).copy()
    if df.empty:
        return df

    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    dup_mask = (
        df["timestamp"].diff().abs().fillna(1.0) < 1e-7
    ) & (
        (df[["x", "y", "z"]].diff().abs().sum(axis=1).fillna(1.0)) < 1e-6
    )
    return df.loc[~dup_mask].reset_index(drop=True)


def _smooth_contiguous_segments(
    xyz: np.ndarray,
    is_dropout: np.ndarray,
    window: int,
    polyorder: int,
) -> np.ndarray:
    out = xyz.copy()
    if window < 3 or window % 2 == 0:
        return out

    seg_ids = np.cumsum(is_dropout)
    for seg_id in np.unique(seg_ids):
        idx = np.where(seg_ids == seg_id)[0]
        if len(idx) >= window:
            out[idx] = savgol_filter(xyz[idx], window_length=window, polyorder=polyorder, axis=0)
    return out


def compute_kinematics(
    df: pd.DataFrame,
    savgol_window: int = 5,
    savgol_polyorder: int = 2,
    fixation_thresh_deg_s: float = 30.0,
    dropout_gap_sec: float = 0.10,
) -> pd.DataFrame:
    t = df["timestamp"].to_numpy(dtype=np.float64)
    dt = np.diff(t, prepend=t[0])
    dt[0] = np.median(dt[1:]) if len(dt) > 1 else (1.0 / 30.0)
    dt = np.maximum(dt, 1e-5)
    is_dropout = dt > dropout_gap_sec

    hit_xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    eye_orig = df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float64)
    eye_dir = df[["localEyeDirX", "localEyeDirY", "localEyeDirZ"]].to_numpy(dtype=np.float64)
    eye_dir_norm = eye_dir / (np.linalg.norm(eye_dir, axis=1, keepdims=True) + 1e-8)

    hit_smooth = _smooth_contiguous_segments(hit_xyz, is_dropout, savgol_window, savgol_polyorder)

    vel_vec = np.diff(hit_smooth, axis=0, prepend=hit_smooth[[0]]) / dt[:, None]
    vel_vec[0] = 0.0
    vel_vec[is_dropout] = 0.0
    speed_mm_s = np.linalg.norm(vel_vec, axis=1)

    acc_vec = np.diff(vel_vec, axis=0, prepend=vel_vec[[0]]) / dt[:, None]
    acc_vec[0] = 0.0
    acc_vec[is_dropout] = 0.0
    accel_mm_s2 = np.linalg.norm(acc_vec, axis=1)

    cos_sim = np.sum(eye_dir_norm * np.vstack([eye_dir_norm[0], eye_dir_norm[:-1]]), axis=1)
    ang_rad = np.arccos(np.clip(cos_sim, -1.0, 1.0))
    ang_vel_deg_s = np.degrees(ang_rad) / dt
    ang_vel_deg_s[0] = 0.0
    ang_vel_deg_s[is_dropout] = 0.0

    ray_vec = hit_xyz - eye_orig
    view_dist_mm = np.linalg.norm(ray_vec, axis=1)
    ray_unit = ray_vec / (view_dist_mm[:, None] + 1e-8)
    ray_align_cos = np.sum(ray_unit * eye_dir_norm, axis=1)

    out = df.copy()
    out["dt"] = dt
    out["is_dropout"] = is_dropout
    out["x_smooth"] = hit_smooth[:, 0]
    out["y_smooth"] = hit_smooth[:, 1]
    out["z_smooth"] = hit_smooth[:, 2]
    out["vx_mm_s"] = vel_vec[:, 0]
    out["vy_mm_s"] = vel_vec[:, 1]
    out["vz_mm_s"] = vel_vec[:, 2]
    out["speed_mm_s"] = speed_mm_s
    out["accel_mm_s2"] = accel_mm_s2
    out["ang_vel_deg_s"] = ang_vel_deg_s
    out["is_fixation"] = (~is_dropout) & (ang_vel_deg_s < fixation_thresh_deg_s)
    out["view_dist_mm"] = view_dist_mm
    out["ray_align_cos"] = ray_align_cos
    return out


def _find_companion_audio(artifact_dir: Path) -> Optional[str]:
    for ext in ("*.wav", "*.mp3", "*.m4a", "*.mp4"):
        matches = sorted(artifact_dir.glob(ext))
        if matches:
            return str(matches[0])
    return None


def main():
    setup_crash_logger(run_name="ingest_gaze")
    cfg = KinematicsConfig()
    parser = argparse.ArgumentParser(description="Ingest dynamic 3D Jōmon gaze logs (v1/v2/raw).")
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--input_dir", type=Path, default=None)
    parser.add_argument("--artifact_type", type=str, default="all", choices=["pottery", "dogu", "all"])
    parser.add_argument("--vessel_ids", nargs="*", default=None)
    parser.add_argument("--hololens_ids", nargs="*", default=None)
    parser.add_argument("--complete_only", action="store_true", help="Exclude sessions with < 8 artifacts (v2 behavior)")
    args = parser.parse_args()

    cfg.dataset_version = args.version
    input_dir = args.input_dir or cfg.active_raw_dir
    output_dir = cfg.processed_traj_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit all session timestamp folders across the 3 HoloLens folders
    audit_df = audit_session_folders(input_dir, expected_count=cfg.expected_artifacts_per_session)
    cfg.folder_audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_parquet(cfg.folder_audit_path, index=False)

    incomplete_lookup = {}
    if not audit_df.empty:
        for _, r in audit_df.iterrows():
            incomplete_lookup[(r["hololens_id"], r["session_folder"])] = (
                bool(r["is_complete"]),
                int(r["valid_artifact_count"]),
            )
        inc_rows = audit_df[~audit_df["is_complete"]]
        print(f"[Folder Audit] Found {len(audit_df)} session folders in {input_dir} ({len(inc_rows)} incomplete/empty):")
        for _, r in inc_rows.iterrows():
            print(f"  - {r['hololens_id']} / {r['session_folder']} | items={r['subfolder_count']} ({r['status']})")

    # 2. Discover gaze files (supports pointcloud.csv, gaze.tsv, or any 31-col TSV/CSV)
    raw_files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".tsv", ".txt", ".csv"}
        and not p.name.lower().startswith("qa")
    )

    candidate_rows = []
    for f in raw_files:
        meta = parse_dynamic_session_path(f, root_dir=input_dir)
        is_comp, art_cnt = incomplete_lookup.get((meta["hololens_id"], meta["session_folder"]), (True, 8))
        meta["is_session_complete"] = is_comp
        meta["session_artifact_count"] = art_cnt
        meta["raw_gaze_path"] = str(f)
        meta["raw_audio_path"] = _find_companion_audio(f.parent) or ""
        candidate_rows.append(meta)

    manifest_candidates = pd.DataFrame(candidate_rows)
    if manifest_candidates.empty:
        print(f"[Error] No gaze files found under {input_dir}")
        return

    filtered_df = filter_sessions(
        manifest_candidates,
        hololens_ids=args.hololens_ids,
        artifact_type=args.artifact_type,
        vessel_ids=args.vessel_ids,
        completeness="complete_only" if args.complete_only else "all",
    )

    manifest_records = []
    for _, row in filtered_df.iterrows():
        f = Path(row["raw_gaze_path"])
        try:
            df_clean = load_and_clean_gaze_tsv(f)
            if len(df_clean) < 5:
                print(f"[Skip] Empty or <5 frames: {row['session_key']}")
                continue

            df_kin = compute_kinematics(
                df_clean,
                savgol_window=cfg.savgol_window,
                savgol_polyorder=cfg.savgol_polyorder,
                fixation_thresh_deg_s=cfg.fixation_ang_vel_thresh_deg_s,
                dropout_gap_sec=cfg.dropout_gap_sec,
            )
            out_path = output_dir / f"{row['session_key']}.parquet"
            df_kin.to_parquet(out_path, index=False)

            rec = row.to_dict()
            rec["traj_parquet_path"] = str(out_path)
            rec["num_frames"] = int(len(df_kin))
            rec["duration_sec"] = round(float(df_kin["timestamp"].max()), 3)
            rec["fixation_ratio"] = round(float(df_kin["is_fixation"].mean()), 4)
            rec["mean_speed_mm_s"] = round(float(df_kin["speed_mm_s"].mean()), 2)
            manifest_records.append(rec)
            print(
                f"[Ingested] {row['hololens_id']} | {row['session_folder']} | "
                f"{row['artifact_type']}:{row['vessel_id']} -> {len(df_kin)} frames ({rec['duration_sec']}s)"
            )
        except Exception as e:
            print(f"[Skip/Err] {f}: {e}")

    if manifest_records:
        cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(manifest_records).to_parquet(cfg.manifest_path, index=False)
        print(f"[Manifest] Saved {len(manifest_records)} artifact instances to {cfg.manifest_path}")


if __name__ == "__main__":
    main()