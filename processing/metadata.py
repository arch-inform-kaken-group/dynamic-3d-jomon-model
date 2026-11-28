import re
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

POTTERY_DICT: Dict[str, str] = {
    "IN0009": "5",
    "NM0154": "42",
    "SK0003": "58",
    "TJ0005": "63",
    "UD0302": "78",
    "UD0411": "83",
}

DOGU_DICT: Dict[str, str] = {
    "NZ0001": "90",
    "SK0035": "91",
}

ASSIGNED_NUMBERS_DICT: Dict[str, str] = {**POTTERY_DICT, **DOGU_DICT}
SESSION_TS_PATTERN = re.compile(r"^\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}$")


def normalize_vessel_id(raw_id: str) -> str:
    return raw_id.split("(")[0].strip().upper()


def format_vessel_id(raw_id: str) -> str:
    if "(" in raw_id and raw_id.endswith(")"):
        return raw_id.strip()
    base = normalize_vessel_id(raw_id)
    if base in ASSIGNED_NUMBERS_DICT:
        return f"{base}({ASSIGNED_NUMBERS_DICT[base]})"
    return raw_id.strip()


def classify_artifact_type(vessel_id: str) -> str:
    base = normalize_vessel_id(vessel_id)
    if base in DOGU_DICT:
        return "dogu"
    if base in POTTERY_DICT:
        return "pottery"
    return "unknown"


def parse_dynamic_session_path(file_path: Path, root_dir: Path) -> Dict:
    """
    Parses paths under:
      <root>/<hololens_folder>/<YYYY_MM_DD_HH_MM_SS>/<artifact_folder>/<gaze_file>
    Also supports <root>/<YYYY_MM_DD_HH_MM_SS>/<artifact_folder>/<gaze_file>.
    """
    try:
        rel_parts = file_path.relative_to(root_dir).parts
    except ValueError:
        rel_parts = file_path.parts

    hololens_id = "HoloLens_Default"
    session_folder = "UNKNOWN"
    vessel_match = "UNKNOWN"

    for idx, part in enumerate(rel_parts[:-1]):
        if SESSION_TS_PATTERN.match(part):
            session_folder = part
            if idx > 0:
                hololens_id = rel_parts[idx - 1]
        base = normalize_vessel_id(part)
        if base in ASSIGNED_NUMBERS_DICT:
            vessel_match = format_vessel_id(part)

    if vessel_match == "UNKNOWN":
        for tok in re.split(r"[_\-/\\]+", file_path.stem):
            base = normalize_vessel_id(tok)
            if base in ASSIGNED_NUMBERS_DICT:
                vessel_match = format_vessel_id(tok)
                break

    artifact_type = classify_artifact_type(vessel_match)
    session_key = f"{hololens_id}__{session_folder}__{vessel_match}"

    return {
        "session_key": session_key,
        "hololens_id": hololens_id,
        "session_folder": session_folder,
        "artifact_type": artifact_type,
        "vessel_id": vessel_match,
        "vessel_base_id": normalize_vessel_id(vessel_match),
        "language": "ja",
    }


def audit_session_folders(root_dir: Path, expected_count: int = 8) -> pd.DataFrame:
    """
    Replicates and extends your folder completeness check across all 3 HoloLens folders:
    identifies completely empty folders (0 items) vs. incomplete sessions (< 8 items).
    """
    records = []
    if not root_dir.exists():
        return pd.DataFrame(records)

    for p in sorted(root_dir.rglob("*")):
        if p.is_dir() and SESSION_TS_PATTERN.match(p.name):
            try:
                rel = p.relative_to(root_dir).parts
                hl_id = rel[0] if len(rel) > 1 else "HoloLens_Default"
            except ValueError:
                hl_id = p.parent.name

            children = [c.name for c in p.iterdir() if c.is_dir()]
            valid_artifacts = [
                format_vessel_id(c)
                for c in children
                if normalize_vessel_id(c) in ASSIGNED_NUMBERS_DICT
            ]
            n_items = len(children)
            if n_items == 0:
                status = "empty"
            elif len(valid_artifacts) < expected_count:
                status = "incomplete"
            else:
                status = "complete"

            records.append(
                {
                    "hololens_id": hl_id,
                    "session_folder": p.name,
                    "folder_path": str(p),
                    "subfolder_count": n_items,
                    "valid_artifact_count": len(valid_artifacts),
                    "is_complete": len(valid_artifacts) >= expected_count,
                    "status": status,
                    "present_artifacts": ",".join(sorted(valid_artifacts)),
                }
            )
    return pd.DataFrame(records)


def filter_sessions(
    manifest_df: pd.DataFrame,
    hololens_ids: Optional[List[str]] = None,
    artifact_type: str = "all",
    vessel_ids: Optional[List[str]] = None,
    session_folders: Optional[List[str]] = None,
    completeness: str = "all",              # "all", "complete_only", "incomplete_only"
    split: str = "all",                     # "all", "train", or "val"
    val_vessel_ids: Optional[List[str]] = None,
    verified_only: bool = False,
    min_duration_sec: float = 0.0,
) -> pd.DataFrame:
    df = manifest_df.copy()
    if df.empty:
        return df

    if hololens_ids:
        df = df[df["hololens_id"].isin(hololens_ids)]

    if artifact_type and artifact_type.lower() not in ("all", "both"):
        df = df[df["artifact_type"].str.lower() == artifact_type.lower()]

    if vessel_ids:
        target_exact = {format_vessel_id(v) for v in vessel_ids}
        target_base = {normalize_vessel_id(v) for v in vessel_ids}
        df = df[df["vessel_id"].isin(target_exact) | df["vessel_base_id"].isin(target_base)]

    if session_folders:
        df = df[df["session_folder"].isin(session_folders)]

    if completeness == "complete_only" and "is_session_complete" in df.columns:
        df = df[df["is_session_complete"] == True]
    elif completeness == "incomplete_only" and "is_session_complete" in df.columns:
        df = df[df["is_session_complete"] == False]

    if split in ("train", "val") and val_vessel_ids:
        val_exact = {format_vessel_id(v) for v in val_vessel_ids}
        val_base = {normalize_vessel_id(v) for v in val_vessel_ids}
        is_val = df["vessel_id"].isin(val_exact) | df["vessel_base_id"].isin(val_base)
        df = df[is_val] if split == "val" else df[~is_val]

    if verified_only and "transcript_verified" in df.columns:
        df = df[df["transcript_verified"] == True]

    if min_duration_sec > 0.0 and "duration_sec" in df.columns:
        df = df[df["duration_sec"] >= min_duration_sec]

    return df.reset_index(drop=True)