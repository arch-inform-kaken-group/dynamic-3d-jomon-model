import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from config import KinematicsConfig
from processing.metadata import normalize_vessel_id


def format_timestamp(seconds: float) -> str:
    """Formats seconds into MM:SS.ss (or HH:MM:SS.ss if >= 1 hour)."""
    total_sec = max(0.0, float(seconds))
    hours = int(total_sec // 3600)
    minutes = int((total_sec % 3600) // 60)
    secs = total_sec % 60.0
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
    return f"{minutes:02d}:{secs:05.2f}"


def format_utterances_block(payload: Dict[str, Any]) -> Tuple[str, int]:
    """
    Formats transcript utterances into:
      [MM:SS.ss - MM:SS.ss] utterance text
    joined by newlines.
    """
    raw_utts = payload.get("utterances", [])
    if not isinstance(raw_utts, list) or not raw_utts:
        # Fallback if a JSON only has top-level "text"
        fallback_text = str(payload.get("text", "")).strip()
        if fallback_text:
            return f"[00:00.00] {fallback_text}", 1
        return "", 0

    lines: List[str] = []
    for u in raw_utts:
        if not isinstance(u, dict):
            continue
        text = str(u.get("text", "")).strip()
        if not text:
            continue
        start = float(u.get("start", 0.0))
        end = float(u.get("end", start))
        t_str = f"[{format_timestamp(start)}-{format_timestamp(end)}]"
        lines.append(f"{t_str} {text}")

    return "\n".join(lines), len(lines)


def parse_session_and_pottery_from_key(session_key: str) -> Tuple[str, str]:
    """
    Extracts (session_id, pottery_id) from a session_key such as
    '2026_07_07_09_34_40__IN0009(5)' -> ('2026_07_07_09_34_40', 'IN0009(5)').
    """
    if "__" in session_key:
        sess_part, obj_part = session_key.split("__", 1)
        return sess_part.strip(), obj_part.strip()
    return session_key.strip(), "unknown"


def sanitize_filename(name: str) -> str:
    """Keeps vessel IDs clean while stripping illegal path characters."""
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip())
    return cleaned or "unknown"


def resolve_wav_path(
    row: Optional[pd.Series],
    session_key: str,
    session_folder: str,
    pottery_id: str,
    raw_roots: List[Path],
    transcript_payload: Dict[str, Any],
) -> Optional[Path]:
    """Finds the original .wav file across manifest columns, JSON metadata, or raw directories."""
    candidates: List[Path] = []

    # 1. Check manifest columns if present
    if row is not None:
        for col in ("audio_path", "wav_path", "raw_audio_path", "sound_path"):
            if col in row and pd.notna(row[col]) and str(row[col]).strip():
                candidates.append(Path(str(row[col]).strip()))

        # Check alongside raw_gaze_path if present
        if "raw_gaze_path" in row and pd.notna(row["raw_gaze_path"]):
            gaze_p = Path(str(row["raw_gaze_path"]).strip())
            if gaze_p.parent.exists():
                candidates.extend(sorted(gaze_p.parent.glob("*.wav")))

    # 2. Check transcript JSON metadata keys
    for key in ("audio_path", "wav_path", "source_audio", "input_audio"):
        val = transcript_payload.get(key)
        if val:
            candidates.append(Path(str(val).strip()))

    for c in candidates:
        if c.is_file() and c.suffix.lower() == ".wav":
            return c

    # 3. Search raw data roots for matching session_key / session_folder + pottery_id
    pottery_base = normalize_vessel_id(pottery_id)
    for root in raw_roots:
        if not root.exists():
            continue

        # Direct session_key match anywhere under root
        direct_matches = list(root.rglob(f"*{session_key}*.wav"))
        if direct_matches:
            return sorted(direct_matches)[0]

        # Match inside participant session folder
        if session_folder:
            sess_dirs = [d for d in root.rglob(session_folder) if d.is_dir()]
            for s_dir in sess_dirs:
                wavs = sorted(s_dir.rglob("*.wav"))
                # Prefer exact pottery_id or normalized base ID match
                for w in wavs:
                    if pottery_id and pottery_id.lower() in w.stem.lower():
                        return w
                for w in wavs:
                    if pottery_base and pottery_base.lower() in w.stem.lower():
                        return w
                if len(wavs) == 1:
                    return wavs[0]

    return None


def style_excel_workbook(writer: pd.ExcelWriter, df: pd.DataFrame, sheet_name: str = "Transcripts") -> None:
    """Applies clean formatting, wrapped text for multi-line utterances, and column widths."""
    ws = writer.sheets[sheet_name]
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    header_fill = PatternFill(start_color="1F2937", end_color="1F2937", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    zebra_fill = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid")

    for col_idx in range(1, len(df.columns) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 26

    col_widths = {
        "session_number": 16,
        "session_folder": 28,
        "session_key": 34,
        "pottery_id": 18,
        "pottery_base_id": 18,
        "utterance_count": 16,
        "original": 55,
        "editted": 55,
        "audio_rel_path": 36,
        "audio_found": 14,
    }

    for idx, col_name in enumerate(df.columns, start=1):
        col_letter = get_column_letter(idx)
        ws.column_dimensions[col_letter].width = col_widths.get(col_name, 22)

    orig_col_idx = list(df.columns).index("original") + 1
    edit_col_idx = list(df.columns).index("editted") + 1

    for row_idx in range(2, len(df) + 2):
        orig_val = str(ws.cell(row=row_idx, column=orig_col_idx).value or "")
        line_count = max(1, orig_val.count("\n") + 1)
        ws.row_dimensions[row_idx].height = min(420, max(22, line_count * 16 + 6))

        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            if row_idx % 2 == 1:
                cell.fill = zebra_fill
            is_text_col = col_idx in (orig_col_idx, edit_col_idx)
            cell.alignment = Alignment(
                horizontal="left",
                vertical="top",
                wrap_text=is_text_col,
            )


def main() -> None:
    cfg = KinematicsConfig()

    parser = argparse.ArgumentParser(
        description="Export all transcripts into a grouped Excel sheet and organize .wav files into session/pottery_ID.wav."
    )
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--output_xlsx", type=Path, default=Path("exports/transcripts_review.xlsx"))
    parser.add_argument("--output_audio_dir", type=Path, default=Path("exports/audio_by_session"))
    parser.add_argument(
        "--raw_audio_roots",
        nargs="*",
        type=Path,
        default=None,
        help="Optional extra root folders to search for original .wav files.",
    )
    parser.add_argument(
        "--include_silent",
        action="store_true",
        help="Include trials that have 0 utterances in the Excel sheet (default: include all manifest/transcript rows).",
    )
    parser.add_argument(
        "--only_spoken",
        action="store_true",
        help="Only include trials with at least 1 utterance.",
    )
    args = parser.parse_args()

    cfg = KinematicsConfig(dataset_version=args.version)

    raw_roots: List[Path] = []
    if args.raw_audio_roots:
        raw_roots.extend(args.raw_audio_roots)
    for attr in ("raw_root", "data_root", "processed_root"):
        p = getattr(cfg, attr, None)
        if isinstance(p, Path) and p.exists() and p not in raw_roots:
            raw_roots.append(p)
    if Path("data").exists() and Path("data") not in raw_roots:
        raw_roots.append(Path("data"))

    records: List[Dict[str, Any]] = []
    seen_keys = set()

    # Load from manifest first so participant session_folder and vessel_id metadata are preserved
    if cfg.manifest_path.exists():
        manifest_df = pd.read_parquet(cfg.manifest_path)
        for _, row in manifest_df.iterrows():
            session_key = str(row["session_key"]).strip()
            seen_keys.add(session_key)

            parsed_sess, parsed_pottery = parse_session_and_pottery_from_key(session_key)
            session_folder = str(row.get("session_folder", "")).strip() or parsed_sess
            pottery_id = str(row.get("vessel_id", "")).strip() or parsed_pottery
            pottery_base = normalize_vessel_id(str(row.get("vessel_base_id", pottery_id)))

            t_json = cfg.processed_transcript_dir / f"{session_key}_transcript.json"
            payload: Dict[str, Any] = {}
            if t_json.exists():
                with open(t_json, "r", encoding="utf-8") as f:
                    payload = json.load(f)

            formatted_text, utt_count = format_utterances_block(payload)
            if args.only_spoken and utt_count == 0:
                continue

            wav_src = resolve_wav_path(
                row=row,
                session_key=session_key,
                session_folder=session_folder,
                pottery_id=pottery_id,
                raw_roots=raw_roots,
                transcript_payload=payload,
            )

            records.append({
                "session_folder": session_folder,
                "session_key": session_key,
                "pottery_id": pottery_id,
                "pottery_base_id": pottery_base,
                "utterance_count": utt_count,
                "original": formatted_text,
                "editted": formatted_text,
                "wav_src": wav_src,
            })

    # Also pick up any standalone *_transcript.json files not in manifest
    if cfg.processed_transcript_dir.exists():
        for t_json in sorted(cfg.processed_transcript_dir.glob("*_transcript.json")):
            session_key = t_json.name.replace("_transcript.json", "")
            if session_key in seen_keys:
                continue
            with open(t_json, "r", encoding="utf-8") as f:
                payload = json.load(f)

            parsed_sess, parsed_pottery = parse_session_and_pottery_from_key(session_key)
            session_folder = str(payload.get("session_folder", "")).strip() or parsed_sess
            pottery_id = str(payload.get("vessel_id", "")).strip() or parsed_pottery
            pottery_base = normalize_vessel_id(pottery_id)

            formatted_text, utt_count = format_utterances_block(payload)
            if args.only_spoken and utt_count == 0:
                continue

            wav_src = resolve_wav_path(
                row=None,
                session_key=session_key,
                session_folder=session_folder,
                pottery_id=pottery_id,
                raw_roots=raw_roots,
                transcript_payload=payload,
            )

            records.append({
                "session_folder": session_folder,
                "session_key": session_key,
                "pottery_id": pottery_id,
                "pottery_base_id": pottery_base,
                "utterance_count": utt_count,
                "original": formatted_text,
                "editted": formatted_text,
                "wav_src": wav_src,
            })

    if not records:
        raise RuntimeError(
            f"No records found in manifest ({cfg.manifest_path}) or transcript dir ({cfg.processed_transcript_dir})."
        )

    # Sort and group by participant session
    records.sort(key=lambda r: (r["session_folder"], r["session_key"], r["pottery_id"]))
    unique_sessions = sorted({r["session_folder"] for r in records})
    session_to_num = {sess: idx + 1 for idx, sess in enumerate(unique_sessions)}

    args.output_audio_dir.mkdir(parents=True, exist_ok=True)
    args.output_xlsx.parent.mkdir(parents=True, exist_ok=True)

    copied_count = 0
    missing_wav_count = 0
    export_rows: List[Dict[str, Any]] = []

    for rec in records:
        sess_folder = rec["session_folder"]
        sess_num = session_to_num[sess_folder]
        safe_sess_dir = sanitize_filename(sess_folder)
        safe_pottery_name = sanitize_filename(rec["pottery_id"])

        wav_src: Optional[Path] = rec["wav_src"]
        rel_audio_str = ""
        audio_found = False

        if wav_src is not None and wav_src.exists():
            dest_dir = args.output_audio_dir / safe_sess_dir
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / f"{safe_pottery_name}.wav"

            # Avoid overwriting if the same participant viewed the same pottery_ID twice in one session
            if dest_path.exists() and dest_path.resolve() != wav_src.resolve():
                suffix_idx = 2
                while (dest_dir / f"{safe_pottery_name}_{suffix_idx}.wav").exists():
                    suffix_idx += 1
                dest_path = dest_dir / f"{safe_pottery_name}_{suffix_idx}.wav"

            shutil.copy2(wav_src, dest_path)
            rel_audio_str = f"{safe_sess_dir}/{dest_path.name}"
            audio_found = True
            copied_count += 1
        else:
            missing_wav_count += 1

        export_rows.append({
            "session_number": sess_num,
            "session_folder": sess_folder,
            "session_key": rec["session_key"],
            "pottery_id": rec["pottery_id"],
            "pottery_base_id": rec["pottery_base_id"],
            "utterance_count": rec["utterance_count"],
            "original": rec["original"],
            "editted": rec["editted"],
            "audio_rel_path": rel_audio_str,
            "audio_found": audio_found,
        })

    out_df = pd.DataFrame(export_rows)

    with pd.ExcelWriter(args.output_xlsx, engine="openpyxl") as writer:
        out_df.to_excel(writer, sheet_name="Transcripts", index=False)
        style_excel_workbook(writer, out_df, sheet_name="Transcripts")

        # Secondary summary sheet grouped by participant session
        session_summary = (
            out_df.groupby(["session_number", "session_folder"], as_index=False)
            .agg(
                trials=("session_key", "count"),
                spoken_trials=("utterance_count", lambda s: int((s > 0).sum())),
                total_utterances=("utterance_count", "sum"),
                wav_files_copied=("audio_found", "sum"),
            )
        )
        session_summary.to_excel(writer, sheet_name="Sessions_Summary", index=False)

    print("=== Export Complete ===")
    print(f"Participant sessions : {len(unique_sessions)}")
    print(f"Total rows exported  : {len(out_df)}")
    print(f"Excel workbook       : {args.output_xlsx}")
    print(f"Audio root folder    : {args.output_audio_dir} (copied={copied_count}, missing={missing_wav_count})")


if __name__ == "__main__":
    main()