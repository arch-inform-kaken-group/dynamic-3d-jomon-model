import argparse
import json
from pathlib import Path
from faster_whisper import WhisperModel
import pandas as pd
from tqdm import tqdm

from config import KinematicsConfig
from utils.crash_logger import setup_crash_logger


def transcribe_file(
    model: WhisperModel,
    audio_path: Path,
    meta: dict,
) -> dict:
    segments, info = model.transcribe(
        str(audio_path),
        language="ja",
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    utterances = []
    for idx, seg in enumerate(segments):
        utterances.append(
            {
                "id": idx,
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg.text.strip(),
                "verified": False,
                "words": [
                    {
                        "word": w.word,
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "prob": round(float(w.probability), 3),
                    }
                    for w in (seg.words or [])
                ],
            }
        )

    return {
        "session_key": meta["session_key"],
        "hololens_id": meta["hololens_id"],
        "session_folder": meta["session_folder"],
        "artifact_type": meta["artifact_type"],
        "vessel_id": meta["vessel_id"],
        "audio_path": str(audio_path),
        "language": "ja",
        "duration": round(float(info.duration), 3),
        "utterances": utterances,
    }


def main():
    setup_crash_logger(run_name="transcribe_audio")
    cfg = KinematicsConfig()
    parser = argparse.ArgumentParser(description="Batch Japanese ASR using kotoba-whisper-v2.0-faster.")
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument("--model_id", type=str, default=cfg.asr_model_id)
    parser.add_argument("--device", type=str, default=cfg.asr_device)
    parser.add_argument("--compute_type", type=str, default=cfg.asr_compute_type)
    args = parser.parse_args()

    cfg.dataset_version = args.version
    if not cfg.manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {cfg.manifest_path}. Run ingest_gaze.py first.")

    manifest_df = pd.read_parquet(cfg.manifest_path)
    out_dir = cfg.processed_transcript_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = WhisperModel(args.model_id, device=args.device, compute_type=args.compute_type)

    for _, row in tqdm(manifest_df.iterrows(), total=len(manifest_df), desc="Japanese ASR"):
        key = row["session_key"]
        out_json = out_dir / f"{key}_transcript.json"
        if out_json.exists():
            continue

        audio_str = str(row.get("raw_audio_path", ""))
        if not audio_str or not Path(audio_str).exists():
            # Fallback search inside the raw gaze file's parent folder
            gaze_parent = Path(row["raw_gaze_path"]).parent
            cands = sorted(
                p for p in gaze_parent.iterdir()
                if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".mp4"}
            )
            audio_str = str(cands[0]) if cands else ""

        if not audio_str or not Path(audio_str).exists():
            print(f"[Warn] No audio found for {key}")
            continue

        payload = transcribe_file(model, Path(audio_str), meta=row.to_dict())
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()