import argparse
import json
from typing import Optional

import numpy as np
import pandas as pd

import processing.transcribe_audio as ta
from config import KinematicsConfig


def pick_single_row(
    manifest_df: pd.DataFrame,
    session_key: Optional[str] = None,
    row_idx: int = 0,
) -> pd.Series:
    if session_key:
        matched = manifest_df[manifest_df["session_key"].astype(str) == session_key]
        if matched.empty:
            raise ValueError(f"session_key={session_key!r} not found in manifest.")
        return matched.iloc[0]
    if row_idx < 0 or row_idx >= len(manifest_df):
        raise IndexError(f"row_idx={row_idx} out of range (manifest rows={len(manifest_df)}).")
    return manifest_df.iloc[row_idx]


def run_single_instance(
    version: str = "v1",
    session_key: Optional[str] = None,
    row_idx: int = 0,
    model_id: Optional[str] = None,
    min_silence_ms: int = 300,
    speech_pad_ms: int = 200,
    max_speech_duration_s: float = 10.0,
    denoise: bool = False,
    write_json: bool = False,
) -> None:
    ta._ensure_cuda12_libs()
    cfg = KinematicsConfig()
    cfg.dataset_version = version

    if not cfg.manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {cfg.manifest_path}")

    manifest_df = pd.read_parquet(cfg.manifest_path)
    row = pick_single_row(manifest_df, session_key=session_key, row_idx=row_idx)

    s_key = str(row["session_key"])
    art_type = str(row.get("artifact_type", "pottery"))
    vessel_id = str(row.get("vessel_id", ""))
    language = getattr(cfg, "asr_language", "ja")
    asr_model_id = model_id or getattr(cfg, "asr_model_id", "Systran/faster-whisper-large-v3")
    device = getattr(cfg, "asr_device", "cuda")
    compute_type = getattr(cfg, "asr_compute_type", "float16")
    beam_size = int(getattr(cfg, "asr_beam_size", 5))

    audio_path = ta.resolve_audio_file(row, cfg.active_raw_dir)
    print("=== Single Instance Pipeline Test ===")
    print(f"session_key : {s_key}")
    print(f"vessel_id   : {vessel_id} ({art_type})")
    print(f"audio_path  : {audio_path}")
    print(f"asr_model   : {asr_model_id} | denoise={denoise}")

    if audio_path is None or not audio_path.exists():
        print("[Warn] No audio file found.")
        return

    wav = ta.load_audio_16k_mono(audio_path, sample_rate=16000)
    if denoise:
        wav = ta.apply_optional_denoise(wav, sample_rate=16000)
    print(
        f"audio_dur   : {wav.size / 16000.0:.2f}s | "
        f"peak={float(np.max(np.abs(wav)) if wav.size else 0.0):.5f} | "
        f"rms={float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) if wav.size else 0.0):.5f}"
    )

    from faster_whisper import WhisperModel

    model = WhisperModel(asr_model_id, device=device, compute_type=compute_type)
    utts = ta.run_asr_on_audio(
        model=model,
        audio_arr=wav,
        language=language,
        beam_size=beam_size,
        min_silence_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
        max_speech_duration_s=max_speech_duration_s,
    )

    print(f"\nSegments ({len(utts)}):")
    for u in utts:
        print(
            f"  [{u['start']:.3f}s - {u['end']:.3f}s] "
            f"(logprob={u['avg_logprob']:.2f}, no_speech={u['no_speech_prob']:.2f}, "
            f"review={u['needs_review']}, status={u['triage_status']}) {u['text']}"
        )

    payload = {
        "session_key": s_key,
        "session_folder": str(row["session_folder"]),
        "artifact_type": art_type,
        "vessel_id": vessel_id,
        "audio_path": str(audio_path),
        "language": language,
        "asr_model": asr_model_id,
        "refiner_model": "",
        "utterances": utts,
    }
    print("\n=== Final Payload JSON ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if write_json:
        out_path = cfg.processed_transcript_dir / f"{s_key}_transcript.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ta.write_validated_json(out_path, payload)
        print(f"\n[Saved] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run transcription pipeline on one instance.")
    parser.add_argument("--version", type=str, default="v1")
    parser.add_argument("--session_key", type=str, default=None)
    parser.add_argument("--row_idx", type=int, default=0)
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument("--min_silence_ms", type=int, default=300)
    parser.add_argument("--speech_pad_ms", type=int, default=200)
    parser.add_argument("--max_speech_duration_s", type=float, default=10.0)
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--write_json", action="store_true")
    args = parser.parse_args()

    run_single_instance(
        version=args.version,
        session_key=args.session_key,
        row_idx=args.row_idx,
        model_id=args.model_id,
        min_silence_ms=args.min_silence_ms,
        speech_pad_ms=args.speech_pad_ms,
        max_speech_duration_s=args.max_speech_duration_s,
        denoise=args.denoise,
        write_json=args.write_json,
    )


if __name__ == "__main__":
    main()