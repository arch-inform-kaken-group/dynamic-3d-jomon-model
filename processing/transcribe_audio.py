import argparse
import ctypes
import glob
import json
import os
import re
import site
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import KinematicsConfig
from utils.crash_logger import setup_crash_logger

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".mp4"}

DOMAIN_INITIAL_PROMPT = (
    "縄文土器、火焔型土器、縄文土偶、文様、装飾、突起、把手、口縁部。"
)


def _ensure_cuda12_libs() -> bool:
    """Loads libcublasLt.so.12 before libcublas.so.12 and libcudnn*.so*."""
    lib_dirs: List[str] = []
    for sp in site.getsitepackages():
        lib_dirs.extend(sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib"))))
    wsl_lib = Path("/usr/lib/wsl/lib")
    if wsl_lib.is_dir():
        lib_dirs.append(str(wsl_lib))

    loaded_cublas = False
    ordered_patterns = ["libcublasLt.so.12*", "libcublas.so.12*", "libcudnn*.so*"]
    for pat in ordered_patterns:
        for d in lib_dirs:
            for so_path in sorted(glob.glob(os.path.join(d, pat))):
                try:
                    ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                    if "libcublas.so.12" in os.path.basename(so_path):
                        loaded_cublas = True
                except OSError:
                    pass
    return loaded_cublas


def resolve_audio_file(row: pd.Series, raw_root: Path) -> Optional[Path]:
    stored = str(row.get("raw_audio_path", "")).strip()
    if stored:
        p = Path(stored)
        if p.exists():
            return p
    cand_dirs = [
        raw_root / str(row["session_folder"]) / str(row["vessel_id"]),
        raw_root / str(row["session_folder"]) / str(row.get("vessel_base_id", "")),
    ]
    raw_gaze = str(row.get("raw_gaze_path", "")).strip()
    if raw_gaze:
        cand_dirs.insert(0, Path(raw_gaze).parent)
    for d in cand_dirs:
        if d.exists() and d.is_dir():
            matches = sorted(
                f for f in d.iterdir()
                if f.is_file() and f.suffix.lower() in AUDIO_EXTS
            )
            if matches:
                return matches[0]
    return None


def load_audio_16k_mono(audio_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode audio/video to a contiguous finite 16kHz mono float32 array."""
    arr: Optional[np.ndarray] = None
    try:
        import av

        with av.open(str(audio_path), mode="r") as container:
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
            chunks = []
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            for resampled in resampler.resample(None):
                chunks.append(resampled.to_ndarray().reshape(-1))
            if chunks:
                arr = np.concatenate(chunks).astype(np.float32)
    except Exception:
        arr = None

    if arr is None:
        cmd = [
            "ffmpeg", "-nostdin", "-threads", "0",
            "-i", str(audio_path),
            "-f", "f32le", "-ac", "1", "-acodec", "pcm_f32le",
            "-ar", str(sample_rate), "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True)
        arr = np.frombuffer(proc.stdout, dtype=np.float32)

    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.ascontiguousarray(clean)


def apply_optional_denoise(audio_arr: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Optional stationary noise reduction if `noisereduce` is installed."""
    if audio_arr.size == 0:
        return audio_arr
    try:
        import noisereduce as nr

        reduced = nr.reduce_noise(
            y=audio_arr,
            sr=sample_rate,
            stationary=True,
            prop_decrease=0.75,
        )
        clean = np.nan_to_num(reduced, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return np.ascontiguousarray(clean)
    except ImportError:
        return audio_arr


def normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", "", norm).strip()


def _collapse_excess_repeats(text: str, max_repeats: int = 3) -> str:
    """Collapse repeated n-grams beyond `max_repeats`."""
    s = normalize_text(text)
    if len(s) < 6:
        return s
    for n in range(1, 8):
        pat = re.compile(rf"(.{{{n}}})\1{{{max_repeats},}}")
        s = pat.sub(lambda m: m.group(1) * max_repeats, s)
    return s


def _has_low_prob_word(words: List[Dict[str, Any]], word_prob_thresh: float = 0.25) -> bool:
    return any(float(w.get("probability", 1.0)) < word_prob_thresh for w in words)


def _split_words_by_pause(
    words: List[Dict[str, Any]],
    seg_start: float,
    seg_end: float,
    max_internal_gap_sec: float,
) -> List[Tuple[float, float, List[Dict[str, Any]]]]:
    """Split word sequence into utterances whenever inter-word silence exceeds `max_internal_gap_sec`."""
    if not words:
        return [(seg_start, seg_end, [])]

    groups: List[List[Dict[str, Any]]] = [[words[0]]]
    for w in words[1:]:
        prev_w = groups[-1][-1]
        gap = float(w["start"]) - float(prev_w["end"])
        if gap > max_internal_gap_sec:
            groups.append([w])
        else:
            groups[-1].append(w)

    chunks: List[Tuple[float, float, List[Dict[str, Any]]]] = []
    for idx, grp in enumerate(groups):
        g_start = float(grp[0]["start"]) if idx > 0 else min(seg_start, float(grp[0]["start"]))
        g_end = float(grp[-1]["end"]) if idx < len(groups) - 1 else max(seg_end, float(grp[-1]["end"]))
        chunks.append((round(max(0.0, g_start), 3), round(max(g_start, g_end), 3), grp))
    return chunks


def _rejoin_split_tails(
    utterances: List[Dict[str, Any]],
    max_rejoin_gap_sec: float = 2.5,
) -> List[Dict[str, Any]]:
    """Re-attach short trailing fragments (e.g., split verb endings) to the preceding utterance."""
    if len(utterances) <= 1:
        return utterances

    rejoined: List[Dict[str, Any]] = []
    for utt in utterances:
        if not rejoined:
            rejoined.append(dict(utt))
            continue

        prev = rejoined[-1]
        gap = max(0.0, float(utt["start"]) - float(prev["end"]))
        txt = str(utt["text"])
        plain_len = len(re.sub(r"[。、！？\s]+", "", txt))
        is_short_tail = gap <= max_rejoin_gap_sec and plain_len <= 4 and (
            txt.endswith(("。", "、", "！", "？"))
            or re.match(r"^[えおあいうきけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんーっッ]", txt) is not None
        )

        if is_short_tail:
            prev["end"] = max(float(prev["end"]), float(utt["end"]))
            prev["text"] = _collapse_excess_repeats(f"{prev['text']}{txt}")
            prev["draft_text"] = prev["text"]
            prev["avg_logprob"] = round(
                min(float(prev.get("avg_logprob", 0.0)), float(utt.get("avg_logprob", 0.0))), 4
            )
            prev["no_speech_prob"] = round(
                max(float(prev.get("no_speech_prob", 0.0)), float(utt.get("no_speech_prob", 0.0))), 4
            )
            prev["compression_ratio"] = round(
                max(float(prev.get("compression_ratio", 1.0)), float(utt.get("compression_ratio", 1.0))), 4
            )
            merged_words = list(prev.get("words", [])) + list(utt.get("words", []))
            prev["words"] = merged_words
            prev["needs_review"] = bool(prev.get("needs_review", False) or utt.get("needs_review", False))
            statuses = [
                s for s in dict.fromkeys(
                    str(prev.get("triage_status", "")).split("+") + str(utt.get("triage_status", "")).split("+")
                )
                if s and s != "asr_ok"
            ]
            prev["triage_status"] = "+".join(statuses) if statuses else "asr_ok"
        else:
            rejoined.append(dict(utt))

    for idx, u in enumerate(rejoined):
        u["id"] = idx
    return rejoined


def run_asr_on_audio(
    model,
    audio_arr: np.ndarray,
    language: str = "ja",
    beam_size: int = 5,
    min_silence_ms: int = 300,
    speech_pad_ms: int = 200,
    max_speech_duration_s: float = 10.0,
    no_speech_threshold: float = 0.6,
    log_prob_threshold: float = -1.0,
    compression_ratio_threshold: float = 2.4,
    hallucination_silence_threshold: float = 1.5,
    word_prob_threshold: float = 0.25,
    max_internal_gap_sec: float = 2.0,
    initial_prompt: Optional[str] = DOMAIN_INITIAL_PROMPT,
) -> List[Dict[str, Any]]:
    """
    Transcribe audio with duration-capped Silero VAD, no previous-text carry-over,
    temperature fallback, hallucination silence suppression, pause splitting,
    and word-level QA flags.
    """
    if audio_arr.size == 0:
        return []
    audio_dur = round(float(audio_arr.size) / 16000.0, 3)

    segments, _ = model.transcribe(
        audio_arr,
        language=language,
        beam_size=beam_size,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        compression_ratio_threshold=compression_ratio_threshold,
        log_prob_threshold=log_prob_threshold,
        no_speech_threshold=no_speech_threshold,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
        word_timestamps=True,
        hallucination_silence_threshold=hallucination_silence_threshold,
        vad_filter=True,
        vad_parameters={
            "min_silence_duration_ms": min_silence_ms,
            "speech_pad_ms": speech_pad_ms,
            "max_speech_duration_s": max_speech_duration_s,
        },
    )

    utterances: List[Dict[str, Any]] = []
    prev_end = 0.0
    for seg in segments:
        raw_seg_txt = _collapse_excess_repeats(str(getattr(seg, "text", "")))
        if not raw_seg_txt:
            continue

        s_val = max(0.0, float(getattr(seg, "start", prev_end)), prev_end)
        e_val = max(s_val, float(getattr(seg, "end", s_val)))
        s_val = min(s_val, audio_dur)
        e_val = min(e_val, audio_dur)
        if e_val <= s_val:
            continue

        no_speech_p = float(getattr(seg, "no_speech_prob", 0.0))
        avg_lp = float(getattr(seg, "avg_logprob", 0.0))
        comp_r = float(getattr(seg, "compression_ratio", 1.0))

        words_out: List[Dict[str, Any]] = []
        for w in getattr(seg, "words", None) or []:
            w_txt = normalize_text(str(getattr(w, "word", "")))
            if not w_txt:
                continue
            words_out.append({
                "word": w_txt,
                "start": round(max(0.0, float(getattr(w, "start", s_val))), 3),
                "end": round(max(0.0, float(getattr(w, "end", e_val))), 3),
                "probability": round(float(getattr(w, "probability", 0.0)), 4),
            })

        sub_chunks = _split_words_by_pause(
            words_out,
            seg_start=s_val,
            seg_end=e_val,
            max_internal_gap_sec=max_internal_gap_sec,
        )

        for sub_s, sub_e, sub_words in sub_chunks:
            sub_s = max(sub_s, prev_end)
            sub_e = max(sub_s, sub_e)
            sub_s = min(sub_s, audio_dur)
            sub_e = min(sub_e, audio_dur)
            if sub_e <= sub_s:
                continue

            if len(sub_chunks) == 1 and sub_words:
                sub_txt = raw_seg_txt
            elif sub_words:
                sub_txt = _collapse_excess_repeats("".join(w["word"] for w in sub_words))
            else:
                sub_txt = raw_seg_txt

            if not sub_txt:
                continue

            low_word_prob = _has_low_prob_word(sub_words, word_prob_thresh=word_prob_threshold)
            low_conf = (
                no_speech_p >= no_speech_threshold
                or avg_lp <= log_prob_threshold
                or comp_r >= compression_ratio_threshold
                or low_word_prob
            )

            reasons: List[str] = []
            if no_speech_p >= no_speech_threshold:
                reasons.append("high_no_speech")
            if avg_lp <= log_prob_threshold:
                reasons.append("low_logprob")
            if comp_r >= compression_ratio_threshold:
                reasons.append("high_compression")
            if low_word_prob:
                reasons.append("low_word_prob")

            utterances.append({
                "id": len(utterances),
                "start": round(sub_s, 3),
                "end": round(sub_e, 3),
                "text": sub_txt,
                "draft_text": sub_txt,
                "avg_logprob": round(avg_lp, 4),
                "no_speech_prob": round(no_speech_p, 4),
                "compression_ratio": round(comp_r, 4),
                "needs_review": low_conf,
                "refined_by": "",
                "triage_status": "+".join(reasons) if reasons else "asr_ok",
                "verified": False,
                "words": sub_words,
            })
            prev_end = utterances[-1]["end"]

    return _rejoin_split_tails(utterances, max_rejoin_gap_sec=max(max_internal_gap_sec + 0.5, 2.5))


def validate_payload(payload: Dict[str, Any]) -> Tuple[bool, str]:
    required = {
        "session_key", "session_folder", "artifact_type", "vessel_id",
        "audio_path", "language", "asr_model", "utterances",
    }
    missing = required - set(payload.keys())
    if missing:
        return False, f"missing_keys:{sorted(missing)}"
    utts = payload.get("utterances")
    if not isinstance(utts, list):
        return False, "utterances_not_list"
    prev_end = 0.0
    for idx, u in enumerate(utts):
        if not isinstance(u, dict):
            return False, f"utt_{idx}_not_dict"
        if u.get("id") != idx:
            return False, f"utt_{idx}_id_mismatch"
        if not str(u.get("text", "")).strip():
            return False, f"utt_{idx}_empty_text"
        s = float(u.get("start", -1.0))
        e = float(u.get("end", -1.0))
        if not (np.isfinite(s) and np.isfinite(e)) or s < 0.0 or e < s or s < prev_end - 1e-6:
            return False, f"utt_{idx}_bad_timestamps"
        prev_end = e
    return True, "ok"


def write_validated_json(out_json: Path, payload: Dict[str, Any]) -> bool:
    ok, _ = validate_payload(payload)
    if not ok:
        payload["utterances"] = []
    tmp_path = out_json.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, out_json)
    return ok


def main():
    _ensure_cuda12_libs()
    setup_crash_logger(run_name="transcribe_audio")
    cfg = KinematicsConfig()

    parser = argparse.ArgumentParser(
        description="Japanese ASR pipeline for Jōmon gaze sessions."
    )
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument(
        "--model_id",
        type=str,
        default=getattr(cfg, "asr_model_id", "Systran/faster-whisper-large-v3"),
    )
    parser.add_argument("--device", type=str, default=getattr(cfg, "asr_device", "cuda"))
    parser.add_argument("--compute_type", type=str, default=getattr(cfg, "asr_compute_type", "float16"))
    parser.add_argument("--beam_size", type=int, default=getattr(cfg, "asr_beam_size", 5))
    parser.add_argument("--min_silence_ms", type=int, default=300)
    parser.add_argument("--speech_pad_ms", type=int, default=200)
    parser.add_argument("--max_speech_duration_s", type=float, default=10.0)
    parser.add_argument("--no_speech_threshold", type=float, default=0.6)
    parser.add_argument("--log_prob_threshold", type=float, default=-1.0)
    parser.add_argument("--compression_ratio_threshold", type=float, default=2.4)
    parser.add_argument("--hallucination_silence_threshold", type=float, default=1.5)
    parser.add_argument("--word_prob_threshold", type=float, default=0.25)
    parser.add_argument("--max_internal_gap_sec", type=float, default=2.0)
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg.dataset_version = args.version
    if not cfg.manifest_path.exists():
        print(f"[Error] Manifest not found at {cfg.manifest_path}. Run ingest_gaze.py first.")
        return

    manifest_df = pd.read_parquet(cfg.manifest_path)
    out_dir = cfg.processed_transcript_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    language = getattr(cfg, "asr_language", "ja")

    targets: List[Tuple[pd.Series, Optional[Path]]] = []
    for _, row in manifest_df.iterrows():
        session_key = str(row["session_key"])
        out_json = out_dir / f"{session_key}_transcript.json"
        if out_json.exists() and not args.overwrite:
            continue
        targets.append((row, resolve_audio_file(row, cfg.active_raw_dir)))

    if not targets:
        print("[ASR Done] Nothing to process (all transcripts exist; use --overwrite to regenerate).")
        return

    from faster_whisper import WhisperModel

    print(f"[ASR] Loading {args.model_id} on {args.device} ({args.compute_type})...")
    model = WhisperModel(args.model_id, device=args.device, compute_type=args.compute_type)

    repaired_count = 0
    for row, audio_path in tqdm(targets, total=len(targets), desc="Transcribing"):
        key = str(row["session_key"])
        art_type = str(row.get("artifact_type", "pottery"))
        vessel_id = str(row.get("vessel_id", ""))
        out_json = out_dir / f"{key}_transcript.json"

        if audio_path is None:
            utts = []
        else:
            wav = load_audio_16k_mono(audio_path, sample_rate=16000)
            if args.denoise:
                wav = apply_optional_denoise(wav, sample_rate=16000)
            utts = run_asr_on_audio(
                model=model,
                audio_arr=wav,
                language=language,
                beam_size=args.beam_size,
                min_silence_ms=args.min_silence_ms,
                speech_pad_ms=args.speech_pad_ms,
                max_speech_duration_s=args.max_speech_duration_s,
                no_speech_threshold=args.no_speech_threshold,
                log_prob_threshold=args.log_prob_threshold,
                compression_ratio_threshold=args.compression_ratio_threshold,
                hallucination_silence_threshold=args.hallucination_silence_threshold,
                word_prob_threshold=args.word_prob_threshold,
                max_internal_gap_sec=args.max_internal_gap_sec,
            )

        payload = {
            "session_key": key,
            "session_folder": str(row["session_folder"]),
            "artifact_type": art_type,
            "vessel_id": vessel_id,
            "audio_path": str(audio_path) if audio_path else "",
            "language": language,
            "asr_model": args.model_id,
            "refiner_model": "",
            "utterances": utts,
        }
        if not write_validated_json(out_json, payload):
            repaired_count += 1

    print(f"[Done] Wrote {len(targets)} session transcript files ({repaired_count} needed payload repair).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[Fatal] transcribe_audio failed: {exc}")
        raise