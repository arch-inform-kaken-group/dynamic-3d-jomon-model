#!/usr/bin/env python3
"""
Refine Japanese Jōmon artifact observation transcripts using the Google GenAI SDK
with few-shot examples matched by item ID (vessel_id) across the 8 dataset items.

Usage:
  1. Ensure GEMINI_API_KEY is exported in your environment:
       export GEMINI_API_KEY="your_api_key"

  2. Single-session test:
       uv run python -m processing.gemini_refine_transcripts --version v1 --mode test --model gemini-4-hydrogen

  3. Full pass over all remaining unprocessed sessions:
       uv run python -m processing.gemini_refine_transcripts --version v1 --mode full --model gemini-4-hydrogen
"""

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

# Allow running from either repo root or processing/
REPO_ROOT = Path(__file__).resolve().parent
if not (REPO_ROOT / "config.py").exists() and (REPO_ROOT.parent / "config.py").exists():
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from google import genai
from google.genai import types

from config import KinematicsConfig
from utils.crash_logger import setup_crash_logger

# ---------------------------------------------------------------------------
# Hardcoded session IDs (matches session_folder, session_key, or file stem)
# ---------------------------------------------------------------------------
DEFAULT_EXAMPLE_SESSION_IDS: List[str] = [
    "2026_07_07_09_34_40",
    "2026_07_07_10_56_30",
    "2026_07_07_12_45_00",
]

DEFAULT_PROCESSED_SESSION_IDS: List[str] = [
    "2026_07_07_09_34_40",
    "2026_07_07_09_49_29",
    "2026_07_07_10_17_39",
    "2026_07_07_10_33_19",
    "2026_07_07_10_43_53",
    "2026_07_07_10_56_30",
    "2026_07_07_11_42_59",
    "2026_07_07_12_28_24",
    "2026_07_07_12_30_34",
    "2026_07_07_12_45_00",
]

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".mp4"}

SYSTEM_INSTRUCTION = """You are an expert Japanese transcriptionist and phonetic/domain editor for a 3D Jōmon archaeological artifact (縄文土器・火焔型土器・縄文土偶) mixed-reality gaze and speech dataset.

Your task is to listen carefully to the participant's Japanese audio recording and produce an accurate, clean utterance-level transcript in JSON format.

Strict Rules:
1. Transcribe ONLY the participant's commentary describing the 3D Jōmon artifact. Ignore background operator/experimenter instructions (such as "エンターボタンを押してください", "立ってください", "白いボックス", "お疲れ様でした", "外してください") unless the participant directly responds to them as part of their observation.
2. Fix ASR homophone and domain errors using the actual audio (e.g., 縄文土器, 火焔型土器, 土偶, 突起, 把手, 口縁部, 文様, 縄目, 渦巻き, 鶏冠/とさか, 埴輪, 空洞, 反り腰, 立体, 焦げた, ぐるぐる, トゲトゲ).
3. Keep the participant's natural spoken phrasing and nuance (do not over-formalize casual expressions like 「ちっちゃ」「かわいい」「ぐるぐる」「トゲトゲ」).
4. Provide accurate `start` and `end` timestamps (in seconds, monotonically non-decreasing, `start < end`, `start >= prev_end`) aligned to when the participant actually speaks each utterance.
5. Split utterances cleanly across natural pauses (> ~1.5–2.0s silence) while keeping short trailing verb endings attached to their clause.
6. Preserve `draft_text` from the corresponding input draft utterance when an utterance matches a draft segment (or set `draft_text` equal to `text` for newly recovered utterances missed by Whisper).
7. Set `needs_review` to true ONLY if a word or phrase in the audio is genuinely unintelligible or ambiguous, and provide a concise `triage_status` ("asr_ok" or reason like "low_volume" / "unclear_word").
"""


class RefinedUtterance(BaseModel):
    id: int = Field(description="0-based sequential utterance index")
    start: float = Field(description="Start timestamp in seconds")
    end: float = Field(description="End timestamp in seconds")
    text: str = Field(description="Verified, accurate Japanese transcript text")
    draft_text: str = Field(description="Original ASR draft text if matched, otherwise same as text")
    needs_review: bool = Field(description="True only if audio is genuinely ambiguous/inaudible")
    triage_status: str = Field(description="Status tag, e.g. 'asr_ok' or 'unclear_word'")


class RefinedTranscriptResponse(BaseModel):
    utterances: List[RefinedUtterance]


def normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", "", norm).strip()


def sanitize_tag(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", tag.strip()) or "default"


def record_identifiers(fp: Path, payload: Dict[str, Any]) -> Set[str]:
    """Return candidate IDs for matching against session_key, folder, vessel_id, or filename."""
    stem = fp.stem
    if stem.endswith("_transcript"):
        stem = stem[: -len("_transcript")]
    vals = {
        str(payload.get("session_key", "")).strip(),
        str(payload.get("session_folder", "")).strip(),
        str(payload.get("vessel_id", "")).strip(),
        fp.name,
        fp.stem,
        stem,
    }
    return {v for v in vals if v}


def matches_any_id(fp: Path, payload: Dict[str, Any], id_set: Set[str]) -> bool:
    if not id_set:
        return False
    return bool(record_identifiers(fp, payload) & id_set)


def resolve_session_audio_path(payload: Dict[str, Any], raw_root: Optional[Path] = None) -> Optional[Path]:
    stored = str(payload.get("audio_path", "")).strip()
    if stored:
        p = Path(stored)
        if p.is_file():
            return p
    if raw_root is not None:
        folder = str(payload.get("session_folder", "")).strip()
        vessel = str(payload.get("vessel_id", "")).strip()
        if folder and vessel:
            cand_dir = raw_root / folder / vessel
            if cand_dir.is_dir():
                matches = sorted(
                    f for f in cand_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in AUDIO_EXTS
                )
                if matches:
                    return matches[0]
    return None


def is_session_processed(
    fp: Path,
    payload: Dict[str, Any],
    explicit_processed_ids: Optional[Set[str]] = None,
) -> bool:
    """Detect whether a transcript JSON is in explicit_processed_ids or already refined/verified."""
    if explicit_processed_ids and matches_any_id(fp, payload, explicit_processed_ids):
        return True
    if str(payload.get("refiner_model", "")).strip():
        return True
    utts = payload.get("utterances") or []
    if not utts:
        return False
    return any(
        bool(u.get("verified", False)) or bool(str(u.get("refined_by", "")).strip())
        for u in utts
    )


def compact_example_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Strip heavy per-word arrays from few-shot examples to keep cached context lean."""
    compact_utts = []
    for u in payload.get("utterances") or []:
        compact_utts.append({
            "id": int(u.get("id", len(compact_utts))),
            "start": round(float(u.get("start", 0.0)), 3),
            "end": round(float(u.get("end", 0.0)), 3),
            "text": str(u.get("text", "")),
            "draft_text": str(u.get("draft_text", u.get("text", ""))),
            "needs_review": bool(u.get("needs_review", False)),
            "triage_status": str(u.get("triage_status", "asr_ok")),
        })
    return {
        "session_key": payload.get("session_key", ""),
        "artifact_type": payload.get("artifact_type", "pottery"),
        "vessel_id": payload.get("vessel_id", ""),
        "language": payload.get("language", "ja"),
        "utterances": compact_utts,
    }


def upload_audio_and_wait(client: genai.Client, audio_path: Path) -> types.File:
    """Upload audio via Files API and poll until ACTIVE."""
    uploaded = client.files.upload(file=str(audio_path))
    while getattr(uploaded.state, "name", str(uploaded.state)) == "PROCESSING":
        time.sleep(1.5)
        uploaded = client.files.get(name=uploaded.name)
    state_name = getattr(uploaded.state, "name", str(uploaded.state))
    if state_name != "ACTIVE":
        raise RuntimeError(f"File upload failed for {audio_path}: state={state_name}")
    return uploaded


def get_or_create_fewshot_cache(
    client: genai.Client,
    model_name: str,
    group_tag: str,
    example_records: List[Tuple[Path, Dict[str, Any], Path]],
    cache_state_path: Path,
    ttl_seconds: int = 7200,
) -> Tuple[Optional[str], List[types.Content], List[str]]:
    """
    Create or reuse a Gemini Context Cache holding verified (audio + JSON) examples for a group/item.
    Returns (cache_name, fallback_contents, uploaded_file_names).
    """
    example_keys = [rec[1]["session_key"] for rec in example_records]

    if cache_state_path.exists():
        try:
            saved = json.loads(cache_state_path.read_text(encoding="utf-8"))
            if (
                saved.get("model") == model_name
                and saved.get("group_tag") == group_tag
                and saved.get("example_keys") == example_keys
                and saved.get("cache_name")
            ):
                cache_obj = client.caches.get(name=saved["cache_name"])
                client.caches.update(
                    name=cache_obj.name,
                    config=types.UpdateCachedContentConfig(ttl=f"{ttl_seconds}s"),
                )
                print(f"[Cache:{group_tag}] Reusing active context cache: {cache_obj.name}")
                return cache_obj.name, [], []
        except Exception as exc:
            print(f"[Cache:{group_tag}] Existing cache expired or unavailable ({exc}); rebuilding...")

    print(f"[Cache:{group_tag}] Uploading {len(example_records)} verified few-shot audio files...")
    contents: List[types.Content] = []
    uploaded_names: List[str] = []

    for idx, (_, payload, audio_path) in enumerate(example_records, start=1):
        uploaded_file = upload_audio_and_wait(client, audio_path)
        uploaded_names.append(uploaded_file.name)

        ex_in = {
            "session_key": payload.get("session_key", ""),
            "artifact_type": payload.get("artifact_type", "pottery"),
            "vessel_id": payload.get("vessel_id", ""),
            "draft_utterances": [
                {
                    "id": u.get("id"),
                    "start": u.get("start"),
                    "end": u.get("end"),
                    "draft_text": u.get("draft_text", u.get("text", "")),
                }
                for u in (payload.get("utterances") or [])
            ],
        }
        ex_out = {"utterances": compact_example_payload(payload)["utterances"]}

        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_uri(
                        file_uri=uploaded_file.uri,
                        mime_type=uploaded_file.mime_type or "audio/wav",
                    ),
                    types.Part.from_text(
                        text=(
                            f"Example {idx} Input Metadata & Whisper Draft:\n"
                            f"{json.dumps(ex_in, ensure_ascii=False, indent=2)}"
                        )
                    ),
                ],
            )
        )
        contents.append(
            types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text=json.dumps(ex_out, ensure_ascii=False, indent=2)
                    )
                ],
            )
        )

    try:
        cache = client.caches.create(
            model=model_name,
            config=types.CreateCachedContentConfig(
                display_name=f"jomon_asr_fewshot_{sanitize_tag(group_tag)}",
                system_instruction=SYSTEM_INSTRUCTION,
                contents=contents,
                ttl=f"{ttl_seconds}s",
            ),
        )
        cache_state_path.write_text(
            json.dumps(
                {
                    "cache_name": cache.name,
                    "model": model_name,
                    "group_tag": group_tag,
                    "example_keys": example_keys,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        usage = getattr(cache, "usage_metadata", None)
        tok_cnt = getattr(usage, "total_token_count", "unknown")
        print(f"[Cache:{group_tag}] Created context cache {cache.name} (cached_tokens={tok_cnt}, ttl={ttl_seconds}s)")
        return cache.name, [], uploaded_names
    except Exception as exc:
        print(f"[Cache:{group_tag} Warning] Explicit cache creation skipped ({exc}); using direct uploaded file handles.")
        return None, contents, uploaded_names


def match_whisper_metadata(
    item_id: Optional[int],
    new_start: float,
    new_end: float,
    orig_utts: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Find matching original Whisper utterance by overlap or ID to preserve acoustic metrics/words."""
    best_u: Optional[Dict[str, Any]] = None
    best_overlap = 0.0
    for u in orig_utts:
        os_ = float(u.get("start", 0.0))
        oe_ = float(u.get("end", 0.0))
        overlap = max(0.0, min(new_end, oe_) - max(new_start, os_))
        if overlap > best_overlap:
            best_overlap = overlap
            best_u = u
    if best_u is not None:
        return best_u
    if item_id is not None:
        for u in orig_utts:
            if u.get("id") == item_id:
                return u
    return None


def merge_and_validate_utterances(
    refined_raw: List[Dict[str, Any]],
    orig_payload: Dict[str, Any],
    refiner_model: str,
    mark_verified: bool = False,
) -> List[Dict[str, Any]]:
    """Sanitize timestamps/IDs and merge Gemini refined utterances back into the full schema."""
    orig_utts = orig_payload.get("utterances") or []
    default_lp = float(orig_utts[0].get("avg_logprob", -0.3)) if orig_utts else 0.0
    default_nsp = float(orig_utts[0].get("no_speech_prob", 0.1)) if orig_utts else 0.0
    default_cr = float(orig_utts[0].get("compression_ratio", 1.2)) if orig_utts else 1.0

    cleaned: List[Dict[str, Any]] = []
    prev_end = 0.0

    for item in sorted(refined_raw, key=lambda x: float(x.get("start", 0.0))):
        txt = normalize_text(str(item.get("text", "")))
        if not txt:
            continue

        s = max(prev_end, round(float(item.get("start", prev_end)), 3))
        e = max(s + 0.05, round(float(item.get("end", s + 0.2)), 3))
        item_id = item.get("id")

        matched = match_whisper_metadata(item_id, s, e, orig_utts)
        orig_draft = str(matched.get("draft_text", matched.get("text", ""))) if matched else ""
        model_draft = normalize_text(str(item.get("draft_text", "")))
        draft_txt = orig_draft if orig_draft else (model_draft if model_draft else txt)

        words: List[Dict[str, Any]] = []
        if matched and isinstance(matched.get("words"), list):
            for w in matched["words"]:
                ws = float(w.get("start", 0.0))
                we = float(w.get("end", ws))
                mid = 0.5 * (ws + we)
                if s - 0.25 <= mid <= e + 0.25:
                    words.append(w)

        needs_rev = bool(item.get("needs_review", False))
        triage = str(item.get("triage_status", "")).strip() or ("needs_review" if needs_rev else "asr_ok")

        cleaned.append({
            "id": len(cleaned),
            "start": s,
            "end": e,
            "text": txt,
            "draft_text": draft_txt,
            "avg_logprob": round(float(matched.get("avg_logprob", default_lp)), 4) if matched else round(default_lp, 4),
            "no_speech_prob": round(float(matched.get("no_speech_prob", default_nsp)), 4) if matched else round(default_nsp, 4),
            "compression_ratio": round(float(matched.get("compression_ratio", default_cr)), 4) if matched else round(default_cr, 4),
            "needs_review": needs_rev,
            "refined_by": refiner_model,
            "triage_status": triage,
            "verified": bool(mark_verified),
            "words": words,
        })
        prev_end = e

    return cleaned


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
        if u.get("id") != idx:
            return False, f"utt_{idx}_id_mismatch"
        if not str(u.get("text", "")).strip():
            return False, f"utt_{idx}_empty_text"
        s = float(u.get("start", -1.0))
        e = float(u.get("end", -1.0))
        if s < 0.0 or e < s or s < prev_end - 1e-6:
            return False, f"utt_{idx}_bad_timestamps"
        prev_end = e
    return True, "ok"


def atomic_write_json(out_path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, out_path)


def refine_single_session(
    client: genai.Client,
    model_name: str,
    transcript_path: Path,
    payload: Dict[str, Any],
    audio_path: Path,
    cache_name: Optional[str],
    fallback_contents: List[types.Content],
    mark_verified: bool = False,
    max_retries: int = 3,
) -> Dict[str, Any]:
    if not audio_path.is_file():
        raise FileNotFoundError(f"Target audio not found for {payload.get('session_key')}: {audio_path}")

    uploaded_target = upload_audio_and_wait(client, audio_path)

    target_in = {
        "session_key": payload.get("session_key", ""),
        "artifact_type": payload.get("artifact_type", "pottery"),
        "vessel_id": payload.get("vessel_id", ""),
        "draft_utterances": [
            {
                "id": u.get("id"),
                "start": u.get("start"),
                "end": u.get("end"),
                "draft_text": u.get("draft_text", u.get("text", "")),
            }
            for u in (payload.get("utterances") or [])
        ],
    }

    user_turn = types.Content(
        role="user",
        parts=[
            types.Part.from_uri(
                file_uri=uploaded_target.uri,
                mime_type=uploaded_target.mime_type or "audio/wav",
            ),
            types.Part.from_text(
                text=(
                    "Now transcribe and refine this new session using the exact same JSON schema and domain accuracy:\n"
                    f"{json.dumps(target_in, ensure_ascii=False, indent=2)}"
                )
            ),
        ],
    )

    if cache_name:
        req_contents: Any = [user_turn]
        gen_config = types.GenerateContentConfig(
            cached_content=cache_name,
            temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
            response_mime_type="application/json",
            response_schema=RefinedTranscriptResponse,
        )
    else:
        req_contents = list(fallback_contents) + [user_turn]
        gen_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
            response_mime_type="application/json",
            response_schema=RefinedTranscriptResponse,
        )

    last_err: Optional[Exception] = None
    try:
        for attempt in range(1, max_retries + 1):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=req_contents,
                    config=gen_config,
                )
                usage = getattr(resp, "usage_metadata", None)
                cached_toks = getattr(usage, "cached_content_token_count", 0) or 0
                prompt_toks = getattr(usage, "prompt_token_count", 0) or 0
                out_toks = getattr(usage, "candidates_token_count", 0) or 0
                print(
                    f"  [Tokens] prompt={prompt_toks} (cached={cached_toks}), output={out_toks}"
                )

                parsed = json.loads(resp.text)
                refined_utts = merge_and_validate_utterances(
                    refined_raw=parsed.get("utterances", []),
                    orig_payload=payload,
                    refiner_model=model_name,
                    mark_verified=mark_verified,
                )

                updated_payload = dict(payload)
                updated_payload["audio_path"] = str(audio_path)
                updated_payload["refiner_model"] = model_name
                updated_payload["utterances"] = refined_utts

                ok, reason = validate_payload(updated_payload)
                if not ok:
                    raise ValueError(f"Payload validation failed ({reason})")

                atomic_write_json(transcript_path, updated_payload)
                return updated_payload
            except Exception as exc:
                last_err = exc
                print(f"  [Retry {attempt}/{max_retries}] {exc}")
                time.sleep(2.0 * attempt)
    finally:
        try:
            client.files.delete(name=uploaded_target.name)
        except Exception:
            pass

    raise RuntimeError(f"Failed to refine {payload.get('session_key')}: {last_err}")


def select_examples_for_item(
    target_payload: Dict[str, Any],
    processed_records: List[Tuple[Path, Dict[str, Any], Optional[Path]]],
    all_records: List[Tuple[Path, Dict[str, Any], Optional[Path]]],
    num_examples: int = 3,
) -> Tuple[str, List[Tuple[Path, Dict[str, Any], Path]]]:
    """
    Select up to `num_examples` verified examples matching the target's item ID (`vessel_id`),
    falling back to same `artifact_type` or `DEFAULT_EXAMPLE_SESSION_IDS` if needed.
    Returns (group_tag, example_records).
    """
    vessel_id = str(target_payload.get("vessel_id", "")).strip()
    art_type = str(target_payload.get("artifact_type", "pottery")).strip() or "pottery"
    target_key = str(target_payload.get("session_key", "")).strip()

    def _valid(recs: List[Tuple[Path, Dict[str, Any], Optional[Path]]]) -> List[Tuple[Path, Dict[str, Any], Path]]:
        out: List[Tuple[Path, Dict[str, Any], Path]] = []
        seen: Set[str] = set()
        for fp, d, wav in recs:
            k = str(d.get("session_key", fp.stem))
            if k == target_key or k in seen:
                continue
            if d.get("utterances") and wav is not None and wav.is_file():
                out.append((fp, d, wav))
                seen.add(k)
        return out

    # 1. Exact item ID (vessel_id) match from processed sessions
    same_item = _valid([
        rec for rec in processed_records
        if vessel_id and str(rec[1].get("vessel_id", "")).strip() == vessel_id
    ])
    if len(same_item) >= num_examples:
        return f"item_{vessel_id}", same_item[:num_examples]

    chosen: List[Tuple[Path, Dict[str, Any], Path]] = list(same_item)
    seen_keys: Set[str] = {str(d.get("session_key", fp.stem)) for fp, d, _ in chosen}

    # 2. Same artifact_type (pottery vs dogu) from processed sessions
    same_type = _valid([
        rec for rec in processed_records
        if str(rec[1].get("artifact_type", "pottery")).strip() == art_type
    ])
    for rec in same_type:
        k = str(rec[1].get("session_key", rec[0].stem))
        if k not in seen_keys:
            chosen.append(rec)
            seen_keys.add(k)
        if len(chosen) >= num_examples:
            break

    # 3. Any remaining processed sessions, then hardcoded fallback IDs
    if len(chosen) < num_examples:
        for rec in _valid(processed_records):
            k = str(rec[1].get("session_key", rec[0].stem))
            if k not in seen_keys:
                chosen.append(rec)
                seen_keys.add(k)
            if len(chosen) >= num_examples:
                break

    if len(chosen) < num_examples:
        for req_id in DEFAULT_EXAMPLE_SESSION_IDS:
            for rec in all_records:
                if matches_any_id(rec[0], rec[1], {req_id.strip()}):
                    fp, d, wav = rec
                    k = str(d.get("session_key", fp.stem))
                    if k not in seen_keys and wav is not None and wav.is_file():
                        chosen.append((fp, d, wav))
                        seen_keys.add(k)
                    break
            if len(chosen) >= num_examples:
                break

    group_tag = f"item_{vessel_id}" if same_item else f"type_{art_type}"
    return group_tag, chosen[:num_examples]


def main() -> None:
    setup_crash_logger(run_name="gemini_refine_transcripts")
    cfg = KinematicsConfig()

    parser = argparse.ArgumentParser(
        description="Refine Japanese Jōmon gaze-session transcripts with Gemini API + per-item few-shot examples."
    )
    parser.add_argument("--version", type=str, default=cfg.dataset_version, choices=["raw", "v1", "v2"])
    parser.add_argument(
        "--mode",
        type=str,
        default="test",
        choices=["test", "full"],
        help="'test' processes 1 unprocessed session and prints full output; 'full' processes all remaining unprocessed sessions.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-4-hydrogen",
        help="Gemini model name (default: gemini-4-hydrogen).",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=3,
        help="Number of few-shot examples per item (default: 3).",
    )
    parser.add_argument(
        "--test_session_key",
        type=str,
        default="",
        help="Optional explicit unprocessed session_key to run in --mode test.",
    )
    parser.add_argument(
        "--cache_ttl",
        type=int,
        default=7200,
        help="TTL in seconds for the Gemini context cache (default: 7200 = 2 hours).",
    )
    parser.add_argument(
        "--mark_verified",
        action="store_true",
        help="Set verified=True on LLM-refined utterances (default: False).",
    )
    parser.add_argument(
        "--sleep_sec",
        type=float,
        default=1.0,
        help="Delay between API calls in full mode to respect rate limits.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("[Error] Set GEMINI_API_KEY in your environment before running.")
        sys.exit(1)

    cfg.dataset_version = args.version
    tx_dir = cfg.processed_transcript_dir
    if not tx_dir.exists():
        print(f"[Error] Transcript directory not found: {tx_dir}")
        sys.exit(1)

    all_files = sorted(tx_dir.glob("*_transcript.json"))
    if not all_files:
        print(f"[Error] No *_transcript.json files found in {tx_dir}")
        sys.exit(1)

    explicit_processed_ids: Set[str] = {k.strip() for k in DEFAULT_PROCESSED_SESSION_IDS if k and k.strip()}

    raw_root = getattr(cfg, "active_raw_dir", None)
    all_records: List[Tuple[Path, Dict[str, Any], Optional[Path]]] = []
    processed_records: List[Tuple[Path, Dict[str, Any], Optional[Path]]] = []
    unprocessed_records: List[Tuple[Path, Dict[str, Any], Optional[Path]]] = []

    for fp in all_files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        resolved_wav = resolve_session_audio_path(data, raw_root=raw_root)
        rec = (fp, data, resolved_wav)
        all_records.append(rec)
        if is_session_processed(fp, data, explicit_processed_ids=explicit_processed_ids):
            processed_records.append(rec)
        else:
            unprocessed_records.append(rec)

    print(
        f"[Scan] Found {len(all_files)} transcripts in {tx_dir}: "
        f"{len(processed_records)} processed, {len(unprocessed_records)} unprocessed."
    )

    if not unprocessed_records:
        print("[Done] All transcripts are already processed!")
        return

    if args.mode == "test":
        if args.test_session_key:
            target_id_set = {args.test_session_key.strip()}
            matches = [rec for rec in unprocessed_records if matches_any_id(rec[0], rec[1], target_id_set)]
            if not matches:
                print(f"[Error] --test_session_key '{args.test_session_key}' not found in unprocessed transcripts.")
                sys.exit(1)
            targets = [matches[0]]
        else:
            with_audio = [rec for rec in unprocessed_records if rec[2] is not None]
            targets = [with_audio[0] if with_audio else unprocessed_records[0]]
    else:
        targets = unprocessed_records

    client = genai.Client(api_key=api_key)

    # Cache / prepare examples per item (vessel_id) or artifact_type group
    group_cache_map: Dict[str, Tuple[Optional[str], List[types.Content], List[str]]] = {}

    print(f"\n[Run] Mode={args.mode} | Model={args.model} | Targets={len(targets)}")
    try:
        for idx, (fp, payload, resolved_wav) in enumerate(targets, start=1):
            s_key = payload["session_key"]
            if resolved_wav is None:
                print(f"[{idx}/{len(targets)}] [Skip] No audio found for {s_key} ({fp.name})")
                continue

            group_tag, ex_records = select_examples_for_item(
                target_payload=payload,
                processed_records=processed_records,
                all_records=all_records,
                num_examples=args.num_examples,
            )

            if group_tag not in group_cache_map:
                print(f"\n[Examples for {group_tag}]")
                for _, d, w in ex_records:
                    print(f"  - {d['session_key']} ({len(d.get('utterances', []))} utts) -> {w}")
                cache_state_path = tx_dir / f".gemini_fewshot_cache_{sanitize_tag(group_tag)}.json"
                group_cache_map[group_tag] = get_or_create_fewshot_cache(
                    client=client,
                    model_name=args.model,
                    group_tag=group_tag,
                    example_records=ex_records,
                    cache_state_path=cache_state_path,
                    ttl_seconds=args.cache_ttl,
                )

            cache_name, fallback_contents, _ = group_cache_map[group_tag]

            print(f"[{idx}/{len(targets)}] Refining {s_key} ({group_tag}) -> {fp.name}")
            updated = refine_single_session(
                client=client,
                model_name=args.model,
                transcript_path=fp,
                payload=payload,
                audio_path=resolved_wav,
                cache_name=cache_name,
                fallback_contents=fallback_contents,
                mark_verified=args.mark_verified,
            )
            print(f"  [Saved] {len(updated['utterances'])} utterances written to {fp}")

            # Treat newly refined sessions as available examples for later sessions of the same item
            processed_records.append((fp, updated, resolved_wav))

            if args.mode == "test":
                print("\n=== TEST OUTPUT PREVIEW ===")
                print(json.dumps(updated, ensure_ascii=False, indent=2))
                print(
                    f"\n[Test Complete] Verify {fp} above. "
                    f"When ready, run:\n  uv run python -m processing.gemini_refine_transcripts --version {args.version} --mode full --model {args.model}"
                )
            elif idx < len(targets) and args.sleep_sec > 0:
                time.sleep(args.sleep_sec)
    finally:
        for cache_name, _, uploaded_names in group_cache_map.values():
            if cache_name is None and uploaded_names:
                for fname in uploaded_names:
                    try:
                        client.files.delete(name=fname)
                    except Exception:
                        pass


if __name__ == "__main__":
    main()