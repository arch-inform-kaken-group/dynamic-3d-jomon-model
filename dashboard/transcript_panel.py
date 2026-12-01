import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from config import KinematicsConfig
from dashboard.waveform_editor import render_draggable_waveform_editor, render_static_audio_player


def _seek_to_time(df: pd.DataFrame, target_sec: float) -> int:
    if df is None or len(df) == 0 or "timestamp" not in df.columns:
        return 0
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    diffs = (ts - float(target_sec)).abs().dropna()
    if diffs.empty:
        return 0
    return int(diffs.idxmin())


def _normalize_utterance(utt: dict, idx: int, orig_utt: dict | None = None) -> dict:
    base = dict(orig_utt) if isinstance(orig_utt, dict) else {}
    text_val = str(utt.get("text", "")).strip()
    start_val = round(float(utt.get("start", 0.0)), 3)
    end_val = round(float(utt.get("end", start_val)), 3)
    if end_val < start_val:
        end_val = start_val

    draft_text = str(base.get("draft_text", utt.get("draft_text", text_val)))
    words_val = utt.get("words") if isinstance(utt.get("words"), list) else base.get("words", [])
    verified_val = bool(utt.get("verified", base.get("verified", False)))
    needs_review_val = bool(utt.get("needs_review", base.get("needs_review", False)))
    triage_status_val = str(utt.get("triage_status", base.get("triage_status", "asr_ok")))
    refined_by_val = str(utt.get("refined_by", base.get("refined_by", "")))

    if verified_val and not needs_review_val and triage_status_val == "low_word_prob":
        triage_status_val = "verified"

    return {
        "id": int(idx),
        "start": start_val,
        "end": end_val,
        "text": text_val,
        "draft_text": draft_text,
        "avg_logprob": round(float(utt.get("avg_logprob", base.get("avg_logprob", 0.0))), 4),
        "no_speech_prob": round(float(utt.get("no_speech_prob", base.get("no_speech_prob", 0.0))), 4),
        "compression_ratio": round(float(utt.get("compression_ratio", base.get("compression_ratio", 1.0))), 4),
        "needs_review": needs_review_val,
        "refined_by": refined_by_val,
        "triage_status": triage_status_val,
        "verified": verified_val,
        "words": words_val,
    }


def _normalize_transcript_payload(
    raw_data: dict | None,
    session_key: str,
    sel_row: pd.Series,
    audio_str: str,
) -> dict:
    src = dict(raw_data) if isinstance(raw_data, dict) else {}
    raw_utts = src.get("utterances", [])
    norm_utts = [
        _normalize_utterance(u, idx=i, orig_utt=u if isinstance(u, dict) else None)
        for i, u in enumerate(raw_utts)
        if isinstance(u, dict)
    ]
    return {
        "session_key": str(src.get("session_key", session_key)),
        "session_folder": str(src.get("session_folder", sel_row.get("session_folder", ""))),
        "artifact_type": str(src.get("artifact_type", sel_row.get("artifact_type", "pottery"))),
        "vessel_id": str(src.get("vessel_id", sel_row.get("vessel_id", ""))),
        "audio_path": str(src.get("audio_path", audio_str)),
        "language": str(src.get("language", "ja")),
        "asr_model": str(src.get("asr_model", "Systran/faster-whisper-large-v3")),
        "refiner_model": str(src.get("refiner_model", "")),
        "utterances": norm_utts,
    }


def _save_transcript_file(
    transcript_path: Path,
    processed_transcript_dir: Path,
    transcript_data: dict,
    utterances: list[dict],
    sel_row: pd.Series,
    session_key: str,
    audio_str: str,
) -> dict:
    processed_transcript_dir.mkdir(parents=True, exist_ok=True)
    if transcript_path.exists():
        shutil.copy2(transcript_path, transcript_path.with_suffix(".json.bak"))

    orig_utts = transcript_data.get("utterances", []) if isinstance(transcript_data, dict) else []
    paired = [
        (u, orig_utts[i] if i < len(orig_utts) else None)
        for i, u in enumerate(utterances)
    ]
    paired.sort(key=lambda pair: (float(pair[0].get("start", 0.0)), float(pair[0].get("end", 0.0))))

    normalized_utts = [
        _normalize_utterance(u, idx=i, orig_utt=orig_u)
        for i, (u, orig_u) in enumerate(paired)
    ]

    payload = _normalize_transcript_payload(transcript_data, session_key, sel_row, audio_str)
    payload["utterances"] = normalized_utts

    tmp_path = transcript_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp_path.replace(transcript_path)
    st.cache_data.clear()
    return payload


def render_transcript_panel(
    cfg: KinematicsConfig,
    sel_row: pd.Series,
    selected_key: str,
    transcript_path: Path,
    df: pd.DataFrame,
    current_t: float,
    max_t: float,
    editor_mode: bool,
) -> None:
    audio_str = str(sel_row.get("raw_audio_path", ""))
    st.subheader("Japanese Audio & Transcript")
    render_static_audio_player(audio_str, start_sec=current_t)

    utterances = st.session_state["transcript_data"].get("utterances", [])
    review_total = sum(1 for u in utterances if bool(u.get("needs_review", False)))
    verified_count = sum(1 for u in utterances if bool(u.get("verified", False)))
    if utterances:
        st.caption(
            f"Utterances: **{len(utterances)}** | Needs Review: **{review_total}** | "
            f"Verified: **{verified_count}** / **{len(utterances)}**"
        )

    active_utts = [u for u in utterances if float(u.get("start", 0.0)) <= current_t <= float(u.get("end", 0.0))]
    if active_utts:
        au = active_utts[0]
        badge = " ⚠️ Needs Review" if au.get("needs_review") else ""
        st.success(f"**[{float(au['start']):.2f}s – {float(au['end']):.2f}s]** {au['text']}{badge}")

    u_idx = int(np.clip(st.session_state.get("utt_idx", 0), 0, max(0, len(utterances) - 1))) if utterances else 0
    if utterances:
        u_prev, u_sel, u_next = st.columns([0.7, 3.0, 0.7])
        with u_prev:
            if st.button("◀ Utt", use_container_width=True):
                u_idx = max(0, u_idx - 1)
                st.session_state["utt_idx"] = u_idx
                st.session_state["cur_idx"] = _seek_to_time(df, float(utterances[u_idx]["start"]))
                st.rerun()
        with u_sel:
            utt_labels = [
                f"#{i + 1} [{float(u['start']):.2f}s–{float(u['end']):.2f}s | dur={max(0.0, float(u['end']) - float(u['start'])):.2f}s] "
                f"{'✓ ' if u.get('verified') else ''}{'⚠ ' if u.get('needs_review') else ''}{u.get('text', '')[:32]}"
                for i, u in enumerate(utterances)
            ]
            chosen_lbl = st.selectbox("Select Utterance", utt_labels, index=u_idx)
            new_u_idx = utt_labels.index(chosen_lbl)
            if new_u_idx != u_idx:
                u_idx = new_u_idx
                st.session_state["utt_idx"] = u_idx
                st.session_state["cur_idx"] = _seek_to_time(df, float(utterances[u_idx]["start"]))
                st.rerun()
        with u_next:
            if st.button("Utt ▶", use_container_width=True):
                u_idx = min(len(utterances) - 1, u_idx + 1)
                st.session_state["utt_idx"] = u_idx
                st.session_state["cur_idx"] = _seek_to_time(df, float(utterances[u_idx]["start"]))
                st.rerun()

    if editor_mode:
        wf_start, wf_end, _ = render_draggable_waveform_editor(
            audio_path=audio_str,
            utterances=utterances,
            selected_utt_idx=u_idx,
            max_duration_sec=max(max_t, 60.0),
            current_t=current_t,
            session_key=selected_key,
            full_span_mode=False,
            show_play_controls=True,
            state_prefix="wf_sel",
            show_metrics=True,
        )

        if utterances:
            cur_u = utterances[u_idx]
            utt_text_key = f"wf_utt_text_{selected_key}_{u_idx}"
            if utt_text_key not in st.session_state:
                st.session_state[utt_text_key] = str(cur_u.get("text", ""))

            edited_utt_text = st.text_input("Selected Utterance Text (JA)", key=utt_text_key)
            if cur_u.get("draft_text") and str(cur_u.get("draft_text")) != str(cur_u.get("text")):
                st.caption(f"ASR Draft: `{cur_u.get('draft_text')}` | Status: `{cur_u.get('triage_status', 'asr_ok')}`")

            act_c1, act_c2 = st.columns(2)
            if act_c1.button("Apply Start/End & Text", key=f"btn_apply_wf_{selected_key}_{u_idx}", use_container_width=True):
                s_out = round(float(wf_start), 3)
                e_out = round(max(float(wf_start), float(wf_end)), 3)
                updated_u = dict(cur_u)
                updated_u["start"] = s_out
                updated_u["end"] = e_out
                updated_u["text"] = str(edited_utt_text).strip()
                if updated_u["text"] != str(cur_u.get("text", "")).strip():
                    updated_u["refined_by"] = updated_u.get("refined_by") or "manual_dashboard"
                utterances[u_idx] = _normalize_utterance(updated_u, idx=u_idx, orig_utt=cur_u)
                st.session_state["transcript_data"]["utterances"] = utterances
                st.session_state["wf_sel_sync_token"] = ""
                st.session_state["wf_full_sync_token"] = ""
                st.session_state["utt_editor_ver"] = int(st.session_state.get("utt_editor_ver", 0)) + 1
                st.session_state["cur_idx"] = _seek_to_time(df, s_out)
                st.rerun()

            if act_c2.button("✓ Verify, Apply & Next Utterance", key=f"btn_verify_wf_{selected_key}_{u_idx}", type="primary", use_container_width=True):
                s_out = round(float(wf_start), 3)
                e_out = round(max(float(wf_start), float(wf_end)), 3)
                updated_u = dict(cur_u)
                updated_u["start"] = s_out
                updated_u["end"] = e_out
                updated_u["text"] = str(edited_utt_text).strip()
                if updated_u["text"] != str(cur_u.get("text", "")).strip():
                    updated_u["refined_by"] = updated_u.get("refined_by") or "manual_dashboard"
                updated_u["verified"] = True
                utterances[u_idx] = _normalize_utterance(updated_u, idx=u_idx, orig_utt=cur_u)
                st.session_state["transcript_data"] = _save_transcript_file(
                    transcript_path,
                    cfg.processed_transcript_dir,
                    st.session_state["transcript_data"],
                    utterances,
                    sel_row=sel_row,
                    session_key=selected_key,
                    audio_str=audio_str,
                )
                next_u = min(len(utterances) - 1, u_idx + 1)
                st.session_state["utt_idx"] = next_u
                st.session_state["wf_sel_sync_token"] = ""
                st.session_state["wf_full_sync_token"] = ""
                st.session_state["utt_editor_ver"] = int(st.session_state.get("utt_editor_ver", 0)) + 1
                st.session_state.pop(f"wf_utt_text_{selected_key}_{next_u}", None)
                st.session_state["cur_idx"] = _seek_to_time(df, float(utterances[next_u]["start"]))
                st.rerun()

    editor_rows = [
        {
            "id": int(u.get("id", i)),
            "start": float(u.get("start", 0.0)),
            "end": float(u.get("end", 0.0)),
            "text": str(u.get("text", "")),
            "needs_review": bool(u.get("needs_review", False)),
            "triage_status": str(u.get("triage_status", "asr_ok")),
            "avg_logprob": float(u.get("avg_logprob", 0.0)),
            "no_speech_prob": float(u.get("no_speech_prob", 0.0)),
            "verified": bool(u.get("verified", False)),
        }
        for i, u in enumerate(utterances)
    ]
    utt_df = pd.DataFrame(
        editor_rows,
        columns=["id", "start", "end", "text", "needs_review", "triage_status", "avg_logprob", "no_speech_prob", "verified"],
    )

    editor_ver = int(st.session_state.get("utt_editor_ver", 0))
    if editor_mode:
        edited_df = st.data_editor(
            utt_df,
            num_rows="dynamic",
            use_container_width=True,
            height=290,
            key=f"utt_editor_{selected_key}_{editor_ver}",
            column_config={
                "id": st.column_config.NumberColumn("ID", disabled=True, width="small"),
                "start": st.column_config.NumberColumn("Start (s)", format="%.2f", width="small"),
                "end": st.column_config.NumberColumn("End (s)", format="%.2f", width="small"),
                "text": st.column_config.TextColumn("Transcript (JA)", width="large"),
                "needs_review": st.column_config.CheckboxColumn("Review", width="small"),
                "triage_status": st.column_config.TextColumn("Status", disabled=True, width="medium"),
                "avg_logprob": st.column_config.NumberColumn("LogProb", disabled=True, format="%.2f", width="small"),
                "no_speech_prob": st.column_config.NumberColumn("NoSpeech", disabled=True, format="%.2f", width="small"),
                "verified": st.column_config.CheckboxColumn("Verified", width="small"),
            },
        )

        st.markdown("---")
        st.markdown("**Full 60s Timeline Window & Add / Delete Utterance**")
        full_span_sec = max(float(max_t), 60.0)
        default_new_start = (
            round(float(utterances[u_idx]["end"]), 3)
            if utterances and float(utterances[u_idx]["end"]) < full_span_sec - 0.5
            else round(min(float(current_t), max(0.0, full_span_sec - 2.0)), 3)
        )
        default_new_end = round(min(full_span_sec, default_new_start + 2.0), 3)
        if default_new_end <= default_new_start:
            default_new_end = round(min(full_span_sec, default_new_start + 1.0), 3)

        new_nonce_key = f"new_utt_nonce_{selected_key}"
        new_nonce = int(st.session_state.get(new_nonce_key, 0))

        add_s, add_e, add_dur = render_draggable_waveform_editor(
            audio_path=audio_str,
            utterances=utterances,
            selected_utt_idx=u_idx,
            max_duration_sec=full_span_sec,
            current_t=current_t,
            session_key=selected_key,
            full_span_mode=True,
            show_play_controls=True,
            state_prefix="wf_full",
            init_start_override=default_new_start,
            init_end_override=default_new_end,
            sync_nonce=new_nonce,
            show_metrics=False,
        )

        m_ns, m_ne, m_nd = st.columns(3)
        m_ns.metric("New Utterance Start", f"{add_s:.2f}s")
        m_ne.metric("New Utterance End", f"{add_e:.2f}s")
        m_nd.metric("New Duration", f"{add_dur:.2f}s")

        new_utt_text = st.text_input(
            "New Utterance Text (JA, optional before adding)",
            value="",
            key=f"new_utt_text_{selected_key}_{new_nonce}",
            placeholder="追加する発話テキストを入力...",
        )

        bot_add_col, bot_del_col, bot_save_col = st.columns([1.3, 1.2, 1.3])

        if bot_add_col.button("+ Add Utterance", key=f"btn_add_utt_bottom_{selected_key}", use_container_width=True):
            s_new = round(max(0.0, min(full_span_sec, float(add_s))), 3)
            e_new = round(max(s_new, min(full_span_sec, float(add_e))), 3)
            if e_new <= s_new:
                e_new = round(min(full_span_sec, s_new + 1.0), 3)
            new_utt = _normalize_utterance(
                {
                    "id": len(utterances),
                    "start": s_new,
                    "end": e_new,
                    "text": str(new_utt_text).strip(),
                    "triage_status": "manual_added",
                    "verified": False,
                },
                idx=len(utterances),
            )
            utterances.append(new_utt)
            utterances.sort(key=lambda item: (float(item.get("start", 0.0)), float(item.get("end", 0.0))))
            inserted_idx = next(
                (i for i, item in enumerate(utterances) if float(item["start"]) == s_new and float(item["end"]) == e_new),
                len(utterances) - 1,
            )
            st.session_state["transcript_data"] = _save_transcript_file(
                transcript_path,
                cfg.processed_transcript_dir,
                st.session_state["transcript_data"],
                utterances,
                sel_row=sel_row,
                session_key=selected_key,
                audio_str=audio_str,
            )
            st.session_state["utt_idx"] = inserted_idx
            st.session_state[new_nonce_key] = new_nonce + 1
            st.session_state["wf_sel_sync_token"] = ""
            st.session_state["wf_full_sync_token"] = ""
            st.session_state["utt_editor_ver"] = int(st.session_state.get("utt_editor_ver", 0)) + 1
            for k in list(st.session_state.keys()):
                if str(k).startswith(f"wf_utt_text_{selected_key}_"):
                    st.session_state.pop(k, None)
            st.toast(f"Added utterance #{inserted_idx + 1} [{s_new:.2f}s–{e_new:.2f}s]")
            st.rerun()

        if bot_del_col.button(
            "🗑 Delete Selected",
            key=f"btn_del_utt_bottom_{selected_key}_{u_idx}",
            disabled=len(utterances) == 0,
            use_container_width=True,
        ):
            removed = utterances.pop(u_idx)
            st.session_state["transcript_data"] = _save_transcript_file(
                transcript_path,
                cfg.processed_transcript_dir,
                st.session_state["transcript_data"],
                utterances,
                sel_row=sel_row,
                session_key=selected_key,
                audio_str=audio_str,
            )
            st.session_state["utt_idx"] = max(0, min(u_idx, len(utterances) - 1))
            st.session_state[new_nonce_key] = new_nonce + 1
            st.session_state["wf_sel_sync_token"] = ""
            st.session_state["wf_full_sync_token"] = ""
            st.session_state["utt_editor_ver"] = int(st.session_state.get("utt_editor_ver", 0)) + 1
            for k in list(st.session_state.keys()):
                if str(k).startswith(f"wf_utt_text_{selected_key}_"):
                    st.session_state.pop(k, None)
            st.toast(f"Deleted utterance [{float(removed.get('start', 0.0)):.2f}s–{float(removed.get('end', 0.0)):.2f}s]")
            st.rerun()

        if bot_save_col.button("Save Transcript Changes", type="primary", use_container_width=True):
            clean_df = edited_df.reset_index(drop=True)
            updated_utts = []
            for idx, row in clean_df.iterrows():
                orig_utt = utterances[idx] if idx < len(utterances) else None
                row_dict = row.to_dict()
                if orig_utt is not None and str(row_dict.get("text", "")).strip() != str(orig_utt.get("text", "")).strip():
                    row_dict["refined_by"] = row_dict.get("refined_by") or "manual_dashboard"
                updated_utts.append(_normalize_utterance(row_dict, idx=len(updated_utts), orig_utt=orig_utt))

            st.session_state["transcript_data"] = _save_transcript_file(
                transcript_path,
                cfg.processed_transcript_dir,
                st.session_state["transcript_data"],
                updated_utts,
                sel_row=sel_row,
                session_key=selected_key,
                audio_str=audio_str,
            )
            st.session_state["utt_idx"] = max(0, min(u_idx, len(updated_utts) - 1))
            st.session_state[new_nonce_key] = new_nonce + 1
            st.session_state["wf_sel_sync_token"] = ""
            st.session_state["wf_full_sync_token"] = ""
            st.session_state["utt_editor_ver"] = int(st.session_state.get("utt_editor_ver", 0)) + 1
            st.toast(f"Saved {len(updated_utts)} utterances to {transcript_path.name}")
            st.rerun()
    else:
        st.dataframe(utt_df, use_container_width=True, height=360)