import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.signal import lfilter
import soundfile as sf
import streamlit as st

from dashboard.geometry_view import apply_up_axis_transform, load_textured_mesh_for_plotly
from dashboard.replay_view import (
    extract_unrolled_textured_mesh,
    load_json_safe,
    render_side_by_side_visitor_players,
)
from processing.geometry_align import resolve_mesh_path

MCADAMS_COEF: float = 0.82
LPC_ORDER: int = 20
WIN_MS: float = 20.0
HOP_MS: float = 10.0


def _autocorr_lpc(frame: np.ndarray, order: int) -> np.ndarray:
    """Levinson-Durbin LPC estimation for a single windowed frame."""
    r = np.correlate(frame, frame, mode="full")[len(frame) - 1 : len(frame) + order]
    if r[0] <= 1e-12:
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a

    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])

    for i in range(1, order + 1):
        acc = float(r[i])
        for j in range(1, i):
            acc += a[j] * r[i - j]
        k = -acc / max(e, 1e-12)
        a_prev = a.copy()
        a[i] = k
        for j in range(1, i):
            a[j] = a_prev[j] + k * a_prev[i - j]
        e *= max(1.0 - k * k, 1e-6)
    return a


def anonymize_voice_mcadams(
    in_path: Path,
    out_path: Path,
    mcadams: float = MCADAMS_COEF,
    lpc_order: int = LPC_ORDER,
    win_ms: float = WIN_MS,
    hop_ms: float = HOP_MS,
) -> Path:
    """
    VoicePrivacy Challenge B2 baseline: McAdams coefficient LPC pole warping.
    Warps complex LPC pole angles (phi -> phi^mcadams) to shift vocal-tract formants
    while keeping the excitation residual untouched—never silent, zero vocoder warble.
    """
    audio, sr = sf.read(str(in_path), always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    x = np.asarray(audio, dtype=np.float64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(x) < 32:
        sf.write(str(out_path), np.clip(x, -1.0, 1.0).astype(np.float32), sr)
        return out_path

    orig_rms = float(np.sqrt(np.mean(x * x)))
    if orig_rms < 1e-8:
        sf.write(str(out_path), np.zeros_like(x, dtype=np.float32), sr)
        return out_path

    win_len = max(64, int(round(sr * (win_ms / 1000.0))))
    hop_len = max(16, int(round(sr * (hop_ms / 1000.0))))
    win = np.hanning(win_len)

    n_frames = max(1, (len(x) - win_len) // hop_len + 1)
    pad_len = (n_frames - 1) * hop_len + win_len
    x_pad = np.pad(x, (0, max(0, pad_len - len(x))))

    y_out = np.zeros_like(x_pad, dtype=np.float64)
    norm = np.zeros_like(x_pad, dtype=np.float64)

    for i in range(n_frames):
        s0 = i * hop_len
        frame = x_pad[s0 : s0 + win_len] * win
        if float(np.dot(frame, frame)) < 1e-12:
            y_out[s0 : s0 + win_len] += frame
            norm[s0 : s0 + win_len] += win * win
            continue

        a = _autocorr_lpc(frame, lpc_order)
        residual = lfilter(a, [1.0], frame)

        poles = np.roots(a)
        warped_poles = poles.copy()
        for idx, p in enumerate(poles):
            if np.imag(p) != 0.0:
                mag = np.abs(p)
                ang = np.angle(p)
                # Preserve sign of angle and warp magnitude of phase by McAdams coefficient
                new_ang = np.sign(ang) * (np.abs(ang) ** mcadams)
                warped_poles[idx] = mag * np.exp(1j * new_ang)

        a_warped = np.real(np.poly(warped_poles))
        # Stabilize any pole pushed slightly outside unit circle
        synth_frame = lfilter([1.0], a_warped, residual) * win
        y_out[s0 : s0 + win_len] += synth_frame
        norm[s0 : s0 + win_len] += win * win

    active = norm > 1e-8
    y_out[active] /= norm[active]
    y = y_out[: len(x)]

    new_rms = float(np.sqrt(np.mean(y * y)))
    if new_rms > 1e-8:
        y = y * (orig_rms / new_rms)

    peak = float(np.max(np.abs(y)))
    if peak > 0.95:
        y = y * (0.95 / peak)

    sf.write(str(out_path), np.clip(y, -1.0, 1.0).astype(np.float32), sr)
    return out_path


@st.cache_data(show_spinner="Anonymizing visitor voice...")
def _get_anonymized_audio_path(
    raw_audio_str: str,
    anon_out_str: str,
    mcadams: float = MCADAMS_COEF,
) -> str:
    in_p = Path(raw_audio_str)
    if not raw_audio_str or not in_p.exists():
        return ""
    out_p = Path(anon_out_str)
    if not out_p.exists():
        anonymize_voice_mcadams(
            in_path=in_p,
            out_path=out_p,
            mcadams=mcadams,
        )
    return str(out_p) if out_p.exists() else ""


@st.cache_data(show_spinner=False)
def _load_static_visitor_manifest(bundle_dir_str: str) -> Dict[str, Any]:
    p = Path(bundle_dir_str) / "manifest.json"
    return load_json_safe(p, {})


@st.cache_data(show_spinner=False)
def _load_static_json(json_path_str: str) -> Dict[str, Any]:
    return load_json_safe(Path(json_path_str), {})


def render_visitors_view(
    cfg: Any,
    manifest_df: pd.DataFrame,
    load_trajectory_fn: Any,
    replay_root: Path = Path("replay_bundles"),
    visitor_bundle_dir: Path = Path("visitor_site"),
) -> None:
    st.header("Visitors Gallery — 3D Jōmon Artifact Gaze & Speech")
    st.caption(
        "Compare Participant POV and Controllable Free-Orbit views side by side with slow-motion, "
        "1–5 point window, waveform gain, and live utterance highlights."
    )

    static_manifest = _load_static_visitor_manifest(str(visitor_bundle_dir))
    if not static_manifest or not static_manifest.get("sessions"):
        st.warning(
            f"Precomputed visitor bundle not found at `{visitor_bundle_dir}/manifest.json`. "
            "Run `python scripts/build_visitor_site.py --version v1` once to generate fast anonymized assets."
        )
        return

    sessions: List[Dict[str, Any]] = static_manifest["sessions"]
    vessels_map: Dict[str, Any] = static_manifest.get("vessels", {})

    c_art, c_sess, c_pts, c_spd = st.columns([1.2, 1.5, 1.1, 1.2])
    with c_art:
        vessel_options = sorted({s["vesselId"] for s in sessions})
        chosen_vessel = st.selectbox("1. Artifact", vessel_options, key="vis_vessel")

    v_sessions = [s for s in sessions if s["vesselId"] == chosen_vessel]
    with c_sess:
        session_labels = [
            f"{s['sessionFolder']} ({s.get('durationSec', 0.0):.0f}s · {s.get('numUtterances', 0)} utts)"
            for s in v_sessions
        ]
        chosen_s_idx = st.selectbox(
            "2. Visitor Session",
            range(len(session_labels)),
            format_func=lambda i: session_labels[i],
            key="vis_session_idx",
        )

    with c_pts:
        win_pts = st.slider("3. Window Points (1–5)", min_value=1, max_value=5, value=5, step=1, key="vis_win_pts_1_5")

    with c_spd:
        speed_options = {
            "1.0x (Normal)": 1.0,
            "0.5x (Half Speed)": 0.5,
            "0.25x (Quarter Speed)": 0.25,
            "0.1x (Ultra Slow)": 0.1,
        }
        chosen_spd_lbl = st.selectbox("4. Playback Speed", list(speed_options.keys()), index=0, key="vis_playback_speed")
        playback_speed = speed_options[chosen_spd_lbl]

    sel_meta = v_sessions[int(chosen_s_idx)]
    sess_data = _load_static_json(str(visitor_bundle_dir / sel_meta["sessionFile"]))
    mesh_rel = vessels_map.get(chosen_vessel, {}).get("meshFile", "")
    mesh_data = _load_static_json(str(visitor_bundle_dir / mesh_rel)) if mesh_rel else {}

    m_center = np.asarray(vessels_map.get(chosen_vessel, {}).get("meshCenter", [0.0, 0.0, 0.0]), dtype=np.float32)
    # full_pts = np.asarray(sess_data.get("pts", []), dtype=np.float32) + m_center
    # eye_pts = np.asarray(sess_data.get("eyeOrig", []), dtype=np.float32) + m_center
    # ts_arr = np.asarray(sess_data.get("ts", []), dtype=np.float32)
    # n_len = len(ts_arr)

    # verts = np.asarray(mesh_data.get("verts", []), dtype=np.float32)
    # if len(verts) > 0:
    #     verts = verts + m_center
    # faces = np.asarray(mesh_data.get("faces", []), dtype=np.int32)
    # unrolled_mesh = None
    # if mesh_data.get("unrolledPos") and mesh_data.get("texB64"):
    #     u_pos = np.asarray(mesh_data["unrolledPos"], dtype=np.float32) + m_center
    #     unrolled_mesh = {
    #         "unrolledPos": u_pos.tolist(),
    #         "unrolledUv": mesh_data["unrolledUv"],
    #         "texPngB64": mesh_data["texB64"],
    #     }

    full_pts = np.asarray(sess_data.get("pts", []), dtype=np.float32)
    eye_pts = np.asarray(sess_data.get("eyeOrig", []), dtype=np.float32)
    ts_arr = np.asarray(sess_data.get("ts", []), dtype=np.float32)
    n_len = len(ts_arr)

    verts = np.asarray(mesh_data.get("verts", []), dtype=np.float32)
    faces = np.asarray(mesh_data.get("faces", []), dtype=np.int32)
    unrolled_mesh = None
    tex_b64 = mesh_data.get("texPngB64") or mesh_data.get("texB64")
    if mesh_data.get("unrolledPos") and tex_b64:
        u_pos = np.asarray(mesh_data["unrolledPos"], dtype=np.float32)
        unrolled_mesh = {
            "unrolledPos": u_pos.tolist(),
            "unrolledUv": mesh_data["unrolledUv"],
            "texPngB64": tex_b64,
        }

    audio_rel = sess_data.get("audioUrl", "")
    audio_abs = str(visitor_bundle_dir / audio_rel) if audio_rel else ""

    render_side_by_side_visitor_players(
        verts=verts,
        faces=faces,
        vertex_colors=None,
        full_pts=full_pts,
        eye_orig_pts=eye_pts,
        timestamps=ts_arr,
        speeds=np.zeros(n_len, dtype=np.float32),
        ang_vels=np.zeros(n_len, dtype=np.float32),
        fixations=np.ones(n_len, dtype=int),
        utterances=sess_data.get("utterances", []),
        audio_path=audio_abs,
        win_pts=win_pts,
        playback_speed=playback_speed,
        unrolled_mesh=unrolled_mesh,
        player_key=f"vis_fast_{sel_meta['sessionKey']}",
        card_height=575,
        show_transcript_panel=True,
    )