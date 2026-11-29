import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from dashboard.geometry_view import apply_up_axis_transform, load_textured_mesh_for_plotly
from dashboard.replay_view import (
    extract_unrolled_textured_mesh,
    load_json_safe,
    render_side_by_side_visitor_players,
)
from processing.geometry_align import resolve_mesh_path


def render_visitors_view(
    cfg: Any,
    manifest_df: pd.DataFrame,
    load_trajectory_fn: Any,
    replay_root: Path = Path("replay_bundles"),
) -> None:
    """
    Visitor gallery with equal-height side-by-side POV and Controllable 3D views,
    playback slow-down control, 1–5 point time-window slider, and a single below-view
    waveform (with gain) and active-highlighted utterance timeline.
    """
    st.header("Visitors Gallery — 3D Jōmon Artifact Gaze & Speech")
    st.caption("Compare Participant POV and Controllable Free-Orbit views side by side with slow-motion, 1–5 point window, waveform gain, and live utterance highlights.")

    if manifest_df.empty:
        st.info("No processed artifact sessions are available yet.")
        return

    c_art, c_sess, c_pts, c_spd = st.columns([1.2, 1.5, 1.1, 1.2])
    with c_art:
        vessel_options = sorted(manifest_df["vessel_id"].dropna().unique().tolist())
        chosen_vessel = st.selectbox("1. Artifact", vessel_options, key="vis_vessel")
    v_df = manifest_df[manifest_df["vessel_id"] == chosen_vessel].reset_index(drop=True)

    with c_sess:
        session_labels = [
            f"{row['session_folder']} ({row.get('duration_sec', 0.0):.0f}s)"
            for _, row in v_df.iterrows()
        ]
        chosen_s_idx = st.selectbox(
            "2. Visitor Session",
            range(len(session_labels)),
            format_func=lambda i: session_labels[i],
            key="vis_session_idx",
        )

    with c_pts:
        win_pts = st.slider(
            "3. Window Points (1–5)",
            min_value=1,
            max_value=5,
            value=5,
            step=1,
            key="vis_win_pts_1_5",
        )

    with c_spd:
        speed_options = {
            "1.0x (Normal)": 1.0,
            "0.5x (Half Speed)": 0.5,
            "0.25x (Quarter Speed)": 0.25,
            "0.1x (Ultra Slow)": 0.1,
        }
        chosen_spd_lbl = st.selectbox(
            "4. Playback Speed",
            list(speed_options.keys()),
            index=0,
            key="vis_playback_speed",
        )
        playback_speed = speed_options[chosen_spd_lbl]

    sel_row = v_df.iloc[int(chosen_s_idx)]
    session_key = str(sel_row["session_key"])
    df = load_trajectory_fn(sel_row["traj_parquet_path"])
    if len(df) == 0:
        st.warning("This session has no trajectory frames.")
        return

    transcript_path = cfg.processed_transcript_dir / f"{session_key}_transcript.json"
    tx_data = load_json_safe(transcript_path, {"utterances": []})
    utterances: List[Dict[str, Any]] = tx_data.get("utterances", [])

    x_col = "proj_x" if "proj_x" in df.columns else "x_smooth"
    y_col = "proj_y" if "proj_y" in df.columns else "y_smooth"
    z_col = "proj_z" if "proj_z" in df.columns else "z_smooth"

    full_pts = apply_up_axis_transform(df[[x_col, y_col, z_col]].to_numpy(dtype=np.float32), upright_z_up=True)
    eye_pts = apply_up_axis_transform(
        df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float32),
        upright_z_up=True,
    )

    mesh_path = resolve_mesh_path(
        cfg.raw_mesh_dir,
        sel_row["vessel_id"],
        sel_row["vessel_base_id"],
        raw_gaze_path=str(sel_row.get("raw_gaze_path", "")),
    )
    if mesh_path is not None and mesh_path.exists():
        verts, faces, vcolors = load_textured_mesh_for_plotly(str(mesh_path), max_faces=8000)
        verts = apply_up_axis_transform(verts, upright_z_up=True)
        unrolled_mesh = extract_unrolled_textured_mesh(str(mesh_path), upright_z_up=True, max_faces=8000)
    else:
        verts = np.empty((0, 3), dtype=np.float32)
        faces = np.empty((0, 3), dtype=np.int32)
        vcolors = None
        unrolled_mesh = None

    ts_arr = df["timestamp"].to_numpy(dtype=np.float32)
    sp_arr = df["speed_mm_s"].to_numpy(dtype=np.float32)
    av_arr = df["ang_vel_deg_s"].to_numpy(dtype=np.float32)
    fx_arr = df["is_fixation"].to_numpy(dtype=bool)
    audio_str = str(sel_row.get("raw_audio_path", ""))

    render_side_by_side_visitor_players(
        verts=verts,
        faces=faces,
        vertex_colors=vcolors,
        full_pts=full_pts,
        eye_orig_pts=eye_pts,
        timestamps=ts_arr,
        speeds=sp_arr,
        ang_vels=av_arr,
        fixations=fx_arr,
        utterances=utterances,
        audio_path=audio_str,
        win_pts=win_pts,
        playback_speed=playback_speed,
        unrolled_mesh=unrolled_mesh,
        player_key=f"vis_pair_{session_key}_{win_pts}_{playback_speed}",
        card_height=575,
        show_transcript_panel=True,
    )