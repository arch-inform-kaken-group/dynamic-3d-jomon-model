from typing import Dict, List
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


def compute_sliding_vertex_heatmap(
    verts: np.ndarray,
    trail_pts: np.ndarray,
    trail_ts: np.ndarray,
    current_t: float,
    spatial_sigma_mm: float = 1.5,
    decay_tau_sec: float = 1.0,
) -> np.ndarray:
    intensities = np.zeros(len(verts), dtype=np.float32)
    if len(trail_pts) == 0:
        return intensities

    temporal_weights = np.exp(-np.maximum(current_t - trail_ts, 0.0) / max(decay_tau_sec, 1e-3))
    denom = 2.0 * (spatial_sigma_mm ** 2)

    margin = spatial_sigma_mm * 4.0
    p_min = trail_pts.min(axis=0) - margin
    p_max = trail_pts.max(axis=0) + margin
    cand_mask = np.all((verts >= p_min) & (verts <= p_max), axis=1)
    cand_idx = np.where(cand_mask)[0]
    if len(cand_idx) == 0:
        return intensities

    cand_verts = verts[cand_idx]
    diff = cand_verts[:, None, :] - trail_pts[None, :, :]
    sq_dist = np.sum(diff ** 2, axis=-1)
    spatial_weights = np.exp(-sq_dist / denom)
    intensities[cand_idx] = spatial_weights @ temporal_weights

    max_val = float(intensities.max())
    if max_val > 1e-8:
        intensities = np.log1p(intensities) / np.log1p(max_val)
    return intensities


def build_kinematics_timeline(
    df: pd.DataFrame,
    current_t: float,
    utterances: List[Dict],
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Surface Scanpath Speed (mm/s)", "Angular Eye Velocity (deg/s) & I-VT Threshold"),
    )
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["speed_mm_s"], mode="lines", name="Speed (mm/s)", line=dict(color="#1f77b4", width=1.5)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["ang_vel_deg_s"], mode="lines", name="Ang. Vel (deg/s)", line=dict(color="#ff7f0e", width=1.5)),
        row=2, col=1,
    )
    fig.add_hline(y=30.0, line_dash="dot", line_color="green", row=2, col=1)

    for u in utterances:
        u_start = float(u.get("start", 0.0))
        u_end = float(u.get("end", u_start))
        needs_review = bool(u.get("needs_review", False))
        is_verified = bool(u.get("verified", False))

        if needs_review and not is_verified:
            fill_rgba = "rgba(241, 196, 15, 0.22)"
        elif is_verified:
            fill_rgba = "rgba(52, 152, 219, 0.16)"
        else:
            fill_rgba = "rgba(46, 204, 113, 0.16)"

        fig.add_vrect(
            x0=u_start,
            x1=u_end,
            fillcolor=fill_rgba,
            line_width=0,
            row="all",
            col=1,
        )

    fig.add_vline(x=current_t, line_color="crimson", line_width=2)
    fig.update_layout(height=270, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
    fig.update_xaxes(title_text="Timestamp (s)", row=2, col=1)
    return fig


def render_eda_tab(manifest_df: pd.DataFrame, audit_df: pd.DataFrame) -> None:
    st.subheader("Dynamic 3D Jōmon Dataset EDA & Folder Audit")

    active_sessions = manifest_df["session_folder"].nunique() if not manifest_df.empty else 0
    audited_sessions = len(audit_df) if not audit_df.empty else active_sessions
    empty_gaze_sessions = max(audited_sessions - active_sessions, 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ingested Artifact Instances", len(manifest_df))
    c2.metric("Active Session Folders", active_sessions, help="Folders with >= 5 valid gaze frames")
    c3.metric("Audited Folders", audited_sessions, delta=f"-{empty_gaze_sessions} empty gaze logs", delta_color="off")
    c4.metric(
        "Mean Duration (s)",
        f"{manifest_df['duration_sec'].mean():.1f}s" if "duration_sec" in manifest_df.columns and not manifest_df.empty else "N/A",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if not manifest_df.empty:
            counts = manifest_df.groupby(["vessel_id", "artifact_type"]).size().reset_index(name="instances")
            fig_bar = px.bar(
                counts,
                x="vessel_id",
                y="instances",
                color="artifact_type",
                title="Valid Instances per Pottery / Dogū ID",
                text_auto=True,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        if not manifest_df.empty and "duration_sec" in manifest_df.columns:
            fig_box = px.box(
                manifest_df,
                x="vessel_id",
                y="duration_sec",
                color="artifact_type",
                title="Session Duration (s) by Pottery / Dogū ID",
            )
            st.plotly_chart(fig_box, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        if not manifest_df.empty and "fixation_ratio" in manifest_df.columns:
            fig_kin = px.scatter(
                manifest_df,
                x="mean_speed_mm_s",
                y="fixation_ratio",
                color="artifact_type",
                hover_data=["session_folder", "vessel_id"],
                title="Scanpath Mean Speed (mm/s) vs. Fixation Ratio",
            )
            st.plotly_chart(fig_kin, use_container_width=True)

    with col_d:
        st.markdown("**Session Folder Completeness Audit (`expected = 8 artifacts`)**")
        if not audit_df.empty:
            active_set = set(manifest_df["session_folder"].unique()) if not manifest_df.empty else set()
            audit_view = audit_df.copy()
            audit_view["gaze_status"] = np.where(
                audit_view["session_folder"].isin(active_set),
                audit_view["status"],
                "empty_gaze_files (<5 rows)",
            )
            status_counts = audit_view["gaze_status"].value_counts().reset_index()
            status_counts.columns = ["status", "folders"]
            fig_stat = px.bar(
                status_counts,
                x="status",
                y="folders",
                color="status",
                title=f"Folder Breakdown (Total {audited_sessions} Folders -> {active_sessions} Active)",
                text_auto=True,
            )
            st.plotly_chart(fig_stat, use_container_width=True)

    if not audit_df.empty:
        active_set = set(manifest_df["session_folder"].unique()) if not manifest_df.empty else set()
        flagged_df = audit_df[(~audit_df["is_complete"]) | (~audit_df["session_folder"].isin(active_set))].copy()
        flagged_df["has_valid_gaze"] = flagged_df["session_folder"].isin(active_set)
        st.markdown(f"**Incomplete or Empty-Log Folders ({len(flagged_df)} folders)**")
        st.dataframe(flagged_df, use_container_width=True)


def render_methodology_tab() -> None:
    st.subheader("Data Processing & Mathematical Calculation Reference")
    st.markdown(
        "Every trajectory, surface projection, kinematic metric, and transcript alignment shown in this dashboard "
        "is generated deterministically through the four stages below."
    )

    with st.expander("Stage 1 — Data Cleaning, Deduplication & Dropout Detection (ingest_gaze.py)", expanded=True):
        st.markdown(
            """
            1. **Schema & NaN Filtering:** Verifies all 31 HoloLens 2 columns (`x, y, z, timestamp`, world-space `global*` / `head*` / `eye*` in meters, and pottery-local `localHead*` / `localEyeOrigin*` / `localEyeDir*` in millimeters) and drops rows with missing coordinates or timestamps.
            2. **Chronological Sort & Duplicate Removal:** Sorts rows with stable `mergesort` on `timestamp` and removes consecutive duplicate samples where:
               $$|\\Delta t| < 10^{-7}\\text{ s} \\quad \\text{and} \\quad |\\Delta x| + |\\Delta y| + |\\Delta z| < 10^{-6}\\text{ mm}$$
            3. **Minimum Frame Threshold:** Artifact instances with fewer than `5` valid frames are skipped and logged in the folder audit.
            4. **Tracking Dropout Flag (`is_dropout`):** Any frame gap exceeding $\\Delta t > 0.10\\text{ s}$ ($100\\text{ ms}$) is flagged as `is_dropout = True`. All smoothing filters and temporal derivatives are reset across dropout boundaries so missing tracking intervals never create artificial velocity spikes.
            """
        )

    with st.expander("Stage 2 — Kinematic & Eye-Movement Metrics (ingest_gaze.py)", expanded=True):
        st.markdown(
            """
            * **Savitzky-Golay Trajectory Smoothing (`x_smooth, y_smooth, z_smooth`):** Applied independently to each contiguous non-dropout segment using a 5-frame quadratic polynomial window (`window=5, polyorder=2`) to suppress high-frequency HoloLens 2 sensor jitter while preserving sharp saccade corners.
            * **Surface Scanpath Speed (`speed_mm_s`):**
              $$\\mathbf{v}_t = \\frac{\\mathbf{p}^{\\text{smooth}}_t - \\mathbf{p}^{\\text{smooth}}_{t-1}}{\\Delta t}, \\qquad \\text{speed}_t = \\|\\mathbf{v}_t\\|_2 \\quad (\\text{mm/s})$$
            * **Surface Acceleration (`accel_mm_s2`):**
              $$\\mathbf{a}_t = \\frac{\\mathbf{v}_t - \\mathbf{v}_{t-1}}{\\Delta t}, \\qquad \\text{accel}_t = \\|\\mathbf{a}_t\\|_2 \\quad (\\text{mm/s}^2)$$
            * **Angular Eye Velocity (`ang_vel_deg_s`):** Computed from unit pottery-local gaze direction vectors $\\hat{\\mathbf{d}}_t = \\mathbf{d}_t / \\|\\mathbf{d}_t\\|_2$:
              $$\\omega_t = \\frac{\\arccos\\!\\left(\\text{clip}(\\hat{\\mathbf{d}}_t \\cdot \\hat{\\mathbf{d}}_{t-1}, -1, 1)\\right)}{\\Delta t} \\cdot \\frac{180}{\\pi} \\quad (\\text{deg/s})$$
            * **I-VT Fixation vs. Saccade Classification (`is_fixation`):** Velocity-Threshold Identification classifies a sample as a **Fixation** when `(~is_dropout) and (ang_vel_deg_s < 30.0 deg/s)`, and as a **Saccade** otherwise.
            * **Viewing Distance (`view_dist_mm`):** Euclidean distance between the participant's pottery-local eye origin $\\mathbf{o}_t$ and the surface hit point $\\mathbf{p}_t$:
              $$d_{\\text{view}}(t) = \\|\\mathbf{p}_t - \\mathbf{o}_t\\|_2 \\quad (\\text{mm})$$
            """
        )

    with st.expander("Stage 3 — 3D Raycast Surface Projection & Barycentric Normals (geometry_align.py)", expanded=True):
        st.markdown(
            """
            1. **Primary Ray-Mesh Intersection (`proj_x, proj_y, proj_z`):** Casts each pottery-local gaze ray $[\\mathbf{o}_t, \\hat{\\mathbf{d}}_t]$ into an Open3D `RaycastingScene` built from the artifact's triangle mesh (`IN0009(5)`–`SK0035(91)`). If the ray intersects a triangle at $t_{\\text{hit}} > 0$ within $5.0\\text{ mm}$ of the logged `(x, y, z)` hit, the exact ray intersection $\\mathbf{o}_t + t_{\\text{hit}}\\hat{\\mathbf{d}}_t$ is recorded.
            2. **Silhouette Closest-Surface Fallback (`is_ray_miss`):** When a gaze ray grazes an outer flame-rim edge (`t_hit == inf` or residual $> 5.0\\text{ mm}$), `compute_closest_points()` snaps $\\mathbf{p}_t$ onto the nearest mesh triangle and sets `is_ray_miss = True`.
            3. **Barycentric Surface Normal & Viewing Incidence Angle (`incidence_deg`):** Computes barycentric weights $(u_t, v_t, w_t)$ on the hit triangle $(a, b, c)$ to interpolate the smooth outward surface normal $\\hat{\\mathbf{n}}_t = u_t\\mathbf{n}_a + v_t\\mathbf{n}_b + w_t\\mathbf{n}_c$, then derives the viewing incidence angle:
               $$\\theta_t = \\arccos\\!\\left(-\\hat{\\mathbf{d}}_t \\cdot \\hat{\\mathbf{n}}_t\\right) \\quad (0^\\circ = \\text{perpendicular frontal view},\\ 90^\\circ = \\text{grazing view})$$
            4. **Upright Display Transform (`Y-up → Z-up`):** Photogrammetry scans are stored in Unity/Blender Y-up space; the dashboard applies $(x, y, z) \\mapsto (x, -z, y)$ identically to the mesh vertices, trajectory points, and eye ray so the artifact stands upright without altering relative geometry.
            """
        )

    with st.expander("Stage 4 — Sliding Gaussian Attention Heatmap & Japanese Speech Alignment", expanded=True):
        st.markdown(
            """
            * **Time-Decaying Gaussian Surface Heatmap (`components.py`):** When enabled in the 3D viewport, each mesh vertex $\\mathbf{x}_v$ accumulates spatial-temporal attention over the active window $[t - \\Delta W, t]$ using HoloLens 2 spatial uncertainty $\\sigma_{\\text{HL2}} = 1.5\\text{ mm}$ and exponential temporal decay $\\tau = 1.0\\text{ s}$:
              $$I_v(t) = \\sum_{\\tau \\in [t - \\Delta W, t]} \\exp\\!\\left(-\\frac{t - \\tau}{\\tau_{\\text{decay}}}\\right) \\exp\\!\\left(-\\frac{\\|\\mathbf{x}_v - \\mathbf{p}_\\tau\\|_2^2}{2\\sigma_{\\text{HL2}}^2}\\right)$$
              Normalized via $\\log(1 + I_v) / \\log(1 + \\max_u I_u)$ for visual contrast.
            * **Japanese Speech-to-Text (`transcribe_audio.py`):** Uses `Systran/faster-whisper-large-v3` (`faster-whisper`, `float16`) with Silero VAD (`min_silence_duration_ms=300`, `speech_pad_ms=200`, `max_speech_duration_s=10.0`), `word_timestamps=True`, `condition_on_previous_text=False`, pause splitting, and decoding triage flags (`needs_review`, `triage_status`) to align utterance `[start, end]` intervals directly onto the timeline.
            """
        )