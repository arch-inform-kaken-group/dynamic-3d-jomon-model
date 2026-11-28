from typing import Dict, List
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


def compute_sliding_vertex_heatmap(
    verts: np.ndarray,
    trail_df: pd.DataFrame,
    current_t: float,
    spatial_sigma_mm: float = 1.5,
    decay_tau_sec: float = 1.5,
) -> np.ndarray:
    intensities = np.zeros(len(verts), dtype=np.float32)
    if trail_df.empty:
        return intensities

    x_col = "proj_x" if "proj_x" in trail_df.columns else "x_smooth"
    y_col = "proj_y" if "proj_y" in trail_df.columns else "y_smooth"
    z_col = "proj_z" if "proj_z" in trail_df.columns else "z_smooth"

    pts = trail_df[[x_col, y_col, z_col]].to_numpy(dtype=np.float32)
    ts = trail_df["timestamp"].to_numpy(dtype=np.float32)
    temporal_weights = np.exp(-np.maximum(current_t - ts, 0.0) / max(decay_tau_sec, 1e-3))
    denom = 2.0 * (spatial_sigma_mm ** 2)

    margin = spatial_sigma_mm * 4.0
    p_min = pts.min(axis=0) - margin
    p_max = pts.max(axis=0) + margin
    cand_mask = np.all((verts >= p_min) & (verts <= p_max), axis=1)
    cand_idx = np.where(cand_mask)[0]
    if len(cand_idx) == 0:
        return intensities

    cand_verts = verts[cand_idx]
    diff = cand_verts[:, None, :] - pts[None, :, :]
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
        fig.add_vrect(
            x0=u["start"], x1=u["end"],
            fillcolor="rgba(46, 204, 113, 0.16)", line_width=0,
            row="all", col=1,
        )

    fig.add_vline(x=current_t, line_color="crimson", line_width=2)
    fig.update_layout(height=270, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
    fig.update_xaxes(title_text="Timestamp (s)", row=2, col=1)
    return fig


def render_eda_tab(manifest_df: pd.DataFrame, audit_df: pd.DataFrame) -> None:
    st.subheader("Dynamic 3D Jōmon Dataset EDA & Folder Audit")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ingested Artifact Instances", len(manifest_df))
    c2.metric("Unique Session Folders", manifest_df["session_folder"].nunique() if not manifest_df.empty else 0)
    c3.metric("HoloLens Devices", manifest_df["hololens_id"].nunique() if not manifest_df.empty else 0)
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
                color="hololens_id",
                title="Session Duration (s) by Artifact & HoloLens Device",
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
                hover_data=["hololens_id", "session_folder", "vessel_id"],
                title="Scanpath Mean Speed (mm/s) vs. Fixation Ratio",
            )
            st.plotly_chart(fig_kin, use_container_width=True)

    with col_d:
        st.markdown("**Session Folder Completeness Audit (`expected = 8 artifacts`)**")
        if not audit_df.empty:
            status_counts = audit_df.groupby(["hololens_id", "status"]).size().reset_index(name="folders")
            fig_stat = px.bar(
                status_counts,
                x="hololens_id",
                y="folders",
                color="status",
                barmode="group",
                title="Folder Completeness across the 3 HoloLens Folders",
                text_auto=True,
            )
            st.plotly_chart(fig_stat, use_container_width=True)

    if not audit_df.empty:
        incomplete_df = audit_df[~audit_df["is_complete"]]
        st.markdown(f"**Incomplete / Empty Session Folders ({len(incomplete_df)} folders with `< 8` artifacts)**")
        st.dataframe(incomplete_df, use_container_width=True)