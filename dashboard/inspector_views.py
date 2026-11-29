from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.geometry_view import apply_up_axis_transform, compute_scene_bounds
from dashboard.replay_view import (
    load_json_safe,
    render_gaze_progressive_3d_replay,
)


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
        go.Scatter(x=df["timestamp"], y=df["speed_mm_s"], mode="lines", name="Speed (mm/s)", line=dict(color="#4cc9f0", width=1.5)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["ang_vel_deg_s"], mode="lines", name="Ang. Vel (deg/s)", line=dict(color="#ff9f1c", width=1.5)),
        row=2, col=1,
    )
    fig.add_hline(y=30.0, line_dash="dot", line_color="#2ecc71", row=2, col=1)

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
        fig.add_vrect(x0=u_start, x1=u_end, fillcolor=fill_rgba, line_width=0, row="all", col=1)

    fig.add_vline(x=current_t, line_color="#ff595e", line_width=2)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#161920",
        plot_bgcolor="#10131a",
        height=270,
        margin=dict(l=10, r=10, t=30, b=10),
        showlegend=False,
    )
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
            fig_a = px.bar(counts, x="vessel_id", y="instances", color="artifact_type", title="Valid Instances per Pottery / Dogū ID", text_auto=True)
            fig_a.update_layout(template="plotly_dark")
            st.plotly_chart(fig_a, use_container_width=True)
    with col_b:
        if not manifest_df.empty and "duration_sec" in manifest_df.columns:
            fig_b = px.box(manifest_df, x="vessel_id", y="duration_sec", color="artifact_type", title="Session Duration (s) by Pottery / Dogū ID")
            fig_b.update_layout(template="plotly_dark")
            st.plotly_chart(fig_b, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        if not manifest_df.empty and "fixation_ratio" in manifest_df.columns:
            fig_c = px.scatter(manifest_df, x="mean_speed_mm_s", y="fixation_ratio", color="artifact_type", hover_data=["session_folder", "vessel_id"], title="Scanpath Mean Speed (mm/s) vs. Fixation Ratio")
            fig_c.update_layout(template="plotly_dark")
            st.plotly_chart(fig_c, use_container_width=True)
    with col_d:
        st.markdown("**Session Folder Completeness Audit (`expected = 8 artifacts`)**")
        if not audit_df.empty:
            active_set = set(manifest_df["session_folder"].unique()) if not manifest_df.empty else set()
            audit_view = audit_df.copy()
            audit_view["gaze_status"] = np.where(audit_view["session_folder"].isin(active_set), audit_view["status"], "empty_gaze_files (<5 rows)")
            status_counts = audit_view["gaze_status"].value_counts().reset_index()
            status_counts.columns = ["status", "folders"]
            fig_d = px.bar(status_counts, x="status", y="folders", color="status", title=f"Folder Breakdown (Total {audited_sessions} Folders -> {active_sessions} Active)", text_auto=True)
            fig_d.update_layout(template="plotly_dark")
            st.plotly_chart(fig_d, use_container_width=True)

    if not audit_df.empty:
        active_set = set(manifest_df["session_folder"].unique()) if not manifest_df.empty else set()
        flagged_df = audit_df[(~audit_df["is_complete"]) | (~audit_df["session_folder"].isin(active_set))].copy()
        flagged_df["has_valid_gaze"] = flagged_df["session_folder"].isin(active_set)
        st.markdown(f"**Incomplete or Empty-Log Folders ({len(flagged_df)} folders)**")
        st.dataframe(flagged_df, use_container_width=True)


def render_methodology_tab() -> None:
    st.subheader("Data Processing & Mathematical Calculation Reference")
    with st.expander("Stage 1 — Data Cleaning, Deduplication & Dropout Detection (ingest_gaze.py)", expanded=True):
        st.markdown(
            """
            1. **Schema & NaN Filtering:** Verifies all 31 HoloLens 2 columns and drops rows with missing coordinates or timestamps.
            2. **Chronological Sort & Duplicate Removal:** Sorts rows with stable `mergesort` on `timestamp` and drops near-duplicate samples.
            3. **Dropout Flag (`is_dropout`):** Flags $\\Delta t > 0.10\\text{ s}$ so smoothing and derivatives never bridge gaps.
            """
        )
    with st.expander("Stage 2 — Kinematic & Eye-Movement Metrics (ingest_gaze.py)", expanded=True):
        st.markdown(
            """
            * **Savitzky-Golay Smoothing:** Applied per contiguous non-dropout segment (`window=5, polyorder=2`).
            * **Surface Speed & Acceleration:** $\\mathbf{v}_t = \\Delta\\mathbf{p}^{\\text{smooth}}_t / \\Delta t$, $\\mathbf{a}_t = \\Delta\\mathbf{v}_t / \\Delta t$.
            * **I-VT Fixation Classification:** Fixation when `(~is_dropout) and (ang_vel_deg_s < 30.0 deg/s)`.
            """
        )
    with st.expander("Stage 3 — 3D Raycast Surface Projection & Upright Display", expanded=True):
        st.markdown(
            """
            * **Raycasting + Closest-Surface Fallback:** Intersects pottery-local eye rays against the mesh (`5.0 mm` residual gate), falling back to closest triangle points on silhouette misses.
            * **Upright Display Transform:** Applies $(x, y, z) \\mapsto (x, -z, y)$ consistently across meshes, trajectories, and eye rays.
            """
        )


def render_smoke_test_tab(smoke_root: Path = Path("smoke_artifacts")) -> None:
    st.subheader("Smoke Test Samples & Model/Mode Combination Inspector")
    if not smoke_root.exists():
        st.info(f"No smoke artifacts found at `{smoke_root}`.")
        return

    run_dirs = sorted([p for p in smoke_root.iterdir() if p.is_dir() and (p / "manifest.json").exists()], reverse=True)
    if not run_dirs:
        st.warning(f"No `manifest.json` run bundles found in `{smoke_root}`.")
        return

    chosen_run_name = st.selectbox("Smoke Test Run Bundle", [p.name for p in run_dirs], index=0)
    run_dir = smoke_root / chosen_run_name
    manifest_meta = load_json_safe(run_dir / "manifest.json", {})
    raw_samples = load_json_safe(run_dir / "raw" / "raw_samples.json", {})
    proc_samples = load_json_safe(run_dir / "processed" / "processed_samples.json", {})
    dl_samples = load_json_safe(run_dir / "dataset_dataloader" / "dataloader_samples.json", {})
    combos_table = load_json_safe(run_dir / "combinations" / "combinations_table.json", [])

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Dataset Version", str(manifest_meta.get("version", "N/A")))
    m2.metric("Real Instances", int(manifest_meta.get("num_real_instances", len(proc_samples.get("manifest_rows", [])))))
    m3.metric("Elapsed (s)", str(manifest_meta.get("elapsed_sec", "N/A")))
    m4.metric("Combinations", int(manifest_meta.get("num_combinations", len(combos_table))))
    m5.metric("Rollout (s)", str(manifest_meta.get("rollout_sec", 30.0)))

    sub_t1, sub_t2, sub_t3, sub_t4 = st.tabs([
        "1. Real Data & Object Samples",
        "2. Processed Trajectories & Utterances",
        "3. Point Cloud Segments & Batches",
        "4. Model × Mode Rollouts & Utterances",
    ])

    with sub_t1:
        if raw_samples.get("selected_real_instances"):
            st.dataframe(pd.DataFrame(raw_samples["selected_real_instances"]), use_container_width=True)
        if raw_samples.get("raw_gaze_head_rows"):
            st.dataframe(pd.DataFrame(raw_samples["raw_gaze_head_rows"]), use_container_width=True, height=240)
        if raw_samples.get("folder_audit_rows"):
            st.dataframe(pd.DataFrame(raw_samples["folder_audit_rows"]), use_container_width=True, height=220)

    with sub_t2:
        if proc_samples.get("manifest_rows"):
            st.dataframe(pd.DataFrame(proc_samples["manifest_rows"]), use_container_width=True)
        traj_map = proc_samples.get("trajectories", {})
        tx_map = proc_samples.get("transcripts", {})
        if traj_map:
            t_key = st.selectbox("Select Processed Session", list(traj_map.keys()))
            t_info = traj_map[t_key]
            utts = (tx_map.get(t_key) or {}).get("utterances", [])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Frames", int(t_info.get("num_rows", 0)))
            c2.metric("Dropouts (>100ms)", int(t_info.get("dropout_frames", 0)))
            c3.metric("Ray Misses (>5mm)", int(t_info.get("ray_miss_frames", 0)))
            c4.metric("Utterances", len(utts))
            if t_info.get("rows_sample"):
                st.dataframe(pd.DataFrame(t_info["rows_sample"]), use_container_width=True, height=220)
            if utts:
                st.dataframe(pd.DataFrame(utts), use_container_width=True, height=180)

    with sub_t3:
        if dl_samples:
            dl_mode = st.selectbox("Select Dataset / DataLoader Mode", list(dl_samples.keys()))
            d_info = dl_samples[dl_mode]
            seg = d_info.get("selected_segment", {})
            surf_raw = seg.get("object_surface_mm")
            surf_arr = apply_up_axis_transform(np.asarray(surf_raw, dtype=np.float32), upright_z_up=True) if surf_raw else np.empty((0, 3), dtype=np.float32)
            ctx_raw = seg.get("ctx_pos_mm")
            ctx_arr = apply_up_axis_transform(np.asarray(ctx_raw, dtype=np.float32), upright_z_up=True) if ctx_raw else np.empty((0, 3), dtype=np.float32)
            fut_raw = seg.get("fut_pos_mm")
            fut_arr = apply_up_axis_transform(np.asarray(fut_raw, dtype=np.float32), upright_z_up=True) if fut_raw else np.empty((0, 3), dtype=np.float32)

            if len(fut_arr) > 0:
                all_gaze = np.vstack([ctx_arr, fut_arr]) if len(ctx_arr) > 0 else fut_arr
                m_center, b_r = compute_scene_bounds(surf_arr, all_gaze)
                fig_seg = go.Figure()
                if len(surf_arr) > 0:
                    s_rel = surf_arr - m_center
                    fig_seg.add_trace(go.Scatter3d(x=s_rel[:, 0], y=s_rel[:, 1], z=s_rel[:, 2], mode="markers", name="Object Surface", marker=dict(size=2.5, color="#8f7d67", opacity=0.45)))
                for g_s in seg.get("gazed_segments", []):
                    s_pts_raw = g_s.get("points_mm")
                    if s_pts_raw:
                        sp_rel = apply_up_axis_transform(np.asarray(s_pts_raw, dtype=np.float32), upright_z_up=True) - m_center
                        fig_seg.add_trace(go.Scatter3d(x=sp_rel[:, 0], y=sp_rel[:, 1], z=sp_rel[:, 2], mode="markers", name=f"Segment #{g_s.get('segment_id', 0)}", marker=dict(size=4.5, color=g_s.get("segment_colors") or "#d4a373", opacity=0.92)))
                if len(ctx_arr) > 0:
                    c2 = ctx_arr[-2:] - m_center
                    fig_seg.add_trace(go.Scatter3d(x=c2[:, 0], y=c2[:, 1], z=c2[:, 2], mode="lines+markers", name="Context Gaze (Last 2)", line=dict(color="#3498db", width=5), marker=dict(size=6, color="#3498db")))
                f2 = fut_arr[-2:] - m_center
                fig_seg.add_trace(go.Scatter3d(x=f2[:, 0], y=f2[:, 1], z=f2[:, 2], mode="lines+markers", name="Future Gaze (Last 2)", line=dict(color="#2ecc71", width=6), marker=dict(size=7, color="#2ecc71")))

                sym_axis = dict(visible=False, showgrid=False, zeroline=False, showline=False, showticklabels=False, range=[-b_r, b_r], autorange=False, title="")
                ui_rev = f"smoke_seg_{dl_mode}_{seg.get('session_key', '')}"
                fig_seg.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#161920",
                    height=480,
                    margin=dict(l=0, r=0, t=35, b=0),
                    title=f"Upright Point Cloud Segments — {seg.get('session_key', '')}",
                    uirevision=ui_rev,
                    scene=dict(
                        aspectmode="cube",
                        uirevision=ui_rev,
                        bgcolor="#161920",
                        camera=dict(
                            eye=dict(x=1.05, y=-1.15, z=0.75),
                            center=dict(x=0, y=0, z=0),
                            up=dict(x=0, y=0, z=1),
                        ),
                        xaxis=sym_axis,
                        yaxis=sym_axis,
                        zaxis=sym_axis,
                    ),
                )
                st.plotly_chart(fig_seg, use_container_width=True, key=f"smoke_seg_plot_{ui_rev}")

    with sub_t4:
        if combos_table:
            cdf = pd.DataFrame(combos_table)
            m_col1, m_col2, m_col3 = st.columns(3)
            chosen_model = m_col1.selectbox("Model", sorted(cdf["model"].dropna().unique().tolist()), index=0)
            chosen_drop = m_col2.selectbox("Dropout Mode", sorted(cdf["dropout_mode"].dropna().unique().tolist()), index=0)
            chosen_rollout = m_col3.selectbox("Rollout Mode", sorted(cdf["rollout_mode"].dropna().unique().tolist()), index=0)
            chosen_combo = f"{chosen_model}__{chosen_drop}__{chosen_rollout}"
            combo_detail = load_json_safe(run_dir / "combinations" / f"{chosen_combo}.json", {})
            sample_out = combo_detail.get("sample_output", {})
            utt_comp = combo_detail.get("utterances_comparison", {})

            unrolled_tex = None
            v_id = str(combo_detail.get("vessel_id") or sample_out.get("vessel_id") or "")
            if v_id:
                try:
                    from config import KinematicsConfig
                    from dashboard.replay_view import extract_unrolled_textured_mesh
                    from processing.geometry_align import resolve_mesh_path

                    cfg_smoke = KinematicsConfig(dataset_version=str(manifest_meta.get("version") or "v1"))
                    base_id = v_id.split("(")[0]
                    m_path = resolve_mesh_path(cfg_smoke.raw_mesh_dir, v_id, base_id)
                    if m_path is not None and m_path.exists():
                        unrolled_tex = extract_unrolled_textured_mesh(
                            str(m_path),
                            upright_z_up=True,
                            max_faces=8000,
                        )
                except Exception:
                    unrolled_tex = None

            replay_payload = {
                "pred_pos_mm": sample_out.get("pred_pos_mm", []),
                "gt_pos_mm": sample_out.get("gt_pos_mm", []),
                "eye_pos_mm": sample_out.get("eye_pos_mm") or sample_out.get("eye_origin_mm"),
                "object_surface_mm": sample_out.get("object_surface_mm"),
                "full_mesh": sample_out.get("full_mesh"),
                "unrolled_mesh": unrolled_tex,
                "progressive_segments": sample_out.get("progressive_step_segments") or sample_out.get("progressive_segments") or [],
            }
            render_gaze_progressive_3d_replay(
                replay_3d=replay_payload,
                combo_id=chosen_combo,
                utterances=utt_comp.get("training_session_utterances") or utt_comp.get("training_window_utterances") or [],
                upright_z_up=True,
            )