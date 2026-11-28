import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import KinematicsConfig
from dashboard.components import (
    build_kinematics_timeline,
    compute_sliding_vertex_heatmap,
    render_eda_tab,
)
from processing.geometry_align import load_triangle_mesh_o3d, resolve_mesh_path
from processing.metadata import filter_sessions, parse_session_metadata

st.set_page_config(page_title="Dynamic 3D Jōmon Gaze & Speech Inspector", layout="wide")


@st.cache_data
def load_manifest_and_audit(version: str):
    cfg = KinematicsConfig(dataset_version=version)
    if cfg.manifest_path.exists():
        df = pd.read_parquet(cfg.manifest_path)
    else:
        traj_files = sorted(cfg.processed_traj_dir.glob("*.parquet")) if cfg.processed_traj_dir.exists() else []
        rows = []
        for p in traj_files:
            meta = parse_session_metadata(p, root_dir=cfg.processed_traj_dir)
            meta["traj_parquet_path"] = str(p)
            rows.append(meta)
        df = pd.DataFrame(rows)

    audit_df = pd.read_parquet(cfg.folder_audit_path) if cfg.folder_audit_path.exists() else pd.DataFrame()

    if not df.empty:
        verified_flags = []
        for key in df["session_key"]:
            t_json = cfg.processed_transcript_dir / f"{key}_transcript.json"
            if t_json.exists():
                with open(t_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                utts = data.get("utterances", [])
                verified_flags.append(bool(utts) and all(u.get("verified", False) for u in utts))
            else:
                verified_flags.append(False)
        df["transcript_verified"] = verified_flags

    return df, audit_df


@st.cache_data
def load_trajectory(parquet_path: str) -> pd.DataFrame:
    return pd.read_parquet(parquet_path)


@st.cache_data
def load_mesh_for_plotly(mesh_path: str, max_faces: int = 25000):
    mesh = load_triangle_mesh_o3d(Path(mesh_path))
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_faces)
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.triangles, dtype=np.int32)


def main():
    st.title("Dynamic 3D Jōmon Gaze Trajectory & Japanese Speech Inspector")

    with st.sidebar:
        st.header("Dataset & Filters")
        sel_version = st.selectbox("Dataset Version", ["v1", "v2", "raw"], index=0)
        cfg = KinematicsConfig(dataset_version=sel_version)
        manifest_df, audit_df = load_manifest_and_audit(sel_version)

        if manifest_df.empty:
            st.warning(f"No processed trajectories found for `{sel_version}`. Run `ingest_gaze.py --version {sel_version}` first.")
            return

        avail_hl = sorted(manifest_df["hololens_id"].unique().tolist())
        sel_hl = st.multiselect("HoloLens Folder (3 Devices)", avail_hl, default=[])

        sel_artifact = st.selectbox("Object Type", ["all", "pottery", "dogu"])
        sel_completeness = st.selectbox("Session Folder Status", ["all", "complete_only", "incomplete_only"])
        sel_split = st.selectbox("Split", ["all", "train", "val (Held-out)"])
        split_arg = "val" if sel_split.startswith("val") else sel_split

        sub_df = filter_sessions(
            manifest_df,
            hololens_ids=sel_hl or None,
            artifact_type=sel_artifact,
            completeness=sel_completeness,
            split=split_arg,
            val_vessel_ids=cfg.val_vessel_ids,
        )

        avail_vessels = sorted(sub_df["vessel_id"].unique().tolist()) if not sub_df.empty else []
        sel_vessels = st.multiselect("Pottery / Dogū ID (8 Objects)", avail_vessels, default=[])

        avail_sessions = sorted(sub_df["session_folder"].unique().tolist()) if not sub_df.empty else []
        sel_folders = st.multiselect("Session Timestamp Folder", avail_sessions, default=[])

        verified_only = st.checkbox("Verified Transcripts Only", value=False)

        filtered_df = filter_sessions(
            manifest_df,
            hololens_ids=sel_hl or None,
            artifact_type=sel_artifact,
            vessel_ids=sel_vessels or None,
            session_folders=sel_folders or None,
            completeness=sel_completeness,
            split=split_arg,
            val_vessel_ids=cfg.val_vessel_ids,
            verified_only=verified_only,
        )

        st.caption(f"Matching Instances: **{len(filtered_df)}** / {len(manifest_df)}")

    tab_inspector, tab_eda = st.tabs(["3D Trajectory & Speech Inspector", "Dataset EDA & Folder Audit"])

    with tab_eda:
        render_eda_tab(manifest_df, audit_df)

    with tab_inspector:
        if filtered_df.empty:
            st.error("No sessions match the selected sidebar filters.")
            return

        with st.sidebar:
            st.divider()
            session_options = filtered_df["session_key"].tolist()
            selected_key = st.selectbox(
                "Active Recording Instance",
                session_options,
                format_func=lambda k: (
                    f"{filtered_df.loc[filtered_df['session_key'] == k, 'hololens_id'].values[0]} | "
                    f"{filtered_df.loc[filtered_df['session_key'] == k, 'session_folder'].values[0]} | "
                    f"{filtered_df.loc[filtered_df['session_key'] == k, 'vessel_id'].values[0]}"
                ),
            )
            sel_row = filtered_df[filtered_df["session_key"] == selected_key].iloc[0]

            st.header("3D Viewport Options")
            mesh_files = (
                sorted(p for p in cfg.raw_mesh_dir.rglob("*") if p.suffix.lower() in {".obj", ".ply", ".glb", ".stl"})
                if cfg.raw_mesh_dir.exists() else []
            )
            default_mesh = resolve_mesh_path(
                cfg.raw_mesh_dir,
                sel_row["vessel_id"],
                sel_row["vessel_base_id"],
                raw_gaze_path=str(sel_row.get("raw_gaze_path", "")),
            )
            default_idx = mesh_files.index(default_mesh) if (default_mesh in mesh_files) else 0
            selected_mesh = st.selectbox("3D Mesh Override", mesh_files, index=default_idx, format_func=lambda p: p.name) if mesh_files else None

            use_projected = st.checkbox("Use Surface-Projected Coordinates", value=True)
            trail_sec = st.slider("Trajectory Trail Window (s)", 0.2, 10.0, 2.0, 0.2)
            show_full_path = st.checkbox("Show Full Session Scanpath", value=True)
            show_eye_ray = st.checkbox("Show 3D Eye Ray (localEyeOrigin → Hit)", value=True)
            show_gaussian_hm = st.checkbox("Overlay Sliding Gaussian Heatmap", value=False)
            color_by = st.selectbox("Path Color Metric", ["timestamp", "speed_mm_s", "ang_vel_deg_s"])

        df = load_trajectory(sel_row["traj_parquet_path"])
        x_col = "proj_x" if (use_projected and "proj_x" in df.columns) else "x_smooth"
        y_col = "proj_y" if (use_projected and "proj_y" in df.columns) else "y_smooth"
        z_col = "proj_z" if (use_projected and "proj_z" in df.columns) else "z_smooth"

        t_min, t_max = float(df["timestamp"].min()), float(df["timestamp"].max())

        transcript_path = cfg.processed_transcript_dir / f"{selected_key}_transcript.json"
        if st.session_state.get("loaded_session") != selected_key:
            if transcript_path.exists():
                with open(transcript_path, "r", encoding="utf-8") as f:
                    st.session_state["transcript_data"] = json.load(f)
            else:
                st.session_state["transcript_data"] = {
                    "session_key": selected_key,
                    "hololens_id": sel_row["hololens_id"],
                    "session_folder": sel_row["session_folder"],
                    "artifact_type": sel_row["artifact_type"],
                    "vessel_id": sel_row["vessel_id"],
                    "audio_path": str(sel_row.get("raw_audio_path", "")),
                    "language": "ja",
                    "utterances": [],
                }
            st.session_state["loaded_session"] = selected_key
            st.session_state["current_t"] = t_min

        current_t = st.slider(
            "Session Timestamp (s)",
            min_value=t_min,
            max_value=t_max,
            value=float(np.clip(st.session_state.get("current_t", t_min), t_min, t_max)),
            step=0.05,
        )
        st.session_state["current_t"] = current_t

        cur_idx = int((df["timestamp"] - current_t).abs().idxmin())
        cur_row = df.iloc[cur_idx]
        trail_df = df[(df["timestamp"] >= current_t - trail_sec) & (df["timestamp"] <= current_t)]
        utterances = st.session_state["transcript_data"].get("utterances", [])

        col_3d, col_transcript = st.columns([1.35, 1.0])

        with col_3d:
            fig = go.Figure()
            if selected_mesh is not None:
                verts, faces = load_mesh_for_plotly(str(selected_mesh), max_faces=cfg.max_mesh_faces_display)
                if show_gaussian_hm:
                    v_intensities = compute_sliding_vertex_heatmap(
                        verts, trail_df, current_t, spatial_sigma_mm=cfg.hololens_2_spatial_error_mm
                    )
                    fig.add_trace(
                        go.Mesh3d(
                            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                            intensity=v_intensities, colorscale="Jet", showscale=False,
                            opacity=0.85, name="Gaze Heatmap",
                        )
                    )
                else:
                    fig.add_trace(
                        go.Mesh3d(
                            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                            color="lightgray", opacity=0.45, flatshading=False, name="Artifact Mesh",
                        )
                    )

            if show_full_path:
                fig.add_trace(
                    go.Scatter3d(
                        x=df[x_col], y=df[y_col], z=df[z_col],
                        mode="lines",
                        line=dict(color="rgba(120,120,120,0.28)", width=2),
                        name="Full Scanpath",
                    )
                )

            if len(trail_df) > 0:
                fig.add_trace(
                    go.Scatter3d(
                        x=trail_df[x_col], y=trail_df[y_col], z=trail_df[z_col],
                        mode="lines+markers",
                        marker=dict(size=3, color=trail_df[color_by], colorscale="Turbo", showscale=True),
                        line=dict(color="crimson", width=5),
                        name=f"Trail ({trail_sec:.1f}s)",
                    )
                )

            fig.add_trace(
                go.Scatter3d(
                    x=[cur_row[x_col]], y=[cur_row[y_col]], z=[cur_row[z_col]],
                    mode="markers",
                    marker=dict(size=8, color="yellow", line=dict(color="black", width=2)),
                    name="Active Gaze Hit",
                )
            )

            if show_eye_ray:
                fig.add_trace(
                    go.Scatter3d(
                        x=[cur_row["localEyeOriginX"], cur_row[x_col]],
                        y=[cur_row["localEyeOriginY"], cur_row[y_col]],
                        z=[cur_row["localEyeOriginZ"], cur_row[z_col]],
                        mode="lines+markers",
                        marker=dict(size=4, color="cyan"),
                        line=dict(color="cyan", width=3, dash="dash"),
                        name="Eye Ray",
                    )
                )

            fig.update_layout(
                height=560,
                margin=dict(l=0, r=0, t=25, b=0),
                scene=dict(aspectmode="data"),
                legend=dict(orientation="h", y=1.02),
            )
            st.plotly_chart(fig, use_container_width=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Speed (mm/s)", f"{cur_row['speed_mm_s']:.1f}")
            m2.metric("Ang. Vel (deg/s)", f"{cur_row['ang_vel_deg_s']:.1f}")
            m3.metric("State", "Fixation" if cur_row["is_fixation"] else "Saccade")
            m4.metric("View Dist (mm)", f"{cur_row['view_dist_mm']:.0f}")

            st.plotly_chart(build_kinematics_timeline(df, current_t, utterances), use_container_width=True)

        with col_transcript:
            st.subheader("Japanese Audio & Editable Transcript")
            audio_str = str(sel_row.get("raw_audio_path", ""))
            if audio_str and Path(audio_str).exists():
                st.audio(audio_str)
            else:
                st.info("No audio file found in this artifact's folder.")

            active_utts = [u for u in utterances if u["start"] <= current_t <= u["end"]]
            if active_utts:
                st.success(f"**[{active_utts[0]['start']:.2f}s – {active_utts[0]['end']:.2f}s]** {active_utts[0]['text']}")

            if utterances:
                jump_options = {f"[{u['start']:.2f}s - {u['end']:.2f}s] {u['text'][:35]}": u["start"] for u in utterances}
                chosen_label = st.selectbox("Jump Slider to Utterance", list(jump_options.keys()))
                if st.button("Jump to Selected Utterance"):
                    st.session_state["current_t"] = float(jump_options[chosen_label])
                    st.rerun()

            utt_df = pd.DataFrame(utterances) if utterances else pd.DataFrame(columns=["id", "start", "end", "text", "verified"])
            display_cols = [c for c in ["id", "start", "end", "text", "verified"] if c in utt_df.columns]
            edited_df = st.data_editor(
                utt_df[display_cols],
                num_rows="dynamic",
                use_container_width=True,
                height=460,
                column_config={
                    "id": st.column_config.NumberColumn("ID", disabled=True, width="small"),
                    "start": st.column_config.NumberColumn("Start (s)", format="%.2f", width="small"),
                    "end": st.column_config.NumberColumn("End (s)", format="%.2f", width="small"),
                    "text": st.column_config.TextColumn("Transcript (JA)", width="large"),
                    "verified": st.column_config.CheckboxColumn("Verified", width="small"),
                },
            )

            if st.button("Save Transcript Changes", type="primary"):
                cfg.processed_transcript_dir.mkdir(parents=True, exist_ok=True)
                if transcript_path.exists():
                    shutil.copy2(transcript_path, transcript_path.with_suffix(".json.bak"))

                updated_utts = []
                for idx, row in edited_df.iterrows():
                    orig_words = utterances[idx].get("words", []) if idx < len(utterances) else []
                    updated_utts.append(
                        {
                            "id": int(idx),
                            "start": round(float(row["start"]), 3),
                            "end": round(float(row["end"]), 3),
                            "text": str(row["text"]).strip(),
                            "verified": bool(row.get("verified", False)),
                            "words": orig_words,
                        }
                    )
                st.session_state["transcript_data"]["utterances"] = updated_utts
                with open(transcript_path, "w", encoding="utf-8") as f:
                    json.dump(st.session_state["transcript_data"], f, ensure_ascii=False, indent=2)
                st.cache_data.clear()
                st.toast(f"Saved {len(updated_utts)} utterances to {transcript_path.name}")


if __name__ == "__main__":
    main()