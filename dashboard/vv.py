import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from config import KinematicsConfig
from dashboard.geometry_view import (
    apply_up_axis_transform,
    compute_pov_camera,
    compute_scene_bounds,
    compute_sliding_vertex_heatmap,
    lift_surface_marker,
    load_textured_mesh_for_plotly,
)
from dashboard.inspector_views import (
    build_kinematics_timeline,
    render_eda_tab,
    render_smoke_test_tab,
)
from dashboard.replay_view import (
    extract_unrolled_textured_mesh,
    load_json_safe,
    render_full_replay_dashboard,
    render_realtime_synced_player,
)
from dashboard.transcript_panel import _normalize_transcript_payload, render_transcript_panel
from dashboard.visitor_view import render_visitors_view
from processing.geometry_align import resolve_mesh_path
from processing.metadata import filter_sessions, parse_dynamic_session_path

st.set_page_config(page_title="Dynamic 3D Jōmon Gaze Inspector (Unconditioned)", layout="wide")


def _resolve_architecture_image_path() -> Path | None:
    candidates = [
        ROOT_DIR / "architecture.webp",
        Path(__file__).resolve().parent / "architecture.webp",
        Path("architecture.webp"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _arrow(label: str = "", dashed: bool = False) -> str:
    dash_attr = ' stroke-dasharray="4,3"' if dashed else ""
    lbl = f'<span class="arrow-lbl">{label}</span>' if label else ""
    return f"""
    <div class="arrow-row">
      <svg width="18" height="22" viewBox="0 0 18 22" aria-hidden="true">
        <defs>
          <marker id="m_arr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b" />
          </marker>
        </defs>
        <line x1="9" y1="1" x2="9" y2="17" stroke="#1e293b" stroke-width="1.7"{dash_attr} marker-end="url(#m_arr)" />
      </svg>
      {lbl}
    </div>
    """


def _build_nested_architecture_html(view_mode: str = "full") -> str:
    css = """
    <style>
      * { box-sizing: border-box; }
      body {
        margin: 0;
        padding: 14px;
        background: #ffffff;
        color: #0f172a;
        font-family: "Inter", "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        line-height: 1.32;
      }
      .canvas {
        max-width: 1320px;
        margin: 0 auto;
        background: #ffffff;
        border: 1.5px solid #94a3b8;
        border-radius: 14px;
        padding: 18px 20px;
      }
      .top-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        flex-wrap: wrap;
        padding-bottom: 10px;
        margin-bottom: 14px;
        border-bottom: 2px solid #0f172a;
      }
      .top-bar h2 { margin: 0; font-size: 1.12rem; font-weight: 700; }
      .chip {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 999px;
        border: 1px solid #cbd5e1;
        background: #f1f5f9;
        color: #1e293b;
      }
      .lvl1 {
        border: 1.5px solid #94a3b8;
        border-radius: 12px;
        padding: 12px 14px;
        background: #f8fafc;
        margin-bottom: 12px;
      }
      .lvl1-hdr {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 10px;
        font-size: 0.76rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.05em;
      }
      .g2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
      .g3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
      .stack { display: flex; flex-direction: column; }
      .lvl2 {
        border-radius: 10px;
        padding: 9px 10px;
        border: 1.5px solid #64748b;
        background: #ffffff;
      }
      .lvl2-title-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        margin-bottom: 6px;
      }
      .lvl2-title { font-size: 0.81rem; font-weight: 700; color: #0f172a; }
      .dim {
        font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.67rem;
        font-weight: 600;
        padding: 1px 6px;
        border-radius: 5px;
        background: rgba(15, 23, 42, 0.08);
      }
      .lvl3-box {
        border-radius: 7px;
        padding: 6px 8px;
        border: 1px solid rgba(15, 23, 42, 0.22);
        background: rgba(255, 255, 255, 0.86);
        margin-top: 6px;
        font-size: 0.71rem;
      }
      .lvl3-box:first-child { margin-top: 0; }
      .lvl3-lbl { font-weight: 700; font-size: 0.71rem; color: #0f172a; display: block; margin-bottom: 2px; }
      .micro-list { margin: 0; padding-left: 14px; font-size: 0.69rem; color: #1e293b; }
      .t-mint { background: #ecfdf5; border-color: #10b981; }
      .t-blue { background: #eff6ff; border-color: #3b82f6; }
      .t-violet { background: #f5f3ff; border-color: #8b5cf6; }
      .arrow-row { display: flex; align-items: center; justify-content: center; gap: 6px; height: 22px; }
      .arrow-lbl {
        font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.66rem;
        color: #334155;
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 4px;
        padding: 0 6px;
      }
    </style>
    """
    body = f"""
    <div class="lvl1">
      <div class="lvl1-hdr">
        <span>Unconditioned Stage 5 Pipeline &amp; Full Input/Output Replay</span>
        <span class="chip">Conditioning: Disabled · Full I/O Replay Enabled</span>
      </div>
      <div class="g2">
        <div class="lvl2 t-mint">
          <div class="lvl2-title-row"><span class="lvl2-title">1. Unconditioned Kinematics &amp; Mesh Inputs</span><span class="dim">30 Hz</span></div>
          <div class="lvl3-box"><span class="lvl3-lbl">Inputs Captured</span><ul class="micro-list"><li><code>ctx_pos_mm</code>, <code>eye_orig_mm</code>, <code>surface_cloud_mm</code></li><li>No speech/text or metadata conditioning injected</li></ul></div>
        </div>
        <div class="lvl2 t-blue">
          <div class="lvl2-title-row"><span class="lvl2-title">2. Full Rollout Outputs &amp; Replay JSON</span><span class="dim">ADE / FDE / F1</span></div>
          <div class="lvl3-box"><span class="lvl3-lbl">Outputs Captured</span><ul class="micro-list"><li><code>pred_pos_mm</code>, <code>pred_fix_prob</code>, <code>step_err_mm</code> &amp; 5s snapshots</li><li>Step-by-step inputs &amp; outputs exported for replay</li></ul></div>
        </div>
      </div>
    </div>
    """
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8" />{css}</head><body><div class="canvas"><div class="top-bar"><h2>Unconditioned Gaze Trajectory &amp; Full I/O Replay</h2><span class="chip">{view_mode}</span></div>{body}</div></body></html>"""


def render_methodology_tab() -> None:
    st.subheader("Unconditioned Pipeline & Full Input/Output Replay Reference")
    st.markdown(
        "This pipeline trains and evaluates 3D surface-grounded gaze trajectory forecasting **without conditioning** "
        "(zero speech/text or external conditioning vectors) and exports **full input and output replay** traces "
        "(context kinematics, eye origin, surface cloud, predicted positions, fixation probabilities, errors, and 5s snapshots)."
    )
    components.html(_build_nested_architecture_html("full"), height=280, scrolling=False)
    arch_img_path = _resolve_architecture_image_path()
    if arch_img_path is not None:
        st.image(str(arch_img_path), caption="Static Architecture Reference", use_container_width=True)


def render_full_io_replay_tab(replay_root: Path) -> None:
    st.subheader("Full Input & Output Replay Explorer")
    render_full_replay_dashboard(replay_root)

    replay_files = sorted(replay_root.rglob("replays/*.json")) if replay_root.exists() else []
    if not replay_files:
        return

    st.markdown("### Full Step-by-Step Input & Output Trace")
    sel_file = st.selectbox(
        "Select Replay JSON for Full I/O Inspection",
        replay_files,
        format_func=lambda p: f"{p.parent.parent.name} / {p.name}",
        key="full_io_tab_select",
    )
    payload = load_json_safe(sel_file, {})
    full_io = payload.get("full_io_replay", {})
    inp = full_io.get("inputs", {})
    out = full_io.get("outputs", {})

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Full Inputs Summary**")
        st.json({
            "conditioning": payload.get("conditioning", "none"),
            "session_key": payload.get("session_key", ""),
            "ctx_pos_steps": len(inp.get("ctx_pos_mm", [])),
            "ctx_feature_dim": inp.get("ctx_feature_dim"),
            "eye_orig_steps": len(inp.get("eye_orig_mm", [])),
            "surface_cloud_points": len(inp.get("surface_cloud_mm", [])),
            "vessel_radius_mm": inp.get("vessel_radius_mm"),
        })
    with c2:
        st.markdown("**Full Outputs Summary**")
        st.json({
            "rollout_mode": payload.get("rollout_mode", ""),
            "pred_pos_steps": len(out.get("pred_pos_mm", [])),
            "pred_fix_steps": len(out.get("pred_fix_prob", [])),
            "rollout_chunks": len(out.get("rollout_chunks", [])),
            "metrics": payload.get("metrics", {}),
            "loss": payload.get("loss"),
        })

    if payload.get("steps"):
        st.dataframe(pd.DataFrame(payload["steps"]), use_container_width=True, height=320)


@st.cache_data
def load_manifest_and_audit(version: str):
    cfg = KinematicsConfig(dataset_version=version)
    if cfg.manifest_path.exists():
        df = pd.read_parquet(cfg.manifest_path)
    else:
        traj_files = sorted(cfg.processed_traj_dir.glob("*.parquet")) if cfg.processed_traj_dir.exists() else []
        rows = []
        for p in traj_files:
            meta = parse_dynamic_session_path(p, root_dir=cfg.processed_traj_dir)
            meta["traj_parquet_path"] = str(p)
            rows.append(meta)
        df = pd.DataFrame(rows)

    audit_df = pd.read_parquet(cfg.folder_audit_path) if cfg.folder_audit_path.exists() else pd.DataFrame()
    if not df.empty:
        verified_flags, utt_counts, review_counts = [], [], []
        for key in df["session_key"]:
            t_json = cfg.processed_transcript_dir / f"{key}_transcript.json"
            if t_json.exists():
                with open(t_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                utts = data.get("utterances", [])
                utt_counts.append(len(utts))
                verified_flags.append(bool(utts) and all(bool(u.get("verified", False)) for u in utts))
                review_counts.append(sum(1 for u in utts if bool(u.get("needs_review", False))))
            else:
                utt_counts.append(0)
                verified_flags.append(False)
                review_counts.append(0)
        df["transcript_verified"] = verified_flags
        df["num_utterances"] = utt_counts
        df["review_utterances"] = review_counts

    return df, audit_df


@st.cache_data
def load_trajectory(parquet_path: str) -> pd.DataFrame:
    return pd.read_parquet(parquet_path)


def _step_widget_key(widget_key: str, nav_key: str, options: list[str], delta: int) -> None:
    if not options:
        return
    current = st.session_state.get(widget_key) or st.session_state.get(nav_key)
    idx = options.index(current) if current in options else 0
    new_idx = int(np.clip(idx + delta, 0, len(options) - 1))
    chosen = options[new_idx]
    st.session_state[widget_key] = chosen
    st.session_state[nav_key] = chosen


def is_public_domain_visitor() -> bool:
    headers = st.context.headers
    return headers.get("X-Public-Domain-Access") == "1"


def main() -> None:
    if is_public_domain_visitor():
        sel_version = st.selectbox("Dataset Version", ["v1", "v2", "raw"], index=0)
        cfg = KinematicsConfig(dataset_version=sel_version)
        manifest_df, audit_df = load_manifest_and_audit(sel_version)
        render_visitors_view(
            cfg=cfg,
            manifest_df=manifest_df,
            load_trajectory_fn=load_trajectory,
            replay_root=Path("replay_bundles"),
        )
    else:
        st.title("Dynamic 3D Jōmon Gaze Trajectory Inspector (Unconditioned · Full I/O Replay)")

        with st.sidebar:
            st.header("Dataset & Filters")
            editor_mode = st.toggle("Editor Mode", value=True)
            sel_version = st.selectbox("Dataset Version", ["v1", "v2", "raw"], index=0)
            cfg = KinematicsConfig(dataset_version=sel_version)
            manifest_df, audit_df = load_manifest_and_audit(sel_version)

            if manifest_df.empty:
                st.warning(f"No processed trajectories found for `{sel_version}`. Run `ingest_gaze.py --version {sel_version}` first.")
                return

            sel_artifact = st.selectbox("Object Type", ["all", "pottery", "dogu"])
            sel_completeness = st.selectbox("Session Folder Status", ["all", "complete_only", "incomplete_only"])
            sel_split = st.selectbox("Split", ["all", "train", "val (Held-out)"])
            split_arg = "val" if sel_split.startswith("val") else sel_split

            sub_df = filter_sessions(
                manifest_df,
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
            unverified_only = st.checkbox("Unverified Transcripts Only (Review Queue)", value=False)
            needs_review_only = st.checkbox("Has Flagged Utterances (needs_review)", value=False)

            filtered_df = filter_sessions(
                manifest_df,
                artifact_type=sel_artifact,
                vessel_ids=sel_vessels or None,
                session_folders=sel_folders or None,
                completeness=sel_completeness,
                split=split_arg,
                val_vessel_ids=cfg.val_vessel_ids,
                verified_only=verified_only,
            )
            if unverified_only and not filtered_df.empty and "transcript_verified" in filtered_df.columns:
                filtered_df = filtered_df[~filtered_df["transcript_verified"]]
            if needs_review_only and not filtered_df.empty and "review_utterances" in filtered_df.columns:
                filtered_df = filtered_df[filtered_df["review_utterances"] > 0]

        tab_visitors, tab_inspector, tab_eda, tab_docs, tab_smoke, replay_tab = st.tabs([
            "Visitors View",
            "3D Trajectory Inspector",
            "Dataset EDA & Folder Audit",
            "Processing & Math Reference",
            "Smoke Test & Combinations Inspector",
            "Full I/O Replay & Eval",
        ])

        with tab_visitors:
            render_visitors_view(
                cfg=cfg,
                manifest_df=manifest_df,
                load_trajectory_fn=load_trajectory,
                replay_root=Path("replay_bundles"),
            )

        with tab_eda:
            render_eda_tab(manifest_df, audit_df)

        with tab_docs:
            render_methodology_tab()

        with tab_inspector:
            if filtered_df.empty:
                st.error("No sessions match the selected sidebar filters.")
                return

            session_folders_in_filter = sorted(filtered_df["session_folder"].unique().tolist())
            if not session_folders_in_filter:
                st.error("No sessions match the selected sidebar filters.")
                return

            if st.session_state.get("nav_session_folder") not in session_folders_in_filter:
                st.session_state["nav_session_folder"] = session_folders_in_filter[0]

            nav_s1, nav_s2, nav_s3, nav_i1, nav_i2, nav_i3 = st.columns([0.7, 2.2, 0.7, 0.7, 2.4, 0.7])
            with nav_s1:
                st.button(
                    "◀ Sess",
                    key="btn_prev_sess",
                    use_container_width=True,
                    on_click=_step_widget_key,
                    args=("select_session_folder", "nav_session_folder", session_folders_in_filter, -1),
                )
            with nav_s2:
                chosen_folder = st.selectbox(
                    "Participant / Session Folder",
                    session_folders_in_filter,
                    index=session_folders_in_filter.index(st.session_state["nav_session_folder"]),
                    key="select_session_folder",
                )
                st.session_state["nav_session_folder"] = chosen_folder
            with nav_s3:
                st.button(
                    "Sess ▶",
                    key="btn_next_sess",
                    use_container_width=True,
                    on_click=_step_widget_key,
                    args=("select_session_folder", "nav_session_folder", session_folders_in_filter, +1),
                )

            folder_df = filtered_df[filtered_df["session_folder"] == chosen_folder].reset_index(drop=True)
            instance_keys = folder_df["session_key"].tolist()
            if not instance_keys:
                st.warning("No data instances found in this session folder.")
                return

            if st.session_state.get("active_folder_for_inst") != chosen_folder:
                st.session_state["active_folder_for_inst"] = chosen_folder
                st.session_state["nav_session_key"] = instance_keys[0]
            elif st.session_state.get("nav_session_key") not in instance_keys:
                st.session_state["nav_session_key"] = instance_keys[0]

            with nav_i1:
                st.button(
                    "◀ Inst",
                    key="btn_prev_inst",
                    use_container_width=True,
                    on_click=_step_widget_key,
                    args=("select_session_key", "nav_session_key", instance_keys, -1),
                )
            with nav_i2:
                selected_key = st.selectbox(
                    "Data Instance (Artifact)",
                    instance_keys,
                    index=instance_keys.index(st.session_state["nav_session_key"]),
                    format_func=lambda k: (
                        f"{folder_df.loc[folder_df['session_key'] == k, 'vessel_id'].values[0]} "
                        f"({folder_df.loc[folder_df['session_key'] == k, 'artifact_type'].values[0]}) "
                        f"{'✓' if folder_df.loc[folder_df['session_key'] == k, 'transcript_verified'].values[0] else '○'}"
                    ),
                    key="select_session_key",
                )
                st.session_state["nav_session_key"] = selected_key
            with nav_i3:
                st.button(
                    "Inst ▶",
                    key="btn_next_inst",
                    use_container_width=True,
                    on_click=_step_widget_key,
                    args=("select_session_key", "nav_session_key", instance_keys, +1),
                )

            sel_row = folder_df[folder_df["session_key"] == selected_key].iloc[0]

            with st.sidebar:
                st.divider()
                st.header("3D Viewport & POV")
                mesh_files = (
                    sorted(p for p in cfg.raw_mesh_dir.rglob("*") if p.suffix.lower() in {".obj", ".ply", ".glb", ".stl"})
                    if cfg.raw_mesh_dir.exists()
                    else []
                )
                default_mesh = resolve_mesh_path(
                    cfg.raw_mesh_dir,
                    sel_row["vessel_id"],
                    sel_row["vessel_base_id"],
                    raw_gaze_path=str(sel_row.get("raw_gaze_path", "")),
                )
                default_idx = mesh_files.index(default_mesh) if (default_mesh in mesh_files) else 0
                selected_mesh = (
                    st.selectbox("3D Mesh Override", mesh_files, index=default_idx, format_func=lambda p: p.name)
                    if mesh_files
                    else None
                )

                upright_z_up = st.checkbox("Stand Pottery Upright (Y-up → Z-up)", value=True)
                follow_pov = st.checkbox("Participant POV Direction (Uncheck for Free Angle)", value=False)
                if st.button("Reset Free Camera", key="insp_reset_cam", use_container_width=True):
                    st.session_state["insp_force_cam"] = True
                use_projected = st.checkbox("Use Surface-Projected Coordinates", value=True)
                show_eye_ray = st.checkbox("Show 3D Eye Ray Pointer", value=True)
                show_gaussian_hm = st.checkbox("Overlay Sliding Gaussian Heatmap", value=False)
                show_full_path = st.checkbox("Show Full Session Scanpath", value=False)
                color_by = st.selectbox("Path Color Metric", ["timestamp", "speed_mm_s", "ang_vel_deg_s"])

            df = load_trajectory(sel_row["traj_parquet_path"])
            x_col = "proj_x" if (use_projected and "proj_x" in df.columns) else "x_smooth"
            y_col = "proj_y" if (use_projected and "proj_y" in df.columns) else "y_smooth"
            z_col = "proj_z" if (use_projected and "proj_z" in df.columns) else "z_smooth"
            n_frames = len(df)
            audio_str = str(sel_row.get("raw_audio_path", ""))
            transcript_path = cfg.processed_transcript_dir / f"{selected_key}_transcript.json"

            if st.session_state.get("loaded_session") != selected_key:
                raw_t_data = None
                if transcript_path.exists():
                    with open(transcript_path, "r", encoding="utf-8") as f:
                        raw_t_data = json.load(f)
                st.session_state["transcript_data"] = _normalize_transcript_payload(
                    raw_t_data,
                    session_key=selected_key,
                    sel_row=sel_row,
                    audio_str=audio_str,
                )
                st.session_state["loaded_session"] = selected_key
                st.session_state["cur_idx"] = 0
                st.session_state["utt_idx"] = 0
                st.session_state["realtime_mode"] = False

            ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.2, 1.3, 0.9, 0.9, 1.3])
            with ctrl1:
                win_mode = st.selectbox("Gaze Window Mode", ["Time Window (s)", "Gaze Points (frames)"])
            with ctrl2:
                if win_mode == "Time Window (s)":
                    win_sec = st.slider("Window Span (s)", min_value=0.05, max_value=1.00, value=0.50, step=0.05)
                    win_pts = None
                else:
                    win_pts = st.slider("Window Points", min_value=1, max_value=30, value=5, step=1)
                    win_sec = None
            with ctrl3:
                st.write("")
                if st.button("◀ Prev", use_container_width=True):
                    st.session_state["realtime_mode"] = False
                    cur_i = int(st.session_state.get("cur_idx", 0))
                    if win_mode == "Gaze Points (frames)":
                        st.session_state["cur_idx"] = max(0, cur_i - win_pts)
                    else:
                        cand_i = int((df["timestamp"] - (float(df.iloc[cur_i]["timestamp"]) - win_sec)).abs().idxmin())
                        st.session_state["cur_idx"] = max(0, min(cur_i - 1, cand_i))
            with ctrl4:
                st.write("")
                if st.button("Next ▶", use_container_width=True):
                    st.session_state["realtime_mode"] = False
                    cur_i = int(st.session_state.get("cur_idx", 0))
                    if win_mode == "Gaze Points (frames)":
                        st.session_state["cur_idx"] = min(n_frames - 1, cur_i + win_pts)
                    else:
                        cand_i = int((df["timestamp"] - (float(df.iloc[cur_i]["timestamp"]) + win_sec)).abs().idxmin())
                        st.session_state["cur_idx"] = min(n_frames - 1, max(cur_i + 1, cand_i))
            with ctrl5:
                st.write("")
                rt_active = st.session_state.get("realtime_mode", False)
                if st.button(
                    "Exit Live Replay" if rt_active else "▶ Launch 60FPS Synced Replay",
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state["realtime_mode"] = not rt_active
                    st.rerun()

            full_pts = apply_up_axis_transform(
                df[[x_col, y_col, z_col]].to_numpy(dtype=np.float32),
                upright_z_up,
            )
            all_eye_orig = apply_up_axis_transform(
                df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float32),
                upright_z_up,
            )

            if selected_mesh is not None:
                verts, faces, vertex_colors = load_textured_mesh_for_plotly(str(selected_mesh), max_faces=8000)
                uv_tex = extract_unrolled_textured_mesh(str(selected_mesh), upright_z_up=upright_z_up, max_faces=8000)
            else:
                verts, faces, vertex_colors = (
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0, 3), dtype=np.int32),
                    None,
                )
                uv_tex = None

            verts = apply_up_axis_transform(verts, upright_z_up)
            mesh_center, box_r = compute_scene_bounds(verts, full_pts)
            utterances = st.session_state["transcript_data"].get("utterances", [])

            if st.session_state.get("realtime_mode", False):
                render_realtime_synced_player(
                    verts=verts,
                    faces=faces,
                    vertex_colors=vertex_colors,
                    full_pts=full_pts,
                    eye_orig_pts=all_eye_orig,
                    timestamps=df["timestamp"].to_numpy(dtype=np.float32),
                    speeds=df["speed_mm_s"].to_numpy(dtype=np.float32),
                    ang_vels=df["ang_vel_deg_s"].to_numpy(dtype=np.float32),
                    fixations=df["is_fixation"].to_numpy(dtype=bool),
                    utterances=utterances,
                    audio_path=audio_str,
                    win_mode=win_mode,
                    win_sec=win_sec or 0.5,
                    win_pts=win_pts or 5,
                    follow_pov=follow_pov,
                    show_eye_ray=show_eye_ray,
                    start_idx=int(st.session_state.get("cur_idx", 0)),
                    uv_tex_data=uv_tex,
                )
                return

            cur_idx = int(
                st.slider(
                    "Frame Index (Fine Scrubbing)",
                    min_value=0,
                    max_value=max(0, n_frames - 1),
                    value=int(np.clip(st.session_state.get("cur_idx", 0), 0, max(0, n_frames - 1))),
                    step=1,
                )
            )
            st.session_state["cur_idx"] = cur_idx
            cur_row = df.iloc[cur_idx]
            current_t = float(cur_row["timestamp"])
            max_t = float(df["timestamp"].max()) if n_frames > 0 else 60.0

            if win_mode == "Gaze Points (frames)":
                trail_df = df.iloc[max(0, cur_idx - win_pts + 1) : cur_idx + 1]
                window_label = f"Trail ({len(trail_df)} pts)"
            else:
                trail_df = df[(df["timestamp"] >= current_t - win_sec) & (df["timestamp"] <= current_t)]
                if trail_df.empty:
                    trail_df = df.iloc[[cur_idx]]
                window_label = f"Trail ({win_sec:.2f}s | {len(trail_df)} pts)"

            trail_pts = apply_up_axis_transform(
                trail_df[[x_col, y_col, z_col]].to_numpy(dtype=np.float32),
                upright_z_up,
            )
            cur_pt = full_pts[cur_idx]
            eye_orig_pt = all_eye_orig[cur_idx]
            lifted_cur_pt = lift_surface_marker(cur_pt, eye_orig_pt, lift_mm=1.2)

            v_rel = verts - mesh_center if len(verts) > 0 else verts
            full_rel = full_pts - mesh_center
            trail_rel = trail_pts - mesh_center
            cur_rel = lifted_cur_pt - mesh_center

            ray_vec = cur_pt - eye_orig_pt
            ray_norm = float(np.linalg.norm(ray_vec))
            ray_tail_rel = (cur_pt - (ray_vec / max(ray_norm, 1e-5)) * 70.0) - mesh_center

            col_3d, col_transcript = st.columns([1.2, 1.2])
            with col_3d:
                fig = go.Figure()
                if len(v_rel) > 0:
                    if show_gaussian_hm:
                        v_intensities = compute_sliding_vertex_heatmap(
                            v_rel,
                            trail_rel,
                            trail_df["timestamp"].to_numpy(dtype=np.float32),
                            current_t,
                            spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
                        )
                        fig.add_trace(
                            go.Mesh3d(
                                x=v_rel[:, 0], y=v_rel[:, 1], z=v_rel[:, 2],
                                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                                intensity=v_intensities, colorscale="Jet", showscale=False,
                                opacity=0.95, name="Gaze Heatmap",
                            )
                        )
                    else:
                        mesh_kwargs = dict(
                            x=v_rel[:, 0], y=v_rel[:, 1], z=v_rel[:, 2],
                            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                            opacity=1.0, flatshading=False,
                            lighting=dict(ambient=0.45, diffuse=0.62, specular=0.05),
                            name="Artifact Mesh",
                        )
                        if vertex_colors is not None and len(vertex_colors) == len(v_rel):
                            mesh_kwargs["vertexcolor"] = vertex_colors
                        else:
                            mesh_kwargs["color"] = "#8f7d67"
                        fig.add_trace(go.Mesh3d(**mesh_kwargs))

                if show_full_path:
                    fig.add_trace(
                        go.Scatter3d(
                            x=full_rel[:, 0], y=full_rel[:, 1], z=full_rel[:, 2],
                            mode="lines", line=dict(color="rgba(160,160,160,0.25)", width=1.5),
                            name="Full Scanpath",
                        )
                    )
                if len(trail_rel) > 0:
                    fig.add_trace(
                        go.Scatter3d(
                            x=trail_rel[:, 0], y=trail_rel[:, 1], z=trail_rel[:, 2],
                            mode="lines+markers",
                            marker=dict(size=5, color=trail_df[color_by], colorscale="Turbo", showscale=False),
                            line=dict(color="crimson", width=6),
                            name=window_label,
                        )
                    )
                fig.add_trace(
                    go.Scatter3d(
                        x=[cur_rel[0]], y=[cur_rel[1]], z=[cur_rel[2]],
                        mode="markers",
                        marker=dict(size=9, color="yellow", line=dict(color="black", width=2)),
                        name="Active Gaze Hit",
                    )
                )
                if show_eye_ray:
                    fig.add_trace(
                        go.Scatter3d(
                            x=[ray_tail_rel[0], cur_rel[0]],
                            y=[ray_tail_rel[1], cur_rel[1]],
                            z=[ray_tail_rel[2], cur_rel[2]],
                            mode="lines+markers",
                            marker=dict(size=4, color="cyan"),
                            line=dict(color="cyan", width=4, dash="dash"),
                            name="Eye Ray",
                        )
                    )

                ui_rev = f"insp_lock_{selected_key}_{selected_mesh}_{upright_z_up}"
                init_key = f"insp_cam_inited_{ui_rev}"
                need_default_cam = (not st.session_state.get(init_key, False)) or bool(
                    st.session_state.pop("insp_force_cam", False)
                )
                default_cam = dict(
                    eye=dict(x=1.05, y=-1.15, z=0.75),
                    center=dict(x=0, y=0, z=0),
                    up=dict(x=0, y=0, z=1),
                )
                sym_hidden_axis = dict(
                    visible=False, showgrid=False, zeroline=False, showline=False,
                    showticklabels=False, range=[-box_r, box_r], autorange=False, title="",
                )
                scene_cfg = dict(
                    aspectmode="cube",
                    uirevision=ui_rev,
                    bgcolor="#161920",
                    xaxis=sym_hidden_axis,
                    yaxis=sym_hidden_axis,
                    zaxis=sym_hidden_axis,
                )
                if follow_pov:
                    scene_cfg["camera"] = compute_pov_camera(
                        eye_orig_pt, cur_pt, mesh_center, follow_pov=True, cam_dist=1.65
                    )
                elif need_default_cam:
                    scene_cfg["camera"] = default_cam

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#161920",
                    height=520,
                    margin=dict(l=0, r=0, t=25, b=0),
                    legend=dict(orientation="h", y=1.02),
                    uirevision=ui_rev,
                    scene=scene_cfg,
                )
                st.session_state[init_key] = True
                st.plotly_chart(fig, use_container_width=True, key=f"insp_plot_{ui_rev}")

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Time (s)", f"{current_t:.2f}s")
                m2.metric("Speed (mm/s)", f"{cur_row['speed_mm_s']:.1f}")
                m3.metric("Ang. Vel (deg/s)", f"{cur_row['ang_vel_deg_s']:.1f}")
                m4.metric("State", "Fixation" if cur_row["is_fixation"] else "Saccade")
                m5.metric("View Dist (mm)", f"{cur_row['view_dist_mm']:.0f}")

                st.plotly_chart(build_kinematics_timeline(df, current_t, utterances), use_container_width=True)

            with col_transcript:
                render_transcript_panel(
                    cfg=cfg,
                    sel_row=sel_row,
                    selected_key=selected_key,
                    transcript_path=transcript_path,
                    df=df,
                    current_t=current_t,
                    max_t=max_t,
                    editor_mode=editor_mode,
                )

        with tab_smoke:
            render_smoke_test_tab(ROOT_DIR / "smoke_artifacts")

        with replay_tab:
            render_full_io_replay_tab(Path("replay_bundles"))


if __name__ == "__main__":
    main()