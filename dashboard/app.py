# import json
# import sys
# from pathlib import Path

# ROOT_DIR = Path(__file__).resolve().parent.parent
# if str(ROOT_DIR) not in sys.path:
#     sys.path.insert(0, str(ROOT_DIR))

# import numpy as np
# import pandas as pd
# import plotly.graph_objects as go
# import streamlit as st
# import streamlit.components.v1 as components

# from config import KinematicsConfig
# from dashboard.geometry_view import (
#     apply_up_axis_transform,
#     compute_pov_camera,
#     compute_scene_bounds,
#     compute_sliding_vertex_heatmap,
#     lift_surface_marker,
#     load_textured_mesh_for_plotly,
# )
# from dashboard.inspector_views import (
#     build_kinematics_timeline,
#     render_eda_tab,
#     render_smoke_test_tab,
# )
# from dashboard.replay_view import (
#     extract_unrolled_textured_mesh,
#     render_full_replay_dashboard,
#     render_realtime_synced_player,
# )
# from dashboard.transcript_panel import _normalize_transcript_payload, render_transcript_panel
# from dashboard.visitor_view import render_visitors_view
# from processing.geometry_align import resolve_mesh_path
# from processing.metadata import filter_sessions, parse_dynamic_session_path

# st.set_page_config(page_title="Dynamic 3D Jōmon Gaze & Speech Inspector", layout="wide")


# def _resolve_architecture_image_path() -> Path | None:
#     candidates = [
#         ROOT_DIR / "architecture.webp",
#         Path(__file__).resolve().parent / "architecture.webp",
#         Path("architecture.webp"),
#     ]
#     for p in candidates:
#         if p.exists():
#             return p
#     return None


# def _arrow(label: str = "", dashed: bool = False) -> str:
#     dash_attr = ' stroke-dasharray="4,3"' if dashed else ""
#     lbl = f'<span class="arrow-lbl">{label}</span>' if label else ""
#     return f"""
#     <div class="arrow-row">
#       <svg width="18" height="22" viewBox="0 0 18 22" aria-hidden="true">
#         <defs>
#           <marker id="m_arr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
#             <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b" />
#           </marker>
#         </defs>
#         <line x1="9" y1="1" x2="9" y2="17" stroke="#1e293b" stroke-width="1.7"{dash_attr} marker-end="url(#m_arr)" />
#       </svg>
#       {lbl}
#     </div>
#     """


# def _build_nested_architecture_html(view_mode: str = "full") -> str:
#     """
#     Renders deeply nested multi-level HTML/CSS/SVG schematics showing internal
#     sub-modules, gates, attention projections, EMA/VICReg dynamics, and surface snapping.
#     """
#     css = """
#     <style>
#       * { box-sizing: border-box; }
#       body {
#         margin: 0;
#         padding: 14px;
#         background: #ffffff;
#         color: #0f172a;
#         font-family: "Inter", "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
#         line-height: 1.32;
#       }
#       .canvas {
#         max-width: 1320px;
#         margin: 0 auto;
#         background: #ffffff;
#         border: 1.5px solid #94a3b8;
#         border-radius: 14px;
#         padding: 18px 20px;
#       }
#       .top-bar {
#         display: flex;
#         justify-content: space-between;
#         align-items: center;
#         gap: 12px;
#         flex-wrap: wrap;
#         padding-bottom: 10px;
#         margin-bottom: 14px;
#         border-bottom: 2px solid #0f172a;
#       }
#       .top-bar h2 {
#         margin: 0;
#         font-size: 1.12rem;
#         font-weight: 700;
#       }
#       .chip {
#         font-size: 0.72rem;
#         font-weight: 700;
#         padding: 3px 9px;
#         border-radius: 999px;
#         border: 1px solid #cbd5e1;
#         background: #f1f5f9;
#         color: #1e293b;
#       }
#       .chip-indep {
#         background: #fef3c7;
#         border-color: #f59e0b;
#         color: #78350f;
#       }

#       /* Level 1 outer container */
#       .lvl1 {
#         border: 1.5px solid #94a3b8;
#         border-radius: 12px;
#         padding: 12px 14px;
#         background: #f8fafc;
#         margin-bottom: 12px;
#       }
#       .lvl1:last-child { margin-bottom: 0; }
#       .lvl1-hdr {
#         display: flex;
#         justify-content: space-between;
#         align-items: center;
#         flex-wrap: wrap;
#         gap: 8px;
#         margin-bottom: 10px;
#         font-size: 0.76rem;
#         font-weight: 800;
#         text-transform: uppercase;
#         letter-spacing: 0.05em;
#       }

#       .g3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
#       .g2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
#       .g4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; }
#       .stack { display: flex; flex-direction: column; }

#       /* Level 2 module container */
#       .lvl2 {
#         border-radius: 10px;
#         padding: 9px 10px;
#         border: 1.5px solid #64748b;
#         background: #ffffff;
#       }
#       .lvl2-title-row {
#         display: flex;
#         justify-content: space-between;
#         align-items: center;
#         gap: 6px;
#         margin-bottom: 6px;
#       }
#       .lvl2-title {
#         font-size: 0.81rem;
#         font-weight: 700;
#         color: #0f172a;
#       }
#       .dim {
#         font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
#         font-size: 0.67rem;
#         font-weight: 600;
#         padding: 1px 6px;
#         border-radius: 5px;
#         background: rgba(15, 23, 42, 0.08);
#       }

#       /* Level 3 nested sub-blocks inside Level 2 */
#       .lvl3-box {
#         border-radius: 7px;
#         padding: 6px 8px;
#         border: 1px solid rgba(15, 23, 42, 0.22);
#         background: rgba(255, 255, 255, 0.86);
#         margin-top: 6px;
#         font-size: 0.71rem;
#       }
#       .lvl3-box:first-child { margin-top: 0; }
#       .lvl3-lbl {
#         font-weight: 700;
#         font-size: 0.71rem;
#         color: #0f172a;
#         display: block;
#         margin-bottom: 2px;
#       }
#       .micro-list {
#         margin: 0;
#         padding-left: 14px;
#         font-size: 0.69rem;
#         color: #1e293b;
#       }
#       .micro-list li { margin-bottom: 1px; }

#       .t-mint { background: #ecfdf5; border-color: #10b981; }
#       .t-blue { background: #eff6ff; border-color: #3b82f6; }
#       .t-amber { background: #fffbeb; border-color: #f59e0b; }
#       .t-violet { background: #f5f3ff; border-color: #8b5cf6; }
#       .t-rose { background: #fff1f2; border-color: #f43f5e; }
#       .t-cyan { background: #ecfeff; border-color: #06b6d4; }

#       .model-shell {
#         border: 1.5px dashed #475569;
#         border-radius: 12px;
#         padding: 11px;
#         background: #ffffff;
#       }
#       .model-top {
#         display: flex;
#         justify-content: space-between;
#         align-items: center;
#         gap: 6px;
#         padding-bottom: 6px;
#         margin-bottom: 8px;
#         border-bottom: 1px solid #e2e8f0;
#       }
#       .model-top strong { font-size: 0.86rem; }
#       .model-top span {
#         font-size: 0.67rem;
#         font-weight: 700;
#         background: #e0e7ff;
#         color: #1e3a8a;
#         padding: 2px 7px;
#         border-radius: 999px;
#       }

#       .arrow-row {
#         display: flex;
#         align-items: center;
#         justify-content: center;
#         gap: 6px;
#         height: 22px;
#       }
#       .arrow-lbl {
#         font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
#         font-size: 0.66rem;
#         color: #334155;
#         background: #f1f5f9;
#         border: 1px solid #cbd5e1;
#         border-radius: 4px;
#         padding: 0 6px;
#       }
#       .loss-banner {
#         margin-top: 10px;
#         padding: 9px 12px;
#         border-radius: 8px;
#         background: #0f172a;
#         color: #f8fafc;
#         font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
#         font-size: 0.71rem;
#         overflow-x: auto;
#       }
#       @media (max-width: 1020px) {
#         .g3, .g2, .g4 { grid-template-columns: 1fr; }
#       }
#     </style>
#     """

#     stage_a = f"""
#     <div class="lvl1">
#       <div class="lvl1-hdr">
#         <span>Stage A · 90 Hz Ingestion, Kinematics, 3D Raycast Alignment &amp; Japanese ASR</span>
#         <span class="chip">3 Parallel Streams &#8594; v1 Session Artifacts</span>
#       </div>
#       <div class="g3">
#         <!-- Stream 1: Gaze -->
#         <div class="stack">
#           <div class="lvl2 t-mint">
#             <div class="lvl2-title-row"><span class="lvl2-title">1. ingest_gaze.py (90 Hz TSV)</span><span class="dim">31 cols</span></div>
#             <div class="lvl3-box">
#               <span class="lvl3-lbl">Validation &amp; Chronology</span>
#               <ul class="micro-list">
#                 <li>Schema &amp; NaN check on gaze/head/eye vectors</li>
#                 <li>Stable <code>mergesort</code> + duplicate removal</li>
#               </ul>
#             </div>
#             <div class="lvl3-box">
#               <span class="lvl3-lbl">Dropout Gate (&Delta;t_k &gt; 0.10 s)</span>
#               <ul class="micro-list">
#                 <li>Sets <code>is_dropout = True</code> on gaps &gt; 0.10 s or bad tracking</li>
#                 <li>Splits into isolated non-dropout segments</li>
#               </ul>
#             </div>
#           </div>
#           {_arrow("per non-dropout run")}
#           <div class="lvl2 t-mint">
#             <div class="lvl2-title-row"><span class="lvl2-title">2. Savitzky–Golay &amp; I-VT Fixation</span><span class="dim">win=5, poly=2</span></div>
#             <div class="g2">
#               <div class="lvl3-box">
#                 <span class="lvl3-lbl">Kinematics</span>
#                 <ul class="micro-list">
#                   <li>Smooth <b>p_t</b> (win=5, poly=2)</li>
#                   <li><b>v_t</b>, <b>a_t</b>, speed (mm/s)</li>
#                 </ul>
#               </div>
#               <div class="lvl3-box">
#                 <span class="lvl3-lbl">I-VT Classifier</span>
#                 <ul class="micro-list">
#                   <li><code>&omega;_t &lt; 30.0&deg;/s</code></li>
#                   <li><code>&not;is_dropout</code> &rarr; fixation</li>
#                 </ul>
#               </div>
#             </div>
#           </div>
#         </div>

#         <!-- Stream 2: 3D Mesh -->
#         <div class="stack">
#           <div class="lvl2 t-blue">
#             <div class="lvl2-title-row"><span class="lvl2-title">1. geometry_align.py (3D Mesh)</span><span class="dim">.obj/.ply/.stl/.glb</span></div>
#             <div class="lvl3-box">
#               <span class="lvl3-lbl">Ray–Mesh Intersection (5.0 mm Gate)</span>
#               <ul class="micro-list">
#                 <li>Intersects pottery-local eye rays against artifact mesh</li>
#                 <li>Accepts hit if residual &le; <b>5.0 mm</b></li>
#               </ul>
#             </div>
#             <div class="lvl3-box">
#               <span class="lvl3-lbl">Closest-Surface Fallback</span>
#               <ul class="micro-list">
#                 <li>Projects to nearest surface point on ray/silhouette miss</li>
#               </ul>
#             </div>
#           </div>
#           {_arrow("(x, -z, y) upright")}
#           <div class="lvl2 t-blue">
#             <div class="lvl2-title-row"><span class="lvl2-title">2. Canonical .npz Surface Cache</span><span class="dim">32,768 pts</span></div>
#             <div class="lvl3-box">
#               <span class="lvl3-lbl">Cached Geometry &amp; Scale</span>
#               <ul class="micro-list">
#                 <li><b>32,768</b> surface points + upright transform <code>(x, -z, y)</code></li>
#                 <li>Estimates vessel radius <b>R_vessel</b> (mm)</li>
#               </ul>
#             </div>
#           </div>
#         </div>

#         <!-- Stream 3: Audio ASR -->
#         <div class="stack">
#           <div class="lvl2 t-amber">
#             <div class="lvl2-title-row"><span class="lvl2-title">1. transcribe_audio.py (Audio)</span><span class="dim">16 kHz mono</span></div>
#             <div class="lvl3-box">
#               <span class="lvl3-lbl">Decode &amp; Denoise</span>
#               <ul class="micro-list">
#                 <li><code>av</code>/<code>ffmpeg</code> &rarr; 16 kHz mono + optional <code>noisereduce</code></li>
#               </ul>
#             </div>
#             <div class="lvl3-box">
#               <span class="lvl3-lbl">kotoba-whisper-v2.0-faster [ja]</span>
#               <ul class="micro-list">
#                 <li>Japanese ASR + word timestamps + Silero VAD (&le; 10 s)</li>
#                 <li>Pause/tail utterance splitting</li>
#               </ul>
#             </div>
#           </div>
#           {_arrow("sync to work-dir")}
#           <div class="lvl2 t-amber">
#             <div class="lvl2-title-row"><span class="lvl2-title">2. Session Transcript JSONs</span><span class="dim">380 sessions</span></div>
#             <div class="lvl3-box">
#               <span class="lvl3-lbl">Utterance Records</span>
#               <ul class="micro-list">
#                 <li>380 JSON files synced to working directory</li>
#               </ul>
#             </div>
#           </div>
#         </div>
#       </div>
#     </div>
#     """

#     stage_b = f"""
#     <div class="lvl1">
#       <div class="lvl1-hdr">
#         <span>Stage B · v1 Participant-Grouped Splits, 30 Hz Windows &amp; Foveated Conditioning</span>
#         <span class="chip">380 Sessions &#8226; 51 Folders &#8226; 30 Hz Grid</span>
#       </div>
#       <div class="g2">
#         <div class="lvl2 t-violet">
#           <div class="lvl2-title-row"><span class="lvl2-title">1. Dataset Splits &amp; 30 Hz Windows</span><span class="dim">stride 0.5 s</span></div>
#           <div class="lvl3-box">
#             <span class="lvl3-lbl">51 Folders (310 Spoken / 1,570 Utts; 70 Silent)</span>
#             <ul class="micro-list">
#               <li><b>269</b> train &nbsp;|&nbsp; <b>41</b> <code>val_spoken</code> &nbsp;|&nbsp; <b>70</b> <code>silent_test</code></li>
#             </ul>
#           </div>
#           <div class="lvl3-box">
#             <span class="lvl3-lbl">30 Hz Sliding Windows</span>
#             <ul class="micro-list">
#               <li>Context: <b>1.0 s = 30f</b> &nbsp;|&nbsp; Horizon: <b>0.5 s = 15f</b></li>
#               <li><b>18,278</b> train windows &nbsp;|&nbsp; <b>2,727</b> val windows</li>
#             </ul>
#           </div>
#         </div>
#         <div class="lvl2 t-mint">
#           <div class="lvl2-title-row"><span class="lvl2-title">2. Foveated Cloud &amp; 93-d Context</span><span class="dim">d = 64</span></div>
#           <div class="lvl3-box">
#             <span class="lvl3-lbl">256-pt Cloud + Gaze-Bias Attention</span>
#             <ul class="micro-list">
#               <li><b>128</b> global FPS + <b>128</b> foveal (&le; 30 mm) + <b>log(I_i + &varepsilon;)</b> bias</li>
#               <li><code>FoveatedSurfaceEncoder</code> (4-head attn) + <code>ContextConditioningEncoder</code> (<code>country_id</code>, <code>artifact_type_id</code>, <code>R_vessel</code>)</li>
#             </ul>
#           </div>
#           <div class="lvl3-box">
#             <span class="lvl3-lbl">93-d <code>ctx_x</code> (p_drop = 0.5)</span>
#             <ul class="micro-list">
#               <li><b>27</b> kin + <b>64</b> ja speech emb + mask + onset (speech dropout p=0.5)</li>
#             </ul>
#           </div>
#         </div>
#       </div>
#     </div>
#     """

#     head_and_snap = f"""
#     <div class="lvl2 t-violet">
#       <div class="lvl2-title-row"><span class="lvl2-title">Output Head &amp; Differentiable Surface Projection</span><span class="dim">32,768 pts</span></div>
#       <div class="g2">
#         <div class="lvl3-box">
#           <span class="lvl3-lbl">_KinematicHead</span>
#           <ul class="micro-list">
#             <li>Cumulative <code>&Delta;pos</code> &rarr; 3D trajectory</li>
#             <li><code>eye_dir</code>, <code>head_fwd</code> &amp; fixation logits</li>
#           </ul>
#         </div>
#         <div class="lvl3-box">
#           <span class="lvl3-lbl">snap_to_surface_cloud</span>
#           <ul class="micro-list">
#             <li><b>Hard-NN + soft-min STE</b> onto <b>32,768</b> mesh pts</li>
#             <li>Preserves surface geometry &amp; gradient flow</li>
#           </ul>
#         </div>
#       </div>
#     </div>
#     """

#     model_1 = f"""
#     <div class="model-shell">
#       <div class="model-top">
#         <strong>Model 1: GRUSeq2SeqBaseline</strong>
#         <span>STANDALONE &#8226; NOT ENSEMBLE</span>
#       </div>
#       <div class="lvl2 t-blue">
#         <div class="lvl2-title-row"><span class="lvl2-title">Conditioning &amp; Surface Encoders</span><span class="dim">d=64, 4h</span></div>
#         <div class="lvl3-box"><span class="lvl3-lbl">ContextConditioningEncoder</span><ul class="micro-list"><li><code>country_id</code>, <code>artifact_type_id</code>, <code>R_vessel</code> &rarr; 64-d</li></ul></div>
#         <div class="lvl3-box"><span class="lvl3-lbl">FoveatedSurfaceEncoder</span><ul class="micro-list"><li>256-pt cloud + <code>log(I_i + &varepsilon;)</code> bias &rarr; 4-head attn</li></ul></div>
#       </div>
#       {_arrow("30-frame ctx_x (93-d)")}
#       <div class="lvl2 t-mint">
#         <div class="lvl2-title-row"><span class="lvl2-title">Encoder GRU &#8594; Decoder GRU</span><span class="dim">H=15, d=64</span></div>
#         <div class="lvl3-box"><span class="lvl3-lbl">Encoder GRU</span><ul class="micro-list"><li>Gates <b>r_t, z_t, h&#771;_t</b> over 30 steps &rarr; <b>h_T</b></li></ul></div>
#         <div class="lvl3-box"><span class="lvl3-lbl">Decoder GRU</span><ul class="micro-list"><li>Unrolls <b>H = 15</b> future steps with context &amp; surface features</li></ul></div>
#       </div>
#       {_arrow("15-step hidden states")}
#       {head_and_snap}
#     </div>
#     """

#     model_2 = f"""
#     <div class="model-shell">
#       <div class="model-top">
#         <strong>Model 2: ScanpathFormer3DBaseline</strong>
#         <span>STANDALONE &#8226; NOT ENSEMBLE</span>
#       </div>
#       <div class="lvl2 t-blue">
#         <div class="lvl2-title-row"><span class="lvl2-title">TransformerEncoder</span><span class="dim">d=64, n_heads=4</span></div>
#         <div class="lvl3-box"><span class="lvl3-lbl">Self-Attention + FFN Sub-Layers</span><ul class="micro-list"><li><code>Q, K, V</code> 4-head attention + residual + LayerNorm</li><li>Position-wise MLP FFN + residual + LayerNorm</li></ul></div>
#       </div>
#       {_arrow("horizon queries (H=15)")}
#       <div class="lvl2 t-amber">
#         <div class="lvl2-title-row"><span class="lvl2-title">Temporal &amp; Gaze-Bias Cross-Attn</span><span class="dim">log(I_i+&varepsilon;)</span></div>
#         <div class="lvl3-box"><span class="lvl3-lbl">Temporal Cross-Attention</span><ul class="micro-list"><li>15 horizon queries attend to 30-frame encoder tokens</li></ul></div>
#         <div class="lvl3-box"><span class="lvl3-lbl">GazeBiasCrossAttentionBlock</span><ul class="micro-list"><li>Attends to 256-pt cloud with <code>log(I_i + &varepsilon;)</code> additive bias</li></ul></div>
#       </div>
#       {_arrow("attended horizon tokens")}
#       {head_and_snap}
#     </div>
#     """

#     model_3 = f"""
#     <div class="model-shell">
#       <div class="model-top">
#         <strong>Model 3: SurfaceGroundedTrajectoryJEPA</strong>
#         <span>STANDALONE &#8226; NOT ENSEMBLE</span>
#       </div>
#       <div class="g2">
#         <div class="lvl2 t-cyan">
#           <div class="lvl2-title-row"><span class="lvl2-title">Online f_&#952; &amp; g_&#966;</span><span class="dim">Z&#770;_&#123;t+1..t+H&#125;</span></div>
#           <div class="lvl3-box"><span class="lvl3-lbl">_StepContextEncoder f_&#952;</span><ul class="micro-list"><li>93-d <code>ctx_x</code> + gaze-biased cross-attn on 256-pt cloud</li></ul></div>
#           <div class="lvl3-box"><span class="lvl3-lbl">Predictor g_&#966; &amp; Speech</span><ul class="micro-list"><li>GRU/MLP &rarr; <b>Z&#770;</b> + cosine Speech-Align Head</li></ul></div>
#         </div>
#         <div class="lvl2 t-rose">
#           <div class="lvl2-title-row"><span class="lvl2-title">EMA Target f&#772;_&#952;</span><span class="dim">&tau; = 0.996</span></div>
#           <div class="lvl3-box"><span class="lvl3-lbl">fut_kin (H=15)</span><ul class="micro-list"><li>EMA target encoder over future kinematics (no speech)</li><li><code>&#952;&#772; &larr; 0.996&#952;&#772; + 0.004&#952;</code></li></ul></div>
#         </div>
#       </div>
#       {_arrow("Smooth-L1 + VICReg (var/cov)", dashed=True)}
#       <div class="lvl2 t-amber">
#         <div class="lvl2-title-row"><span class="lvl2-title">JEPA &amp; VICReg Objective</span><span class="dim">anti-collapse</span></div>
#         <div class="lvl3-box"><span class="lvl3-lbl">Latent Alignment + Regularization</span><ul class="micro-list"><li>Smooth-L1 on <b>Z&#770;</b> vs. EMA target + VICReg variance &amp; covariance</li></ul></div>
#       </div>
#       {_arrow("predicted horizon")}
#       {head_and_snap}
#     </div>
#     """

#     models_all = f"""
#     <div class="lvl1">
#       <div class="lvl1-hdr">
#         <span>Stage 5 Candidate Architectures (d_model = 64 &#8226; n_heads = 4 &#8226; H = 15)</span>
#         <span class="chip chip-indep">3 Independent Models — Trained Separately (Not an Ensemble / Not Parallel)</span>
#       </div>
#       <div class="g3">
#         {model_1}
#         {model_2}
#         {model_3}
#       </div>
#       <div class="loss-banner">
#         Loss: L = 10 &middot; (L2 + Huber) + 1 &middot; dir + 0.5 &middot; fix + 1 &middot; JEPA + 0.2 &middot; speech (zero-target guarded) &nbsp;||&nbsp; Head: _KinematicHead(&Delta;pos cumsum, eye_dir, head_fwd, fix_logits) &rarr; snap_to_surface_cloud(32,768 pts, hard-NN + soft-min STE)
#       </div>
#     </div>
#     """

#     stage_c = f"""
#     <div class="lvl1">
#       <div class="lvl1-hdr">
#         <span>Stage C · Training Schedule, Checkpointing, 900-Step Rollouts &amp; Replay Export</span>
#         <span class="chip">6 Combos &#8226; 30 s = 900 Steps @ 30 Hz &#8226; 12 Replays</span>
#       </div>
#       <div class="g3">
#         <div class="lvl2 t-blue">
#           <div class="lvl2-title-row"><span class="lvl2-title">1. Training Runs</span><span class="dim">RTX 4080 · bf16</span></div>
#           <div class="lvl3-box"><span class="lvl3-lbl">6 Combinations</span><ul class="micro-list"><li><code>{'{JEPA, GRU, ScanpathFormer}'} &times; {'{dropout 0.5, no-dropout}'}</code></li><li><b>8</b> epochs, batch <b>4</b>, <code>bf16-mixed</code> precision</li></ul></div>
#         </div>
#         <div class="lvl2 t-violet">
#           <div class="lvl2-title-row"><span class="lvl2-title">2. Validation &amp; Checkpoint</span><span class="dim">val/fde_0.50s_mm</span></div>
#           <div class="lvl3-box"><span class="lvl3-lbl">ModelCheckpoint</span><ul class="micro-list"><li>Native Lightning val loop each epoch</li><li>Monitors <code>val/fde_0.50s_mm</code> &amp; restores best weights</li></ul></div>
#         </div>
#         <div class="lvl2 t-mint">
#           <div class="lvl2-title-row"><span class="lvl2-title">3. Rollouts, Replays &amp; Eval</span><span class="dim">900 steps = 30 s</span></div>
#           <div class="lvl3-box"><span class="lvl3-lbl">12 Replay JSONs &amp; Metrics</span><ul class="micro-list"><li><b>30 s = 900 steps</b> (30 Hz): horizon-block &amp; closed-loop AR &rarr; <b>12</b> JSONs</li><li><b>ADE/FDE</b> @ <b>0.25s, 0.50s, 1.00s</b> + <b>Fixation F1</b>; <code>silent_test</code> (<b>70</b>) separate</li></ul></div>
#         </div>
#       </div>
#     </div>
#     """

#     views = {
#         "stage_a": ("Stage A · 90 Hz Ingestion, Kinematics, 3D Alignment & ASR", "v1 Preprocessing", stage_a),
#         "stage_b": ("Stage B · v1 Splits, 30 Hz Windows & Foveated Conditioning", "380 Sessions · 51 Folders", stage_b),
#         "stage_c": ("Stage C · Training, Checkpointing, 900-Step Rollouts & Evaluation", "6 Combos · 12 Replays", stage_c),
#         "model_1": ("Standalone Architecture 1 · GRUSeq2SeqBaseline", "d_model=64 · n_heads=4 · H=15", f'<div class="lvl1"><div class="lvl1-hdr"><span>Recurrent Sequence-to-Sequence Baseline</span><span class="chip chip-indep">Trained Individually (Not Ensemble)</span></div>{model_1}</div>'),
#         "model_2": ("Standalone Architecture 2 · ScanpathFormer3DBaseline", "d_model=64 · n_heads=4 · H=15", f'<div class="lvl1"><div class="lvl1-hdr"><span>Transformer + Gaze-Biased Cross-Attention Baseline</span><span class="chip chip-indep">Trained Individually (Not Ensemble)</span></div>{model_2}</div>'),
#         "model_3": ("Standalone Architecture 3 · SurfaceGroundedTrajectoryJEPA", "d_model=64 · n_heads=4 · EMA τ=0.996", f'<div class="lvl1"><div class="lvl1-hdr"><span>Surface-Grounded Trajectory JEPA + VICReg</span><span class="chip chip-indep">Trained Individually (Not Ensemble)</span></div>{model_3}</div>'),
#     }

#     if view_mode in views:
#         title, badge, body = views[view_mode]
#     else:
#         title = "Jōmon Gaze & Speech — Multi-Level Stage 5 Pipeline & Standalone Model Schematics (v1)"
#         badge = "3 Independent Models · 6 Combos · 12 Replays"
#         body = f"{stage_a}{_arrow('v1 session artifacts')}{stage_b}{_arrow('30 Hz windows & foveated conditioning')}{models_all}{_arrow('checkpoint per run')}{stage_c}"

#     return f"""
#     <!DOCTYPE html>
#     <html lang="en">
#     <head><meta charset="utf-8" />{css}</head>
#     <body>
#       <div class="canvas">
#         <div class="top-bar">
#           <h2>{title}</h2>
#           <span class="chip">{badge}</span>
#         </div>
#         {body}
#       </div>
#     </body>
#     </html>
#     """


# def _render_rate_pooling_visual() -> None:
#     st.markdown(
#         """
#         <div style="background:#141821;border:1px solid #2b3242;border-radius:10px;padding:14px 16px;margin:8px 0 12px 0;">
#           <div style="font-size:0.85rem;color:#9fb0cc;margin-bottom:8px;font-weight:600;">
#             90 Hz Capture &amp; Timestamped Kinematics &#8594; 30 Hz Window / Rollout Grid (~33.3 ms step)
#           </div>
#           <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;font-family:monospace;font-size:0.82rem;">
#             <div style="background:#1c2434;border:1px solid #3c5378;border-radius:8px;padding:8px 10px;">
#               <div style="color:#7cc4ff;font-weight:700;">30 Hz Bin 0 (0.00s)</div>
#               <div style="color:#e6edf7;margin-top:4px;">
#                 <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#1</span>
#                 <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#2</span>
#                 <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#3</span>
#               </div>
#             </div>
#             <div style="color:#7e8ba3;">&#10142;</div>
#             <div style="background:#1c2434;border:1px solid #3c5378;border-radius:8px;padding:8px 10px;">
#               <div style="color:#7cc4ff;font-weight:700;">30 Hz Bin 1 (0.033s)</div>
#               <div style="color:#e6edf7;margin-top:4px;">
#                 <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#4</span>
#                 <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#5</span>
#                 <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#6</span>
#               </div>
#             </div>
#             <div style="color:#7e8ba3;">&#10142;</div>
#             <div style="background:#2a1f24;border:1px dashed #c96a7a;border-radius:8px;padding:8px 10px;">
#               <div style="color:#ff9aa9;font-weight:700;">Gap &gt; 0.10 s</div>
#               <div style="color:#f5d0d6;margin-top:4px;">is_dropout = True (no bridge)</div>
#             </div>
#             <div style="color:#7e8ba3;">&#10142;</div>
#             <div style="background:#1b2b24;border:1px solid #3a6b54;border-radius:8px;padding:8px 10px;">
#               <div style="color:#7ce8b4;font-weight:700;">Model Rollout &amp; Eval</div>
#               <div style="color:#dff7ec;margin-top:4px;">30 Hz steps &#8226; ADE/FDE @ 0.25s, 0.50s, 1.00s</div>
#             </div>
#           </div>
#         </div>
#         """,
#         unsafe_allow_html=True,
#     )


# def _render_savgol_curve_visual() -> None:
#     try:
#         from scipy.signal import savgol_filter
#     except Exception:
#         savgol_filter = None

#     t = np.linspace(0.0, 1.0, 90)
#     clean_curve = 35.0 * np.sin(2.0 * np.pi * 1.4 * t) + 12.0 * np.cos(2.0 * np.pi * 0.7 * t)
#     rng = np.random.default_rng(42)
#     noisy_pts = clean_curve + rng.normal(0.0, 4.5, size=t.shape)

#     fig = go.Figure()
#     fig.add_trace(
#         go.Scatter(
#             x=t,
#             y=noisy_pts,
#             mode="markers",
#             name="Raw / 90 Hz Samples",
#             marker=dict(size=5, color="#7cc4ff", opacity=0.75),
#         )
#     )
#     if savgol_filter is not None:
#         sg_curve = savgol_filter(noisy_pts, window_length=5, polyorder=2)
#         fig.add_trace(
#             go.Scatter(
#                 x=t,
#                 y=sg_curve,
#                 mode="lines",
#                 name="Savitzky-Golay (win=5, poly=2)",
#                 line=dict(color="#ff7b72", width=3),
#             )
#         )
#     fig.add_trace(
#         go.Scatter(
#             x=t,
#             y=clean_curve,
#             mode="lines",
#             name="Underlying Smooth Trajectory",
#             line=dict(color="#7ce8b4", width=2, dash="dash"),
#         )
#     )
#     fig.update_layout(
#         template="plotly_dark",
#         paper_bgcolor="#141821",
#         plot_bgcolor="#141821",
#         height=230,
#         margin=dict(l=45, r=15, t=32, b=35),
#         title=dict(text="Savitzky-Golay Curve Fitting Over Noisy Samples", font=dict(size=13)),
#         xaxis_title="Time (s)",
#         yaxis_title="Coordinate (mm)",
#         legend=dict(orientation="h", y=1.18, x=0.0),
#     )
#     st.plotly_chart(fig, use_container_width=True)


# def render_methodology_tab() -> None:
#     st.subheader("Data Processing, Model Architecture & Replay-Export Reference (v1)")

#     st.markdown("### 1. Nested Multi-Level Architecture Schematics")
#     figure_options = {
#         "full": "Full Pipeline Overview (Stages A–C + 3 Standalone Models)",
#         "stage_a": "Stage A · 90 Hz Ingestion, Kinematics, 3D Alignment & ASR",
#         "stage_b": "Stage B · v1 Splits, 30 Hz Windows & Foveated Conditioning",
#         "stage_c": "Stage C · Training, Checkpointing, 900-Step Rollouts & Evaluation",
#         "model_1": "Standalone Model 1 · GRUSeq2SeqBaseline",
#         "model_2": "Standalone Model 2 · ScanpathFormer3DBaseline",
#         "model_3": "Standalone Model 3 · SurfaceGroundedTrajectoryJEPA",
#     }
#     selected_fig_key = st.selectbox(
#         "Select Schematic",
#         options=list(figure_options.keys()),
#         format_func=lambda k: figure_options[k],
#         key="pub_arch_fig_select",
#     )
#     iframe_height = 1220 if selected_fig_key == "full" else 640
#     components.html(
#         _build_nested_architecture_html(view_mode=selected_fig_key),
#         height=iframe_height,
#         scrolling=True,
#     )

#     arch_img_path = _resolve_architecture_image_path()
#     if arch_img_path is not None:
#         st.image(
#             str(arch_img_path),
#             caption="Static Raster Architecture Asset",
#             use_container_width=True,
#         )

#     _render_rate_pooling_visual()

#     st.markdown("#### A. Data Ingestion, Kinematics, Surface Alignment & ASR")
#     st.markdown(
#         "HoloLens 2 raw gaze tables (31 columns, captured at 90 Hz) undergo schema and NaN filtering, stable `mergesort` chronological sorting, and duplicate removal in `ingest_gaze.py`. Gaps with $\\Delta t_k > 0.10\\text{ s}$ or invalid tracking state are flagged as `is_dropout = True` so smoothing and derivatives never bridge missing segments. Within each non-dropout run, a Savitzky-Golay filter (`window = 5`, `polyorder = 2`) denoises coordinates while preserving curvature to compute velocity $\\mathbf{v}_t$, acceleration $\\mathbf{a}_t$, and I-VT fixations (`ang_vel < 30.0°/s`). In parallel, `geometry_align.py` intersects pottery-local eye rays against 3D artifact meshes (`.obj`/`.ply`/`.stl`/`.glb`) under a **5.0 mm** residual gate with closest-surface fallback, caches **32,768-point** `.npz` surface clouds and vessel radius $R_{\\text{vessel}}$, and applies the upright coordinate transform $(x, -z, y)$. In `transcribe_audio.py`, session audio is decoded to 16 kHz mono via `av`/`ffmpeg`, optionally denoised with `noisereduce`, and transcribed with `kotoba-whisper-v2.0-faster` (`language='ja'`, Silero VAD $\\le 10\\text{ s}$, word timestamps, pause/tail splits), producing **380** transcript JSONs synced to the working directory."
#     )

#     st.markdown("#### B. v1 Splits, 30 Hz Windows & Standalone Model Architectures (`d_model = 64`, `n_heads = 4`)")
#     st.markdown(
#         "Across **380** sessions (**310** spoken with **1,570** utterances / **70** silent), participant-grouped splitting across **51** session folders yields **269** train, **41** `val_spoken`, and **70** `silent_test` sessions. Windows run on a **30 Hz** grid with context `1.0 s = 30 frames`, horizon `0.5 s = 15 frames`, and stride `0.5 s` (**18,278** train / **2,727** val windows), pairing a **256-point** foveated cloud (**128** global FPS + **128** foveal $\\le 30\\text{ mm}$) + $\\log(I_i + \\varepsilon)$ gaze bias with **93-d** context inputs (`27` kinematics + `64` speech embedding + mask + onset) and speech dropout $p = 0.5$. Each candidate architecture is trained **individually** (not as an ensemble) with `d_model = 64` and `n_heads = 4`: **GRUSeq2SeqBaseline** combines `ContextConditioningEncoder` and `FoveatedSurfaceEncoder` through encoder and decoder GRUs ($H = 15$); **ScanpathFormer3DBaseline** uses a transformer encoder, horizon queries with temporal cross-attention, and `GazeBiasCrossAttentionBlock`; and **SurfaceGroundedTrajectoryJEPA** forecasts future latents $\\hat{\\mathbf{Z}}_{t+1..t+H}$ via `_StepContextEncoder` $f_\\theta$ and predictor $g_\\phi$ (plus a speech-alignment head) against an EMA target encoder $f_{\\bar{\\theta}}$ ($\\tau = 0.996$) over `fut_kin` using Smooth-L1 and VICReg variance/covariance terms."
#     )

#     st.markdown("#### C. Surface Snapping, Training Loss & 900-Step Replay Export")
#     st.markdown(
#         "`_KinematicHead` predicts $\\Delta\\text{pos}$ cumulative sums, `eye_dir`, `head_fwd`, and fixation logits, projecting onto the **32,768-point** mesh via `snap_to_surface_cloud` (hard-NN + soft-min straight-through estimator) under loss $\\mathcal{L} = 10(\\text{L2} + \\text{Huber}) + 1\\cdot\\text{dir} + 0.5\\cdot\\text{fix} + 1\\cdot\\text{JEPA} + 0.2\\cdot\\text{speech}$ (zero-target guarded). Training runs **6** combinations (`{JEPA, GRU, ScanpathFormer}` $\\times$ `{dropout 0.5, no-dropout}`) for **8** epochs at batch size **4** in `bf16-mixed` on an RTX 4080 with a native Lightning validation loop each epoch, restoring best weights via `ModelCheckpoint` monitoring `val/fde_0.50s_mm`. Rollouts run for **30 s = 900 steps** (`30 Hz`) in both horizon-block and closed-loop autoregressive modes to export **12** replay JSONs, reporting **ADE/FDE** at **0.25 s**, **0.50 s**, and **1.00 s** plus **Fixation F1**, with `silent_test` (**70**) evaluated separately."
#     )

#     st.markdown("---")
#     st.markdown("### 2. Data Processing & Mathematical Calculation Reference (Stages 1–3)")

#     st.markdown("#### Stage 1 — Data Cleaning, Deduplication & Dropout Detection (`ingest_gaze.py`)")
#     st.markdown(
#         "1. **Schema & NaN Filtering:** Verifies all **31** expected HoloLens 2 columns and drops rows with missing timestamps or invalid/missing 3D coordinates.\n"
#         "2. **Chronological Sort & Duplicate Removal:** Sorts rows stably along `timestamp` using mergesort (`kind=\"mergesort\"`) and removes duplicate or near-duplicate samples.\n"
#         "3. **Dropout Flag (`is_dropout`):** Flags $\\Delta t_k = t_k - t_{k-1} > 0.10\\text{ s}$ (or invalid tracking state) as `is_dropout = True` so smoothing and derivatives never bridge gaps."
#     )

#     st.markdown("#### Stage 2 — Kinematic & Eye-Movement Metrics (`ingest_gaze.py`)")
#     _render_savgol_curve_visual()
#     st.markdown(
#         "* **Savitzky-Golay Smoothing:** Applied per contiguous non-dropout segment (`window_length = 5`, `polyorder = 2`) to denoise coordinates while preserving surface curvature.\n"
#         "* **Surface Speed & Acceleration:** Computed from smoothed positions $\\mathbf{p}_t^{\\text{smooth}}$ (mm) and actual step intervals $\\Delta t_t$:\n"
#         "  $$\\mathbf{v}_t = \\frac{\\Delta \\mathbf{p}_t^{\\text{smooth}}}{\\Delta t_t}, \\qquad \\mathbf{a}_t = \\frac{\\Delta \\mathbf{v}_t}{\\Delta t_t}, \\qquad s_t = \\|\\mathbf{v}_t\\|_2\\ (\\text{mm/s})$$\n"
#         "* **I-VT Fixation Classification:** Flags fixations (`is_fixation = True`) when $(\\neg \\text{is\\_dropout}_t) \\land (\\omega_t < 30.0^\\circ/\\text{s})$, where $\\omega_t$ is gaze angular velocity in $\\text{deg/s}$."
#     )

#     st.markdown("#### Stage 3 — 3D Raycast Surface Projection & Upright Display (`geometry_align.py`)")
#     st.markdown(
#         "* **Raycasting + Closest-Surface Fallback:** Intersects pottery-local eye rays against the 3D artifact mesh with a **5.0 mm** residual gate, falling back to the closest surface point on silhouette/ray misses, and caches **32,768-point** `.npz` surface clouds + radius $R_{\\text{vessel}}$ (mm).\n"
#         "* **Upright Display Transform:** Applies $(x, -z, y)$ consistently across 3D meshes, trajectories, and eye rays so vertical elevation aligns with $+Z$."
#     )

#     st.markdown("---")
#     st.markdown("### 3. Model Architectures, Training & Replay Export Details (Stages 4–5)")

#     st.markdown("#### v1 Splits, 30 Hz Windows & 256-Point Foveated Surface Cloud")
#     st.markdown(
#         "* **Participant-Grouped Utterance Splits (51 Folders):** **380** sessions split into **310** spoken (**1,570** utterances) and **70** silent sessions, grouped across **51** session folders into **269** train, **41** `val_spoken`, and **70** `silent_test`.\n"
#         "* **30 Hz Sequence Windows & 93-d Context:** Uses `ctx = 1.0 s (30 frames)`, `horizon = 0.5 s (15 frames)`, and `stride = 0.5 s` (**18,278** train / **2,727** val windows), with `ctx_x` in **93-d** (`27` kinematics + `64` speech embedding + mask + onset) and training speech dropout $p = 0.5$.\n"
#         "* **256-Point Foveated Cloud & Gaze Bias:** Samples **128** global FPS points + **128** foveal points within $\\le 30\\text{ mm}$ of gaze anchors, computing $\\log(I_i + \\varepsilon)$ gaze-intensity bias."
#     )

#     st.markdown("#### Standalone Model Architectures (`d_model = 64`, `n_heads = 4`)")
#     st.markdown(
#         "* **GRUSeq2SeqBaseline (`gru`):** `ContextConditioningEncoder` + `FoveatedSurfaceEncoder` feeding encoder and decoder GRUs over horizon $H = 15$.\n"
#         "* **ScanpathFormer3DBaseline (`scanpathformer`):** `TransformerEncoder` over temporal context, horizon queries with temporal cross-attention, and `GazeBiasCrossAttentionBlock` over foveated surface tokens.\n"
#         "* **SurfaceGroundedTrajectoryJEPA (`jepa`):** `_StepContextEncoder` $f_\\theta$ + predictor GRU/MLP $g_\\phi$ forecasting $\\hat{\\mathbf{Z}}_{t+1..t+H}$ (plus speech-align head) against EMA target encoder $f_{\\bar{\\theta}}$ ($\\tau = 0.996$) over `fut_kin` with Smooth-L1 + VICReg variance/covariance regularizers."
#     )

#     st.markdown("#### Surface Snapping, Training Loss, Rollouts & Evaluation")
#     st.markdown(
#         "* **Surface Snapping & Loss:** `_KinematicHead` outputs $\\Delta\\text{pos}$ cumsum, `eye_dir`, `head_fwd`, and fixation logits snapped onto the **32,768-point** mesh via `snap_to_surface_cloud` (hard-NN + soft-min STE) with loss $\\mathcal{L} = 10(\\text{L2} + \\text{Huber}) + 1\\cdot\\text{dir} + 0.5\\cdot\\text{fix} + 1\\cdot\\text{JEPA} + 0.2\\cdot\\text{speech}$ (zero-target guarded).\n"
#         "* **Training & 900-Step Replay Export:** Runs **6** combinations (`{JEPA, GRU, ScanpathFormer}` $\\times$ `{dropout 0.5, no-dropout}`) for **8** epochs (`batch_size=4`, `bf16-mixed` on RTX 4080) with native Lightning validation each epoch and `ModelCheckpoint` restoring best weights on `val/fde_0.50s_mm`.\n"
#         "* **Horizon & Autoregressive Rollouts:** Evaluates **30 s = 900 steps** (`30 Hz`) in both horizon-block and closed-loop autoregressive modes to produce **12** replay JSONs, reporting **ADE/FDE** at **0.25 s**, **0.50 s**, and **1.00 s** plus **Fixation F1**, with `silent_test` (**70**) evaluated separately."
#     )


# @st.cache_data
# def load_manifest_and_audit(version: str):
#     cfg = KinematicsConfig(dataset_version=version)
#     if cfg.manifest_path.exists():
#         df = pd.read_parquet(cfg.manifest_path)
#     else:
#         traj_files = sorted(cfg.processed_traj_dir.glob("*.parquet")) if cfg.processed_traj_dir.exists() else []
#         rows = []
#         for p in traj_files:
#             meta = parse_dynamic_session_path(p, root_dir=cfg.processed_traj_dir)
#             meta["traj_parquet_path"] = str(p)
#             rows.append(meta)
#         df = pd.DataFrame(rows)

#     audit_df = pd.read_parquet(cfg.folder_audit_path) if cfg.folder_audit_path.exists() else pd.DataFrame()
#     if not df.empty:
#         verified_flags, utt_counts, review_counts = [], [], []
#         for key in df["session_key"]:
#             t_json = cfg.processed_transcript_dir / f"{key}_transcript.json"
#             if t_json.exists():
#                 with open(t_json, "r", encoding="utf-8") as f:
#                     data = json.load(f)
#                 utts = data.get("utterances", [])
#                 utt_counts.append(len(utts))
#                 verified_flags.append(bool(utts) and all(bool(u.get("verified", False)) for u in utts))
#                 review_counts.append(sum(1 for u in utts if bool(u.get("needs_review", False))))
#             else:
#                 utt_counts.append(0)
#                 verified_flags.append(False)
#                 review_counts.append(0)
#         df["transcript_verified"] = verified_flags
#         df["num_utterances"] = utt_counts
#         df["review_utterances"] = review_counts

#     return df, audit_df


# @st.cache_data
# def load_trajectory(parquet_path: str) -> pd.DataFrame:
#     return pd.read_parquet(parquet_path)


# def _step_widget_key(widget_key: str, nav_key: str, options: list[str], delta: int) -> None:
#     if not options:
#         return
#     current = st.session_state.get(widget_key) or st.session_state.get(nav_key)
#     idx = options.index(current) if current in options else 0
#     new_idx = int(np.clip(idx + delta, 0, len(options) - 1))
#     chosen = options[new_idx]
#     st.session_state[widget_key] = chosen
#     st.session_state[nav_key] = chosen

# def is_public_domain_visitor() -> bool:
#     headers = st.context.headers
#     return headers.get("X-Public-Domain-Access") == "1"

# def main() -> None:
#     if is_public_domain_visitor():
#         sel_version = st.selectbox("Dataset Version", ["v1", "v2", "raw"], index=0)
#         cfg = KinematicsConfig(dataset_version=sel_version)
#         manifest_df, audit_df = load_manifest_and_audit(sel_version)
#         render_visitors_view(
#                         cfg=cfg,
#                         manifest_df=manifest_df,
#                         load_trajectory_fn=load_trajectory,
#                         replay_root=Path("replay_bundles"),
#                     )
#     else:
#         st.title("Dynamic 3D Jōmon Gaze Trajectory & Japanese Speech Inspector")

#         with st.sidebar:
#             st.header("Dataset & Filters")
#             editor_mode = st.toggle("Editor Mode", value=True)
#             sel_version = st.selectbox("Dataset Version", ["v1", "v2", "raw"], index=0)
#             cfg = KinematicsConfig(dataset_version=sel_version)
#             manifest_df, audit_df = load_manifest_and_audit(sel_version)

#             if manifest_df.empty:
#                 st.warning(f"No processed trajectories found for `{sel_version}`. Run `ingest_gaze.py --version {sel_version}` first.")
#                 return

#             sel_artifact = st.selectbox("Object Type", ["all", "pottery", "dogu"])
#             sel_completeness = st.selectbox("Session Folder Status", ["all", "complete_only", "incomplete_only"])
#             sel_split = st.selectbox("Split", ["all", "train", "val (Held-out)"])
#             split_arg = "val" if sel_split.startswith("val") else sel_split

#             sub_df = filter_sessions(
#                 manifest_df,
#                 artifact_type=sel_artifact,
#                 completeness=sel_completeness,
#                 split=split_arg,
#                 val_vessel_ids=cfg.val_vessel_ids,
#             )
#             avail_vessels = sorted(sub_df["vessel_id"].unique().tolist()) if not sub_df.empty else []
#             sel_vessels = st.multiselect("Pottery / Dogū ID (8 Objects)", avail_vessels, default=[])
#             avail_sessions = sorted(sub_df["session_folder"].unique().tolist()) if not sub_df.empty else []
#             sel_folders = st.multiselect("Session Timestamp Folder", avail_sessions, default=[])

#             verified_only = st.checkbox("Verified Transcripts Only", value=False)
#             unverified_only = st.checkbox("Unverified Transcripts Only (Review Queue)", value=False)
#             needs_review_only = st.checkbox("Has Flagged Utterances (needs_review)", value=False)

#             filtered_df = filter_sessions(
#                 manifest_df,
#                 artifact_type=sel_artifact,
#                 vessel_ids=sel_vessels or None,
#                 session_folders=sel_folders or None,
#                 completeness=sel_completeness,
#                 split=split_arg,
#                 val_vessel_ids=cfg.val_vessel_ids,
#                 verified_only=verified_only,
#             )
#             if unverified_only and not filtered_df.empty and "transcript_verified" in filtered_df.columns:
#                 filtered_df = filtered_df[~filtered_df["transcript_verified"]]
#             if needs_review_only and not filtered_df.empty and "review_utterances" in filtered_df.columns:
#                 filtered_df = filtered_df[filtered_df["review_utterances"] > 0]

#         tab_visitors, tab_inspector, tab_eda, tab_docs, tab_smoke, replay_tab = st.tabs([
#             "Visitors View",
#             "3D Trajectory & Speech Inspector",
#             "Dataset EDA & Folder Audit",
#             "Processing & Math Reference",
#             "Smoke Test & Combinations Inspector",
#             "Full Replay & Eval",
#         ])

#         with tab_visitors:
#             render_visitors_view(
#                 cfg=cfg,
#                 manifest_df=manifest_df,
#                 load_trajectory_fn=load_trajectory,
#                 replay_root=Path("replay_bundles"),
#             )

#         with tab_eda:
#             render_eda_tab(manifest_df, audit_df)

#         with tab_docs:
#             render_methodology_tab()

#         with tab_inspector:
#             if filtered_df.empty:
#                 st.error("No sessions match the selected sidebar filters.")
#                 return

#             session_folders_in_filter = sorted(filtered_df["session_folder"].unique().tolist())
#             if not session_folders_in_filter:
#                 st.error("No sessions match the selected sidebar filters.")
#                 return

#             if st.session_state.get("nav_session_folder") not in session_folders_in_filter:
#                 st.session_state["nav_session_folder"] = session_folders_in_filter[0]

#             nav_s1, nav_s2, nav_s3, nav_i1, nav_i2, nav_i3 = st.columns([0.7, 2.2, 0.7, 0.7, 2.4, 0.7])
#             with nav_s1:
#                 st.button(
#                     "◀ Sess",
#                     key="btn_prev_sess",
#                     use_container_width=True,
#                     on_click=_step_widget_key,
#                     args=("select_session_folder", "nav_session_folder", session_folders_in_filter, -1),
#                 )
#             with nav_s2:
#                 chosen_folder = st.selectbox(
#                     "Participant / Session Folder",
#                     session_folders_in_filter,
#                     index=session_folders_in_filter.index(st.session_state["nav_session_folder"]),
#                     key="select_session_folder",
#                 )
#                 st.session_state["nav_session_folder"] = chosen_folder
#             with nav_s3:
#                 st.button(
#                     "Sess ▶",
#                     key="btn_next_sess",
#                     use_container_width=True,
#                     on_click=_step_widget_key,
#                     args=("select_session_folder", "nav_session_folder", session_folders_in_filter, +1),
#                 )

#             folder_df = filtered_df[filtered_df["session_folder"] == chosen_folder].reset_index(drop=True)
#             instance_keys = folder_df["session_key"].tolist()
#             if not instance_keys:
#                 st.warning("No data instances found in this session folder.")
#                 return

#             if st.session_state.get("active_folder_for_inst") != chosen_folder:
#                 st.session_state["active_folder_for_inst"] = chosen_folder
#                 st.session_state["nav_session_key"] = instance_keys[0]
#             elif st.session_state.get("nav_session_key") not in instance_keys:
#                 st.session_state["nav_session_key"] = instance_keys[0]

#             with nav_i1:
#                 st.button(
#                     "◀ Inst",
#                     key="btn_prev_inst",
#                     use_container_width=True,
#                     on_click=_step_widget_key,
#                     args=("select_session_key", "nav_session_key", instance_keys, -1),
#                 )
#             with nav_i2:
#                 selected_key = st.selectbox(
#                     "Data Instance (Artifact)",
#                     instance_keys,
#                     index=instance_keys.index(st.session_state["nav_session_key"]),
#                     format_func=lambda k: (
#                         f"{folder_df.loc[folder_df['session_key'] == k, 'vessel_id'].values[0]} "
#                         f"({folder_df.loc[folder_df['session_key'] == k, 'artifact_type'].values[0]}) "
#                         f"{'✓' if folder_df.loc[folder_df['session_key'] == k, 'transcript_verified'].values[0] else '○'}"
#                     ),
#                     key="select_session_key",
#                 )
#                 st.session_state["nav_session_key"] = selected_key
#             with nav_i3:
#                 st.button(
#                     "Inst ▶",
#                     key="btn_next_inst",
#                     use_container_width=True,
#                     on_click=_step_widget_key,
#                     args=("select_session_key", "nav_session_key", instance_keys, +1),
#                 )

#             sel_row = folder_df[folder_df["session_key"] == selected_key].iloc[0]

#             with st.sidebar:
#                 st.divider()
#                 st.header("3D Viewport & POV")
#                 mesh_files = (
#                     sorted(p for p in cfg.raw_mesh_dir.rglob("*") if p.suffix.lower() in {".obj", ".ply", ".glb", ".stl"})
#                     if cfg.raw_mesh_dir.exists()
#                     else []
#                 )
#                 default_mesh = resolve_mesh_path(
#                     cfg.raw_mesh_dir,
#                     sel_row["vessel_id"],
#                     sel_row["vessel_base_id"],
#                     raw_gaze_path=str(sel_row.get("raw_gaze_path", "")),
#                 )
#                 default_idx = mesh_files.index(default_mesh) if (default_mesh in mesh_files) else 0
#                 selected_mesh = (
#                     st.selectbox("3D Mesh Override", mesh_files, index=default_idx, format_func=lambda p: p.name)
#                     if mesh_files
#                     else None
#                 )

#                 upright_z_up = st.checkbox("Stand Pottery Upright (Y-up → Z-up)", value=True)
#                 follow_pov = st.checkbox("Participant POV Direction (Uncheck for Free Angle)", value=False)
#                 if st.button("Reset Free Camera", key="insp_reset_cam", use_container_width=True):
#                     st.session_state["insp_force_cam"] = True
#                 use_projected = st.checkbox("Use Surface-Projected Coordinates", value=True)
#                 show_eye_ray = st.checkbox("Show 3D Eye Ray Pointer", value=True)
#                 show_gaussian_hm = st.checkbox("Overlay Sliding Gaussian Heatmap", value=False)
#                 show_full_path = st.checkbox("Show Full Session Scanpath", value=False)
#                 color_by = st.selectbox("Path Color Metric", ["timestamp", "speed_mm_s", "ang_vel_deg_s"])

#             df = load_trajectory(sel_row["traj_parquet_path"])
#             x_col = "proj_x" if (use_projected and "proj_x" in df.columns) else "x_smooth"
#             y_col = "proj_y" if (use_projected and "proj_y" in df.columns) else "y_smooth"
#             z_col = "proj_z" if (use_projected and "proj_z" in df.columns) else "z_smooth"
#             n_frames = len(df)
#             audio_str = str(sel_row.get("raw_audio_path", ""))
#             transcript_path = cfg.processed_transcript_dir / f"{selected_key}_transcript.json"

#             if st.session_state.get("loaded_session") != selected_key:
#                 raw_t_data = None
#                 if transcript_path.exists():
#                     with open(transcript_path, "r", encoding="utf-8") as f:
#                         raw_t_data = json.load(f)
#                 st.session_state["transcript_data"] = _normalize_transcript_payload(
#                     raw_t_data,
#                     session_key=selected_key,
#                     sel_row=sel_row,
#                     audio_str=audio_str,
#                 )
#                 st.session_state["loaded_session"] = selected_key
#                 st.session_state["cur_idx"] = 0
#                 st.session_state["utt_idx"] = 0
#                 st.session_state["realtime_mode"] = False

#             ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.2, 1.3, 0.9, 0.9, 1.3])
#             with ctrl1:
#                 win_mode = st.selectbox("Gaze Window Mode", ["Time Window (s)", "Gaze Points (frames)"])
#             with ctrl2:
#                 if win_mode == "Time Window (s)":
#                     win_sec = st.slider("Window Span (s)", min_value=0.05, max_value=1.00, value=0.50, step=0.05)
#                     win_pts = None
#                 else:
#                     win_pts = st.slider("Window Points", min_value=1, max_value=30, value=5, step=1)
#                     win_sec = None
#             with ctrl3:
#                 st.write("")
#                 if st.button("◀ Prev", use_container_width=True):
#                     st.session_state["realtime_mode"] = False
#                     cur_i = int(st.session_state.get("cur_idx", 0))
#                     if win_mode == "Gaze Points (frames)":
#                         st.session_state["cur_idx"] = max(0, cur_i - win_pts)
#                     else:
#                         cand_i = int((df["timestamp"] - (float(df.iloc[cur_i]["timestamp"]) - win_sec)).abs().idxmin())
#                         st.session_state["cur_idx"] = max(0, min(cur_i - 1, cand_i))
#             with ctrl4:
#                 st.write("")
#                 if st.button("Next ▶", use_container_width=True):
#                     st.session_state["realtime_mode"] = False
#                     cur_i = int(st.session_state.get("cur_idx", 0))
#                     if win_mode == "Gaze Points (frames)":
#                         st.session_state["cur_idx"] = min(n_frames - 1, cur_i + win_pts)
#                     else:
#                         cand_i = int((df["timestamp"] - (float(df.iloc[cur_i]["timestamp"]) + win_sec)).abs().idxmin())
#                         st.session_state["cur_idx"] = min(n_frames - 1, max(cur_i + 1, cand_i))
#             with ctrl5:
#                 st.write("")
#                 rt_active = st.session_state.get("realtime_mode", False)
#                 if st.button(
#                     "Exit Live Replay" if rt_active else "▶ Launch 60FPS Synced Replay",
#                     type="primary",
#                     use_container_width=True,
#                 ):
#                     st.session_state["realtime_mode"] = not rt_active
#                     st.rerun()

#             full_pts = apply_up_axis_transform(
#                 df[[x_col, y_col, z_col]].to_numpy(dtype=np.float32),
#                 upright_z_up,
#             )
#             all_eye_orig = apply_up_axis_transform(
#                 df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float32),
#                 upright_z_up,
#             )

#             if selected_mesh is not None:
#                 verts, faces, vertex_colors = load_textured_mesh_for_plotly(str(selected_mesh), max_faces=8000)
#                 uv_tex = extract_unrolled_textured_mesh(str(selected_mesh), upright_z_up=upright_z_up, max_faces=8000)
#             else:
#                 verts, faces, vertex_colors = (
#                     np.empty((0, 3), dtype=np.float32),
#                     np.empty((0, 3), dtype=np.int32),
#                     None,
#                 )
#                 uv_tex = None

#             verts = apply_up_axis_transform(verts, upright_z_up)
#             mesh_center, box_r = compute_scene_bounds(verts, full_pts)
#             utterances = st.session_state["transcript_data"].get("utterances", [])

#             if st.session_state.get("realtime_mode", False):
#                 render_realtime_synced_player(
#                     verts=verts,
#                     faces=faces,
#                     vertex_colors=vertex_colors,
#                     full_pts=full_pts,
#                     eye_orig_pts=all_eye_orig,
#                     timestamps=df["timestamp"].to_numpy(dtype=np.float32),
#                     speeds=df["speed_mm_s"].to_numpy(dtype=np.float32),
#                     ang_vels=df["ang_vel_deg_s"].to_numpy(dtype=np.float32),
#                     fixations=df["is_fixation"].to_numpy(dtype=bool),
#                     utterances=utterances,
#                     audio_path=audio_str,
#                     win_mode=win_mode,
#                     win_sec=win_sec or 0.5,
#                     win_pts=win_pts or 5,
#                     follow_pov=follow_pov,
#                     show_eye_ray=show_eye_ray,
#                     start_idx=int(st.session_state.get("cur_idx", 0)),
#                     uv_tex_data=uv_tex,
#                 )
#                 return

#             cur_idx = int(
#                 st.slider(
#                     "Frame Index (Fine Scrubbing)",
#                     min_value=0,
#                     max_value=max(0, n_frames - 1),
#                     value=int(np.clip(st.session_state.get("cur_idx", 0), 0, max(0, n_frames - 1))),
#                     step=1,
#                 )
#             )
#             st.session_state["cur_idx"] = cur_idx
#             cur_row = df.iloc[cur_idx]
#             current_t = float(cur_row["timestamp"])
#             max_t = float(df["timestamp"].max()) if n_frames > 0 else 60.0

#             if win_mode == "Gaze Points (frames)":
#                 trail_df = df.iloc[max(0, cur_idx - win_pts + 1) : cur_idx + 1]
#                 window_label = f"Trail ({len(trail_df)} pts)"
#             else:
#                 trail_df = df[(df["timestamp"] >= current_t - win_sec) & (df["timestamp"] <= current_t)]
#                 if trail_df.empty:
#                     trail_df = df.iloc[[cur_idx]]
#                 window_label = f"Trail ({win_sec:.2f}s | {len(trail_df)} pts)"

#             trail_pts = apply_up_axis_transform(
#                 trail_df[[x_col, y_col, z_col]].to_numpy(dtype=np.float32),
#                 upright_z_up,
#             )
#             cur_pt = full_pts[cur_idx]
#             eye_orig_pt = all_eye_orig[cur_idx]
#             lifted_cur_pt = lift_surface_marker(cur_pt, eye_orig_pt, lift_mm=1.2)

#             v_rel = verts - mesh_center if len(verts) > 0 else verts
#             full_rel = full_pts - mesh_center
#             trail_rel = trail_pts - mesh_center
#             cur_rel = lifted_cur_pt - mesh_center

#             ray_vec = cur_pt - eye_orig_pt
#             ray_norm = float(np.linalg.norm(ray_vec))
#             ray_tail_rel = (cur_pt - (ray_vec / max(ray_norm, 1e-5)) * 70.0) - mesh_center

#             col_3d, col_transcript = st.columns([1.2, 1.2])
#             with col_3d:
#                 fig = go.Figure()
#                 if len(v_rel) > 0:
#                     if show_gaussian_hm:
#                         v_intensities = compute_sliding_vertex_heatmap(
#                             v_rel,
#                             trail_rel,
#                             trail_df["timestamp"].to_numpy(dtype=np.float32),
#                             current_t,
#                             spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
#                         )
#                         fig.add_trace(
#                             go.Mesh3d(
#                                 x=v_rel[:, 0], y=v_rel[:, 1], z=v_rel[:, 2],
#                                 i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
#                                 intensity=v_intensities, colorscale="Jet", showscale=False,
#                                 opacity=0.95, name="Gaze Heatmap",
#                             )
#                         )
#                     else:
#                         mesh_kwargs = dict(
#                             x=v_rel[:, 0], y=v_rel[:, 1], z=v_rel[:, 2],
#                             i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
#                             opacity=1.0, flatshading=False,
#                             lighting=dict(ambient=0.45, diffuse=0.62, specular=0.05),
#                             name="Artifact Mesh",
#                         )
#                         if vertex_colors is not None and len(vertex_colors) == len(v_rel):
#                             mesh_kwargs["vertexcolor"] = vertex_colors
#                         else:
#                             mesh_kwargs["color"] = "#8f7d67"
#                         fig.add_trace(go.Mesh3d(**mesh_kwargs))

#                 if show_full_path:
#                     fig.add_trace(
#                         go.Scatter3d(
#                             x=full_rel[:, 0], y=full_rel[:, 1], z=full_rel[:, 2],
#                             mode="lines", line=dict(color="rgba(160,160,160,0.25)", width=1.5),
#                             name="Full Scanpath",
#                         )
#                     )
#                 if len(trail_rel) > 0:
#                     fig.add_trace(
#                         go.Scatter3d(
#                             x=trail_rel[:, 0], y=trail_rel[:, 1], z=trail_rel[:, 2],
#                             mode="lines+markers",
#                             marker=dict(size=5, color=trail_df[color_by], colorscale="Turbo", showscale=False),
#                             line=dict(color="crimson", width=6),
#                             name=window_label,
#                         )
#                     )
#                 fig.add_trace(
#                     go.Scatter3d(
#                         x=[cur_rel[0]], y=[cur_rel[1]], z=[cur_rel[2]],
#                         mode="markers",
#                         marker=dict(size=9, color="yellow", line=dict(color="black", width=2)),
#                         name="Active Gaze Hit",
#                     )
#                 )
#                 if show_eye_ray:
#                     fig.add_trace(
#                         go.Scatter3d(
#                             x=[ray_tail_rel[0], cur_rel[0]],
#                             y=[ray_tail_rel[1], cur_rel[1]],
#                             z=[ray_tail_rel[2], cur_rel[2]],
#                             mode="lines+markers",
#                             marker=dict(size=4, color="cyan"),
#                             line=dict(color="cyan", width=4, dash="dash"),
#                             name="Eye Ray",
#                         )
#                     )

#                 ui_rev = f"insp_lock_{selected_key}_{selected_mesh}_{upright_z_up}"
#                 init_key = f"insp_cam_inited_{ui_rev}"
#                 need_default_cam = (not st.session_state.get(init_key, False)) or bool(
#                     st.session_state.pop("insp_force_cam", False)
#                 )
#                 default_cam = dict(
#                     eye=dict(x=1.05, y=-1.15, z=0.75),
#                     center=dict(x=0, y=0, z=0),
#                     up=dict(x=0, y=0, z=1),
#                 )
#                 sym_hidden_axis = dict(
#                     visible=False, showgrid=False, zeroline=False, showline=False,
#                     showticklabels=False, range=[-box_r, box_r], autorange=False, title="",
#                 )
#                 scene_cfg = dict(
#                     aspectmode="cube",
#                     uirevision=ui_rev,
#                     bgcolor="#161920",
#                     xaxis=sym_hidden_axis,
#                     yaxis=sym_hidden_axis,
#                     zaxis=sym_hidden_axis,
#                 )
#                 if follow_pov:
#                     scene_cfg["camera"] = compute_pov_camera(
#                         eye_orig_pt, cur_pt, mesh_center, follow_pov=True, cam_dist=1.65
#                     )
#                 elif need_default_cam:
#                     scene_cfg["camera"] = default_cam

#                 fig.update_layout(
#                     template="plotly_dark",
#                     paper_bgcolor="#161920",
#                     height=520,
#                     margin=dict(l=0, r=0, t=25, b=0),
#                     legend=dict(orientation="h", y=1.02),
#                     uirevision=ui_rev,
#                     scene=scene_cfg,
#                 )
#                 st.session_state[init_key] = True
#                 st.plotly_chart(fig, use_container_width=True, key=f"insp_plot_{ui_rev}")

#                 m1, m2, m3, m4, m5 = st.columns(5)
#                 m1.metric("Time (s)", f"{current_t:.2f}s")
#                 m2.metric("Speed (mm/s)", f"{cur_row['speed_mm_s']:.1f}")
#                 m3.metric("Ang. Vel (deg/s)", f"{cur_row['ang_vel_deg_s']:.1f}")
#                 m4.metric("State", "Fixation" if cur_row["is_fixation"] else "Saccade")
#                 m5.metric("View Dist (mm)", f"{cur_row['view_dist_mm']:.0f}")

#                 st.plotly_chart(build_kinematics_timeline(df, current_t, utterances), use_container_width=True)

#             with col_transcript:
#                 render_transcript_panel(
#                     cfg=cfg,
#                     sel_row=sel_row,
#                     selected_key=selected_key,
#                     transcript_path=transcript_path,
#                     df=df,
#                     current_t=current_t,
#                     max_t=max_t,
#                     editor_mode=editor_mode,
#                 )

#         with tab_smoke:
#             render_smoke_test_tab(ROOT_DIR / "smoke_artifacts")

#         with replay_tab:
#             render_full_replay_dashboard(Path("replay_bundles"))


# if __name__ == "__main__":
#     main()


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
    render_full_replay_dashboard,
    render_realtime_synced_player,
)
from dashboard.model_output_view import render_model_output_page
from dashboard.transcript_panel import _normalize_transcript_payload, render_transcript_panel
from dashboard.visitor_view import render_visitors_view
from processing.geometry_align import resolve_mesh_path
from processing.metadata import filter_sessions, parse_dynamic_session_path

st.set_page_config(page_title="Dynamic 3D Jōmon Gaze & Speech Inspector", layout="wide")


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
    """
    Renders deeply nested multi-level HTML/CSS/SVG schematics showing internal
    sub-modules, gates, attention projections, EMA/VICReg dynamics, and surface snapping.
    """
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
      .top-bar h2 {
        margin: 0;
        font-size: 1.12rem;
        font-weight: 700;
      }
      .chip {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 999px;
        border: 1px solid #cbd5e1;
        background: #f1f5f9;
        color: #1e293b;
      }
      .chip-indep {
        background: #fef3c7;
        border-color: #f59e0b;
        color: #78350f;
      }

      /* Level 1 outer container */
      .lvl1 {
        border: 1.5px solid #94a3b8;
        border-radius: 12px;
        padding: 12px 14px;
        background: #f8fafc;
        margin-bottom: 12px;
      }
      .lvl1:last-child { margin-bottom: 0; }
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

      .g3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
      .g2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
      .g4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; }
      .stack { display: flex; flex-direction: column; }

      /* Level 2 module container */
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
      .lvl2-title {
        font-size: 0.81rem;
        font-weight: 700;
        color: #0f172a;
      }
      .dim {
        font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.67rem;
        font-weight: 600;
        padding: 1px 6px;
        border-radius: 5px;
        background: rgba(15, 23, 42, 0.08);
      }

      /* Level 3 nested sub-blocks inside Level 2 */
      .lvl3-box {
        border-radius: 7px;
        padding: 6px 8px;
        border: 1px solid rgba(15, 23, 42, 0.22);
        background: rgba(255, 255, 255, 0.86);
        margin-top: 6px;
        font-size: 0.71rem;
      }
      .lvl3-box:first-child { margin-top: 0; }
      .lvl3-lbl {
        font-weight: 700;
        font-size: 0.71rem;
        color: #0f172a;
        display: block;
        margin-bottom: 2px;
      }
      .micro-list {
        margin: 0;
        padding-left: 14px;
        font-size: 0.69rem;
        color: #1e293b;
      }
      .micro-list li { margin-bottom: 1px; }

      .t-mint { background: #ecfdf5; border-color: #10b981; }
      .t-blue { background: #eff6ff; border-color: #3b82f6; }
      .t-amber { background: #fffbeb; border-color: #f59e0b; }
      .t-violet { background: #f5f3ff; border-color: #8b5cf6; }
      .t-rose { background: #fff1f2; border-color: #f43f5e; }
      .t-cyan { background: #ecfeff; border-color: #06b6d4; }

      .model-shell {
        border: 1.5px dashed #475569;
        border-radius: 12px;
        padding: 11px;
        background: #ffffff;
      }
      .model-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        padding-bottom: 6px;
        margin-bottom: 8px;
        border-bottom: 1px solid #e2e8f0;
      }
      .model-top strong { font-size: 0.86rem; }
      .model-top span {
        font-size: 0.67rem;
        font-weight: 700;
        background: #e0e7ff;
        color: #1e3a8a;
        padding: 2px 7px;
        border-radius: 999px;
      }

      .arrow-row {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        height: 22px;
      }
      .arrow-lbl {
        font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.66rem;
        color: #334155;
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 4px;
        padding: 0 6px;
      }
      .loss-banner {
        margin-top: 10px;
        padding: 9px 12px;
        border-radius: 8px;
        background: #0f172a;
        color: #f8fafc;
        font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.71rem;
        overflow-x: auto;
      }
      @media (max-width: 1020px) {
        .g3, .g2, .g4 { grid-template-columns: 1fr; }
      }
    </style>
    """

    stage_a = f"""
    <div class="lvl1">
      <div class="lvl1-hdr">
        <span>Stage A · 90 Hz Ingestion, Kinematics, 3D Raycast Alignment &amp; Japanese ASR</span>
        <span class="chip">3 Parallel Streams &#8594; v1 Session Artifacts</span>
      </div>
      <div class="g3">
        <!-- Stream 1: Gaze -->
        <div class="stack">
          <div class="lvl2 t-mint">
            <div class="lvl2-title-row"><span class="lvl2-title">1. ingest_gaze.py (90 Hz TSV)</span><span class="dim">31 cols</span></div>
            <div class="lvl3-box">
              <span class="lvl3-lbl">Validation &amp; Chronology</span>
              <ul class="micro-list">
                <li>Schema &amp; NaN check on gaze/head/eye vectors</li>
                <li>Stable <code>mergesort</code> + duplicate removal</li>
              </ul>
            </div>
            <div class="lvl3-box">
              <span class="lvl3-lbl">Dropout Gate (&Delta;t_k &gt; 0.10 s)</span>
              <ul class="micro-list">
                <li>Sets <code>is_dropout = True</code> on gaps &gt; 0.10 s or bad tracking</li>
                <li>Splits into isolated non-dropout segments</li>
              </ul>
            </div>
          </div>
          {_arrow("per non-dropout run")}
          <div class="lvl2 t-mint">
            <div class="lvl2-title-row"><span class="lvl2-title">2. Savitzky–Golay &amp; I-VT Fixation</span><span class="dim">win=5, poly=2</span></div>
            <div class="g2">
              <div class="lvl3-box">
                <span class="lvl3-lbl">Kinematics</span>
                <ul class="micro-list">
                  <li>Smooth <b>p_t</b> (win=5, poly=2)</li>
                  <li><b>v_t</b>, <b>a_t</b>, speed (mm/s)</li>
                </ul>
              </div>
              <div class="lvl3-box">
                <span class="lvl3-lbl">I-VT Classifier</span>
                <ul class="micro-list">
                  <li><code>&omega;_t &lt; 30.0&deg;/s</code></li>
                  <li><code>&not;is_dropout</code> &rarr; fixation</li>
                </ul>
              </div>
            </div>
          </div>
        </div>

        <!-- Stream 2: 3D Mesh -->
        <div class="stack">
          <div class="lvl2 t-blue">
            <div class="lvl2-title-row"><span class="lvl2-title">1. geometry_align.py (3D Mesh)</span><span class="dim">.obj/.ply/.stl/.glb</span></div>
            <div class="lvl3-box">
              <span class="lvl3-lbl">Ray–Mesh Intersection (5.0 mm Gate)</span>
              <ul class="micro-list">
                <li>Intersects pottery-local eye rays against artifact mesh</li>
                <li>Accepts hit if residual &le; <b>5.0 mm</b></li>
              </ul>
            </div>
            <div class="lvl3-box">
              <span class="lvl3-lbl">Closest-Surface Fallback</span>
              <ul class="micro-list">
                <li>Projects to nearest surface point on ray/silhouette miss</li>
              </ul>
            </div>
          </div>
          {_arrow("(x, -z, y) upright")}
          <div class="lvl2 t-blue">
            <div class="lvl2-title-row"><span class="lvl2-title">2. Canonical .npz Surface Cache</span><span class="dim">32,768 pts</span></div>
            <div class="lvl3-box">
              <span class="lvl3-lbl">Cached Geometry &amp; Scale</span>
              <ul class="micro-list">
                <li><b>32,768</b> surface points + upright transform <code>(x, -z, y)</code></li>
                <li>Estimates vessel radius <b>R_vessel</b> (mm)</li>
              </ul>
            </div>
          </div>
        </div>

        <!-- Stream 3: Audio ASR -->
        <div class="stack">
          <div class="lvl2 t-amber">
            <div class="lvl2-title-row"><span class="lvl2-title">1. transcribe_audio.py (Audio)</span><span class="dim">16 kHz mono</span></div>
            <div class="lvl3-box">
              <span class="lvl3-lbl">Decode &amp; Denoise</span>
              <ul class="micro-list">
                <li><code>av</code>/<code>ffmpeg</code> &rarr; 16 kHz mono + optional <code>noisereduce</code></li>
              </ul>
            </div>
            <div class="lvl3-box">
              <span class="lvl3-lbl">kotoba-whisper-v2.0-faster [ja]</span>
              <ul class="micro-list">
                <li>Japanese ASR + word timestamps + Silero VAD (&le; 10 s)</li>
                <li>Pause/tail utterance splitting</li>
              </ul>
            </div>
          </div>
          {_arrow("sync to work-dir")}
          <div class="lvl2 t-amber">
            <div class="lvl2-title-row"><span class="lvl2-title">2. Session Transcript JSONs</span><span class="dim">380 sessions</span></div>
            <div class="lvl3-box">
              <span class="lvl3-lbl">Utterance Records</span>
              <ul class="micro-list">
                <li>380 JSON files synced to working directory</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
    """

    stage_b = f"""
    <div class="lvl1">
      <div class="lvl1-hdr">
        <span>Stage B · v1 Participant-Grouped Splits, 30 Hz Windows &amp; Foveated Conditioning</span>
        <span class="chip">380 Sessions &#8226; 51 Folders &#8226; 30 Hz Grid</span>
      </div>
      <div class="g2">
        <div class="lvl2 t-violet">
          <div class="lvl2-title-row"><span class="lvl2-title">1. Dataset Splits &amp; 30 Hz Windows</span><span class="dim">stride 0.5 s</span></div>
          <div class="lvl3-box">
            <span class="lvl3-lbl">51 Folders (310 Spoken / 1,570 Utts; 70 Silent)</span>
            <ul class="micro-list">
              <li><b>269</b> train &nbsp;|&nbsp; <b>41</b> <code>val_spoken</code> &nbsp;|&nbsp; <b>70</b> <code>silent_test</code></li>
            </ul>
          </div>
          <div class="lvl3-box">
            <span class="lvl3-lbl">30 Hz Sliding Windows</span>
            <ul class="micro-list">
              <li>Context: <b>1.0 s = 30f</b> &nbsp;|&nbsp; Horizon: <b>0.5 s = 15f</b></li>
              <li><b>18,278</b> train windows &nbsp;|&nbsp; <b>2,727</b> val windows</li>
            </ul>
          </div>
        </div>
        <div class="lvl2 t-mint">
          <div class="lvl2-title-row"><span class="lvl2-title">2. Foveated Cloud &amp; 93-d Context</span><span class="dim">d = 64</span></div>
          <div class="lvl3-box">
            <span class="lvl3-lbl">256-pt Cloud + Gaze-Bias Attention</span>
            <ul class="micro-list">
              <li><b>128</b> global FPS + <b>128</b> foveal (&le; 30 mm) + <b>log(I_i + &varepsilon;)</b> bias</li>
              <li><code>FoveatedSurfaceEncoder</code> (4-head attn) + <code>ContextConditioningEncoder</code> (<code>country_id</code>, <code>artifact_type_id</code>, <code>R_vessel</code>)</li>
            </ul>
          </div>
          <div class="lvl3-box">
            <span class="lvl3-lbl">93-d <code>ctx_x</code> (p_drop = 0.5)</span>
            <ul class="micro-list">
              <li><b>27</b> kin + <b>64</b> ja speech emb + mask + onset (speech dropout p=0.5)</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
    """

    head_and_snap = f"""
    <div class="lvl2 t-violet">
      <div class="lvl2-title-row"><span class="lvl2-title">Output Head &amp; Differentiable Surface Projection</span><span class="dim">32,768 pts</span></div>
      <div class="g2">
        <div class="lvl3-box">
          <span class="lvl3-lbl">_KinematicHead</span>
          <ul class="micro-list">
            <li>Cumulative <code>&Delta;pos</code> &rarr; 3D trajectory</li>
            <li><code>eye_dir</code>, <code>head_fwd</code> &amp; fixation logits</li>
          </ul>
        </div>
        <div class="lvl3-box">
          <span class="lvl3-lbl">snap_to_surface_cloud</span>
          <ul class="micro-list">
            <li><b>Hard-NN + soft-min STE</b> onto <b>32,768</b> mesh pts</li>
            <li>Preserves surface geometry &amp; gradient flow</li>
          </ul>
        </div>
      </div>
    </div>
    """

    model_1 = f"""
    <div class="model-shell">
      <div class="model-top">
        <strong>Model 1: GRUSeq2SeqBaseline</strong>
        <span>STANDALONE &#8226; NOT ENSEMBLE</span>
      </div>
      <div class="lvl2 t-blue">
        <div class="lvl2-title-row"><span class="lvl2-title">Conditioning &amp; Surface Encoders</span><span class="dim">d=64, 4h</span></div>
        <div class="lvl3-box"><span class="lvl3-lbl">ContextConditioningEncoder</span><ul class="micro-list"><li><code>country_id</code>, <code>artifact_type_id</code>, <code>R_vessel</code> &rarr; 64-d</li></ul></div>
        <div class="lvl3-box"><span class="lvl3-lbl">FoveatedSurfaceEncoder</span><ul class="micro-list"><li>256-pt cloud + <code>log(I_i + &varepsilon;)</code> bias &rarr; 4-head attn</li></ul></div>
      </div>
      {_arrow("30-frame ctx_x (93-d)")}
      <div class="lvl2 t-mint">
        <div class="lvl2-title-row"><span class="lvl2-title">Encoder GRU &#8594; Decoder GRU</span><span class="dim">H=15, d=64</span></div>
        <div class="lvl3-box"><span class="lvl3-lbl">Encoder GRU</span><ul class="micro-list"><li>Gates <b>r_t, z_t, h&#771;_t</b> over 30 steps &rarr; <b>h_T</b></li></ul></div>
        <div class="lvl3-box"><span class="lvl3-lbl">Decoder GRU</span><ul class="micro-list"><li>Unrolls <b>H = 15</b> future steps with context &amp; surface features</li></ul></div>
      </div>
      {_arrow("15-step hidden states")}
      {head_and_snap}
    </div>
    """

    model_2 = f"""
    <div class="model-shell">
      <div class="model-top">
        <strong>Model 2: ScanpathFormer3DBaseline</strong>
        <span>STANDALONE &#8226; NOT ENSEMBLE</span>
      </div>
      <div class="lvl2 t-blue">
        <div class="lvl2-title-row"><span class="lvl2-title">TransformerEncoder</span><span class="dim">d=64, n_heads=4</span></div>
        <div class="lvl3-box"><span class="lvl3-lbl">Self-Attention + FFN Sub-Layers</span><ul class="micro-list"><li><code>Q, K, V</code> 4-head attention + residual + LayerNorm</li><li>Position-wise MLP FFN + residual + LayerNorm</li></ul></div>
      </div>
      {_arrow("horizon queries (H=15)")}
      <div class="lvl2 t-amber">
        <div class="lvl2-title-row"><span class="lvl2-title">Temporal &amp; Gaze-Bias Cross-Attn</span><span class="dim">log(I_i+&varepsilon;)</span></div>
        <div class="lvl3-box"><span class="lvl3-lbl">Temporal Cross-Attention</span><ul class="micro-list"><li>15 horizon queries attend to 30-frame encoder tokens</li></ul></div>
        <div class="lvl3-box"><span class="lvl3-lbl">GazeBiasCrossAttentionBlock</span><ul class="micro-list"><li>Attends to 256-pt cloud with <code>log(I_i + &varepsilon;)</code> additive bias</li></ul></div>
      </div>
      {_arrow("attended horizon tokens")}
      {head_and_snap}
    </div>
    """

    model_3 = f"""
    <div class="model-shell">
      <div class="model-top">
        <strong>Model 3: SurfaceGroundedTrajectoryJEPA</strong>
        <span>STANDALONE &#8226; NOT ENSEMBLE</span>
      </div>
      <div class="g2">
        <div class="lvl2 t-cyan">
          <div class="lvl2-title-row"><span class="lvl2-title">Online f_&#952; &amp; g_&#966;</span><span class="dim">Z&#770;_&#123;t+1..t+H&#125;</span></div>
          <div class="lvl3-box"><span class="lvl3-lbl">_StepContextEncoder f_&#952;</span><ul class="micro-list"><li>93-d <code>ctx_x</code> + gaze-biased cross-attn on 256-pt cloud</li></ul></div>
          <div class="lvl3-box"><span class="lvl3-lbl">Predictor g_&#966; &amp; Speech</span><ul class="micro-list"><li>GRU/MLP &rarr; <b>Z&#770;</b> + cosine Speech-Align Head</li></ul></div>
        </div>
        <div class="lvl2 t-rose">
          <div class="lvl2-title-row"><span class="lvl2-title">EMA Target f&#772;_&#952;</span><span class="dim">&tau; = 0.996</span></div>
          <div class="lvl3-box"><span class="lvl3-lbl">fut_kin (H=15)</span><ul class="micro-list"><li>EMA target encoder over future kinematics (no speech)</li><li><code>&#952;&#772; &larr; 0.996&#952;&#772; + 0.004&#952;</code></li></ul></div>
        </div>
      </div>
      {_arrow("Smooth-L1 + VICReg (var/cov)", dashed=True)}
      <div class="lvl2 t-amber">
        <div class="lvl2-title-row"><span class="lvl2-title">JEPA &amp; VICReg Objective</span><span class="dim">anti-collapse</span></div>
        <div class="lvl3-box"><span class="lvl3-lbl">Latent Alignment + Regularization</span><ul class="micro-list"><li>Smooth-L1 on <b>Z&#770;</b> vs. EMA target + VICReg variance &amp; covariance</li></ul></div>
      </div>
      {_arrow("predicted horizon")}
      {head_and_snap}
    </div>
    """

    models_all = f"""
    <div class="lvl1">
      <div class="lvl1-hdr">
        <span>Stage 5 Candidate Architectures (d_model = 64 &#8226; n_heads = 4 &#8226; H = 15)</span>
        <span class="chip chip-indep">3 Independent Models — Trained Separately (Not an Ensemble / Not Parallel)</span>
      </div>
      <div class="g3">
        {model_1}
        {model_2}
        {model_3}
      </div>
      <div class="loss-banner">
        Loss: L = 10 &middot; (L2 + Huber) + 1 &middot; dir + 0.5 &middot; fix + 1 &middot; JEPA + 0.2 &middot; speech (zero-target guarded) &nbsp;||&nbsp; Head: _KinematicHead(&Delta;pos cumsum, eye_dir, head_fwd, fix_logits) &rarr; snap_to_surface_cloud(32,768 pts, hard-NN + soft-min STE)
      </div>
    </div>
    """

    stage_c = f"""
    <div class="lvl1">
      <div class="lvl1-hdr">
        <span>Stage C · Training Schedule, Checkpointing, 900-Step Rollouts &amp; Replay Export</span>
        <span class="chip">6 Combos &#8226; 30 s = 900 Steps @ 30 Hz &#8226; 12 Replays</span>
      </div>
      <div class="g3">
        <div class="lvl2 t-blue">
          <div class="lvl2-title-row"><span class="lvl2-title">1. Training Runs</span><span class="dim">RTX 4080 · bf16</span></div>
          <div class="lvl3-box"><span class="lvl3-lbl">6 Combinations</span><ul class="micro-list"><li><code>{'{JEPA, GRU, ScanpathFormer}'} &times; {'{dropout 0.5, no-dropout}'}</code></li><li><b>8</b> epochs, batch <b>4</b>, <code>bf16-mixed</code> precision</li></ul></div>
        </div>
        <div class="lvl2 t-violet">
          <div class="lvl2-title-row"><span class="lvl2-title">2. Validation &amp; Checkpoint</span><span class="dim">val/fde_0.50s_mm</span></div>
          <div class="lvl3-box"><span class="lvl3-lbl">ModelCheckpoint</span><ul class="micro-list"><li>Native Lightning val loop each epoch</li><li>Monitors <code>val/fde_0.50s_mm</code> &amp; restores best weights</li></ul></div>
        </div>
        <div class="lvl2 t-mint">
          <div class="lvl2-title-row"><span class="lvl2-title">3. Rollouts, Replays &amp; Eval</span><span class="dim">900 steps = 30 s</span></div>
          <div class="lvl3-box"><span class="lvl3-lbl">12 Replay JSONs &amp; Metrics</span><ul class="micro-list"><li><b>30 s = 900 steps</b> (30 Hz): horizon-block &amp; closed-loop AR &rarr; <b>12</b> JSONs</li><li><b>ADE/FDE</b> @ <b>0.25s, 0.50s, 1.00s</b> + <b>Fixation F1</b>; <code>silent_test</code> (<b>70</b>) separate</li></ul></div>
        </div>
      </div>
    </div>
    """

    views = {
        "stage_a": ("Stage A · 90 Hz Ingestion, Kinematics, 3D Alignment & ASR", "v1 Preprocessing", stage_a),
        "stage_b": ("Stage B · v1 Splits, 30 Hz Windows & Foveated Conditioning", "380 Sessions · 51 Folders", stage_b),
        "stage_c": ("Stage C · Training, Checkpointing, 900-Step Rollouts & Evaluation", "6 Combos · 12 Replays", stage_c),
        "model_1": ("Standalone Architecture 1 · GRUSeq2SeqBaseline", "d_model=64 · n_heads=4 · H=15", f'<div class="lvl1"><div class="lvl1-hdr"><span>Recurrent Sequence-to-Sequence Baseline</span><span class="chip chip-indep">Trained Individually (Not Ensemble)</span></div>{model_1}</div>'),
        "model_2": ("Standalone Architecture 2 · ScanpathFormer3DBaseline", "d_model=64 · n_heads=4 · H=15", f'<div class="lvl1"><div class="lvl1-hdr"><span>Transformer + Gaze-Biased Cross-Attention Baseline</span><span class="chip chip-indep">Trained Individually (Not Ensemble)</span></div>{model_2}</div>'),
        "model_3": ("Standalone Architecture 3 · SurfaceGroundedTrajectoryJEPA", "d_model=64 · n_heads=4 · EMA τ=0.996", f'<div class="lvl1"><div class="lvl1-hdr"><span>Surface-Grounded Trajectory JEPA + VICReg</span><span class="chip chip-indep">Trained Individually (Not Ensemble)</span></div>{model_3}</div>'),
    }

    if view_mode in views:
        title, badge, body = views[view_mode]
    else:
        title = "Jōmon Gaze & Speech — Multi-Level Stage 5 Pipeline & Standalone Model Schematics (v1)"
        badge = "3 Independent Models · 6 Combos · 12 Replays"
        body = f"{stage_a}{_arrow('v1 session artifacts')}{stage_b}{_arrow('30 Hz windows & foveated conditioning')}{models_all}{_arrow('checkpoint per run')}{stage_c}"

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head><meta charset="utf-8" />{css}</head>
    <body>
      <div class="canvas">
        <div class="top-bar">
          <h2>{title}</h2>
          <span class="chip">{badge}</span>
        </div>
        {body}
      </div>
    </body>
    </html>
    """


def _render_rate_pooling_visual() -> None:
    st.markdown(
        """
        <div style="background:#141821;border:1px solid #2b3242;border-radius:10px;padding:14px 16px;margin:8px 0 12px 0;">
          <div style="font-size:0.85rem;color:#9fb0cc;margin-bottom:8px;font-weight:600;">
            90 Hz Capture &amp; Timestamped Kinematics &#8594; 30 Hz Window / Rollout Grid (~33.3 ms step)
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;font-family:monospace;font-size:0.82rem;">
            <div style="background:#1c2434;border:1px solid #3c5378;border-radius:8px;padding:8px 10px;">
              <div style="color:#7cc4ff;font-weight:700;">30 Hz Bin 0 (0.00s)</div>
              <div style="color:#e6edf7;margin-top:4px;">
                <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#1</span>
                <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#2</span>
                <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#3</span>
              </div>
            </div>
            <div style="color:#7e8ba3;">&#10142;</div>
            <div style="background:#1c2434;border:1px solid #3c5378;border-radius:8px;padding:8px 10px;">
              <div style="color:#7cc4ff;font-weight:700;">30 Hz Bin 1 (0.033s)</div>
              <div style="color:#e6edf7;margin-top:4px;">
                <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#4</span>
                <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#5</span>
                <span style="background:#293952;padding:2px 5px;border-radius:4px;">90Hz#6</span>
              </div>
            </div>
            <div style="color:#7e8ba3;">&#10142;</div>
            <div style="background:#2a1f24;border:1px dashed #c96a7a;border-radius:8px;padding:8px 10px;">
              <div style="color:#ff9aa9;font-weight:700;">Gap &gt; 0.10 s</div>
              <div style="color:#f5d0d6;margin-top:4px;">is_dropout = True (no bridge)</div>
            </div>
            <div style="color:#7e8ba3;">&#10142;</div>
            <div style="background:#1b2b24;border:1px solid #3a6b54;border-radius:8px;padding:8px 10px;">
              <div style="color:#7ce8b4;font-weight:700;">Model Rollout &amp; Eval</div>
              <div style="color:#dff7ec;margin-top:4px;">30 Hz steps &#8226; ADE/FDE @ 0.25s, 0.50s, 1.00s</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_savgol_curve_visual() -> None:
    try:
        from scipy.signal import savgol_filter
    except Exception:
        savgol_filter = None

    t = np.linspace(0.0, 1.0, 90)
    clean_curve = 35.0 * np.sin(2.0 * np.pi * 1.4 * t) + 12.0 * np.cos(2.0 * np.pi * 0.7 * t)
    rng = np.random.default_rng(42)
    noisy_pts = clean_curve + rng.normal(0.0, 4.5, size=t.shape)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t,
            y=noisy_pts,
            mode="markers",
            name="Raw / 90 Hz Samples",
            marker=dict(size=5, color="#7cc4ff", opacity=0.75),
        )
    )
    if savgol_filter is not None:
        sg_curve = savgol_filter(noisy_pts, window_length=5, polyorder=2)
        fig.add_trace(
            go.Scatter(
                x=t,
                y=sg_curve,
                mode="lines",
                name="Savitzky-Golay (win=5, poly=2)",
                line=dict(color="#ff7b72", width=3),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=clean_curve,
            mode="lines",
            name="Underlying Smooth Trajectory",
            line=dict(color="#7ce8b4", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#141821",
        plot_bgcolor="#141821",
        height=230,
        margin=dict(l=45, r=15, t=32, b=35),
        title=dict(text="Savitzky-Golay Curve Fitting Over Noisy Samples", font=dict(size=13)),
        xaxis_title="Time (s)",
        yaxis_title="Coordinate (mm)",
        legend=dict(orientation="h", y=1.18, x=0.0),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_methodology_tab() -> None:
    st.subheader("Data Processing, Model Architecture & Replay-Export Reference (v1)")

    st.markdown("### 1. Nested Multi-Level Architecture Schematics")
    figure_options = {
        "full": "Full Pipeline Overview (Stages A–C + 3 Standalone Models)",
        "stage_a": "Stage A · 90 Hz Ingestion, Kinematics, 3D Alignment & ASR",
        "stage_b": "Stage B · v1 Splits, 30 Hz Windows & Foveated Conditioning",
        "stage_c": "Stage C · Training, Checkpointing, 900-Step Rollouts & Evaluation",
        "model_1": "Standalone Model 1 · GRUSeq2SeqBaseline",
        "model_2": "Standalone Model 2 · ScanpathFormer3DBaseline",
        "model_3": "Standalone Model 3 · SurfaceGroundedTrajectoryJEPA",
    }
    selected_fig_key = st.selectbox(
        "Select Schematic",
        options=list(figure_options.keys()),
        format_func=lambda k: figure_options[k],
        key="pub_arch_fig_select",
    )
    iframe_height = 1220 if selected_fig_key == "full" else 640
    components.html(
        _build_nested_architecture_html(view_mode=selected_fig_key),
        height=iframe_height,
        scrolling=True,
    )

    arch_img_path = _resolve_architecture_image_path()
    if arch_img_path is not None:
        st.image(
            str(arch_img_path),
            caption="Static Raster Architecture Asset",
            use_container_width=True,
        )

    _render_rate_pooling_visual()

    st.markdown("#### A. Data Ingestion, Kinematics, Surface Alignment & ASR")
    st.markdown(
        "HoloLens 2 raw gaze tables (31 columns, captured at 90 Hz) undergo schema and NaN filtering, stable `mergesort` chronological sorting, and duplicate removal in `ingest_gaze.py`. Gaps with $\\Delta t_k > 0.10\\text{ s}$ or invalid tracking state are flagged as `is_dropout = True` so smoothing and derivatives never bridge missing segments. Within each non-dropout run, a Savitzky-Golay filter (`window = 5`, `polyorder = 2`) denoises coordinates while preserving curvature to compute velocity $\\mathbf{v}_t$, acceleration $\\mathbf{a}_t$, and I-VT fixations (`ang_vel < 30.0°/s`). In parallel, `geometry_align.py` intersects pottery-local eye rays against 3D artifact meshes (`.obj`/`.ply`/`.stl`/`.glb`) under a **5.0 mm** residual gate with closest-surface fallback, caches **32,768-point** `.npz` surface clouds and vessel radius $R_{\\text{vessel}}$, and applies the upright coordinate transform $(x, -z, y)$. In `transcribe_audio.py`, session audio is decoded to 16 kHz mono via `av`/`ffmpeg`, optionally denoised with `noisereduce`, and transcribed with `kotoba-whisper-v2.0-faster` (`language='ja'`, Silero VAD $\\le 10\\text{ s}$, word timestamps, pause/tail splits), producing **380** transcript JSONs synced to the working directory."
    )

    st.markdown("#### B. v1 Splits, 30 Hz Windows & Standalone Model Architectures (`d_model = 64`, `n_heads = 4`)")
    st.markdown(
        "Across **380** sessions (**310** spoken with **1,570** utterances / **70** silent), participant-grouped splitting across **51** session folders yields **269** train, **41** `val_spoken`, and **70** `silent_test` sessions. Windows run on a **30 Hz** grid with context `1.0 s = 30 frames`, horizon `0.5 s = 15 frames`, and stride `0.5 s` (**18,278** train / **2,727** val windows), pairing a **256-point** foveated cloud (**128** global FPS + **128** foveal $\\le 30\\text{ mm}$) + $\\log(I_i + \\varepsilon)$ gaze bias with **93-d** context inputs (`27` kinematics + `64` speech embedding + mask + onset) and speech dropout $p = 0.5$. Each candidate architecture is trained **individually** (not as an ensemble) with `d_model = 64` and `n_heads = 4`: **GRUSeq2SeqBaseline** combines `ContextConditioningEncoder` and `FoveatedSurfaceEncoder` through encoder and decoder GRUs ($H = 15$); **ScanpathFormer3DBaseline** uses a transformer encoder, horizon queries with temporal cross-attention, and `GazeBiasCrossAttentionBlock`; and **SurfaceGroundedTrajectoryJEPA** forecasts future latents $\\hat{\\mathbf{Z}}_{t+1..t+H}$ via `_StepContextEncoder` $f_\\theta$ and predictor $g_\\phi$ (plus a speech-alignment head) against an EMA target encoder $f_{\\bar{\\theta}}$ ($\\tau = 0.996$) over `fut_kin` using Smooth-L1 and VICReg variance/covariance terms."
    )

    st.markdown("#### C. Surface Snapping, Training Loss & 900-Step Replay Export")
    st.markdown(
        "`_KinematicHead` predicts $\\Delta\\text{pos}$ cumulative sums, `eye_dir`, `head_fwd`, and fixation logits, projecting onto the **32,768-point** mesh via `snap_to_surface_cloud` (hard-NN + soft-min straight-through estimator) under loss $\\mathcal{L} = 10(\\text{L2} + \\text{Huber}) + 1\\cdot\\text{dir} + 0.5\\cdot\\text{fix} + 1\\cdot\\text{JEPA} + 0.2\\cdot\\text{speech}$ (zero-target guarded). Training runs **6** combinations (`{JEPA, GRU, ScanpathFormer}` $\\times$ `{dropout 0.5, no-dropout}`) for **8** epochs at batch size **4** in `bf16-mixed` on an RTX 4080 with a native Lightning validation loop each epoch, restoring best weights via `ModelCheckpoint` monitoring `val/fde_0.50s_mm`. Rollouts run for **30 s = 900 steps** (`30 Hz`) in both horizon-block and closed-loop autoregressive modes to export **12** replay JSONs, reporting **ADE/FDE** at **0.25 s**, **0.50 s**, and **1.00 s** plus **Fixation F1**, with `silent_test` (**70**) evaluated separately."
    )

    st.markdown("---")
    st.markdown("### 2. Data Processing & Mathematical Calculation Reference (Stages 1–3)")

    st.markdown("#### Stage 1 — Data Cleaning, Deduplication & Dropout Detection (`ingest_gaze.py`)")
    st.markdown(
        "1. **Schema & NaN Filtering:** Verifies all **31** expected HoloLens 2 columns and drops rows with missing timestamps or invalid/missing 3D coordinates.\n"
        "2. **Chronological Sort & Duplicate Removal:** Sorts rows stably along `timestamp` using mergesort (`kind=\"mergesort\"`) and removes duplicate or near-duplicate samples.\n"
        "3. **Dropout Flag (`is_dropout`):** Flags $\\Delta t_k = t_k - t_{k-1} > 0.10\\text{ s}$ (or invalid tracking state) as `is_dropout = True` so smoothing and derivatives never bridge gaps."
    )

    st.markdown("#### Stage 2 — Kinematic & Eye-Movement Metrics (`ingest_gaze.py`)")
    _render_savgol_curve_visual()
    st.markdown(
        "* **Savitzky-Golay Smoothing:** Applied per contiguous non-dropout segment (`window_length = 5`, `polyorder = 2`) to denoise coordinates while preserving surface curvature.\n"
        "* **Surface Speed & Acceleration:** Computed from smoothed positions $\\mathbf{p}_t^{\\text{smooth}}$ (mm) and actual step intervals $\\Delta t_t$:\n"
        "  $$\\mathbf{v}_t = \\frac{\\Delta \\mathbf{p}_t^{\\text{smooth}}}{\\Delta t_t}, \\qquad \\mathbf{a}_t = \\frac{\\Delta \\mathbf{v}_t}{\\Delta t_t}, \\qquad s_t = \\|\\mathbf{v}_t\\|_2\\ (\\text{mm/s})$$\n"
        "* **I-VT Fixation Classification:** Flags fixations (`is_fixation = True`) when $(\\neg \\text{is\\_dropout}_t) \\land (\\omega_t < 30.0^\\circ/\\text{s})$, where $\\omega_t$ is gaze angular velocity in $\\text{deg/s}$."
    )

    st.markdown("#### Stage 3 — 3D Raycast Surface Projection & Upright Display (`geometry_align.py`)")
    st.markdown(
        "* **Raycasting + Closest-Surface Fallback:** Intersects pottery-local eye rays against the 3D artifact mesh with a **5.0 mm** residual gate, falling back to the closest surface point on silhouette/ray misses, and caches **32,768-point** `.npz` surface clouds + radius $R_{\\text{vessel}}$ (mm).\n"
        "* **Upright Display Transform:** Applies $(x, -z, y)$ consistently across 3D meshes, trajectories, and eye rays so vertical elevation aligns with $+Z$."
    )

    st.markdown("---")
    st.markdown("### 3. Model Architectures, Training & Replay Export Details (Stages 4–5)")

    st.markdown("#### v1 Splits, 30 Hz Windows & 256-Point Foveated Surface Cloud")
    st.markdown(
        "* **Participant-Grouped Utterance Splits (51 Folders):** **380** sessions split into **310** spoken (**1,570** utterances) and **70** silent sessions, grouped across **51** session folders into **269** train, **41** `val_spoken`, and **70** `silent_test`.\n"
        "* **30 Hz Sequence Windows & 93-d Context:** Uses `ctx = 1.0 s (30 frames)`, `horizon = 0.5 s (15 frames)`, and `stride = 0.5 s` (**18,278** train / **2,727** val windows), with `ctx_x` in **93-d** (`27` kinematics + `64` speech embedding + mask + onset) and training speech dropout $p = 0.5$.\n"
        "* **256-Point Foveated Cloud & Gaze Bias:** Samples **128** global FPS points + **128** foveal points within $\\le 30\\text{ mm}$ of gaze anchors, computing $\\log(I_i + \\varepsilon)$ gaze-intensity bias."
    )

    st.markdown("#### Standalone Model Architectures (`d_model = 64`, `n_heads = 4`)")
    st.markdown(
        "* **GRUSeq2SeqBaseline (`gru`):** `ContextConditioningEncoder` + `FoveatedSurfaceEncoder` feeding encoder and decoder GRUs over horizon $H = 15$.\n"
        "* **ScanpathFormer3DBaseline (`scanpathformer`):** `TransformerEncoder` over temporal context, horizon queries with temporal cross-attention, and `GazeBiasCrossAttentionBlock` over foveated surface tokens.\n"
        "* **SurfaceGroundedTrajectoryJEPA (`jepa`):** `_StepContextEncoder` $f_\\theta$ + predictor GRU/MLP $g_\\phi$ forecasting $\\hat{\\mathbf{Z}}_{t+1..t+H}$ (plus speech-alignment head) against EMA target encoder $f_{\\bar{\\theta}}$ ($\\tau = 0.996$) over `fut_kin` with Smooth-L1 + VICReg variance/covariance regularizers."
    )

    st.markdown("#### Surface Snapping, Training Loss, Rollouts & Evaluation")
    st.markdown(
        "* **Surface Snapping & Loss:** `_KinematicHead` outputs $\\Delta\\text{pos}$ cumsum, `eye_dir`, `head_fwd`, and fixation logits snapped onto the **32,768-point** mesh via `snap_to_surface_cloud` (hard-NN + soft-min STE) with loss $\\mathcal{L} = 10(\\text{L2} + \\text{Huber}) + 1\\cdot\\text{dir} + 0.5\\cdot\\text{fix} + 1\\cdot\\text{JEPA} + 0.2\\cdot\\text{speech}$ (zero-target guarded).\n"
        "* **Training & 900-Step Replay Export:** Runs **6** combinations (`{JEPA, GRU, ScanpathFormer}` $\\times$ `{dropout 0.5, no-dropout}`) for **8** epochs (`batch_size=4`, `bf16-mixed` on RTX 4080) with native Lightning validation each epoch and `ModelCheckpoint` restoring best weights on `val/fde_0.50s_mm`.\n"
        "* **Horizon & Autoregressive Rollouts:** Evaluates **30 s = 900 steps** (`30 Hz`) in both horizon-block and closed-loop autoregressive modes to produce **12** replay JSONs, reporting **ADE/FDE** at **0.25 s**, **0.50 s**, and **1.00 s** plus **Fixation F1**, with `silent_test` (**70**) evaluated separately."
    )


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
        st.title("Dynamic 3D Jōmon Gaze Trajectory & Japanese Speech Inspector")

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
            "3D Trajectory & Speech Inspector",
            "Dataset EDA & Folder Audit",
            "Processing & Math Reference",
            "Smoke Test & Combinations Inspector",
            "Model Output & Runs",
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
            render_model_output_page(Path("replay_bundles"))


if __name__ == "__main__":
    main()