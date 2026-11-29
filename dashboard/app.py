import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import base64
import json
import shutil
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.spatial import cKDTree
import streamlit as st
import streamlit.components.v1 as components

from config import KinematicsConfig
from dashboard.components import (
    build_kinematics_timeline,
    compute_sliding_vertex_heatmap,
    render_eda_tab,
    render_methodology_tab,
)
from processing.geometry_align import load_triangle_mesh_o3d, resolve_mesh_path
from processing.metadata import filter_sessions, parse_dynamic_session_path

st.set_page_config(page_title="Dynamic 3D Jōmon Gaze & Speech Inspector", layout="wide")


_WAVEFORM_COMPONENT_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body {
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: sans-serif;
    color: #eef2f7;
  }
  .wf-box {
    background: #141821;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid #2b3242;
  }
  .wf-toolbar {
    display: flex;
    gap: 8px;
    align-items: center;
    flex-wrap: wrap;
    margin-bottom: 8px;
  }
  .wf-btn {
    background: #2b2d42;
    color: #fff;
    border: 1px solid #49536a;
    padding: 6px 10px;
    border-radius: 5px;
    cursor: pointer;
    font-size: 12px;
  }
  .wf-btn-play {
    background: #00a896;
    border: none;
    font-weight: bold;
    padding: 6px 12px;
  }
  .wf-readout {
    margin-left: auto;
    font-size: 13px;
    color: #ffd166;
    font-weight: bold;
  }
  canvas {
    width: 100%;
    height: 150px;
    display: block;
    border-radius: 6px;
    background: #0d1017;
    cursor: ew-resize;
  }
  .wf-footer {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: #9aa5b1;
    margin-top: 5px;
  }
</style>
</head>
<body>
<div class="wf-box">
  <div class="wf-toolbar">
    <button id="wf_play_seg" class="wf-btn wf-btn-play" type="button">▶ Play Selection</button>
    <button id="wf_stop" class="wf-btn" type="button">■ Stop</button>
    <button id="wf_zoom_fit" class="wf-btn" type="button">Fit Around Selection</button>
    <span id="wf_readout" class="wf-readout"></span>
  </div>
  <canvas id="wf_canvas" width="900" height="150"></canvas>
  <div class="wf-footer">
    <span>Drag <b>green Start line</b>, <b>red End line</b>, or <b>drag inside shaded region</b> to shift</span>
    <span id="wf_audio_status">Initializing...</span>
  </div>
</div>

<script>
(function() {
  function sendToStreamlit(type, payload) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, payload), "*");
  }

  const canvas = document.getElementById("wf_canvas");
  const ctx = canvas.getContext("2d");
  const readout = document.getElementById("wf_readout");
  const audioStatus = document.getElementById("wf_audio_status");
  const btnPlay = document.getElementById("wf_play_seg");
  const btnStop = document.getElementById("wf_stop");
  const btnZoom = document.getElementById("wf_zoom_fit");

  let CFG = {
    hasAudio: false,
    mime: "audio/wav",
    b64Audio: "",
    utterances: [],
    selectedIdx: 0,
    fallbackDuration: 60.0,
    initStart: 0.0,
    initEnd: 2.0,
    syncToken: ""
  };

  let lastAppliedToken = null;
  let totalDur = 60.0;
  let viewStart = 0.0;
  let viewEnd = 60.0;
  let selStart = 0.0;
  let selEnd = 2.0;
  let peaks = null;
  let decodedForB64 = "";
  let audioCtx = null;
  let audioBuffer = null;
  let activeSource = null;
  let playheadT = null;
  let rafId = null;

  let dragMode = null;
  let dragOffsetStart = 0;
  let dragSpan = 0;

  function emitBounds() {
    const s = Number(selStart.toFixed(3));
    const e = Number(Math.max(s, selEnd).toFixed(3));
    const d = Number(Math.max(0, e - s).toFixed(3));
    readout.textContent = `Start: ${s.toFixed(2)}s | End: ${e.toFixed(2)}s | Duration: ${d.toFixed(2)}s`;
    sendToStreamlit("streamlit:setComponentValue", { value: { start: s, end: e, duration: d } });
  }

  function timeToX(t) {
    const span = Math.max(viewEnd - viewStart, 1e-4);
    return ((t - viewStart) / span) * canvas.width;
  }

  function xToTime(x) {
    const span = Math.max(viewEnd - viewStart, 1e-4);
    const t = viewStart + (x / Math.max(canvas.width, 1)) * span;
    return Math.max(0, Math.min(totalDur, t));
  }

  function focusSelection() {
    const dur = Math.max(0.5, selEnd - selStart);
    const pad = Math.max(1.5, dur * 1.2);
    viewStart = Math.max(0, selStart - pad);
    viewEnd = Math.min(totalDur, selEnd + pad);
    if (viewEnd - viewStart < 1.0) {
      viewEnd = Math.min(totalDur, viewStart + 1.0);
    }
    draw();
  }

  function computePeaks(buffer, numBuckets) {
    const ch0 = buffer.getChannelData(0);
    const ch1 = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : null;
    const len = ch0.length;
    const outMin = new Float32Array(numBuckets);
    const outMax = new Float32Array(numBuckets);
    for (let i = 0; i < numBuckets; i++) {
      const i0 = Math.floor((i * len) / numBuckets);
      const i1 = Math.max(i0 + 1, Math.floor(((i + 1) * len) / numBuckets));
      let mn = 1.0, mx = -1.0;
      for (let j = i0; j < i1; j++) {
        let v = ch0[j];
        if (ch1) v = 0.5 * (v + ch1[j]);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      outMin[i] = mn;
      outMax[i] = mx;
    }
    return { min: outMin, max: outMax };
  }

  function draw() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.max(300, Math.floor(rect.width * dpr));
    const targetH = Math.floor(150 * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const w = canvas.width;
    const h = canvas.height;
    const midY = h * 0.52;
    const amp = h * 0.42;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0d1017";
    ctx.fillRect(0, 0, w, h);

    (CFG.utterances || []).forEach((u, idx) => {
      if (idx === CFG.selectedIdx) return;
      const x1 = timeToX(u.start);
      const x2 = timeToX(u.end);
      if (x2 < 0 || x1 > w) return;
      ctx.fillStyle = "rgba(120, 144, 156, 0.14)";
      ctx.fillRect(x1, 18, Math.max(1, x2 - x1), h - 18);
    });

    const sx = timeToX(selStart);
    const ex = timeToX(selEnd);
    ctx.fillStyle = "rgba(0, 214, 160, 0.22)";
    ctx.fillRect(sx, 16, Math.max(2, ex - sx), h - 16);

    ctx.fillStyle = "#19202e";
    ctx.fillRect(0, 0, w, 16);
    ctx.fillStyle = "#9aa5b1";
    ctx.font = `${Math.round(10 * dpr)}px sans-serif`;
    const visibleSpan = Math.max(0.2, viewEnd - viewStart);
    const stepSec = visibleSpan <= 5 ? 0.5 : visibleSpan <= 20 ? 2.0 : 5.0;
    const firstTick = Math.ceil(viewStart / stepSec) * stepSec;
    for (let t = firstTick; t <= viewEnd; t += stepSec) {
      const tx = timeToX(t);
      ctx.strokeStyle = "#2b3446";
      ctx.beginPath();
      ctx.moveTo(tx, 16);
      ctx.lineTo(tx, h);
      ctx.stroke();
      ctx.fillText(`${t.toFixed(1)}s`, tx + 3 * dpr, 11 * dpr);
    }

    ctx.strokeStyle = "#283040";
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    ctx.fillStyle = "#5c8df6";
    if (peaks) {
      const nBuckets = peaks.min.length;
      for (let px = 0; px < w; px++) {
        const t = viewStart + (px / Math.max(w - 1, 1)) * (viewEnd - viewStart);
        const frac = Math.max(0, Math.min(0.9999, t / Math.max(totalDur, 1e-4)));
        const bIdx = Math.floor(frac * nBuckets);
        const yTop = midY - peaks.max[bIdx] * amp;
        const yBot = midY - peaks.min[bIdx] * amp;
        ctx.fillRect(px, yTop, 1, Math.max(1, yBot - yTop));
      }
    } else {
      for (let px = 0; px < w; px += 2) {
        const t = viewStart + (px / Math.max(w - 1, 1)) * (viewEnd - viewStart);
        const env = 0.25 + 0.2 * Math.sin(t * 3.7) * Math.cos(t * 1.3);
        ctx.fillRect(px, midY - env * amp, 1.5, env * 2 * amp);
      }
    }

    ctx.strokeStyle = "#06d6a0";
    ctx.lineWidth = 2.5 * dpr;
    ctx.beginPath();
    ctx.moveTo(sx, 16);
    ctx.lineTo(sx, h);
    ctx.stroke();
    ctx.fillStyle = "#06d6a0";
    ctx.fillRect(sx - 5 * dpr, 16, 10 * dpr, 12 * dpr);

    ctx.strokeStyle = "#ef476f";
    ctx.lineWidth = 2.5 * dpr;
    ctx.beginPath();
    ctx.moveTo(ex, 16);
    ctx.lineTo(ex, h);
    ctx.stroke();
    ctx.fillStyle = "#ef476f";
    ctx.fillRect(ex - 5 * dpr, 16, 10 * dpr, 12 * dpr);

    if (playheadT !== null) {
      const px = timeToX(playheadT);
      ctx.strokeStyle = "#ffd166";
      ctx.lineWidth = 1.8 * dpr;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
    }

    const s = Number(selStart.toFixed(2));
    const e = Number(Math.max(s, selEnd).toFixed(2));
    const d = Number(Math.max(0, e - s).toFixed(2));
    readout.textContent = `Start: ${s.toFixed(2)}s | End: ${e.toFixed(2)}s | Duration: ${d.toFixed(2)}s`;
  }

  function getCanvasX(ev) {
    const rect = canvas.getBoundingClientRect();
    const dpr = canvas.width / Math.max(rect.width, 1);
    return (ev.clientX - rect.left) * dpr;
  }

  canvas.addEventListener("mousedown", (ev) => {
    const x = getCanvasX(ev);
    const sx = timeToX(selStart);
    const ex = timeToX(selEnd);
    const hitTol = 12 * (window.devicePixelRatio || 1);

    if (Math.abs(x - sx) <= hitTol) {
      dragMode = "start";
    } else if (Math.abs(x - ex) <= hitTol) {
      dragMode = "end";
    } else if (x > sx && x < ex) {
      dragMode = "move";
      dragOffsetStart = xToTime(x) - selStart;
      dragSpan = selEnd - selStart;
    } else {
      dragMode = "create";
      const tClick = xToTime(x);
      selStart = tClick;
      selEnd = tClick;
    }
    draw();
  });

  window.addEventListener("mousemove", (ev) => {
    if (!dragMode) return;
    const x = getCanvasX(ev);
    const t = xToTime(x);
    if (dragMode === "start") {
      selStart = Math.min(t, selEnd);
    } else if (dragMode === "end") {
      selEnd = Math.max(t, selStart);
    } else if (dragMode === "move") {
      let ns = Math.max(0, Math.min(totalDur - dragSpan, t - dragOffsetStart));
      selStart = ns;
      selEnd = ns + dragSpan;
    } else if (dragMode === "create") {
      selStart = Math.min(xToTime(getCanvasX(ev)), selEnd);
      selEnd = Math.max(xToTime(getCanvasX(ev)), selStart);
    }
    draw();
  });

  window.addEventListener("mouseup", () => {
    if (dragMode) {
      dragMode = null;
      emitBounds();
    }
  });

  function stopPlayback() {
    if (activeSource) {
      try { activeSource.stop(); } catch (e) {}
      activeSource = null;
    }
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    playheadT = null;
    draw();
  }

  btnStop.onclick = stopPlayback;
  btnZoom.onclick = focusSelection;

  btnPlay.onclick = async () => {
    stopPlayback();
    if (!audioBuffer) {
      audioStatus.textContent = "No decoded audio available; showing time range only.";
      return;
    }
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === "suspended") await audioCtx.resume();

    const s = Math.max(0, Math.min(selStart, audioBuffer.duration));
    const dur = Math.max(0.05, Math.min(selEnd, audioBuffer.duration) - s);
    const src = audioCtx.createBufferSource();
    src.buffer = audioBuffer;
    src.connect(audioCtx.destination);

    const t0 = audioCtx.currentTime;
    src.start(0, s, dur);
    activeSource = src;

    function tick() {
      if (!activeSource) return;
      const elapsed = audioCtx.currentTime - t0;
      playheadT = s + elapsed;
      draw();
      if (elapsed < dur) {
        rafId = requestAnimationFrame(tick);
      } else {
        stopPlayback();
      }
    }
    rafId = requestAnimationFrame(tick);
    src.onended = () => stopPlayback();
  };

  async function syncAudioAndBounds(args) {
    CFG = Object.assign(CFG, args || {});
    totalDur = Number(CFG.fallbackDuration || 60.0);

    if (CFG.syncToken && CFG.syncToken !== lastAppliedToken) {
      lastAppliedToken = CFG.syncToken;
      selStart = Math.max(0.0, Number(CFG.initStart || 0.0));
      selEnd = Math.max(selStart, Number(CFG.initEnd || selStart + 1.0));
    }

    if (CFG.hasAudio && CFG.b64Audio) {
      if (CFG.b64Audio !== decodedForB64) {
        try {
          const bin = atob(CFG.b64Audio);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
          const AC = window.AudioContext || window.webkitAudioContext;
          audioCtx = audioCtx || new AC();
          audioBuffer = await audioCtx.decodeAudioData(bytes.buffer.slice(0));
          decodedForB64 = CFG.b64Audio;
          totalDur = audioBuffer.duration || totalDur;
          peaks = computePeaks(audioBuffer, 4096);
          audioStatus.textContent = `Audio duration: ${totalDur.toFixed(2)}s`;
        } catch (err) {
          audioStatus.textContent = `Using fallback span (${totalDur.toFixed(1)}s)`;
        }
      } else if (audioBuffer) {
        totalDur = audioBuffer.duration || totalDur;
        audioStatus.textContent = `Audio duration: ${totalDur.toFixed(2)}s`;
      }
    } else {
      audioStatus.textContent = `Timeline range: ${totalDur.toFixed(1)}s (no audio file)`;
    }

    selEnd = Math.min(totalDur, Math.max(selStart, selEnd));
    focusSelection();
    sendToStreamlit("streamlit:setFrameHeight", { height: 225 });
  }

  window.addEventListener("message", (event) => {
    const data = event.data;
    if (!data || data.type !== "streamlit:render") return;
    syncAudioAndBounds(data.args || {});
  });

  window.addEventListener("resize", draw);
  sendToStreamlit("streamlit:componentReady", { apiVersion: 1 });
})();
</script>
</body>
</html>
"""


def _get_waveform_component():
    comp_dir = ROOT_DIR / "dashboard" / "_wf_component"
    comp_dir.mkdir(parents=True, exist_ok=True)
    index_path = comp_dir / "index.html"
    if not index_path.exists() or index_path.read_text(encoding="utf-8") != _WAVEFORM_COMPONENT_HTML:
        index_path.write_text(_WAVEFORM_COMPONENT_HTML, encoding="utf-8")
    return components.declare_component("jomon_draggable_waveform", path=str(comp_dir))


_draggable_waveform_comp = _get_waveform_component()


def apply_up_axis_transform(pts: np.ndarray, upright_z_up: bool = True) -> np.ndarray:
    """Converts Unity/Photogrammetry Y-up coordinates to Plotly Z-up upright coordinates: (x, y, z) -> (x, -z, y)."""
    if not upright_z_up or len(pts) == 0:
        return pts
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0]
    out[:, 1] = -pts[:, 2]
    out[:, 2] = pts[:, 1]
    return out


def compute_centered_camera(eye_pt: np.ndarray, gaze_pt: np.ndarray, cam_dist: float = 1.65) -> dict:
    """
    When the scene is translated so `anchor == (0, 0, 0)` with symmetric axis ranges [-R, R],
    `center: {x: 0, y: 0, z: 0}` keeps the anchor centered on screen.
    """
    view_dir = gaze_pt - eye_pt
    dist = float(np.linalg.norm(view_dir))
    if dist < 1e-5:
        return dict(eye=dict(x=1.05, y=-1.15, z=0.75), center=dict(x=0, y=0, z=0), up=dict(x=0, y=0, z=1))

    unit_dir = view_dir / dist
    cam_eye = -unit_dir * cam_dist
    return dict(
        eye=dict(x=float(cam_eye[0]), y=float(cam_eye[1]), z=float(cam_eye[2])),
        center=dict(x=0.0, y=0.0, z=0.0),
        up=dict(x=0.0, y=0.0, z=1.0),
    )


@st.cache_data
def encode_audio_base64(audio_path: str) -> tuple[str, str]:
    p = Path(audio_path)
    mime_map = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".mp4": "audio/mp4"}
    mime = mime_map.get(p.suffix.lower(), "audio/wav")
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return mime, b64


def render_static_audio_player(audio_path: str, start_sec: float) -> None:
    p = Path(audio_path)
    if not audio_path or not p.exists():
        st.info("No audio file found in this artifact's folder.")
        return

    mime, b64 = encode_audio_base64(audio_path)
    html = f"""
    <audio id="jomon_step_audio" controls style="width: 100%; height: 40px;">
        <source src="data:{mime};base64,{b64}" type="{mime}">
    </audio>
    <script>
        const audio = document.getElementById("jomon_step_audio");
        const seek = () => {{ audio.currentTime = {start_sec:.3f}; }};
        if (audio.readyState >= 1) seek();
        else audio.addEventListener("loadedmetadata", seek, {{ once: true }});
    </script>
    """
    components.html(html, height=50)


def render_draggable_waveform_editor(
    audio_path: str,
    utterances: list[dict],
    selected_utt_idx: int,
    max_duration_sec: float,
    current_t: float,
    session_key: str = "",
) -> tuple[float, float, float]:
    """
    Renders an interactive 2D audio waveform with draggable start/end handles that report
    bounds back to Streamlit and automatically calculate duration (`end - start`).
    """
    p = Path(audio_path)
    has_audio = bool(audio_path and p.exists())
    mime, b64_audio = encode_audio_base64(audio_path) if has_audio else ("audio/wav", "")

    safe_idx = int(np.clip(selected_utt_idx, 0, max(0, len(utterances) - 1))) if utterances else 0
    init_start = float(utterances[safe_idx]["start"]) if utterances else float(current_t)
    init_end = float(utterances[safe_idx]["end"]) if utterances else float(min(max_duration_sec, current_t + 2.0))
    init_start = max(0.0, init_start)
    init_end = max(init_start, init_end)

    sync_token = f"{session_key}_utt_{safe_idx}_{round(init_start, 3)}_{round(init_end, 3)}"
    if st.session_state.get("wf_sync_token") != sync_token:
        st.session_state["wf_sync_token"] = sync_token
        st.session_state["wf_drag_start"] = round(init_start, 3)
        st.session_state["wf_drag_end"] = round(init_end, 3)

    compact_utts = [
        {
            "id": int(u.get("id", i)),
            "start": float(u.get("start", 0.0)),
            "end": float(u.get("end", 0.0)),
            "text": str(u.get("text", "")),
            "verified": bool(u.get("verified", False)),
        }
        for i, u in enumerate(utterances)
    ]

    comp_val = _draggable_waveform_comp(
        hasAudio=has_audio,
        mime=mime,
        b64Audio=b64_audio,
        utterances=compact_utts,
        selectedIdx=safe_idx,
        fallbackDuration=float(max(max_duration_sec, init_end + 1.0, 1.0)),
        initStart=float(init_start),
        initEnd=float(init_end),
        syncToken=sync_token,
        key=f"wf_comp_{session_key}_{safe_idx}",
    )

    if isinstance(comp_val, dict) and "start" in comp_val and "end" in comp_val:
        st.session_state["wf_drag_start"] = round(max(0.0, float(comp_val["start"])), 3)
        st.session_state["wf_drag_end"] = round(
            max(st.session_state["wf_drag_start"], float(comp_val["end"])), 3
        )

    cur_s = float(st.session_state.get("wf_drag_start", init_start))
    cur_e = float(max(cur_s, st.session_state.get("wf_drag_end", init_end)))
    computed_duration = round(max(0.0, cur_e - cur_s), 3)

    m_s, m_e, m_d = st.columns(3)
    m_s.metric("Waveform Start", f"{cur_s:.2f}s")
    m_e.metric("Waveform End", f"{cur_e:.2f}s")
    m_d.metric("Auto Duration", f"{computed_duration:.2f}s")

    return round(cur_s, 3), round(cur_e, 3), computed_duration


def render_realtime_synced_player(
    verts: np.ndarray,
    faces: np.ndarray,
    vertex_colors: list[str] | None,
    full_pts: np.ndarray,
    eye_orig_pts: np.ndarray,
    timestamps: np.ndarray,
    speeds: np.ndarray,
    ang_vels: np.ndarray,
    fixations: np.ndarray,
    utterances: list[dict],
    audio_path: str,
    win_mode: str,
    win_sec: float,
    win_pts: int,
    follow_pov: bool,
    show_eye_ray: bool,
    start_idx: int,
) -> None:
    mesh_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0)) if len(verts) > 0 else np.zeros(3, dtype=np.float32)
    r_mesh = float(np.linalg.norm(verts - mesh_center, axis=1).max()) if len(verts) > 0 else 80.0
    r_gaze = float(np.linalg.norm(full_pts - mesh_center, axis=1).max()) if len(full_pts) > 0 else 80.0
    box_r = max(max(r_mesh, r_gaze) * 1.15, 50.0)

    p = Path(audio_path)
    has_audio = bool(audio_path and p.exists())
    mime, b64_audio = encode_audio_base64(audio_path) if has_audio else ("audio/wav", "")

    payload = {
        "verts": np.round(verts, 2).tolist() if len(verts) > 0 else [],
        "faces": faces.tolist() if len(faces) > 0 else [],
        "vcolors": vertex_colors or [],
        "meshCenter": np.round(mesh_center, 2).tolist(),
        "boxR": round(box_r, 2),
        "pts": np.round(full_pts, 2).tolist(),
        "eyeOrig": np.round(eye_orig_pts, 2).tolist(),
        "ts": np.round(timestamps, 3).tolist(),
        "speed": np.round(speeds, 1).tolist(),
        "angVel": np.round(ang_vels, 1).tolist(),
        "fix": fixations.astype(int).tolist(),
        "utterances": utterances,
        "winMode": win_mode,
        "winSec": float(win_sec or 0.5),
        "winPts": int(win_pts or 5),
        "followPov": bool(follow_pov),
        "showEyeRay": bool(show_eye_ray),
        "startIdx": int(start_idx),
    }
    json_blob = json.dumps(payload, ensure_ascii=False)

    audio_tag = (
        f'<audio id="rt_audio" controls style="width: 100%; height: 38px;"><source src="data:{mime};base64,{b64_audio}" type="{mime}"></audio>'
        if has_audio
        else '<div style="color:#888;font-size:13px;">No audio file attached; running timer-driven 3D replay.</div>'
    )

    html = f"""
    <div style="font-family: sans-serif; color: #eee; background: #161920; padding: 12px; border-radius: 8px;">
        <div style="display: flex; gap: 10px; align-items: center; margin-bottom: 8px; flex-wrap: wrap;">
            <button id="btn_play" style="background:#e63946;color:white;border:none;padding:8px 16px;border-radius:6px;font-weight:bold;cursor:pointer;">▶ Play / Pause</button>
            <button id="btn_restart" style="background:#2b2d42;color:white;border:1px solid #555;padding:8px 12px;border-radius:6px;cursor:pointer;">↺ Restart</button>
            <label style="font-size:13px; cursor:pointer;"><input type="checkbox" id="chk_pov" {"checked" if follow_pov else ""}> First-Person Participant POV (Uncheck to Free-Rotate/Zoom 3D Object)</label>
            <span id="hud_stats" style="font-size:13px; margin-left:auto; color:#ffd166; font-weight:bold;"></span>
        </div>
        {audio_tag}
        <div id="hud_utt" style="min-height: 28px; margin: 6px 0; padding: 6px 10px; background: #1f2430; border-left: 4px solid #06d6a0; border-radius: 4px; font-size: 15px;"></div>
        <div id="rt_plot" style="width: 100%; height: 560px;"></div>
    </div>

    <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
    <script>
        const D = {json_blob};
        const N = D.ts.length;
        let curIdx = Math.min(Math.max(0, D.startIdx), N - 1);
        let isPlaying = true;
        let simTime = D.ts[curIdx];
        let lastWall = performance.now();
        let lastRenderedIdx = -1;

        const audio = document.getElementById("rt_audio");
        const btnPlay = document.getElementById("btn_play");
        const btnRestart = document.getElementById("btn_restart");
        const chkPov = document.getElementById("chk_pov");
        const hudStats = document.getElementById("hud_stats");
        const hudUtt = document.getElementById("hud_utt");

        function getAnchor(idx) {{
            return chkPov.checked ? D.pts[idx] : D.meshCenter;
        }}

        function getCenteredCam(idx) {{
            const e = D.eyeOrig[idx];
            const g = chkPov.checked ? D.pts[idx] : D.meshCenter;
            const vx = g[0] - e[0], vy = g[1] - e[1], vz = g[2] - e[2];
            const dist = Math.hypot(vx, vy, vz) || 1.0;
            const ux = vx / dist, uy = vy / dist, uz = vz / dist;
            const camDist = 1.65;
            return {{
                eye: {{ x: -ux * camDist, y: -uy * camDist, z: -uz * camDist }},
                center: {{ x: 0, y: 0, z: 0 }},
                up: {{ x: 0, y: 0, z: 1 }}
            }};
        }}

        function getWindowSlice(idx) {{
            if (D.winMode === "Gaze Points (frames)") {{
                const s = Math.max(0, idx - D.winPts + 1);
                return [s, idx + 1];
            }} else {{
                const tEnd = D.ts[idx];
                const tStart = tEnd - D.winSec;
                let s = idx;
                while (s > 0 && D.ts[s - 1] >= tStart) s--;
                return [s, idx + 1];
            }}
        }}

        function updateHUD(idx) {{
            const t = D.ts[idx];
            const stateStr = D.fix[idx] ? "FIXATION" : "SACCADE";
            hudStats.textContent = `t = ${{t.toFixed(2)}}s | Speed: ${{D.speed[idx].toFixed(1)}} mm/s | AngVel: ${{D.angVel[idx].toFixed(1)}} deg/s | ${{stateStr}}`;
            const active = D.utterances.find(u => t >= u.start && t <= u.end);
            hudUtt.textContent = active ? `[${{active.start.toFixed(2)}}s - ${{active.end.toFixed(2)}}s] ${{active.text}}` : "（無発話 / Silent）";
        }}

        function getShiftedData(idx) {{
            const anc = getAnchor(idx);
            const [s, e] = getWindowSlice(idx);
            const tPts = D.pts.slice(s, e);
            const curP = D.pts[idx];
            const eyeP = D.eyeOrig[idx];

            const vx = curP[0] - eyeP[0], vy = curP[1] - eyeP[1], vz = curP[2] - eyeP[2];
            const dist = Math.hypot(vx, vy, vz) || 1.0;
            const rayTail = [
                curP[0] - (vx / dist) * 70.0 - anc[0],
                curP[1] - (vy / dist) * 70.0 - anc[1],
                curP[2] - (vz / dist) * 70.0 - anc[2]
            ];
            const curRel = [curP[0] - anc[0], curP[1] - anc[1], curP[2] - anc[2]];

            return {{
                vx: D.verts.map(v => v[0] - anc[0]),
                vy: D.verts.map(v => v[1] - anc[1]),
                vz: D.verts.map(v => v[2] - anc[2]),
                tx: tPts.map(p => p[0] - anc[0]),
                ty: tPts.map(p => p[1] - anc[1]),
                tz: tPts.map(p => p[2] - anc[2]),
                cx: [curRel[0]],
                cy: [curRel[1]],
                cz: [curRel[2]],
                rx: [rayTail[0], curRel[0]],
                ry: [rayTail[1], curRel[1]],
                rz: [rayTail[2], curRel[2]]
            }};
        }}

        const d0 = getShiftedData(curIdx);

        const meshTrace = {{
            type: "mesh3d",
            x: d0.vx, y: d0.vy, z: d0.vz,
            i: D.faces.map(f => f[0]),
            j: D.faces.map(f => f[1]),
            k: D.faces.map(f => f[2]),
            opacity: 1.0,
            flatshading: true,
            lighting: {{ ambient: 0.78, diffuse: 0.75, specular: 0.10 }},
            name: "Artifact"
        }};
        if (D.vcolors && D.vcolors.length === D.verts.length) {{
            meshTrace.vertexcolor = D.vcolors;
        }} else {{
            meshTrace.color = "#b8b0a4";
        }}

        const initTraces = [
            meshTrace,
            {{
                type: "scatter3d",
                mode: "lines+markers",
                x: d0.tx, y: d0.ty, z: d0.tz,
                line: {{ color: "#e63946", width: 7 }},
                marker: {{ size: 4, color: "#ffbe0b" }},
                name: "Gaze Window"
            }},
            {{
                type: "scatter3d",
                mode: "markers",
                x: d0.cx, y: d0.cy, z: d0.cz,
                marker: {{ size: 10, color: "#ffff00", line: {{ color: "#000", width: 2 }} }},
                name: "Active Hit"
            }},
            {{
                type: "scatter3d",
                mode: "lines+markers",
                visible: D.showEyeRay,
                x: d0.rx, y: d0.ry, z: d0.rz,
                line: {{ color: "#00f5d4", width: 4, dash: "dash" }},
                marker: {{ size: 4, color: "#00f5d4" }},
                name: "Eye Ray"
            }}
        ];

        const R = D.boxR;
        const symmetricHiddenAxis = {{
            visible: false,
            showgrid: false,
            zeroline: false,
            showline: false,
            showticklabels: false,
            range: [-R, R],
            autorange: false,
            title: ""
        }};

        const revKey = "persist_" + D.meshCenter.join("_");
        const initLayout = {{
            margin: {{ l: 0, r: 0, t: 0, b: 0 }},
            paper_bgcolor: "#161920",
            uirevision: revKey,
            scene: {{
                bgcolor: "#161920",
                aspectmode: "cube",
                uirevision: revKey,
                camera: getCenteredCam(curIdx),
                xaxis: symmetricHiddenAxis,
                yaxis: symmetricHiddenAxis,
                zaxis: symmetricHiddenAxis
            }},
            showlegend: false
        }};

        Plotly.newPlot("rt_plot", initTraces, initLayout, {{ responsive: true }});
        updateHUD(curIdx);

        if (audio) {{
            audio.currentTime = simTime;
            audio.play().catch(() => {{}});
        }}

        btnPlay.onclick = () => {{
            isPlaying = !isPlaying;
            lastWall = performance.now();
            if (audio) {{
                if (isPlaying) audio.play().catch(() => {{}});
                else audio.pause();
            }}
        }};

        btnRestart.onclick = () => {{
            curIdx = 0;
            simTime = D.ts[0];
            lastWall = performance.now();
            lastRenderedIdx = -1;
            isPlaying = true;
            if (audio) {{
                audio.currentTime = simTime;
                audio.play().catch(() => {{}});
            }}
        }};

        function renderFrame(idx) {{
            if (idx === lastRenderedIdx) return;
            lastRenderedIdx = idx;
            const sd = getShiftedData(idx);

            Plotly.restyle("rt_plot", {{
                x: [sd.vx, sd.tx, sd.cx, sd.rx],
                y: [sd.vy, sd.ty, sd.cy, sd.ry],
                z: [sd.vz, sd.tz, sd.cz, sd.rz]
            }}, [0, 1, 2, 3]);

            if (chkPov.checked) {{
                Plotly.relayout("rt_plot", {{ "scene.camera": getCenteredCam(idx) }});
            }}
            updateHUD(idx);
        }}

        chkPov.onchange = () => {{
            lastRenderedIdx = -1;
            renderFrame(curIdx);
        }};

        function stepLoop(now) {{
            if (isPlaying) {{
                if (audio && !audio.paused && !audio.ended) {{
                    simTime = audio.currentTime;
                }} else {{
                    simTime += (now - lastWall) / 1000.0;
                }}
                lastWall = now;

                while (curIdx < N - 1 && D.ts[curIdx + 1] <= simTime) {{
                    curIdx++;
                }}

                if (curIdx >= N - 1) {{
                    isPlaying = false;
                    if (audio) audio.pause();
                }}

                renderFrame(curIdx);
            }} else {{
                lastWall = now;
            }}
            requestAnimationFrame(stepLoop);
        }}
        requestAnimationFrame(stepLoop);
    </script>
    """
    components.html(html, height=700)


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
        verified_flags = []
        utt_counts = []
        review_counts = []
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


@st.cache_data
def load_textured_mesh_for_plotly(mesh_path: str, max_faces: int = 8000):
    p = Path(mesh_path)
    hi_verts = None
    hi_rgb = None
    tm = None

    try:
        import trimesh
        loaded = trimesh.load(str(p), process=False)
        if isinstance(loaded, trimesh.Scene):
            geoms = []
            for node_name in loaded.graph.nodes_geometry:
                transform, geom_name = loaded.graph[node_name]
                geom = loaded.geometry.get(geom_name)
                if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                    g = geom.copy()
                    g.apply_transform(transform)
                    if hasattr(g.visual, "to_color"):
                        g.visual = g.visual.to_color()
                    geoms.append(g)
            tm = trimesh.util.concatenate(geoms) if geoms else None
        elif isinstance(loaded, trimesh.Trimesh):
            tm = loaded.copy()
            if hasattr(tm.visual, "to_color"):
                tm.visual = tm.visual.to_color()

        if tm is not None and len(tm.vertices) > 0 and len(tm.faces) > 0:
            if hasattr(tm.visual, "vertex_colors") and tm.visual.vertex_colors is not None:
                vc = np.asarray(tm.visual.vertex_colors)
                if len(vc) == len(tm.vertices) and vc.shape[1] >= 3:
                    hi_verts = np.asarray(tm.vertices, dtype=np.float32)
                    hi_rgb = vc[:, :3].astype(np.uint8)
    except Exception:
        tm = None
        hi_verts, hi_rgb = None, None

    if tm is not None and len(tm.vertices) > 0 and len(tm.faces) > 0:
        verts = np.asarray(tm.vertices, dtype=np.float32)
        faces = np.asarray(tm.faces, dtype=np.int32)
        if len(faces) > max_faces:
            import open3d as o3d
            o3d_m = o3d.geometry.TriangleMesh()
            o3d_m.vertices = o3d.utility.Vector3dVector(verts.astype(np.float64))
            o3d_m.triangles = o3d.utility.Vector3iVector(faces)
            o3d_m = o3d_m.simplify_quadric_decimation(
                target_number_of_triangles=max_faces,
                boundary_weight=10.0,
            )
            o3d_m.compute_vertex_normals()
            verts = np.asarray(o3d_m.vertices, dtype=np.float32)
            faces = np.asarray(o3d_m.triangles, dtype=np.int32)
            if hi_verts is not None and hi_rgb is not None and len(verts) > 0:
                _, nn_idx = cKDTree(hi_verts).query(verts, k=1)
                rgb = hi_rgb[nn_idx]
                vertex_colors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
            else:
                vertex_colors = None
            return verts, faces, vertex_colors

        vertex_colors = None
        if hi_rgb is not None and len(verts) == len(hi_rgb):
            vertex_colors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in hi_rgb]
        return verts, faces, vertex_colors

    mesh = load_triangle_mesh_o3d(p)
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(
            target_number_of_triangles=max_faces,
            boundary_weight=10.0,
        )
    mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    vertex_colors = None
    if mesh.has_vertex_colors() and len(verts) > 0:
        rgb = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
        vertex_colors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
    return verts, faces, vertex_colors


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
    normalized_utts = [
        _normalize_utterance(
            u,
            idx=i,
            orig_utt=orig_utts[i] if i < len(orig_utts) else None,
        )
        for i, u in enumerate(utterances)
    ]

    payload = _normalize_transcript_payload(transcript_data, session_key, sel_row, audio_str)
    payload["utterances"] = normalized_utts

    tmp_path = transcript_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp_path.replace(transcript_path)
    st.cache_data.clear()
    return payload


def _step_selection(state_key: str, options: list[str], delta: int) -> None:
    if not options:
        return
    current = st.session_state.get(state_key)
    idx = options.index(current) if current in options else 0
    new_idx = int(np.clip(idx + delta, 0, len(options) - 1))
    st.session_state[state_key] = options[new_idx]


def _render_transcript_panel(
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
            f"Utterances: **{len(utterances)}** | "
            f"Needs Review: **{review_total}** | "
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
                st.session_state["cur_idx"] = int((df["timestamp"] - float(utterances[u_idx]["start"])).abs().idxmin())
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
                st.session_state["cur_idx"] = int((df["timestamp"] - float(utterances[u_idx]["start"])).abs().idxmin())
                st.rerun()
        with u_next:
            if st.button("Utt ▶", use_container_width=True):
                u_idx = min(len(utterances) - 1, u_idx + 1)
                st.session_state["utt_idx"] = u_idx
                st.session_state["cur_idx"] = int((df["timestamp"] - float(utterances[u_idx]["start"])).abs().idxmin())
                st.rerun()

    if editor_mode:
        wf_start, wf_end, _ = render_draggable_waveform_editor(
            audio_path=audio_str,
            utterances=utterances,
            selected_utt_idx=u_idx,
            max_duration_sec=max(max_t, 60.0),
            current_t=current_t,
            session_key=selected_key,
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
                st.session_state["wf_sync_token"] = ""
                st.session_state["utt_editor_ver"] = int(st.session_state.get("utt_editor_ver", 0)) + 1
                st.session_state["cur_idx"] = int((df["timestamp"] - s_out).abs().idxmin())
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
                st.session_state["wf_sync_token"] = ""
                st.session_state["utt_editor_ver"] = int(st.session_state.get("utt_editor_ver", 0)) + 1
                st.session_state.pop(f"wf_utt_text_{selected_key}_{next_u}", None)
                st.session_state["cur_idx"] = int((df["timestamp"] - float(utterances[next_u]["start"])).abs().idxmin())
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
        columns=[
            "id", "start", "end", "text", "needs_review",
            "triage_status", "avg_logprob", "no_speech_prob", "verified",
        ],
    )

    editor_ver = int(st.session_state.get("utt_editor_ver", 0))
    if editor_mode:
        edited_df = st.data_editor(
            utt_df,
            num_rows="dynamic",
            use_container_width=True,
            height=340,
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

        if st.button("Save Transcript Changes", type="primary"):
            updated_utts = []
            for idx, row in edited_df.iterrows():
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
            st.session_state["wf_sync_token"] = ""
            st.session_state["utt_editor_ver"] = int(st.session_state.get("utt_editor_ver", 0)) + 1
            st.toast(f"Saved {len(updated_utts)} utterances to {transcript_path.name}")
            st.rerun()
    else:
        st.dataframe(utt_df, use_container_width=True, height=360)


def main():
    st.title("Dynamic 3D Jōmon Gaze Trajectory & Japanese Speech Inspector")

    with st.sidebar:
        st.header("Dataset & Filters")
        editor_mode = st.toggle(
            "Editor Mode",
            value=True,
            help="Enable waveform timeline dragging, utterance timing apply/verify, table editing, and saving",
        )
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

        verified_total = int(manifest_df["transcript_verified"].sum()) if "transcript_verified" in manifest_df.columns else 0
        review_sess_total = int((manifest_df["review_utterances"] > 0).sum()) if "review_utterances" in manifest_df.columns else 0
        st.caption(
            f"Matching Instances: **{len(filtered_df)}** / {len(manifest_df)} "
            f"| Verified: **{verified_total}** / {len(manifest_df)} "
            f"| Flagged Sessions: **{review_sess_total}**"
        )

    tab_inspector, tab_eda, tab_docs = st.tabs(
        ["3D Trajectory & Speech Inspector", "Dataset EDA & Folder Audit", "Processing & Math Reference"]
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
        if st.session_state.get("nav_session_folder") not in session_folders_in_filter:
            st.session_state["nav_session_folder"] = session_folders_in_filter[0]

        nav_s1, nav_s2, nav_s3, nav_i1, nav_i2, nav_i3 = st.columns([0.7, 2.2, 0.7, 0.7, 2.4, 0.7])
        with nav_s1:
            if st.button("◀ Sess", use_container_width=True, help="Previous participant session folder"):
                _step_selection("nav_session_folder", session_folders_in_filter, -1)
                st.rerun()
        with nav_s2:
            chosen_folder = st.selectbox(
                "Participant / Session Folder",
                session_folders_in_filter,
                index=session_folders_in_filter.index(st.session_state["nav_session_folder"]),
                key="select_session_folder",
            )
            st.session_state["nav_session_folder"] = chosen_folder
        with nav_s3:
            if st.button("Sess ▶", use_container_width=True, help="Next participant session folder"):
                _step_selection("nav_session_folder", session_folders_in_filter, +1)
                st.rerun()

        folder_df = filtered_df[filtered_df["session_folder"] == chosen_folder].reset_index(drop=True)
        instance_keys = folder_df["session_key"].tolist()
        if st.session_state.get("nav_session_key") not in instance_keys:
            st.session_state["nav_session_key"] = instance_keys[0]

        with nav_i1:
            if st.button("◀ Inst", use_container_width=True, help="Previous data instance in session"):
                _step_selection("nav_session_key", instance_keys, -1)
                st.rerun()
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
            if st.button("Inst ▶", use_container_width=True, help="Next data instance in session"):
                _step_selection("nav_session_key", instance_keys, +1)
                st.rerun()

        s_pos = session_folders_in_filter.index(chosen_folder) + 1
        i_pos = instance_keys.index(selected_key) + 1
        sel_row = folder_df[folder_df["session_key"] == selected_key].iloc[0]
        st.caption(
            f"Participant Session **{s_pos} / {len(session_folders_in_filter)}** (`{chosen_folder}`) · "
            f"Instance **{i_pos} / {len(instance_keys)}** (`{sel_row['vessel_id']}`) · "
            f"Transcript Verified: **{'Yes' if sel_row.get('transcript_verified') else 'No'}**"
        )

        with st.sidebar:
            st.divider()
            st.header("3D Viewport & POV")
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

            upright_z_up = st.checkbox("Stand Pottery Upright (Y-up → Z-up)", value=True)
            follow_pov = st.checkbox("Center Gaze Point (Participant POV)", value=True, help="Translates active gaze point to (0,0,0) and aligns camera along the participant's eye ray")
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
                    target_t = float(df.iloc[cur_i]["timestamp"]) - win_sec
                    cand_i = int((df["timestamp"] - target_t).abs().idxmin())
                    st.session_state["cur_idx"] = max(0, min(cur_i - 1, cand_i))
        with ctrl4:
            st.write("")
            if st.button("Next ▶", use_container_width=True):
                st.session_state["realtime_mode"] = False
                cur_i = int(st.session_state.get("cur_idx", 0))
                if win_mode == "Gaze Points (frames)":
                    st.session_state["cur_idx"] = min(n_frames - 1, cur_i + win_pts)
                else:
                    target_t = float(df.iloc[cur_i]["timestamp"]) + win_sec
                    cand_i = int((df["timestamp"] - target_t).abs().idxmin())
                    st.session_state["cur_idx"] = min(n_frames - 1, max(cur_i + 1, cand_i))
        with ctrl5:
            st.write("")
            rt_active = st.session_state.get("realtime_mode", False)
            btn_text = "Exit Live Replay" if rt_active else "▶ Launch 60FPS Synced Replay"
            if st.button(btn_text, type="primary", use_container_width=True):
                st.session_state["realtime_mode"] = not rt_active
                st.rerun()

        full_pts = apply_up_axis_transform(df[[x_col, y_col, z_col]].to_numpy(dtype=np.float32), upright_z_up)
        all_eye_orig = apply_up_axis_transform(
            df[["localEyeOriginX", "localEyeOriginY", "localEyeOriginZ"]].to_numpy(dtype=np.float32),
            upright_z_up,
        )

        if selected_mesh is not None:
            verts, faces, vertex_colors = load_textured_mesh_for_plotly(str(selected_mesh), max_faces=8000)
        else:
            verts, faces, vertex_colors = np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32), None

        verts = apply_up_axis_transform(verts, upright_z_up)
        mesh_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0)) if len(verts) > 0 else np.zeros(3, dtype=np.float32)
        r_mesh = float(np.linalg.norm(verts - mesh_center, axis=1).max()) if len(verts) > 0 else 80.0
        r_gaze = float(np.linalg.norm(full_pts - mesh_center, axis=1).max()) if len(full_pts) > 0 else 80.0
        box_r = max(max(r_mesh, r_gaze) * 1.15, 50.0)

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
            start_i = max(0, cur_idx - win_pts + 1)
            trail_df = df.iloc[start_i : cur_idx + 1]
            window_label = f"Trail ({len(trail_df)} pts)"
        else:
            trail_df = df[(df["timestamp"] >= current_t - win_sec) & (df["timestamp"] <= current_t)]
            if trail_df.empty:
                trail_df = df.iloc[[cur_idx]]
            window_label = f"Trail ({win_sec:.2f}s | {len(trail_df)} pts)"

        trail_pts = apply_up_axis_transform(trail_df[[x_col, y_col, z_col]].to_numpy(dtype=np.float32), upright_z_up)
        cur_pt = full_pts[cur_idx]
        eye_orig_pt = all_eye_orig[cur_idx]

        anchor = cur_pt if follow_pov else mesh_center
        v_rel = verts - anchor if len(verts) > 0 else verts
        full_rel = full_pts - anchor
        trail_rel = trail_pts - anchor
        cur_rel = cur_pt - anchor

        ray_vec = cur_pt - eye_orig_pt
        ray_norm = float(np.linalg.norm(ray_vec))
        ray_tail_rel = (cur_pt - (ray_vec / max(ray_norm, 1e-5)) * 70.0) - anchor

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
                        opacity=1.0, flatshading=True,
                        lighting=dict(ambient=0.78, diffuse=0.75, specular=0.10),
                        name="Artifact Mesh",
                    )
                    if vertex_colors is not None and len(vertex_colors) == len(v_rel):
                        mesh_kwargs["vertexcolor"] = vertex_colors
                    else:
                        mesh_kwargs["color"] = "#b8b0a4"
                    fig.add_trace(go.Mesh3d(**mesh_kwargs))

            if show_full_path:
                fig.add_trace(
                    go.Scatter3d(
                        x=full_rel[:, 0], y=full_rel[:, 1], z=full_rel[:, 2],
                        mode="lines",
                        line=dict(color="rgba(160,160,160,0.22)", width=1.5),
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

            cam = compute_centered_camera(eye_orig_pt, cur_pt, cam_dist=1.65)
            ui_rev = f"{selected_key}_{selected_mesh}_{upright_z_up}_{follow_pov}"
            sym_hidden_axis = dict(
                visible=False,
                showgrid=False,
                zeroline=False,
                showline=False,
                showticklabels=False,
                range=[-box_r, box_r],
                autorange=False,
                title="",
            )

            fig.update_layout(
                height=520,
                margin=dict(l=0, r=0, t=25, b=0),
                scene=dict(
                    aspectmode="cube",
                    camera=cam,
                    xaxis=sym_hidden_axis,
                    yaxis=sym_hidden_axis,
                    zaxis=sym_hidden_axis,
                ),
                uirevision=ui_rev,
                legend=dict(orientation="h", y=1.02),
            )
            st.plotly_chart(fig, use_container_width=True)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Time (s)", f"{current_t:.2f}s")
            m2.metric("Speed (mm/s)", f"{cur_row['speed_mm_s']:.1f}")
            m3.metric("Ang. Vel (deg/s)", f"{cur_row['ang_vel_deg_s']:.1f}")
            m4.metric("State", "Fixation" if cur_row["is_fixation"] else "Saccade")
            m5.metric("View Dist (mm)", f"{cur_row['view_dist_mm']:.0f}")

            st.plotly_chart(build_kinematics_timeline(df, current_t, utterances), use_container_width=True)

        with col_transcript:
            _render_transcript_panel(
                cfg=cfg,
                sel_row=sel_row,
                selected_key=selected_key,
                transcript_path=transcript_path,
                df=df,
                current_t=current_t,
                max_t=max_t,
                editor_mode=editor_mode,
            )


if __name__ == "__main__":
    main()
