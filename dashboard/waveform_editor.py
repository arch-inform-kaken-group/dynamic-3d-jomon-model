import base64
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

_WAVEFORM_COMPONENT_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body { margin: 0; padding: 0; background: transparent; font-family: sans-serif; color: #eef2f7; }
  .wf-box { background: #141821; padding: 10px 12px; border-radius: 8px; border: 1px solid #2b3242; }
  .wf-toolbar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
  .wf-btn { background: #2b2d42; color: #fff; border: 1px solid #49536a; padding: 6px 10px; border-radius: 5px; cursor: pointer; font-size: 12px; }
  .wf-btn-play { background: #00a896; border: none; font-weight: bold; padding: 6px 12px; }
  .wf-readout { margin-left: auto; font-size: 13px; color: #ffd166; font-weight: bold; }
  canvas { width: 100%; height: 150px; display: block; border-radius: 6px; background: #0d1017; cursor: ew-resize; }
  .wf-footer { display: flex; justify-content: space-between; font-size: 11px; color: #9aa5b1; margin-top: 5px; }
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

  let CFG = { hasAudio: false, mime: "audio/wav", b64Audio: "", utterances: [], selectedIdx: 0, fallbackDuration: 60.0, initStart: 0.0, initEnd: 2.0, syncToken: "" };
  let lastAppliedToken = null, totalDur = 60.0, viewStart = 0.0, viewEnd = 60.0, selStart = 0.0, selEnd = 2.0;
  let peaks = null, decodedForB64 = "", audioCtx = null, audioBuffer = null, activeSource = null, playheadT = null, rafId = null;
  let dragMode = null, dragOffsetStart = 0, dragSpan = 0;

  function emitBounds() {
    const s = Number(selStart.toFixed(3));
    const e = Number(Math.max(s, selEnd).toFixed(3));
    const d = Number(Math.max(0, e - s).toFixed(3));
    readout.textContent = `Start: ${s.toFixed(2)}s | End: ${e.toFixed(2)}s | Duration: ${d.toFixed(2)}s`;
    sendToStreamlit("streamlit:setComponentValue", { value: { start: s, end: e, duration: d } });
  }
  function timeToX(t) { return ((t - viewStart) / Math.max(viewEnd - viewStart, 1e-4)) * canvas.width; }
  function xToTime(x) {
    const t = viewStart + (x / Math.max(canvas.width, 1)) * Math.max(viewEnd - viewStart, 1e-4);
    return Math.max(0, Math.min(totalDur, t));
  }
  function focusSelection() {
    const dur = Math.max(0.5, selEnd - selStart);
    const pad = Math.max(1.5, dur * 1.2);
    viewStart = Math.max(0, selStart - pad);
    viewEnd = Math.min(totalDur, selEnd + pad);
    if (viewEnd - viewStart < 1.0) viewEnd = Math.min(totalDur, viewStart + 1.0);
    draw();
  }
  function computePeaks(buffer, numBuckets) {
    const ch0 = buffer.getChannelData(0);
    const ch1 = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : null;
    const len = ch0.length;
    const outMin = new Float32Array(numBuckets), outMax = new Float32Array(numBuckets);
    for (let i = 0; i < numBuckets; i++) {
      const i0 = Math.floor((i * len) / numBuckets), i1 = Math.max(i0 + 1, Math.floor(((i + 1) * len) / numBuckets));
      let mn = 1.0, mx = -1.0;
      for (let j = i0; j < i1; j++) {
        let v = ch0[j]; if (ch1) v = 0.5 * (v + ch1[j]);
        if (v < mn) mn = v; if (v > mx) mx = v;
      }
      outMin[i] = mn; outMax[i] = mx;
    }
    return { min: outMin, max: outMax };
  }
  function draw() {
    const rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const targetW = Math.max(300, Math.floor(rect.width * dpr)), targetH = Math.floor(150 * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) { canvas.width = targetW; canvas.height = targetH; }
    const w = canvas.width, h = canvas.height, midY = h * 0.52, amp = h * 0.42;
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = "#0d1017"; ctx.fillRect(0, 0, w, h);
    (CFG.utterances || []).forEach((u, idx) => {
      if (idx === CFG.selectedIdx) return;
      const x1 = timeToX(u.start), x2 = timeToX(u.end);
      if (x2 < 0 || x1 > w) return;
      ctx.fillStyle = "rgba(120, 144, 156, 0.14)"; ctx.fillRect(x1, 18, Math.max(1, x2 - x1), h - 18);
    });
    const sx = timeToX(selStart), ex = timeToX(selEnd);
    ctx.fillStyle = "rgba(0, 214, 160, 0.22)"; ctx.fillRect(sx, 16, Math.max(2, ex - sx), h - 16);
    ctx.fillStyle = "#19202e"; ctx.fillRect(0, 0, w, 16); ctx.fillStyle = "#9aa5b1"; ctx.font = `${Math.round(10 * dpr)}px sans-serif`;
    const visibleSpan = Math.max(0.2, viewEnd - viewStart), stepSec = visibleSpan <= 5 ? 0.5 : visibleSpan <= 20 ? 2.0 : 5.0;
    for (let t = Math.ceil(viewStart / stepSec) * stepSec; t <= viewEnd; t += stepSec) {
      const tx = timeToX(t); ctx.strokeStyle = "#2b3446"; ctx.beginPath(); ctx.moveTo(tx, 16); ctx.lineTo(tx, h); ctx.stroke();
      ctx.fillText(`${t.toFixed(1)}s`, tx + 3 * dpr, 11 * dpr);
    }
    ctx.strokeStyle = "#283040"; ctx.beginPath(); ctx.moveTo(0, midY); ctx.lineTo(w, midY); ctx.stroke();
    ctx.fillStyle = "#5c8df6";
    if (peaks) {
      const nBuckets = peaks.min.length;
      for (let px = 0; px < w; px++) {
        const t = viewStart + (px / Math.max(w - 1, 1)) * (viewEnd - viewStart);
        const bIdx = Math.floor(Math.max(0, Math.min(0.9999, t / Math.max(totalDur, 1e-4))) * nBuckets);
        ctx.fillRect(px, midY - peaks.max[bIdx] * amp, 1, Math.max(1, (peaks.max[bIdx] - peaks.min[bIdx]) * amp));
      }
    }
    ctx.strokeStyle = "#06d6a0"; ctx.lineWidth = 2.5 * dpr; ctx.beginPath(); ctx.moveTo(sx, 16); ctx.lineTo(sx, h); ctx.stroke();
    ctx.fillStyle = "#06d6a0"; ctx.fillRect(sx - 5 * dpr, 16, 10 * dpr, 12 * dpr);
    ctx.strokeStyle = "#ef476f"; ctx.lineWidth = 2.5 * dpr; ctx.beginPath(); ctx.moveTo(ex, 16); ctx.lineTo(ex, h); ctx.stroke();
    ctx.fillStyle = "#ef476f"; ctx.fillRect(ex - 5 * dpr, 16, 10 * dpr, 12 * dpr);
    if (playheadT !== null) {
      const px = timeToX(playheadT); ctx.strokeStyle = "#ffd166"; ctx.lineWidth = 1.8 * dpr;
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
    }
    const s = Number(selStart.toFixed(2)), e = Number(Math.max(s, selEnd).toFixed(2)), d = Number(Math.max(0, e - s).toFixed(2));
    readout.textContent = `Start: ${s.toFixed(2)}s | End: ${e.toFixed(2)}s | Duration: ${d.toFixed(2)}s`;
  }
  function getCanvasX(ev) {
    const rect = canvas.getBoundingClientRect();
    return (ev.clientX - rect.left) * (canvas.width / Math.max(rect.width, 1));
  }
  canvas.addEventListener("mousedown", (ev) => {
    const x = getCanvasX(ev), sx = timeToX(selStart), ex = timeToX(selEnd), hitTol = 12 * (window.devicePixelRatio || 1);
    if (Math.abs(x - sx) <= hitTol) dragMode = "start";
    else if (Math.abs(x - ex) <= hitTol) dragMode = "end";
    else if (x > sx && x < ex) { dragMode = "move"; dragOffsetStart = xToTime(x) - selStart; dragSpan = selEnd - selStart; }
    else { dragMode = "create"; const tc = xToTime(x); selStart = tc; selEnd = tc; }
    draw();
  });
  window.addEventListener("mousemove", (ev) => {
    if (!dragMode) return;
    const t = xToTime(getCanvasX(ev));
    if (dragMode === "start") selStart = Math.min(t, selEnd);
    else if (dragMode === "end") selEnd = Math.max(t, selStart);
    else if (dragMode === "move") { const ns = Math.max(0, Math.min(totalDur - dragSpan, t - dragOffsetStart)); selStart = ns; selEnd = ns + dragSpan; }
    else if (dragMode === "create") { selStart = Math.min(t, selEnd); selEnd = Math.max(t, selStart); }
    draw();
  });
  window.addEventListener("mouseup", () => { if (dragMode) { dragMode = null; emitBounds(); } });
  function stopPlayback() {
    if (activeSource) { try { activeSource.stop(); } catch (e) {} activeSource = null; }
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    playheadT = null; draw();
  }
  btnStop.onclick = stopPlayback;
  btnZoom.onclick = focusSelection;
  btnPlay.onclick = async () => {
    stopPlayback();
    if (!audioBuffer) { audioStatus.textContent = "No decoded audio available; showing time range only."; return; }
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") await audioCtx.resume();
    const s = Math.max(0, Math.min(selStart, audioBuffer.duration));
    const dur = Math.max(0.05, Math.min(selEnd, audioBuffer.duration) - s);
    const src = audioCtx.createBufferSource(); src.buffer = audioBuffer; src.connect(audioCtx.destination);
    const t0 = audioCtx.currentTime; src.start(0, s, dur); activeSource = src;
    function tick() {
      if (!activeSource) return;
      const elapsed = audioCtx.currentTime - t0; playheadT = s + elapsed; draw();
      if (elapsed < dur) rafId = requestAnimationFrame(tick); else stopPlayback();
    }
    rafId = requestAnimationFrame(tick);
    src.onended = stopPlayback;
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
          const bin = atob(CFG.b64Audio), bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
          const AC = window.AudioContext || window.webkitAudioContext;
          audioCtx = audioCtx || new AC();
          audioBuffer = await audioCtx.decodeAudioData(bytes.buffer.slice(0));
          decodedForB64 = CFG.b64Audio; totalDur = audioBuffer.duration || totalDur;
          peaks = computePeaks(audioBuffer, 4096);
          audioStatus.textContent = `Audio duration: ${totalDur.toFixed(2)}s`;
        } catch (err) { audioStatus.textContent = `Using fallback span (${totalDur.toFixed(1)}s)`; }
      } else if (audioBuffer) {
        totalDur = audioBuffer.duration || totalDur;
        audioStatus.textContent = `Audio duration: ${totalDur.toFixed(2)}s`;
      }
    } else { audioStatus.textContent = `Timeline range: ${totalDur.toFixed(1)}s (no audio file)`; }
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
    comp_dir = Path(__file__).resolve().parent / "_wf_component"
    comp_dir.mkdir(parents=True, exist_ok=True)
    index_path = comp_dir / "index.html"
    if not index_path.exists() or index_path.read_text(encoding="utf-8") != _WAVEFORM_COMPONENT_HTML:
        index_path.write_text(_WAVEFORM_COMPONENT_HTML, encoding="utf-8")
    return components.declare_component("jomon_draggable_waveform", path=str(comp_dir))


_draggable_waveform_comp = _get_waveform_component()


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
    p = Path(audio_path)
    has_audio = bool(audio_path and p.exists())
    mime, b64_audio = encode_audio_base64(audio_path) if has_audio else ("audio/wav", "")

    safe_idx = int(np.clip(selected_utt_idx, 0, max(0, len(utterances) - 1))) if utterances else 0
    init_start = max(0.0, float(utterances[safe_idx]["start"]) if utterances else float(current_t))
    init_end = max(init_start, float(utterances[safe_idx]["end"]) if utterances else float(min(max_duration_sec, current_t + 2.0)))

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
        st.session_state["wf_drag_end"] = round(max(st.session_state["wf_drag_start"], float(comp_val["end"])), 3)

    cur_s = float(st.session_state.get("wf_drag_start", init_start))
    cur_e = float(max(cur_s, st.session_state.get("wf_drag_end", init_end)))
    computed_duration = round(max(0.0, cur_e - cur_s), 3)

    m_s, m_e, m_d = st.columns(3)
    m_s.metric("Waveform Start", f"{cur_s:.2f}s")
    m_e.metric("Waveform End", f"{cur_e:.2f}s")
    m_d.metric("Auto Duration", f"{computed_duration:.2f}s")
    return round(cur_s, 3), round(cur_e, 3), computed_duration