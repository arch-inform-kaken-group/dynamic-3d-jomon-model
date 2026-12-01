# import base64
# from pathlib import Path

# import numpy as np
# import streamlit as st
# import streamlit.components.v1 as components

# _WAVEFORM_COMPONENT_HTML = """<!DOCTYPE html>
# <html>
# <head>
# <meta charset="utf-8" />
# <style>
#   body { margin: 0; padding: 0; background: transparent; font-family: sans-serif; color: #eef2f7; }
#   .wf-box { background: #141821; padding: 10px 12px; border-radius: 8px; border: 1px solid #2b3242; }
#   .wf-toolbar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
#   .wf-btn { background: #2b2d42; color: #fff; border: 1px solid #49536a; padding: 6px 10px; border-radius: 5px; cursor: pointer; font-size: 12px; }
#   .wf-btn-play { background: #00a896; border: none; font-weight: bold; padding: 6px 12px; }
#   .wf-readout { margin-left: auto; font-size: 13px; color: #ffd166; font-weight: bold; }
#   canvas { width: 100%; height: 150px; display: block; border-radius: 6px; background: #0d1017; cursor: ew-resize; }
#   .wf-footer { display: flex; justify-content: space-between; font-size: 11px; color: #9aa5b1; margin-top: 5px; gap: 8px; flex-wrap: wrap; }
# </style>
# </head>
# <body>
# <div class="wf-box">
#   <div class="wf-toolbar">
#     <button id="wf_play_seg" class="wf-btn wf-btn-play" type="button">▶ Play Selection</button>
#     <button id="wf_stop" class="wf-btn" type="button">■ Stop</button>
#     <button id="wf_zoom_fit" class="wf-btn" type="button" id="wf_zoom_btn">Fit Around Selection</button>
#     <span id="wf_readout" class="wf-readout"></span>
#   </div>
#   <canvas id="wf_canvas" width="900" height="150"></canvas>
#   <div class="wf-footer">
#     <span id="wf_help">Drag <b>green Start line</b>, <b>red End line</b>, or <b>drag inside shaded region</b> to shift</span>
#     <span id="wf_audio_status">Initializing...</span>
#   </div>
# </div>
# <script>
# (function() {
#   function sendToStreamlit(type, payload) {
#     window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, payload), "*");
#   }
#   const canvas = document.getElementById("wf_canvas");
#   const ctx = canvas.getContext("2d");
#   const readout = document.getElementById("wf_readout");
#   const audioStatus = document.getElementById("wf_audio_status");
#   const helpText = document.getElementById("wf_help");
#   const btnPlay = document.getElementById("wf_play_seg");
#   const btnStop = document.getElementById("wf_stop");
#   const btnZoom = document.getElementById("wf_zoom_fit");

#   let CFG = {
#     hasAudio: false,
#     mime: "audio/wav",
#     b64Audio: "",
#     utterances: [],
#     selectedIdx: 0,
#     fallbackDuration: 60.0,
#     initStart: 0.0,
#     initEnd: 2.0,
#     syncToken: "",
#     fullSpanMode: false,
#     showPlayControls: true
#   };
#   let lastAppliedToken = null, totalDur = 60.0, viewStart = 0.0, viewEnd = 60.0, selStart = 0.0, selEnd = 2.0;
#   let peaks = null, decodedForB64 = "", audioCtx = null, audioBuffer = null, activeSource = null, playheadT = null, rafId = null;
#   let dragMode = null, dragOffsetStart = 0, dragSpan = 0;

#   function emitBounds() {
#     const s = Number(selStart.toFixed(3));
#     const e = Number(Math.max(s, selEnd).toFixed(3));
#     const d = Number(Math.max(0, e - s).toFixed(3));
#     readout.textContent = `Start: ${s.toFixed(2)}s | End: ${e.toFixed(2)}s | Duration: ${d.toFixed(2)}s`;
#     sendToStreamlit("streamlit:setComponentValue", { value: { start: s, end: e, duration: d } });
#   }
#   function timeToX(t) { return ((t - viewStart) / Math.max(viewEnd - viewStart, 1e-4)) * canvas.width; }
#   function xToTime(x) {
#     const t = viewStart + (x / Math.max(canvas.width, 1)) * Math.max(viewEnd - viewStart, 1e-4);
#     return Math.max(0, Math.min(totalDur, t));
#   }
#   function focusView() {
#     if (CFG.fullSpanMode) {
#       viewStart = 0.0;
#       viewEnd = Math.max(totalDur, 1.0);
#     } else {
#       const dur = Math.max(0.5, selEnd - selStart);
#       const pad = Math.max(1.5, dur * 1.2);
#       viewStart = Math.max(0, selStart - pad);
#       viewEnd = Math.min(totalDur, selEnd + pad);
#       if (viewEnd - viewStart < 1.0) viewEnd = Math.min(totalDur, viewStart + 1.0);
#     }
#     draw();
#   }
#   function computePeaks(buffer, numBuckets) {
#     const ch0 = buffer.getChannelData(0);
#     const ch1 = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : null;
#     const len = ch0.length;
#     const outMin = new Float32Array(numBuckets), outMax = new Float32Array(numBuckets);
#     for (let i = 0; i < numBuckets; i++) {
#       const i0 = Math.floor((i * len) / numBuckets), i1 = Math.max(i0 + 1, Math.floor(((i + 1) * len) / numBuckets));
#       let mn = 1.0, mx = -1.0;
#       for (let j = i0; j < i1; j++) {
#         let v = ch0[j]; if (ch1) v = 0.5 * (v + ch1[j]);
#         if (v < mn) mn = v; if (v > mx) mx = v;
#       }
#       outMin[i] = mn; outMax[i] = mx;
#     }
#     return { min: outMin, max: outMax };
#   }
#   function draw() {
#     const rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
#     const targetW = Math.max(300, Math.floor(rect.width * dpr)), targetH = Math.floor(150 * dpr);
#     if (canvas.width !== targetW || canvas.height !== targetH) { canvas.width = targetW; canvas.height = targetH; }
#     const w = canvas.width, h = canvas.height, midY = h * 0.56, amp = h * 0.36;
#     ctx.clearRect(0, 0, w, h); ctx.fillStyle = "#0d1017"; ctx.fillRect(0, 0, w, h);

#     // Draw all existing utterances clearly with distinct blocks, borders, and labels
#     const palette = [
#       { fill: "rgba(99, 179, 237, 0.24)", stroke: "#63b3ed", tag: "#bee3f8" },
#       { fill: "rgba(246, 173, 85, 0.24)", stroke: "#f6ad55", tag: "#fbd38d" },
#       { fill: "rgba(183, 148, 244, 0.24)", stroke: "#b794f4", tag: "#e9d8fd" },
#       { fill: "rgba(72, 187, 120, 0.22)", stroke: "#48bb78", tag: "#9ae6b4" }
#     ];
#     (CFG.utterances || []).forEach((u, idx) => {
#       const uStart = Number(u.start || 0.0);
#       const uEnd = Math.max(uStart, Number(u.end || uStart));
#       const x1 = timeToX(uStart), x2 = timeToX(uEnd);
#       if (x2 < 0 || x1 > w) return;
#       const bw = Math.max(2 * dpr, x2 - x1);
#       const pal = palette[idx % palette.length];
#       const isCur = (idx === CFG.selectedIdx) && !CFG.fullSpanMode;

#       ctx.fillStyle = isCur ? "rgba(255, 209, 102, 0.22)" : pal.fill;
#       ctx.fillRect(x1, 18 * dpr, bw, h - 18 * dpr);

#       ctx.strokeStyle = isCur ? "#ffd166" : pal.stroke;
#       ctx.lineWidth = (isCur ? 2.0 : 1.25) * dpr;
#       ctx.strokeRect(x1, 18 * dpr, bw, h - 18 * dpr);

#       // Utterance index pill at top of block
#       const label = `#${idx + 1}`;
#       ctx.font = `bold ${Math.round(10 * dpr)}px sans-serif`;
#       const tw = ctx.measureText(label).width + 6 * dpr;
#       if (bw >= tw * 0.75) {
#         ctx.fillStyle = isCur ? "#ffd166" : pal.stroke;
#         ctx.fillRect(x1, 18 * dpr, Math.min(bw, tw), 14 * dpr);
#         ctx.fillStyle = "#0d1017";
#         ctx.fillText(label, x1 + 3 * dpr, 28.5 * dpr);
#       }
#     });

#     // Active draggable selection window
#     const sx = timeToX(selStart), ex = timeToX(selEnd);
#     ctx.fillStyle = CFG.fullSpanMode ? "rgba(255, 209, 102, 0.20)" : "rgba(0, 214, 160, 0.22)";
#     ctx.fillRect(sx, 16 * dpr, Math.max(2 * dpr, ex - sx), h - 16 * dpr);

#     // Time axis ruler
#     ctx.fillStyle = "#19202e"; ctx.fillRect(0, 0, w, 16 * dpr);
#     ctx.fillStyle = "#9aa5b1"; ctx.font = `${Math.round(10 * dpr)}px sans-serif`;
#     const visibleSpan = Math.max(0.2, viewEnd - viewStart);
#     const stepSec = visibleSpan <= 5 ? 0.5 : visibleSpan <= 20 ? 2.0 : visibleSpan <= 65 ? 5.0 : 10.0;
#     for (let t = Math.ceil(viewStart / stepSec) * stepSec; t <= viewEnd; t += stepSec) {
#       const tx = timeToX(t);
#       ctx.strokeStyle = "#2b3446"; ctx.lineWidth = 1;
#       ctx.beginPath(); ctx.moveTo(tx, 16 * dpr); ctx.lineTo(tx, h); ctx.stroke();
#       ctx.fillText(`${t.toFixed(0)}s`, tx + 3 * dpr, 11.5 * dpr);
#     }

#     // Center zero-crossing line & waveform peaks
#     ctx.strokeStyle = "#283040"; ctx.beginPath(); ctx.moveTo(0, midY); ctx.lineTo(w, midY); ctx.stroke();
#     ctx.fillStyle = "#5c8df6";
#     if (peaks) {
#       const nBuckets = peaks.min.length;
#       for (let px = 0; px < w; px++) {
#         const t = viewStart + (px / Math.max(w - 1, 1)) * (viewEnd - viewStart);
#         const bIdx = Math.floor(Math.max(0, Math.min(0.9999, t / Math.max(totalDur, 1e-4))) * nBuckets);
#         ctx.fillRect(px, midY - peaks.max[bIdx] * amp, 1, Math.max(1, (peaks.max[bIdx] - peaks.min[bIdx]) * amp));
#       }
#     }

#     // Green Start handle & Red End handle
#     const startCol = CFG.fullSpanMode ? "#38b2ac" : "#06d6a0";
#     const endCol = CFG.fullSpanMode ? "#f6ad55" : "#ef476f";
#     ctx.strokeStyle = startCol; ctx.lineWidth = 2.5 * dpr;
#     ctx.beginPath(); ctx.moveTo(sx, 16 * dpr); ctx.lineTo(sx, h); ctx.stroke();
#     ctx.fillStyle = startCol; ctx.fillRect(sx - 5 * dpr, 16 * dpr, 10 * dpr, 12 * dpr);

#     ctx.strokeStyle = endCol; ctx.lineWidth = 2.5 * dpr;
#     ctx.beginPath(); ctx.moveTo(ex, 16 * dpr); ctx.lineTo(ex, h); ctx.stroke();
#     ctx.fillStyle = endCol; ctx.fillRect(ex - 5 * dpr, 16 * dpr, 10 * dpr, 12 * dpr);

#     if (playheadT !== null) {
#       const px = timeToX(playheadT); ctx.strokeStyle = "#ffd166"; ctx.lineWidth = 1.8 * dpr;
#       ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
#     }

#     const s = Number(selStart.toFixed(2)), e = Number(Math.max(s, selEnd).toFixed(2)), d = Number(Math.max(0, e - s).toFixed(2));
#     readout.textContent = `Start: ${s.toFixed(2)}s | End: ${e.toFixed(2)}s | Duration: ${d.toFixed(2)}s`;
#   }
#   function getCanvasX(ev) {
#     const rect = canvas.getBoundingClientRect();
#     return (ev.clientX - rect.left) * (canvas.width / Math.max(rect.width, 1));
#   }
#   canvas.addEventListener("mousedown", (ev) => {
#     const x = getCanvasX(ev), sx = timeToX(selStart), ex = timeToX(selEnd), hitTol = 12 * (window.devicePixelRatio || 1);
#     if (Math.abs(x - sx) <= hitTol) dragMode = "start";
#     else if (Math.abs(x - ex) <= hitTol) dragMode = "end";
#     else if (x > sx && x < ex) { dragMode = "move"; dragOffsetStart = xToTime(x) - selStart; dragSpan = selEnd - selStart; }
#     else { dragMode = "create"; const tc = xToTime(x); selStart = tc; selEnd = tc; }
#     draw();
#   });
#   window.addEventListener("mousemove", (ev) => {
#     if (!dragMode) return;
#     const t = xToTime(getCanvasX(ev));
#     if (dragMode === "start") selStart = Math.min(t, selEnd);
#     else if (dragMode === "end") selEnd = Math.max(t, selStart);
#     else if (dragMode === "move") { const ns = Math.max(0, Math.min(totalDur - dragSpan, t - dragOffsetStart)); selStart = ns; selEnd = ns + dragSpan; }
#     else if (dragMode === "create") { selStart = Math.min(t, selEnd); selEnd = Math.max(t, selStart); }
#     draw();
#   });
#   window.addEventListener("mouseup", () => { if (dragMode) { dragMode = null; emitBounds(); } });
#   function stopPlayback() {
#     if (activeSource) { try { activeSource.stop(); } catch (e) {} activeSource = null; }
#     if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
#     playheadT = null; draw();
#   }
#   btnStop.onclick = stopPlayback;
#   btnZoom.onclick = () => {
#     if (CFG.fullSpanMode) {
#       viewStart = 0.0;
#       viewEnd = Math.max(totalDur, 1.0);
#       draw();
#     } else {
#       focusView();
#     }
#   };
#   btnPlay.onclick = async () => {
#     stopPlayback();
#     if (!audioBuffer) { audioStatus.textContent = "No decoded audio available; showing time range only."; return; }
#     audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
#     if (audioCtx.state === "suspended") await audioCtx.resume();
#     const s = Math.max(0, Math.min(selStart, audioBuffer.duration));
#     const dur = Math.max(0.05, Math.min(selEnd, audioBuffer.duration) - s);
#     const src = audioCtx.createBufferSource(); src.buffer = audioBuffer; src.connect(audioCtx.destination);
#     const t0 = audioCtx.currentTime; src.start(0, s, dur); activeSource = src;
#     function tick() {
#       if (!activeSource) return;
#       const elapsed = audioCtx.currentTime - t0; playheadT = s + elapsed; draw();
#       if (elapsed < dur) rafId = requestAnimationFrame(tick); else stopPlayback();
#     }
#     rafId = requestAnimationFrame(tick);
#     src.onended = stopPlayback;
#   };
#   async function syncAudioAndBounds(args) {
#     CFG = Object.assign(CFG, args || {});
#     btnPlay.style.display = CFG.showPlayControls === false ? "none" : "inline-block";
#     btnStop.style.display = CFG.showPlayControls === false ? "none" : "inline-block";
#     btnZoom.textContent = CFG.fullSpanMode ? `Reset Full (${Math.round(totalDur)}s)` : "Fit Around Selection";
#     helpText.innerHTML = CFG.fullSpanMode
#       ? "Drag <b>Start</b> / <b>End</b> handles, drag inside highlight, or click &amp; drag anywhere across the <b>full timeline</b> to pick where to add an utterance"
#       : "Drag <b>green Start line</b>, <b>red End line</b>, or <b>drag inside shaded region</b> to shift";

#     totalDur = CFG.fullSpanMode
#       ? Math.max(Number(CFG.fallbackDuration || 60.0), 60.0)
#       : Number(CFG.fallbackDuration || 60.0);

#     if (CFG.syncToken && CFG.syncToken !== lastAppliedToken) {
#       lastAppliedToken = CFG.syncToken;
#       selStart = Math.max(0.0, Number(CFG.initStart || 0.0));
#       selEnd = Math.max(selStart, Number(CFG.initEnd || selStart + 1.0));
#     }
#     if (CFG.hasAudio && CFG.b64Audio) {
#       if (CFG.b64Audio !== decodedForB64) {
#         try {
#           const bin = atob(CFG.b64Audio), bytes = new Uint8Array(bin.length);
#           for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
#           const AC = window.AudioContext || window.webkitAudioContext;
#           audioCtx = audioCtx || new AC();
#           audioBuffer = await audioCtx.decodeAudioData(bytes.buffer.slice(0));
#           decodedForB64 = CFG.b64Audio;
#           const decodedDur = audioBuffer.duration || totalDur;
#           totalDur = CFG.fullSpanMode ? Math.max(decodedDur, Number(CFG.fallbackDuration || 60.0)) : decodedDur;
#           peaks = computePeaks(audioBuffer, 4096);
#           audioStatus.textContent = `Audio duration: ${decodedDur.toFixed(2)}s (Window: ${totalDur.toFixed(1)}s)`;
#         } catch (err) { audioStatus.textContent = `Using span (${totalDur.toFixed(1)}s)`; }
#       } else if (audioBuffer) {
#         const decodedDur = audioBuffer.duration || totalDur;
#         totalDur = CFG.fullSpanMode ? Math.max(decodedDur, Number(CFG.fallbackDuration || 60.0)) : decodedDur;
#         audioStatus.textContent = `Audio duration: ${decodedDur.toFixed(2)}s (Window: ${totalDur.toFixed(1)}s)`;
#       }
#     } else { audioStatus.textContent = `Timeline range: ${totalDur.toFixed(1)}s (no audio file)`; }
#     selEnd = Math.min(totalDur, Math.max(selStart, selEnd));
#     focusView();
#     sendToStreamlit("streamlit:setFrameHeight", { height: 225 });
#   }
#   window.addEventListener("message", (event) => {
#     const data = event.data;
#     if (!data || data.type !== "streamlit:render") return;
#     syncAudioAndBounds(data.args || {});
#   });
#   window.addEventListener("resize", draw);
#   sendToStreamlit("streamlit:componentReady", { apiVersion: 1 });
# })();
# </script>
# </body>
# </html>
# """


# def _get_waveform_component():
#     comp_dir = Path(__file__).resolve().parent / "_wf_component"
#     comp_dir.mkdir(parents=True, exist_ok=True)
#     index_path = comp_dir / "index.html"
#     if not index_path.exists() or index_path.read_text(encoding="utf-8") != _WAVEFORM_COMPONENT_HTML:
#         index_path.write_text(_WAVEFORM_COMPONENT_HTML, encoding="utf-8")
#     return components.declare_component("jomon_draggable_waveform", path=str(comp_dir))


# _draggable_waveform_comp = _get_waveform_component()


# @st.cache_data
# def encode_audio_base64(audio_path: str) -> tuple[str, str]:
#     p = Path(audio_path)
#     mime_map = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".mp4": "audio/mp4"}
#     mime = mime_map.get(p.suffix.lower(), "audio/wav")
#     b64 = base64.b64encode(p.read_bytes()).decode("ascii")
#     return mime, b64


# def render_static_audio_player(audio_path: str, start_sec: float) -> None:
#     p = Path(audio_path)
#     if not audio_path or not p.exists():
#         st.info("No audio file found in this artifact's folder.")
#         return

#     mime, b64 = encode_audio_base64(audio_path)
#     html = f"""
#     <audio id="jomon_step_audio" controls style="width: 100%; height: 40px;">
#         <source src="data:{mime};base64,{b64}" type="{mime}">
#     </audio>
#     <script>
#         const audio = document.getElementById("jomon_step_audio");
#         const seek = () => {{ audio.currentTime = {start_sec:.3f}; }};
#         if (audio.readyState >= 1) seek();
#         else audio.addEventListener("loadedmetadata", seek, {{ once: true }});
#     </script>
#     """
#     components.html(html, height=50)


# def render_draggable_waveform_editor(
#     audio_path: str,
#     utterances: list[dict],
#     selected_utt_idx: int,
#     max_duration_sec: float,
#     current_t: float,
#     session_key: str = "",
#     full_span_mode: bool = False,
#     show_play_controls: bool = True,
#     state_prefix: str = "wf",
#     init_start_override: float | None = None,
#     init_end_override: float | None = None,
#     sync_nonce: int = 0,
#     show_metrics: bool = True,
# ) -> tuple[float, float, float]:
#     p = Path(audio_path)
#     has_audio = bool(audio_path and p.exists())
#     mime, b64_audio = encode_audio_base64(audio_path) if has_audio else ("audio/wav", "")

#     safe_idx = int(np.clip(selected_utt_idx, 0, max(0, len(utterances) - 1))) if utterances else 0
#     if init_start_override is not None:
#         init_start = max(0.0, float(init_start_override))
#     else:
#         init_start = max(0.0, float(utterances[safe_idx]["start"]) if utterances else float(current_t))

#     if init_end_override is not None:
#         init_end = max(init_start, float(init_end_override))
#     else:
#         init_end = max(init_start, float(utterances[safe_idx]["end"]) if utterances else float(min(max_duration_sec, current_t + 2.0)))

#     span_tag = "full60" if full_span_mode else "zoom"
#     tok_key = f"{state_prefix}_sync_token"
#     start_key = f"{state_prefix}_drag_start"
#     end_key = f"{state_prefix}_drag_end"

#     sync_token = f"{session_key}_{span_tag}_{sync_nonce}_utt_{safe_idx}_{round(init_start, 3)}_{round(init_end, 3)}"
#     if st.session_state.get(tok_key) != sync_token:
#         st.session_state[tok_key] = sync_token
#         st.session_state[start_key] = round(init_start, 3)
#         st.session_state[end_key] = round(init_end, 3)

#     compact_utts = [
#         {
#             "id": int(u.get("id", i)),
#             "start": float(u.get("start", 0.0)),
#             "end": float(u.get("end", 0.0)),
#             "text": str(u.get("text", "")),
#             "verified": bool(u.get("verified", False)),
#         }
#         for i, u in enumerate(utterances)
#     ]

#     fallback_dur = float(max(max_duration_sec, 60.0 if full_span_mode else 1.0, init_end + 1.0))

#     comp_val = _draggable_waveform_comp(
#         hasAudio=has_audio,
#         mime=mime,
#         b64Audio=b64_audio,
#         utterances=compact_utts,
#         selectedIdx=safe_idx,
#         fallbackDuration=fallback_dur,
#         initStart=float(init_start),
#         initEnd=float(init_end),
#         syncToken=sync_token,
#         fullSpanMode=bool(full_span_mode),
#         showPlayControls=bool(show_play_controls),
#         key=f"wf_comp_{state_prefix}_{session_key}_{safe_idx if not full_span_mode else 'full'}",
#     )

#     if isinstance(comp_val, dict) and "start" in comp_val and "end" in comp_val:
#         st.session_state[start_key] = round(max(0.0, float(comp_val["start"])), 3)
#         st.session_state[end_key] = round(max(st.session_state[start_key], float(comp_val["end"])), 3)

#     cur_s = float(st.session_state.get(start_key, init_start))
#     cur_e = float(max(cur_s, st.session_state.get(end_key, init_end)))
#     computed_duration = round(max(0.0, cur_e - cur_s), 3)

#     if show_metrics:
#         m_s, m_e, m_d = st.columns(3)
#         m_s.metric("Waveform Start", f"{cur_s:.2f}s")
#         m_e.metric("Waveform End", f"{cur_e:.2f}s")
#         m_d.metric("Auto Duration", f"{computed_duration:.2f}s")

#     return round(cur_s, 3), round(cur_e, 3), computed_duration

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
  .wf-footer { display: flex; justify-content: space-between; font-size: 11px; color: #9aa5b1; margin-top: 5px; gap: 8px; flex-wrap: wrap; }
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
    <span id="wf_help">Drag <b>green Start line</b>, <b>red End line</b>, or <b>drag inside shaded region</b> to shift</span>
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
  const helpText = document.getElementById("wf_help");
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
    syncToken: "",
    fullSpanMode: false,
    showPlayControls: true
  };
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
  function focusView() {
    if (CFG.fullSpanMode) {
      viewStart = 0.0;
      viewEnd = Math.max(totalDur, 1.0);
    } else {
      const dur = Math.max(0.5, selEnd - selStart);
      const pad = Math.max(1.5, dur * 1.2);
      viewStart = Math.max(0, selStart - pad);
      viewEnd = Math.min(totalDur, selEnd + pad);
      if (viewEnd - viewStart < 1.0) viewEnd = Math.min(totalDur, viewStart + 1.0);
    }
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
    const w = canvas.width, h = canvas.height, midY = h * 0.56, amp = h * 0.36;
    ctx.clearRect(0, 0, w, h); ctx.fillStyle = "#0d1017"; ctx.fillRect(0, 0, w, h);

    const palette = [
      { fill: "rgba(99, 179, 237, 0.24)", stroke: "#63b3ed", tag: "#bee3f8" },
      { fill: "rgba(246, 173, 85, 0.24)", stroke: "#f6ad55", tag: "#fbd38d" },
      { fill: "rgba(183, 148, 244, 0.24)", stroke: "#b794f4", tag: "#e9d8fd" },
      { fill: "rgba(72, 187, 120, 0.22)", stroke: "#48bb78", tag: "#9ae6b4" }
    ];
    (CFG.utterances || []).forEach((u, idx) => {
      const uStart = Number(u.start || 0.0);
      const uEnd = Math.max(uStart, Number(u.end || uStart));
      const x1 = timeToX(uStart), x2 = timeToX(uEnd);
      if (x2 < 0 || x1 > w) return;
      const bw = Math.max(2 * dpr, x2 - x1);
      const pal = palette[idx % palette.length];
      const isCur = (idx === CFG.selectedIdx) && !CFG.fullSpanMode;

      ctx.fillStyle = isCur ? "rgba(255, 209, 102, 0.22)" : pal.fill;
      ctx.fillRect(x1, 18 * dpr, bw, h - 18 * dpr);

      ctx.strokeStyle = isCur ? "#ffd166" : pal.stroke;
      ctx.lineWidth = (isCur ? 2.0 : 1.25) * dpr;
      ctx.strokeRect(x1, 18 * dpr, bw, h - 18 * dpr);

      const label = `#${idx + 1}`;
      ctx.font = `bold ${Math.round(10 * dpr)}px sans-serif`;
      const tw = ctx.measureText(label).width + 6 * dpr;
      if (bw >= tw * 0.75) {
        ctx.fillStyle = isCur ? "#ffd166" : pal.stroke;
        ctx.fillRect(x1, 18 * dpr, Math.min(bw, tw), 14 * dpr);
        ctx.fillStyle = "#0d1017";
        ctx.fillText(label, x1 + 3 * dpr, 28.5 * dpr);
      }
    });

    const sx = timeToX(selStart), ex = timeToX(selEnd);
    ctx.fillStyle = CFG.fullSpanMode ? "rgba(255, 209, 102, 0.20)" : "rgba(0, 214, 160, 0.22)";
    ctx.fillRect(sx, 16 * dpr, Math.max(2 * dpr, ex - sx), h - 16 * dpr);

    ctx.fillStyle = "#19202e"; ctx.fillRect(0, 0, w, 16 * dpr);
    ctx.fillStyle = "#9aa5b1"; ctx.font = `${Math.round(10 * dpr)}px sans-serif`;
    const visibleSpan = Math.max(0.2, viewEnd - viewStart);
    const stepSec = visibleSpan <= 5 ? 0.5 : visibleSpan <= 20 ? 2.0 : visibleSpan <= 65 ? 5.0 : 10.0;
    for (let t = Math.ceil(viewStart / stepSec) * stepSec; t <= viewEnd; t += stepSec) {
      const tx = timeToX(t);
      ctx.strokeStyle = "#2b3446"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(tx, 16 * dpr); ctx.lineTo(tx, h); ctx.stroke();
      ctx.fillText(`${t.toFixed(0)}s`, tx + 3 * dpr, 11.5 * dpr);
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

    const startCol = CFG.fullSpanMode ? "#38b2ac" : "#06d6a0";
    const endCol = CFG.fullSpanMode ? "#f6ad55" : "#ef476f";
    ctx.strokeStyle = startCol; ctx.lineWidth = 2.5 * dpr;
    ctx.beginPath(); ctx.moveTo(sx, 16 * dpr); ctx.lineTo(sx, h); ctx.stroke();
    ctx.fillStyle = startCol; ctx.fillRect(sx - 5 * dpr, 16 * dpr, 10 * dpr, 12 * dpr);

    ctx.strokeStyle = endCol; ctx.lineWidth = 2.5 * dpr;
    ctx.beginPath(); ctx.moveTo(ex, 16 * dpr); ctx.lineTo(ex, h); ctx.stroke();
    ctx.fillStyle = endCol; ctx.fillRect(ex - 5 * dpr, 16 * dpr, 10 * dpr, 12 * dpr);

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
  btnZoom.onclick = () => {
    if (CFG.fullSpanMode) {
      viewStart = 0.0;
      viewEnd = Math.max(totalDur, 1.0);
      draw();
    } else {
      focusView();
    }
  };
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
    btnPlay.style.display = CFG.showPlayControls === false ? "none" : "inline-block";
    btnStop.style.display = CFG.showPlayControls === false ? "none" : "inline-block";
    btnZoom.textContent = CFG.fullSpanMode ? `Reset Full (${Math.round(totalDur)}s)` : "Fit Around Selection";
    helpText.innerHTML = CFG.fullSpanMode
      ? "Drag <b>Start</b> / <b>End</b> handles, drag inside highlight, or click &amp; drag anywhere across the <b>full timeline</b> to pick where to add an utterance"
      : "Drag <b>green Start line</b>, <b>red End line</b>, or <b>drag inside shaded region</b> to shift";

    totalDur = CFG.fullSpanMode
      ? Math.max(Number(CFG.fallbackDuration || 60.0), 60.0)
      : Number(CFG.fallbackDuration || 60.0);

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
          audioBuffer = await new Promise((resolve, reject) => {
            const p = audioCtx.decodeAudioData(bytes.buffer.slice(0), resolve, reject);
            if (p && typeof p.then === "function") p.then(resolve, reject);
          });
          decodedForB64 = CFG.b64Audio;
          const decodedDur = audioBuffer.duration || totalDur;
          totalDur = CFG.fullSpanMode ? Math.max(decodedDur, Number(CFG.fallbackDuration || 60.0)) : decodedDur;
          peaks = computePeaks(audioBuffer, 4096);
          audioStatus.textContent = `Audio duration: ${decodedDur.toFixed(2)}s (Window: ${totalDur.toFixed(1)}s)`;
        } catch (err) {
          audioStatus.textContent = `OGG/Audio decode fallback (${(err && err.message) || "codec"}); using span (${totalDur.toFixed(1)}s)`;
        }
      } else if (audioBuffer) {
        const decodedDur = audioBuffer.duration || totalDur;
        totalDur = CFG.fullSpanMode ? Math.max(decodedDur, Number(CFG.fallbackDuration || 60.0)) : decodedDur;
        audioStatus.textContent = `Audio duration: ${decodedDur.toFixed(2)}s (Window: ${totalDur.toFixed(1)}s)`;
      }
    } else { audioStatus.textContent = `Timeline range: ${totalDur.toFixed(1)}s (no audio file)`; }
    selEnd = Math.min(totalDur, Math.max(selStart, selEnd));
    focusView();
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
    mime_map = {
        ".wav": "audio/wav",
        ".ogg": "audio/ogg; codecs=opus",
        ".opus": "audio/ogg; codecs=opus",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".mp4": "audio/mp4",
    }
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
    full_span_mode: bool = False,
    show_play_controls: bool = True,
    state_prefix: str = "wf",
    init_start_override: float | None = None,
    init_end_override: float | None = None,
    sync_nonce: int = 0,
    show_metrics: bool = True,
) -> tuple[float, float, float]:
    p = Path(audio_path)
    has_audio = bool(audio_path and p.exists())
    mime, b64_audio = encode_audio_base64(audio_path) if has_audio else ("audio/wav", "")

    safe_idx = int(np.clip(selected_utt_idx, 0, max(0, len(utterances) - 1))) if utterances else 0
    if init_start_override is not None:
        init_start = max(0.0, float(init_start_override))
    else:
        init_start = max(0.0, float(utterances[safe_idx]["start"]) if utterances else float(current_t))

    if init_end_override is not None:
        init_end = max(init_start, float(init_end_override))
    else:
        init_end = max(init_start, float(utterances[safe_idx]["end"]) if utterances else float(min(max_duration_sec, current_t + 2.0)))

    span_tag = "full60" if full_span_mode else "zoom"
    tok_key = f"{state_prefix}_sync_token"
    start_key = f"{state_prefix}_drag_start"
    end_key = f"{state_prefix}_drag_end"

    sync_token = f"{session_key}_{span_tag}_{sync_nonce}_utt_{safe_idx}_{round(init_start, 3)}_{round(init_end, 3)}"
    if st.session_state.get(tok_key) != sync_token:
        st.session_state[tok_key] = sync_token
        st.session_state[start_key] = round(init_start, 3)
        st.session_state[end_key] = round(init_end, 3)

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

    fallback_dur = float(max(max_duration_sec, 60.0 if full_span_mode else 1.0, init_end + 1.0))

    comp_val = _draggable_waveform_comp(
        hasAudio=has_audio,
        mime=mime,
        b64Audio=b64_audio,
        utterances=compact_utts,
        selectedIdx=safe_idx,
        fallbackDuration=fallback_dur,
        initStart=float(init_start),
        initEnd=float(init_end),
        syncToken=sync_token,
        fullSpanMode=bool(full_span_mode),
        showPlayControls=bool(show_play_controls),
        key=f"wf_comp_{state_prefix}_{session_key}_{safe_idx if not full_span_mode else 'full'}",
    )

    if isinstance(comp_val, dict) and "start" in comp_val and "end" in comp_val:
        st.session_state[start_key] = round(max(0.0, float(comp_val["start"])), 3)
        st.session_state[end_key] = round(max(st.session_state[start_key], float(comp_val["end"])), 3)

    cur_s = float(st.session_state.get(start_key, init_start))
    cur_e = float(max(cur_s, st.session_state.get(end_key, init_end)))
    computed_duration = round(max(0.0, cur_e - cur_s), 3)

    if show_metrics:
        m_s, m_e, m_d = st.columns(3)
        m_s.metric("Waveform Start", f"{cur_s:.2f}s")
        m_e.metric("Waveform End", f"{cur_e:.2f}s")
        m_d.metric("Auto Duration", f"{computed_duration:.2f}s")

    return round(cur_s, 3), round(cur_e, 3), computed_duration