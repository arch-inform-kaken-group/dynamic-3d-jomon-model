"""Model Output page for JEPA v2 pipeline bundles (full_div_*/).

Handles the v2 layout:
  replay_bundles/<run>/
    runs/phase{a,b,c1..c6}__<dropout>/   config/gates/metrics_step/metrics_epoch/
                                        val_report/per_object/samples/eval_log/
                                        train_log/checkpoints
    eval/<run>__<ckpt>.json              held-out eval + gates + chunk drift
    replays/<run>__<dropout>__<ckpt>__<mode>__item_KK.json
    meshes/<base>.json                   (when --dedupe_mesh)
    summary_table.json / manifest.json / pipeline.json

Legacy 3-part names (jepa_text__with_dropout__autoregressive_rollout) still parse.
"""
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.replay_view import (
    _read_json_fast,
    _resolve_replay_audio,
    load_json_safe,
    render_gaze_progressive_3d_replay,
)

_V2_CKPT = re.compile(r"^(best|last|ep\d+_m[\d.]+)$")
_RUN_RE = re.compile(r"^phase([abc])(\d*)__")


# --------------------------------------------------------------------- parsing
def _parse_combo(stem: str) -> Dict[str, str]:
    parts = stem.split("__")
    mode = next((p for p in parts if p.endswith("_rollout")), "")
    item = next((p for p in parts if p.startswith("item_")), "")
    drop = next((p for p in parts if p in ("with_dropout", "no_dropout")), "")
    ckpt = parts[2] if len(parts) >= 4 and _V2_CKPT.match(parts[2]) else ""
    return {"run": parts[0] if parts else stem,
            "dropout": drop or "n/a", "ckpt": ckpt or "n/a",
            "mode": mode or "n/a", "item": item or "primary", "stem": stem}


def _run_sort_key(name: str) -> Tuple[int, int, str]:
    m = _RUN_RE.match(name)
    if not m:
        return (9, 0, name)
    return ({"a": 0, "b": 1, "c": 2}[m.group(1)], int(m.group(2) or 0), name)


@st.cache_data(show_spinner=False)
def _read_jsonl(path_str: str, mtime_ns: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    p = Path(path_str)
    if not p.is_file():
        return rows
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return _read_jsonl(str(path.resolve()), path.stat().st_mtime_ns)


def _resolve_mesh_ref(bundle: Path, detail: Dict[str, Any]) -> Dict[str, Any]:
    r3 = detail.get("replay_3d") or {}
    fm = r3.get("full_mesh") or {}
    if isinstance(fm, dict) and "ref" in fm:
        p = bundle / str(fm["ref"])
        if p.is_file():
            detail = dict(detail)
            r3 = dict(r3)
            r3["full_mesh"] = load_json_safe(p, {})
            detail["replay_3d"] = r3
    return detail


def _bundles(root: Path) -> List[Tuple[Path, bool, int, int]]:
    out = []
    if not root.exists():
        return out
    for p in sorted(root.iterdir(), reverse=True):
        if not p.is_dir():
            continue
        hm = (p / "manifest.json").exists()
        nr = len(list((p / "replays").glob("*.json"))) if (p / "replays").is_dir() else 0
        nrun = len(list((p / "runs").iterdir())) if (p / "runs").is_dir() else 0
        if hm or nr or nrun or (p / "summary_table.json").exists():
            out.append((p, hm, nr, nrun))
    return out


# ------------------------------------------------------------------ runs browser
def _render_run_overview(run: Path, bundle: Path) -> None:
    cfg = load_json_safe(run / "config.json", {})
    pipe = load_json_safe(bundle / "pipeline.json", [])
    mine = [r for r in pipe if isinstance(r, dict)
            and f"phase{r.get('phase')}{r.get('stage') if r.get('phase') == 'c' else ''}"
            f"__{r.get('dropout_mode')}" == run.name]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Phase / Stage", f"{cfg.get('phase', '?')} / {cfg.get('stage', '?')}")
    c2.metric("Epochs run", cfg.get("epochs", "?"))
    c3.metric("Train windows", cfg.get("train_windows", "?"))
    c4.metric("Opt steps", cfg.get("total_opt_steps", "?"))
    if mine:
        st.caption(f"pipeline status: **{mine[0].get('status')}** · gate_pass={mine[0].get('gate_pass')}")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Schedule / diversity**")
        st.json({k: cfg.get(k) for k in
                 ("horizon_sec", "stride_sec", "horizons", "context_range", "val_context_sec",
                  "yaw_prob", "no_window_jitter", "feedback_noise", "micro_batch", "accum",
                  "clip", "warmup_steps", "lr", "detach_every", "k_sample", "k_sample_eval")})
    with d2:
        st.markdown("**Objective weights / LRs**")
        st.json({"weights": cfg.get("weights", {}), "lrs": cfg.get("lrs", {})})
    with st.expander("Model hparams", expanded=False):
        st.json(cfg.get("hparams", {}))


def _render_run_gates(run: Path) -> None:
    gates = load_json_safe(run / "gates.json", {})
    ep = load_json_safe(run / "metrics_epoch.json", {})
    if gates:
        st.markdown("**Latest gates**")
        st.dataframe(pd.DataFrame([{"gate": k, "pass": bool(v)} for k, v in gates.items()]),
                     use_container_width=True, hide_index=True)
    if not ep:
        st.info("No metrics_epoch.json yet.")
        return
    rows = []
    for k in sorted(ep, key=lambda x: int(x)):
        e = ep[k]
        v = (e.get("val") or {}).get("trajectory", {}).get("metrics", {})
        rows.append({"epoch": int(k), "train_loss": e.get("train_loss"),
                     "sec": e.get("epoch_sec"), "gate_pass": e.get("gate_pass"),
                     "miss": v.get("miss_rate"), "fde0.5": v.get("fde_0.50s_mm"),
                     "ade0.5": v.get("ade_0.50s_mm"), "path_mm": v.get("gaze_path_mm"),
                     "head_travel": v.get("head_travel_ratio")})
    st.markdown("**Per-epoch**")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    gkeys = sorted({g for e in ep.values() for g in (e.get("gates") or {})})
    if gkeys:
        eps = sorted(ep, key=lambda x: int(x))
        M = np.array([[1.0 if (ep[e].get("gates") or {}).get(g) else 0.0 for g in gkeys]
                      for e in eps])
        fig = go.Figure(go.Heatmap(z=M, x=gkeys, y=[f"ep{e}" for e in eps],
                                   colorscale=[[0, "#b91c1c"], [1, "#16a34a"]],
                                   zmin=0, zmax=1, showscale=False))
        fig.update_layout(template="plotly_dark", height=max(220, 26 * len(eps) + 120),
                          margin=dict(l=10, r=10, t=30, b=10),
                          title="Gate matrix (green = PASS)", xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)


def _render_run_curves(run: Path) -> None:
    rows = _jsonl(run / "metrics_step.jsonl")
    if not rows:
        st.info("No metrics_step.jsonl yet.")
        return
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    default = [c for c in ("loss", "miss_rate", "traj_flow_loss", "pos_loss") if c in num]
    sel = st.multiselect("Step metrics", num, default=default or num[:3],
                         key=f"curves_{run.name}")
    if sel:
        x = df["opt_step"] if "opt_step" in df else df.index
        fig = go.Figure()
        for c in sel:
            fig.add_trace(go.Scatter(x=x, y=df[c], mode="lines", name=c))
        fig.update_layout(template="plotly_dark", height=380,
                          margin=dict(l=10, r=10, t=30, b=10),
                          title=f"{len(df)} logged steps", xaxis_title="optimizer step")
        st.plotly_chart(fig, use_container_width=True)
    with st.expander("Raw step table (last 300)", expanded=False):
        st.dataframe(df.tail(300), use_container_width=True, hide_index=True)
    ev = _jsonl(run / "eval_log.jsonl")
    mid = [r for r in ev if r.get("scope") == "mid" and "metrics" in r]
    if mid:
        mdf = pd.DataFrame([{"opt_step": r["opt_step"], "epoch": r["epoch"],
                             **{k: v for k, v in r["metrics"].items()
                                if isinstance(v, (int, float))}} for r in mid])
        st.markdown("**Mid-epoch evals**")
        st.dataframe(mdf, use_container_width=True, hide_index=True)


def _render_run_samples(run: Path) -> None:
    rows = _jsonl(run / "samples.jsonl")
    if not rows:
        st.info("No samples.jsonl yet (enable --sample_every).")
        return
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "texts"} for r in rows])
    st.dataframe(df, use_container_width=True, hide_index=True)
    fig = go.Figure()
    if "miss_rate" in df:
        fig.add_trace(go.Scatter(x=df["opt_step"], y=df["miss_rate"], name="miss", mode="lines+markers"))
    if "gaze_path_mm" in df:
        fig.add_trace(go.Scatter(x=df["opt_step"], y=df["gaze_path_mm"], name="path mm",
                                 yaxis="y2", mode="lines+markers"))
    fig.update_layout(template="plotly_dark", height=320,
                      margin=dict(l=10, r=10, t=30, b=10),
                      yaxis=dict(title="miss"),
                      yaxis2=dict(title="path mm", overlaying="y", side="right"),
                      title="Free-running probe rollouts")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Generated vs GT (latest 12 probes)**")
    for r in rows[-12:][::-1]:
        gen = " | ".join(r.get("texts") or []) or "—"
        st.markdown(f"- `s{r.get('opt_step')} ep{r.get('epoch')}` miss={r.get('miss_rate', 0):.2f} "
                    f"path={r.get('gaze_path_mm') or 0:.0f}mm\n"
                    f"  - gen: {gen}\n  - gt : {r.get('gt_text') or '—'}")


def _render_run_objects(run: Path) -> None:
    p = run / "per_object.csv"
    if not p.is_file():
        st.info("No per_object.csv yet.")
        return
    df = pd.read_csv(p)
    st.dataframe(df, use_container_width=True, hide_index=True)
    if "miss_rate" in df and "vessel" in df:
        d = df.sort_values("miss_rate", ascending=False)
        fig = go.Figure(go.Bar(x=d["vessel"], y=d["miss_rate"], marker_color="#ef4444"))
        fig.update_layout(template="plotly_dark", height=300,
                          margin=dict(l=10, r=10, t=30, b=10), title="miss rate by artifact")
        st.plotly_chart(fig, use_container_width=True)


def _render_run_files(run: Path) -> None:
    ck = run / "checkpoints"
    if ck.is_dir():
        rows = [{"file": p.name, "MB": round(p.stat().st_size / 1e6, 2),
                 "mtime": pd.Timestamp(p.stat().st_mtime, unit="s").isoformat(timespec="seconds")}
                for p in sorted(ck.glob("*.pt"))]
        st.markdown("**Checkpoints**")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    lg = run / "train_log.txt"
    if lg.is_file():
        lines = lg.read_text(encoding="utf-8", errors="ignore").splitlines()
        n = st.slider("log tail lines", 50, 1000, 200, 50, key=f"tail_{run.name}")
        st.code("\n".join(lines[-n:]), language="text")


def _render_runs_tab(bundle: Path) -> None:
    runs_root = bundle / "runs"
    if not runs_root.is_dir():
        st.info("This bundle has no runs/ directory (export-only bundle).")
        return
    runs = sorted([p for p in runs_root.iterdir() if p.is_dir()],
                  key=lambda p: _run_sort_key(p.name))
    if not runs:
        st.info("runs/ is empty.")
        return
    names = [p.name for p in runs]
    sel = st.selectbox("Training run (phase / stage / dropout)", names,
                       index=len(names) - 1, key="runs_sel")
    run = runs_root / sel
    t1, t2, t3, t4, t5, t6 = st.tabs(
        ["Overview", "Gates & Epochs", "Loss curves", "Samples", "Per-object", "Checkpoints & Log"])
    with t1:
        _render_run_overview(run, bundle)
    with t2:
        _render_run_gates(run)
    with t3:
        _render_run_curves(run)
    with t4:
        _render_run_samples(run)
    with t5:
        _render_run_objects(run)
    with t6:
        _render_run_files(run)


# ---------------------------------------------------------------- replay browser
def _render_replays_tab(bundle: Path) -> None:
    rdir = bundle / "replays"
    files = sorted(rdir.glob("*.json")) if rdir.is_dir() else []
    if not files:
        st.warning("No replay JSONs written yet.")
        return
    combos = [_parse_combo(f.stem) for f in files]
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        runs = sorted({c["run"] for c in combos}, key=_run_sort_key)
        run = st.selectbox("Run / stage", runs, index=len(runs) - 1, key="rp_run")
    with c2:
        drops = sorted({c["dropout"] for c in combos if c["run"] == run})
        drop = st.selectbox("Dropout", drops, key="rp_drop")
    with c3:
        cks = sorted({c["ckpt"] for c in combos if c["run"] == run and c["dropout"] == drop})
        ck = st.selectbox("Checkpoint", cks, key="rp_ck")
    with c4:
        modes = sorted({c["mode"] for c in combos
                        if c["run"] == run and c["dropout"] == drop and c["ckpt"] == ck})
        mode = st.selectbox("Rollout mode", modes,
                            index=modes.index("autoregressive_rollout")
                            if "autoregressive_rollout" in modes else 0, key="rp_mode")
    with c5:
        items = sorted({c["item"] for c in combos
                        if c["run"] == run and c["dropout"] == drop
                        and c["ckpt"] == ck and c["mode"] == mode})
        item = st.selectbox("Object / item", items, key="rp_item")
    stem = next(c["stem"] for c in combos
                if c["run"] == run and c["dropout"] == drop and c["ckpt"] == ck
                and c["mode"] == mode and c["item"] == item)
    detail = _resolve_mesh_ref(bundle, _read_json_fast(rdir / f"{stem}.json", {}))
    if not detail:
        st.warning(f"Replay not found: {stem}")
        return
    st.caption(f"Loaded `{stem}`")
    mets = detail.get("metrics") or {}
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rollout", detail.get("rollout_mode", mode))
    m2.metric("FDE 0.50s (mm)", mets.get("fde_0.50s_mm", "N/A"))
    m3.metric("ADE 0.50s (mm)", mets.get("ade_0.50s_mm", "N/A"))
    m4.metric("Miss rate", mets.get("miss_rate", "N/A"))
    m5.metric("Head travel", mets.get("head_travel_ratio", "N/A"))

    tab_r, tab_e, tab_s, tab_t = st.tabs(
        ["Model Output Replay", "Held-out Eval", "Bundle Summary", "Step Telemetry"])
    with tab_r:
        manifest = _read_json_fast(bundle / "manifest.json", {})
        uncond = str(detail.get("conditioning", "")).startswith("unconditioned")
        audio = "" if uncond else _resolve_replay_audio(
            str(detail.get("session_key", "")), str(manifest.get("version", "v1")))
        render_gaze_progressive_3d_replay(
            replay_3d=detail.get("replay_3d") or {},
            combo_id=stem,
            utterances=[] if uncond else (detail.get("gt_utterances") or []),
            steps=detail.get("steps") or [],
            snapshots_5s=detail.get("snapshots_5s"),
            target_hz=float(detail.get("target_hz", 30.0)),
            audio_path=audio, upright_z_up=True, key_salt="mo", detail=detail)
        with st.expander("Run metadata", expanded=False):
            st.json({k: detail.get(k) for k in
                     ("phase", "stage", "model_kind", "best_epoch", "monitor",
                      "checkpoint", "text_source", "text_trigger", "loss", "loss_components")}
                    | {"text_head": detail.get("text_head", {})})
    with tab_e:
        ev = _read_json_fast(bundle / "eval" / f"{run}__{ck}.json", {})
        if not ev:
            st.info("No eval JSON for this run/checkpoint.")
        else:
            st.json({"metrics": ev.get("metrics", {}), "gates": ev.get("gates", {}),
                     "gate_pass": ev.get("gate_pass"), "chunk_drift": ev.get("chunk_drift", {})})
            po = ev.get("per_object") or []
            if po:
                st.dataframe(pd.DataFrame(po), use_container_width=True, hide_index=True)
            if ev.get("generation"):
                st.markdown("**Generation eval**")
                st.json(ev["generation"].get("metrics", {}))
    with tab_s:
        rows = _read_json_fast(bundle / "summary_table.json", [])
        if rows:
            df = pd.DataFrame(rows)
            keep = [c for c in ("combo_id", "phase", "stage", "dropout_mode", "rollout_mode",
                                "vessel_id", "miss_rate", "fde_0.50s_mm", "ade_0.50s_mm",
                                "gaze_path_mm", "head_travel_ratio", "predicted_text") if c in df]
            st.dataframe(df[keep] if keep else df, use_container_width=True, hide_index=True)
        else:
            st.json(mets)
    with tab_t:
        steps = detail.get("steps") or []
        if steps:
            st.dataframe(pd.DataFrame(steps), use_container_width=True, height=340,
                         hide_index=True)
        else:
            st.info("No step telemetry.")


# ------------------------------------------------------------------------- page
def render_model_output_page(replay_root: Path = Path("replay_bundles")) -> None:
    st.subheader("Model Output — training runs & 3D replays")
    cands = _bundles(replay_root)
    if not cands:
        st.warning(f"No bundles in `{replay_root}`. Run scripts/export_replay_bundle.py first.")
        return
    labels = {p.name: f"{p.name}  ·  {'✅' if hm else '⏳'} {nr} replays · {nrun} runs"
              for p, hm, nr, nrun in cands}
    names = list(labels)
    pref = next((i for i, n in enumerate(names) if n.startswith("full_div")), 0)
    if st.session_state.get("mo_bundle") not in names:
        st.session_state["mo_bundle"] = names[pref]
    c1, c2 = st.columns([5, 1])
    with c1:
        chosen = st.selectbox("Bundle", names, format_func=lambda n: labels[n], key="mo_bundle")
    with c2:
        st.write("")
        if st.button("🔄 Refresh", use_container_width=True, key="mo_refresh"):
            st.cache_data.clear()
            st.rerun()
    bundle = next(p for p, _, _, _ in cands if p.name == chosen)
    man = _read_json_fast(bundle / "manifest.json", {})
    if man:
        st.caption(f"pipeline={man.get('pipeline')} · stages={man.get('c_stages')} · "
                   f"gate_policy={man.get('gate_policy')} · "
                   f"combos={man.get('num_combinations')} · elapsed={man.get('elapsed_sec')}s")
    t_runs, t_replay, t_pipe = st.tabs(["Training Runs", "Model Output Replay", "Pipeline"])
    with t_runs:
        _render_runs_tab(bundle)
    with t_replay:
        _render_replays_tab(bundle)
    with t_pipe:
        pipe = _read_json_fast(bundle / "pipeline.json", [])
        if pipe:
            st.dataframe(pd.DataFrame(pipe), use_container_width=True, hide_index=True)
        stages = man.get("pipeline_stages") or []
        if stages:
            st.dataframe(pd.DataFrame(stages), use_container_width=True, hide_index=True)
        if not pipe and not stages:
            st.info("No pipeline.json (export-only bundle).")