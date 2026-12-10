"""Build results_site/ for results.html — meshes, v2.3 outputs AND diagram assets.

A) from a replay bundle (fast, no GPU):
   uv run python scripts/build_results_site.py --bundle replay_bundles/verify_test \
       --out_dir results_site --diagram_dir diagram_assets
B) straight from a checkpoint (runs the rollout):
   uv run python scripts/build_results_site.py --checkpoint .../best.pt --out_dir results_site

Adds to the manifest so results.html can draw the reference-sketch layout:
  manifest["model_constants"]  every number the comprehensive diagram shows
  manifest["stage_config"]     real A / B / C1-6 hyper-parameters
  manifest["instruction_ja"]   the frozen decoder prompt
  manifest["diagrams"]         copied simple/full schematics + per-object paper figures
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import KinematicsConfig
from dashboard.geometry_view import apply_up_axis_transform
from models.encoders import (FOVEAL_PTS, GLOBAL_PTS, GLOBAL_TOKENS, FOVEAL_TOKENS,
                             MIN_COS_INC, RAYCAST_PROXY_PTS)
from models.text_heads import MAX_CHARS, MAX_GEN_TOKENS
from models.trajectory_jepa import (DIR_NOISE_SCALE, FOVEA_SIGMA_MAX, FOVEA_SIGMA_MIN,
                                    HEAD_DRAG, HEAD_ENVELOPE_CANON, HEAD_V_MAX_MM_S,
                                    K_SAMPLE_EVAL, K_SAMPLE_TRAIN, R_HIT, STATE_DIM)
from processing.geometry_align import resolve_mesh_path
from processing.metadata import normalize_vessel_id
from training.train_jepa import A_WEIGHTS, B_WEIGHTS, C_STAGES

MESH_CACHE: Dict[str, Dict[str, Any]] = {}
_EXPORTER = None

INSTRUCTION_JA = ("あなたは博物館で土器や土偶を眺めている見学者です。"
                  "今目の前の実物を見て気付いたことを、日本語の話し言葉で一文だけ言ってください。"
                  "色・模様・形・質感・傷・厚みなど、目に見える特徴を必ず一つ入れてください。"
                  "質問や疑問形、前置き、言い訳、括弧、改行、見出し、記号、コード、日付、外国語は禁止。"
                  "『土器・土偶』『観察』という語をそのまま使うことも禁止です。文は句点で終えてください。")

MODEL_CONSTANTS = {
    "cloud": f"{GLOBAL_PTS} global + {FOVEAL_PTS} foveal = {GLOBAL_PTS+FOVEAL_PTS} × 10",
    "tokens": f"{GLOBAL_TOKENS} + {FOVEAL_TOKENS} = {GLOBAL_TOKENS+FOVEAL_TOKENS} tok, d=64",
    "token_dropout": 0.2,
    "ctx": "1–3 s @30 Hz · 1053-d (27 kin + 1024 e5 + mask + onset)",
    "flow": f"{STATE_DIM}-D [Δeye‖Δhead] · σ={DIR_NOISE_SCALE} · K={K_SAMPLE_TRAIN} train / {K_SAMPLE_EVAL} eval",
    "raycast": f"r_hit={R_HIT} · min|cos inc|={MIN_COS_INC} · 64 samples · {RAYCAST_PROXY_PTS}-pt proxy",
    "head": f"v≤{HEAD_V_MAX_MM_S:.0f} mm/s · drag γ={HEAD_DRAG} · envelope {HEAD_ENVELOPE_CANON}·R · seed clamped",
    "fovea": f"8-comp GMM · σ∈[{FOVEA_SIGMA_MIN},{FOVEA_SIGMA_MAX}] · reg 0.10",
    "onset": "30 Hz head · emission on rising edge of p>thr · no timers / fallback",
    "text": f"resampler 16 tok + desc = 151 prefix → frozen Qwen2.5-1.5B · ≤{MAX_GEN_TOKENS} tok · ≤{MAX_CHARS} ch",
    "jepa": "EMA τ=0.996 · VICReg var+cov · GT enters only via flow velocity MSE",
    "hug": f"{A_WEIGHTS['hug_min_mm']:.0f} mm hinge",
}
STAGE_CONFIG = {
    "A": {"scope": "trajectory only", "horizons": "2,3,5,8 s", "stride": "1 s",
          "ctx": "1–3 s", "epochs": 16, "lr": 3e-4,
          "onset_pos_weight": A_WEIGHTS["onset_pos_weight"], "text": "frozen (Qwen never runs)"},
    "B": {"scope": "text head only", "pre": "3–8 s", "post": "0.5–2 s", "rate": "8 Hz",
          "epochs": 10, "lr_text": 5e-5, "text_weight": B_WEIGHTS["text_weight"],
          "backbone": "frozen"},
    "C": [{"stage": s["stage"], "window": s["window"], "stride": s["stride"],
           "detach": s["detach"], "lr_traj": s["lr_traj"], "lr_text": s["lr_text"],
           "lr_onset": s["lr_onset"], "epochs": s["epochs"]} for s in C_STAGES],
}


def log(m: str) -> None:
    print(m, flush=True)


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


# ------------------------------------------------------------------- meshes
def _gallery_exporter():
    global _EXPORTER
    if _EXPORTER is None:
        p = ROOT / "scripts" / "build_visitor_site.py"
        if not p.is_file():
            raise FileNotFoundError(f"Mesh exporter missing: {p}")
        spec = importlib.util.spec_from_file_location("_visitor_site_builder", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXPORTER = mod._export_vessel_mesh
        log("[mesh] reusing scripts/build_visitor_site.py::_export_vessel_mesh")
    return _EXPORTER


def export_mesh(mesh_path: Path, base: str, meshes_dir: Path) -> Dict[str, Any]:
    if base in MESH_CACHE:
        return MESH_CACHE[base]
    safe = "".join(ch if ch.isalnum() else "_" for ch in base)
    out_json = meshes_dir / f"{safe}.json"
    _gallery_exporter()(mesh_path, out_json)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    payload["_file"] = f"meshes/{safe}.json"
    MESH_CACHE[base] = payload
    log(f"[mesh] {base}: {len(payload.get('verts', [])):,} verts · "
        f"texture={'yes' if payload.get('texPngB64') else 'no'}")
    return payload


def resolve_mesh(cfg, vessel_id: str, base: str, raw_gaze_path: str = "",
                 mesh_dir: Optional[Path] = None) -> Optional[Path]:
    root = Path(mesh_dir) if mesh_dir else cfg.raw_mesh_dir
    p = resolve_mesh_path(root, str(vessel_id), str(base), raw_gaze_path=str(raw_gaze_path or ""))
    return p if (p and Path(p).exists()) else None


# ------------------------------------------------------------------ diagrams
def copy_diagrams(diagram_dir: Optional[Path], out: Path,
                  objects: List[str]) -> Dict[str, Any]:
    dst = out / "diagrams"
    dst.mkdir(parents=True, exist_ok=True)
    info: Dict[str, Any] = {
        "simple": None,
        "full": None,
        "paper_figures_simple": {},
        "paper_figures_full": {},
        "paper_figures": {},
    }
    if not diagram_dir or not diagram_dir.is_dir():
        log("[diagrams] no diagram_dir given — HTML falls back to its CSS schematic")
        return info
    for stem, key in (("model_diagram_simple", "simple"), ("model_diagram_full", "full")):
        for ext in (".png", ".svg"):
            src = diagram_dir / f"{stem}{ext}"
            if src.is_file():
                shutil.copy2(src, dst / src.name)
                if ext == ".svg" or not info[key]:
                    info[key] = f"diagrams/{src.name}"
    for obj in objects:
        for suffix, dict_key in (("_simple", "paper_figures_simple"), ("_full", "paper_figures_full"), ("", "paper_figures")):
            for ext in (".png", ".svg"):
                src = diagram_dir / f"paper_figure_{obj}{suffix}{ext}"
                if src.is_file():
                    shutil.copy2(src, dst / src.name)
                    if ext == ".png":
                        info[dict_key][obj] = f"diagrams/{src.name}"
    for sheet_name, sheet_key in (
        ("all_objects_paper_sheet_simple.png", "sheet_simple"),
        ("all_objects_paper_sheet_full.png", "sheet_full"),
        ("all_objects_paper_sheet.png", "sheet"),
    ):
        sheet = diagram_dir / sheet_name
        if sheet.is_file():
            shutil.copy2(sheet, dst / sheet.name)
            info[sheet_key] = f"diagrams/{sheet.name}"
    log(f"[diagrams] copied -> {dst}")
    return info


# -------------------------------------------------------------------- tracks
def _rel(a: Any, center: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32)
    return a - center if a.size else a


def derive_tracks(pred, gt, head, eye, gt_head, gt_eye, hz, miss, fix, onset) -> Dict[str, List]:
    n = len(pred)
    pad = lambda a, m: a[:m] if len(a) >= m else np.pad(a, (0, m - len(a)))
    err = np.linalg.norm(pred - gt, axis=1)
    dp = np.diff(pred, axis=0, prepend=pred[:1]) * hz
    dg = np.diff(gt, axis=0, prepend=gt[:1]) * hz
    dh = np.diff(head, axis=0, prepend=head[:1]) * hz if len(head) == n else np.zeros(n)
    view = np.linalg.norm(eye - pred, axis=-1) if len(eye) == n else np.zeros(n)
    gview = np.linalg.norm(gt_eye - gt, axis=-1) if len(gt_eye) == n else np.zeros(n)
    return {
        "err": err.round(3).tolist(),
        "speed": np.linalg.norm(dp, axis=1).round(2).tolist(),
        "gtspeed": np.linalg.norm(dg, axis=1).round(2).tolist(),
        "head_speed": np.linalg.norm(dh, axis=1).round(2).tolist(),
        "view_dist": view.round(2).tolist(),
        "gt_view_dist": gview.round(2).tolist(),
        "miss": pad(np.asarray(miss, np.float32), n).round(4).tolist(),
        "fix_prob": pad(np.asarray(fix, np.float32), n).round(4).tolist(),
        "onset_prob": pad(np.asarray(onset, np.float32), n).round(4).tolist(),
    }


def horizon_metrics(pred, gt, fix, gt_fix, hz) -> Dict[str, float]:
    err = np.linalg.norm(pred - gt, axis=1)
    out: Dict[str, float] = {}
    for h in (0.25, 0.5, 1.0, 2.0):
        k = int(min(len(err), max(1, round(h * hz))))
        out[f"ade_{h:.2f}s_mm"] = round(float(err[:k].mean()), 3)
        out[f"fde_{h:.2f}s_mm"] = round(float(err[k - 1]), 3)
        if len(fix) == len(pred) and len(gt_fix) == len(pred):
            p, g = fix[:k] >= 0.5, gt_fix[:k] >= 0.5
            tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
            den = 2 * tp + fp + fn
            out[f"fix_f1_{h:.2f}s"] = round(2 * tp / den, 4) if den else 1.0
    out["ade"] = round(float(err.mean()), 3)
    out["fde_050"] = out.get("fde_0.50s_mm", 0.0)
    return out


def _finish_item(meta, mesh, pred, gt, head, hfwd, eye, ctx, gt_head, gt_eye,
                 fix, gfix, onset, miss, hz, texts, loss, loss_total,
                 backend, text_source, origin) -> Dict[str, Any]:
    n = len(pred)
    metrics = horizon_metrics(pred, gt, fix, gfix, hz)
    metrics["miss_rate"] = round(float(np.mean(miss)), 4) if n else 0.0
    gp = float(np.linalg.norm(np.diff(pred, axis=0), axis=1).sum()) if n > 1 else 0.0
    gg = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum()) if n > 1 else 0.0
    hp_ = float(np.linalg.norm(np.diff(head, axis=0), axis=1).sum()) if len(head) == n and n > 1 else 0.0
    gh = float(np.linalg.norm(np.diff(gt_head, axis=0), axis=1).sum()) if len(gt_head) == n and n > 1 else 0.0
    m = np.asarray(miss, np.float32)
    keep = m <= 0.5
    gph = float(np.linalg.norm(np.diff(pred[keep], axis=0), axis=1).sum()) if keep.sum() > 1 else 0.0
    view = np.linalg.norm(eye - pred, axis=1) if len(eye) == n else np.zeros(n)
    gview = np.linalg.norm(gt_eye - gt, axis=1) if len(gt_eye) == n else np.zeros(n)
    metrics.update({
        "gaze_path": round(gp, 2), "gt_gaze_path": round(gg, 2),
        "gaze_path_hit_only": round(gph, 2),
        "path_ratio": round(gph / max(gg, 1.0), 4),
        "head_path": round(hp_, 2), "gt_head_path": round(gh, 2),
        "head_travel_ratio": round(hp_ / max(gh, 1.0), 4),
        "mean_view_mm": round(float(view.mean()), 2),
        "min_view_mm": round(float(view.min()), 2) if n else 0.0,
        "view_err_mm": round(float(np.abs(view - gview).mean()), 2),
        "onset_trigger_count": sum(1 for t in texts if t.get("trigger") == "onset"),
    })
    return {
        **meta, "hz": hz, "n_steps": n, "duration_sec": round((n - 1) / hz, 3),
        "meshFile": mesh["_file"], "meshCenter": mesh["meshCenter"], "meshRadius": mesh["meshRadius"],
        "pred": np.round(pred, 2).tolist(), "gt": np.round(gt, 2).tolist(),
        "head": np.round(head, 2).tolist() if len(head) == n else [],
        "head_fwd": np.round(hfwd, 4).tolist() if len(hfwd) == n else [],
        "eye": np.round(eye, 2).tolist() if len(eye) == n else [],
        "gt_head": np.round(gt_head, 2).tolist() if len(gt_head) == n else [],
        "ctx": np.round(ctx, 2).tolist(),
        "gt_fix": np.asarray(gfix, np.float32).round(3).tolist() if len(gfix) == n else [],
        **derive_tracks(pred, gt, head, eye, gt_head, gt_eye, hz, miss, fix, onset),
        "texts": texts, "metrics": metrics, "loss": loss or {}, "loss_total": loss_total,
        "rollout_backend": backend, "text_source": text_source, **origin,
    }

# -------------------------------------------------------------- mode A: bundle
def from_bundle(bundle: Path, cfg, out: Path, mesh_dir) -> Tuple[List[Dict], Dict]:
    rdir = bundle / "replays"
    files = sorted(rdir.glob("*__item_*.json")) or sorted(rdir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No replay JSONs in {rdir}")
    src_meta = json.loads((bundle / "manifest.json").read_text(encoding="utf-8")) \
        if (bundle / "manifest.json").is_file() else {}
    mdf = pd.read_parquet(cfg.manifest_path) if cfg.manifest_path.exists() else pd.DataFrame()
    meshes_dir = out / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    by_vessel: Dict[str, Dict] = {}
    for f in files:
        pay = json.loads(f.read_text(encoding="utf-8"))
        r3 = pay.get("replay_3d", {})
        vid = str(pay.get("vessel_id") or "")
        base = normalize_vessel_id(vid or str(pay.get("vessel_base_id") or ""))
        if not base:
            base = normalize_vessel_id(str(pay.get("session_key", "")).split("__")[-1]) or f.stem
        pred = np.asarray(r3.get("pred_pos_mm") or [], np.float32)
        gt = np.asarray(r3.get("gt_pos_mm") or [], np.float32)
        if pred.size == 0 or gt.size == 0:
            log(f"[skip] {f.name}: no trajectory")
            continue
        n = min(len(pred), len(gt))
        pred, gt = pred[:n], gt[:n]
        take = lambda k: np.asarray(r3.get(k) or [], np.float32)[:n]
        head, eye, hfwd = take("head_pos_mm"), take("eye_orig_mm"), take("head_fwd")
        gt_head = take("gt_head_mm")
        fix, gfix, onset = take("pred_fix_prob"), take("gt_fix"), take("pred_onset_prob")
        ctx = np.asarray(r3.get("ctx_pos_mm") or [], np.float32)
        hz = float(pay.get("target_hz") or 30.0)
        steps = pay.get("steps") or []
        if steps and "miss" in steps[0]:
            miss = np.asarray([s.get("miss", 0.0) for s in steps], np.float32)[:n]
        else:
            miss = np.asarray(r3.get("miss") or [], np.float32)[:n]
        if len(miss) < n:
            miss = np.pad(miss, (0, n - len(miss)),
                          constant_values=float(pay.get("metrics", {}).get("miss_rate", 0.0)))
        gaze_path = ""
        if len(mdf) and "vessel_base_id" in mdf.columns:
            row = mdf[mdf["vessel_base_id"].astype(str).map(normalize_vessel_id) == base]
            if len(row):
                gaze_path = str(row.iloc[0].get("raw_gaze_path", ""))
        mp = resolve_mesh(cfg, vid or base, base, gaze_path, mesh_dir)
        if mp is None:
            log(f"[skip] {base}: source mesh not found")
            continue
        mesh = export_mesh(mp, base, meshes_dir)
        C = np.asarray(mesh["meshCenter"], np.float32)
        gt_eye = np.asarray(r3.get("gt_eye_orig_mm") or [], np.float32)[:n]
        if len(gt_eye) != n and len(gt_head) == n and len(eye) == n and len(head) == n:
            gt_eye = gt_head + (eye - head)
        texts = [{"start": float(t.get("timestamp_sec", 0)), "end": float(t.get("end_sec", 0)),
                  "text": str(t.get("text", "")), "trigger": str(t.get("trigger", "")),
                  "onset_prob": t.get("onset_prob"), "prefix_frames": t.get("prefix_frames"),
                  "resampler": str(t.get("text_resampler", "")), "flow": str(t.get("text_flow", ""))}
                 for t in (pay.get("text_head", {}).get("generated_texts_with_ts") or [])]
        item = _finish_item(
            {"id": base, "label": f"{base} · {pay.get('artifact_type','artifact')}",
             "session_key": pay.get("session_key", ""), "artifact_type": pay.get("artifact_type", ""),
             "phase": pay.get("phase"), "stage": pay.get("stage"), "epoch": pay.get("best_epoch")},
            mesh, _rel(pred, C), _rel(gt, C), _rel(head, C), hfwd, _rel(eye, C), _rel(ctx, C),
            _rel(gt_head, C), _rel(gt_eye, C), fix, gfix, onset, miss, hz, texts,
            pay.get("loss_components") or {}, pay.get("loss", 0.0),
            pay.get("rollout_backend", "raycast_flow_matching"),
            pay.get("text_source", "resampler"), {"source_bundle": bundle.name})
        item["onset_config"] = pay.get("onset_config", {})
        item["text_contract"] = pay.get("text_contract", {})
        prev = by_vessel.get(base)
        if prev is None or item["metrics"].get("fde_050", 1e9) < prev["metrics"].get("fde_050", 1e9):
            by_vessel[base] = item
    items = []
    for base, item in sorted(by_vessel.items()):
        write_json(out / "items" / f"{base}.json", item)
        items.append({"id": base, "label": item["label"], "file": f"items/{base}.json",
                      "meshFile": item["meshFile"], "n_steps": item["n_steps"],
                      "duration_sec": item["duration_sec"], "metrics": item["metrics"]})
        m = item["metrics"]
        log(f"[item] {base}: {item['n_steps']} steps · FDE0.5 {m.get('fde_050',0):.1f}mm "
            f"· miss {m['miss_rate']*100:.1f}% · travel {m['head_travel_ratio']:.2f}")
    return items, src_meta


# ---------------------------------------------------------- mode B: checkpoint
def from_checkpoint(ckpt: Path, cfg, out: Path, mesh_dir, steps: int, split_by: str,
                    n_objects: int, text_source: str, context_sec: float):
    import torch
    from models.sequence_dataset import build_dataset_splits, collate_gaze_windows, strip_speech_conditioning
    from models.trajectory_jepa_text import compute_jepa_text_losses
    from training.eval_horizons import (
        load_embedder_for_checkpoint, load_model_from_checkpoint, make_dataset,
    )
    lw = {k: v for k, v in A_WEIGHTS.items() if k != "text_weight"}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model_from_checkpoint(ckpt, dev)
    bb = getattr(model, "backbone", model)
    bb.origin_teacher_prob = 0.0
    has_text = hasattr(model, "text_head")
    hp = dict(ck["hparams"])
    hz = float(cfg.target_hz)
    emb = load_embedder_for_checkpoint(hp, cfg.processed_root / "utterance_emb_cache")
    splits = build_dataset_splits(cfg, split_by, verbose=False)
    pool = splits["test"] + splits["val_spoken"] + splits["train"]
    by_obj: Dict[str, Any] = {}
    for r in pool:
        k = r["vessel_base_id"]
        if k not in by_obj or (r["has_utterances"] and not by_obj[k]["has_utterances"]):
            by_obj[k] = r
    chosen = list(by_obj.values())[:n_objects]
    meshes_dir = out / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    log(f"[checkpoint] {len(chosen)} objects on {dev} · phase={ck.get('phase')}")
    items = []
    with torch.no_grad():
        for i, rec in enumerate(chosen):
            base = rec["vessel_base_id"]
            mp = resolve_mesh(cfg, rec.get("vessel_id", base), base, rec.get("raw_gaze_path", ""), mesh_dir)
            if mp is None:
                log(f"[skip] {base}: mesh not found")
                continue
            mesh = export_mesh(mp, base, meshes_dir)
            C = np.asarray(mesh["meshCenter"], np.float32)
            ds = make_dataset([rec], emb, cfg, "trajectory", 0.5, 0.5, False, 0.0, 42,
                              cfg.hololens_2_spatial_error_mm, context_sec=context_sec,
                              yaw_prob=0.0, window_jitter=False)
            wi = len(ds) // 2
            si, s0 = ds.window_index[wi]
            sess = ds.sessions[si]
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in
                     strip_speech_conditioning(collate_gaze_windows([ds[wi]])).items()}
            fwd = model(batch) if has_text else bb(batch)
            if "text_loss" not in fwd:
                z = torch.zeros((), device=dev)
                fwd.update(text_loss=z, text_flow_loss=z.clone())
            lt, lm = compute_jepa_text_losses(fwd, batch, dt=1.0 / hz, text_weight=0.0, **lw)
            loss_total = round(float(lt), 5)
            loss_comp = {k: round(float(v), 5) for k, v in lm.items()}
            if has_text:
                roll = model.rollout_autoregressive(batch, steps=steps, dt=1.0 / hz,
                                                    generate_text=True, n_flow_steps=16,
                                                    seed=42 + i, feedback=True,
                                                    text_source=text_source, text_trigger="onset")
            else:
                roll = bb.rollout_autoregressive(batch, steps=steps, dt=1.0 / hz,
                                                 n_flow_steps=16, seed=42 + i, feedback=True)
                roll.setdefault("generated_texts_with_ts", [])
            r_mm = float(batch["vessel_radius_mm"][0].item())
            c_mm = batch["bbox_center"][0].detach().cpu().numpy()
            to_mm = lambda t: t[0].detach().float().cpu().numpy() * r_mm + c_mm
            up = lambda a: apply_up_axis_transform(np.asarray(a, np.float32), upright_z_up=True)
            pred = up(to_mm(roll["gaze_hit_norm"]))
            head = up(to_mm(roll["head_pos_norm"]))
            hfwd = up(roll["head_fwd"][0].detach().float().cpu().numpy())
            eye = up(to_mm(roll["eye_orig_norm"])) if "eye_orig_norm" in roll else head
            fix = torch.sigmoid(roll["fix_logits"])[0].detach().float().cpu().numpy()
            onset = roll["onset_probs"][0].detach().float().cpu().numpy()
            miss = roll["miss_prob"][0, :, 0].detach().float().cpu().numpy()
            ck0 = batch["ctx_kin"][0].detach().cpu().numpy()
            ctx = up(ck0[:, :3] * r_mm + c_mm)
            n = len(pred)
            gi = np.clip(s0 + ds.ctx_len + np.arange(n), 0, sess["n"] - 1)
            gt = up(sess["pos_mm"][gi])
            gt_head = up(sess["kin_full"][gi, 18:21] * r_mm + c_mm)
            gt_eye = up(sess["kin_full"][gi, 12:15] * r_mm + c_mm)
            gfix = sess["is_fixation"][gi, 0]
            texts = [{"start": float(t["timestamp_sec"]), "end": float(t["end_sec"]),
                      "text": str(t.get("text", "")), "trigger": str(t.get("trigger", "")),
                      "onset_prob": t.get("onset_prob"), "prefix_frames": t.get("prefix_frames"),
                      "resampler": str(t.get("text_resampler", "")), "flow": str(t.get("text_flow", ""))}
                     for t in roll.get("generated_texts_with_ts", [])]
            item = _finish_item(
                {"id": base, "label": f"{base} · {rec.get('artifact_type','artifact')}",
                 "session_key": rec["session_key"], "artifact_type": rec.get("artifact_type", ""),
                 "phase": ck.get("phase"), "stage": ck.get("stage"), "epoch": ck.get("epoch")},
                mesh, _rel(pred, C), _rel(gt, C), _rel(head, C), hfwd, _rel(eye, C), _rel(ctx, C),
                _rel(gt_head, C), _rel(gt_eye, C), fix, gfix, onset, miss, hz, texts,
                loss_comp, loss_total, roll.get("rollout_backend", "raycast_flow_matching"),
                text_source, {"source_checkpoint": str(ckpt)})
            write_json(out / "items" / f"{base}.json", item)
            m = item["metrics"]
            items.append({"id": base, "label": item["label"], "file": f"items/{base}.json",
                          "meshFile": item["meshFile"], "n_steps": item["n_steps"],
                          "duration_sec": item["duration_sec"], "metrics": m})
            log(f"[item {i+1}/{len(chosen)}] {base}: FDE0.5 {m.get('fde_050',0):.1f}mm "
                f"· miss {m['miss_rate']*100:.1f}% · travel {m['head_travel_ratio']:.2f}")
    return items, {"checkpoint": str(ckpt), "model": "jepa_v2",
                   "phase": ck.get("phase"), "stage": ck.get("stage")}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build results_site/ for the v2.3 viewer.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bundle", type=Path)
    g.add_argument("--checkpoint", type=Path)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results_site")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--split_by", default="object", choices=["object", "utterance"])
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--num_objects", type=int, default=8)
    ap.add_argument("--context_sec", type=float, default=2.0)
    ap.add_argument("--text_source", default="resampler", choices=["resampler", "flow"])
    ap.add_argument("--mesh_dir", type=Path, default=None)
    ap.add_argument("--diagram_dir", type=Path, default=ROOT / "diagram_assets")
    ap.add_argument("--max_faces", type=int, default=0, help="IGNORED — full resolution required.")
    args = ap.parse_args()
    if args.max_faces:
        log("[note] --max_faces ignored: the texture atlas needs every triangle.")

    cfg = KinematicsConfig(dataset_version=args.version)
    out = args.out_dir
    if out.exists():
        shutil.rmtree(out)
    (out / "items").mkdir(parents=True)
    (out / "meshes").mkdir(parents=True)

    if args.bundle:
        items, src = from_bundle(args.bundle, cfg, out, args.mesh_dir)
    else:
        items, src = from_checkpoint(args.checkpoint, cfg, out, args.mesh_dir, args.steps,
                                     args.split_by, args.num_objects, args.text_source,
                                     args.context_sec)
    if not items:
        raise RuntimeError("No items produced — check mesh paths and input data.")

    diagrams = copy_diagrams(args.diagram_dir, out, [i["id"] for i in items])
    agg = lambda k: round(float(np.mean([i["metrics"].get(k, 0) for i in items])), 4)
    manifest = {
        "site_version": "4.0", "model_api": "jepa_v2.3",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_version": args.version, "model": src.get("model", "jepa_v2"),
        "phase": src.get("phase"), "stage": src.get("stage"),
        "checkpoint": src.get("checkpoint", ""),
        "source_bundle": src.get("bundle_dir", str(args.bundle) if args.bundle else ""),
        "mesh_exporter": "scripts/build_visitor_site.py::_export_vessel_mesh",
        "upright_z_up": True, "full_mesh": True, "centre_relative": True,
        "n_items": len(items), "items": items,
        "model_constants": MODEL_CONSTANTS,
        "stage_config": STAGE_CONFIG,
        "instruction_ja": INSTRUCTION_JA,
        "loss_weights": {k: v for k, v in A_WEIGHTS.items()},
        "diagrams": diagrams,
        "aggregate": {"fde_050_mm": agg("fde_050"), "ade_mm": agg("ade"),
                      "miss_rate": agg("miss_rate"), "head_travel_ratio": agg("head_travel_ratio"),
                      "path_ratio": agg("path_ratio"), "min_view_mm": agg("min_view_mm")},
    }
    write_json(out / "manifest.json", manifest)
    mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    log(f"\n[done] {len(items)} items · {mb:.1f} MB · {out}")
    log(f"       FDE0.5 {manifest['aggregate']['fde_050_mm']}mm · "
        f"miss {manifest['aggregate']['miss_rate']*100:.1f}% · "
        f"travel {manifest['aggregate']['head_travel_ratio']:.2f}")


if __name__ == "__main__":
    main()