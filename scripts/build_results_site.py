"""Build results_site/ for results.html — full triangle meshes + projected model outputs.

Two modes:
  A) from an existing replay bundle (fast, no GPU):
     uv run python scripts/build_results_site.py --bundle replay_bundles/verify_20261205_194355 --out_dir results_site
  B) straight from a checkpoint (runs the rollout):
     uv run python scripts/build_results_site.py --checkpoint replay_bundles/20261205_145545/checkpoints/jepa_text__with_dropout_best.pt --out_dir results_site

Output:
  results_site/
    manifest.json
    items/<vessel>.json   full mesh (verts/faces/colors) + pred/gt/head/eye tracks +
                          fixation, miss, error, speed, commentary, metrics, losses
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

from config import KinematicsConfig                        # noqa: E402
from dashboard.geometry_view import apply_up_axis_transform  # noqa: E402
from processing.geometry_align import resolve_mesh_path     # noqa: E402
from processing.metadata import normalize_vessel_id         # noqa: E402

MESH_CACHE: Dict[str, Dict[str, Any]] = {}
_EXPORTER = None


def log(m: str) -> None:
    print(m, flush=True)


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


# --------------------------------------------------------------- reuse the gallery
def _gallery_exporter():
    """Load scripts/build_visitor_site.py and return its _export_vessel_mesh."""
    global _EXPORTER
    if _EXPORTER is None:
        p = ROOT / "scripts" / "build_visitor_site.py"
        if not p.is_file():
            raise FileNotFoundError(f"Working exporter missing: {p}")
        spec = importlib.util.spec_from_file_location("_visitor_site_builder", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)          # errors propagate — no silent fallback
        _EXPORTER = mod._export_vessel_mesh
        log("[mesh] reusing scripts/build_visitor_site.py::_export_vessel_mesh")
    return _EXPORTER


def export_mesh(mesh_path: Path, base: str, meshes_dir: Path) -> Dict[str, Any]:
    """Identical bytes to visitor_site/meshes/*.json. Cached per artifact."""
    if base in MESH_CACHE:
        return MESH_CACHE[base]
    safe = "".join(ch if ch.isalnum() else "_" for ch in base)
    out_json = meshes_dir / f"{safe}.json"
    _gallery_exporter()(mesh_path, out_json)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    payload["_file"] = f"meshes/{safe}.json"
    MESH_CACHE[base] = payload
    log(f"[mesh] {base}: {len(payload['verts']):,} verts / {len(payload['faces']):,} faces "
        f"· texture={'yes' if payload.get('texPngB64') else 'no'}")
    return payload


def resolve_mesh(cfg: KinematicsConfig, vessel_id: str, base: str,
                 raw_gaze_path: str = "", mesh_dir: Optional[Path] = None) -> Optional[Path]:
    root = Path(mesh_dir) if mesh_dir else cfg.raw_mesh_dir
    p = resolve_mesh_path(root, str(vessel_id), str(base), raw_gaze_path=str(raw_gaze_path or ""))
    return p if (p and Path(p).exists()) else None


# ------------------------------------------------------------------------ tracks
def derive_tracks(pred, gt, hz, miss, fix) -> Dict[str, List]:
    n = len(pred)
    err = np.linalg.norm(pred - gt, axis=1)
    dp = np.diff(pred, axis=0, prepend=pred[:1]) * hz
    dg = np.diff(gt, axis=0, prepend=gt[:1]) * hz
    return {
        "err": err.round(3).tolist(),
        "speed": np.linalg.norm(dp, axis=1).round(2).tolist(),
        "gtspeed": np.linalg.norm(dg, axis=1).round(2).tolist(),
        "miss": (miss if miss is not None else np.zeros(n)).round(4).tolist(),
        "fix_prob": (fix if fix is not None else np.full(n, 0.5)).round(4).tolist(),
    }


def horizon_metrics(pred, gt, fix, gt_fix, hz) -> Dict[str, float]:
    err = np.linalg.norm(pred - gt, axis=1)
    out: Dict[str, float] = {}
    for h in (0.25, 0.5, 1.0):
        k = int(min(len(err), max(1, round(h * hz))))
        out[f"ade_{h:.2f}s_mm"] = round(float(err[:k].mean()), 3)
        out[f"fde_{h:.2f}s_mm"] = round(float(err[k - 1]), 3)
        if fix is not None and gt_fix is not None:
            p = fix[:k] >= 0.5
            g = gt_fix[:k] >= 0.5
            tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
            den = 2 * tp + fp + fn
            out[f"fix_f1_{h:.2f}s"] = round(2 * tp / den, 4) if den else 1.0
    out["ade"] = round(float(err.mean()), 3)
    out["fde_050"] = out.get("fde_0.50s_mm", 0.0)
    return out


def _rel(a: Any, center: np.ndarray) -> np.ndarray:
    """Absolute upright mm -> mesh-centre-relative (same frame as gallery verts)."""
    a = np.asarray(a, np.float32)
    return a - center if a.size else a


def _finish_item(meta: Dict[str, Any], mesh: Dict[str, Any],
                 pred, gt, head, hfwd, eye, ctx, fix, gfix, miss,
                 hz: float, texts: List[Dict[str, Any]],
                 loss: Dict[str, Any], loss_total: float,
                 backend: str, text_source: str, origin: Dict[str, str]) -> Dict[str, Any]:
    """All tracks are already centre-relative here. No snapping, no lifting."""
    center = np.asarray(mesh["meshCenter"], np.float32)
    n = len(pred)
    metrics = horizon_metrics(pred, gt, fix if len(fix) == n else None,
                              gfix if len(gfix) == n else None, hz)
    metrics["miss_rate"] = float(np.mean(miss)) if n else 0.0
    metrics["gaze_path"] = float(np.linalg.norm(np.diff(pred, axis=0), axis=1).sum()) if n > 1 else 0.0
    metrics["head_path"] = float(np.linalg.norm(np.diff(head, axis=0), axis=1).sum()) if len(head) == n and n > 1 else 0.0
    return {
        **meta,
        "hz": hz, "n_steps": n, "duration_sec": round((n - 1) / hz, 3),
        "meshFile": mesh["_file"],
        "meshCenter": mesh["meshCenter"],
        "meshRadius": mesh["meshRadius"],
        "pred": np.round(pred, 2).tolist(),
        "gt": np.round(gt, 2).tolist(),
        "head": np.round(head, 2).tolist() if len(head) == n else [],
        "head_fwd": np.round(hfwd, 4).tolist() if len(hfwd) == n else [],
        "eye": np.round(eye, 2).tolist() if len(eye) == n else [],
        "ctx": np.round(ctx, 2).tolist(),
        "gt_fix": np.asarray(gfix, np.float32).round(3).tolist() if len(gfix) == n else [],
        **derive_tracks(pred, gt, hz, miss, fix if len(fix) == n else None),
        "texts": texts, "metrics": metrics,
        "loss": loss or {}, "loss_total": loss_total,
        "rollout_backend": backend, "text_source": text_source,
        **origin,
    }


# ------------------------------------------------------------------ mode A: bundle
def from_bundle(bundle: Path, cfg: KinematicsConfig, out: Path,
                mesh_dir: Optional[Path]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rdir = bundle / "replays"
    files = sorted(rdir.glob("*__item_*.json")) or sorted(rdir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No replay JSONs in {rdir}")
    src_meta = {}
    if (bundle / "manifest.json").is_file():
        src_meta = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    mdf = pd.read_parquet(cfg.manifest_path) if cfg.manifest_path.exists() else pd.DataFrame()
    meshes_dir = out / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    by_vessel: Dict[str, Dict[str, Any]] = {}

    for f in files:
        pay = json.loads(f.read_text(encoding="utf-8"))
        r3 = pay.get("replay_3d", {})
        vid = str(pay.get("vessel_id") or "")
        base = normalize_vessel_id(vid or str(pay.get("vessel_base_id") or ""))
        if not base:
            sk = str(pay.get("session_key", ""))
            base = normalize_vessel_id(sk.split("__")[0]) if sk else f.stem
        pred = np.asarray(r3.get("pred_pos_mm") or [], np.float32)
        gt = np.asarray(r3.get("gt_pos_mm") or [], np.float32)
        if pred.size == 0 or gt.size == 0:
            log(f"[skip] {f.name}: no trajectory")
            continue
        n = min(len(pred), len(gt))
        pred, gt = pred[:n], gt[:n]
        head = np.asarray(r3.get("head_pos_mm") or [], np.float32)[:n]
        eye = np.asarray(r3.get("eye_orig_mm") or [], np.float32)[:n]
        hfwd = np.asarray(r3.get("head_fwd") or [], np.float32)[:n]
        fix = np.asarray(r3.get("pred_fix_prob") or [], np.float32)[:n]
        gfix = np.asarray(r3.get("gt_fix") or [], np.float32)[:n]
        ctx = np.asarray(r3.get("ctx_pos_mm") or [], np.float32)
        hz = float(pay.get("target_hz") or 30.0)
        steps = pay.get("steps") or []
        miss = (np.asarray([s.get("miss", 0.0) for s in steps], np.float32)
                if steps and "miss" in steps[0]
                else np.full(n, float(pay.get("metrics", {}).get("miss_rate", 0.0)), np.float32))
        miss = miss[:n] if len(miss) >= n else np.pad(miss, (0, n - len(miss)))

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

        texts = [{"start": float(t.get("timestamp_sec", 0)), "end": float(t.get("end_sec", 0)),
                  "text": str(t.get("text", "")),
                  "resampler": str(t.get("text_resampler", "")),
                  "flow": str(t.get("text_flow", ""))}
                 for t in (pay.get("text_head", {}).get("generated_texts_with_ts") or [])]

        item = _finish_item(
            {"id": base, "label": f"{base} · {pay.get('artifact_type','artifact')}",
             "session_key": pay.get("session_key", ""), "artifact_type": pay.get("artifact_type", "")},
            mesh, _rel(pred, C), _rel(gt, C), _rel(head, C), hfwd, _rel(eye, C), _rel(ctx, C),
            fix, gfix, miss, hz, texts,
            pay.get("loss_components") or {}, pay.get("loss", 0.0),
            pay.get("rollout_backend", "raycast_flow_matching"),
            pay.get("text_source", "resampler"), {"source_bundle": bundle.name})
        prev = by_vessel.get(base)
        if prev is None or item["metrics"].get("fde_050", 1e9) < prev["metrics"].get("fde_050", 1e9):
            by_vessel[base] = item

    items = []
    for base, item in sorted(by_vessel.items()):
        write_json(out / "items" / f"{base}.json", item)
        items.append({"id": base, "label": item["label"], "file": f"items/{base}.json",
                      "meshFile": item["meshFile"], "n_steps": item["n_steps"],
                      "duration_sec": item["duration_sec"], "metrics": item["metrics"]})
        log(f"[item] {base}: {item['n_steps']} steps · FDE0.5 {item['metrics'].get('fde_050',0):.1f} mm "
            f"· miss {item['metrics']['miss_rate']*100:.1f}%")
    return items, src_meta


# -------------------------------------------------------------- mode B: checkpoint
def from_checkpoint(ckpt: Path, cfg: KinematicsConfig, out: Path, mesh_dir: Optional[Path],
                    steps: int, split_by: str, n_objects: int, text_source: str):
    import torch
    from models.sequence_dataset import (
        JomonGazeSequenceDataset, build_dataset_splits, collate_gaze_windows, strip_speech_conditioning,
    )
    try:
        from models.sequence_dataset import GLOBAL_PTS, FOVEAL_PTS
    except ImportError:
        GLOBAL_PTS, FOVEAL_PTS = 128, 896
    from models.trajectory_jepa_text import compute_jepa_text_losses
    from training.eval_horizons import load_checkpoint_strict, load_speech_embedder

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lit = load_checkpoint_strict(ckpt)
    model = lit.model.to(dev).eval()
    hz = float(cfg.target_hz)
    emb = load_speech_embedder(dict(lit.hparams), cfg.processed_root / "utterance_emb_cache")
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
    log(f"[checkpoint] {len(chosen)} objects on {dev}")

    items = []
    with torch.no_grad():
        for i, rec in enumerate(chosen):
            base = rec["vessel_base_id"]
            mp = resolve_mesh(cfg, rec.get("vessel_id", base), base,
                              rec.get("raw_gaze_path", ""), mesh_dir)
            if mp is None:
                log(f"[skip] {base}: mesh not found")
                continue
            mesh = export_mesh(mp, base, meshes_dir)
            C = np.asarray(mesh["meshCenter"], np.float32)

            ds = JomonGazeSequenceDataset([rec], emb, target_hz=hz, context_sec=1.0, horizon_sec=0.5,
                                          stride_sec=0.5, global_pts=GLOBAL_PTS, foveal_pts=FOVEAL_PTS,
                                          spatial_sigma_mm=cfg.hololens_2_spatial_error_mm,
                                          speech_dropout_prob=0.0, is_train=False)
            wi = len(ds) // 2
            batch = strip_speech_conditioning(collate_gaze_windows([ds[wi]]))
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            si, s0 = ds.window_index[wi]
            t0 = float(ds.sessions[si]["timestamp"][s0 + ds.ctx_len])

            fwd = model(batch)
            try:
                lt, lm = compute_jepa_text_losses(fwd, batch)
                loss_total = round(float(lt.item()), 5)
                loss_comp = {k: round(float(v.item()), 5) for k, v in lm.items()}
            except Exception as e:
                log(f"    [loss] {e}")
                loss_total, loss_comp = 0.0, {}

            roll = model.rollout_autoregressive(batch, steps=steps, dt=1.0 / hz, generate_text=True,
                                                chunk_sec=5.0, max_new_tokens=24, seed=42 + i,
                                                text_source=text_source)
            r_mm = float(batch["vessel_radius_mm"][0].item())
            c_mm = batch["bbox_center"][0].detach().cpu().numpy()
            to_mm = lambda t: t[0].detach().float().cpu().numpy() * r_mm + c_mm
            up = lambda a: apply_up_axis_transform(np.asarray(a, np.float32), upright_z_up=True)

            pred = up(to_mm(roll["snapped_pos_norm"]))
            head = up(to_mm(roll["head_pos_norm"]))
            hfwd = up(roll["head_fwd"][0].detach().float().cpu().numpy())
            fix = torch.sigmoid(roll["fix_logits"])[0].detach().float().cpu().numpy()
            mp_t = roll.get("miss_prob")
            miss = ((mp_t[0, :, 0] if mp_t.dim() == 3 else mp_t[0]).detach().float().cpu().numpy()
                    if mp_t is not None else np.zeros(len(pred), np.float32))
            ck0 = batch["ctx_kin"][0].detach().cpu().numpy()
            offset = ck0[-1, 12:15] - ck0[-1, 18:21]
            eye = up((roll["head_pos_norm"][0].detach().float().cpu().numpy() + offset) * r_mm + c_mm)
            ctx = up(ck0[:, :3] * r_mm + c_mm)

            df = pd.read_parquet(rec["traj_parquet_path"])
            xc = "proj_x" if "proj_x" in df.columns else "x_smooth"
            yc = "proj_y" if "proj_y" in df.columns else "y_smooth"
            zc = "proj_z" if "proj_z" in df.columns else "z_smooth"
            ts = df["timestamp"].to_numpy(np.float32)
            pts = df[[xc, yc, zc]].to_numpy(np.float32)
            gfix = (df["is_fixation"].to_numpy(np.float32) if "is_fixation" in df.columns
                    else np.zeros(len(df), np.float32))
            sidx = int(np.argmin(np.abs(ts - t0)))
            grid = ts[sidx] + np.arange(len(pred), dtype=np.float32) / hz
            gi = np.clip(np.searchsorted(ts, grid), 0, len(pts) - 1)
            gt = up(pts[gi]); gfix_s = gfix[gi]

            texts = [{"start": float(t["timestamp_sec"]), "end": float(t["end_sec"]),
                      "text": str(t.get("text", "")), "resampler": str(t.get("text_resampler", "")),
                      "flow": str(t.get("text_flow", ""))}
                     for t in roll.get("generated_texts_with_ts", [])]

            item = _finish_item(
                {"id": base, "label": f"{base} · {rec.get('artifact_type','artifact')}",
                 "session_key": rec["session_key"], "artifact_type": rec.get("artifact_type", "")},
                mesh, _rel(pred, C), _rel(gt, C), _rel(head, C), hfwd, _rel(eye, C), _rel(ctx, C),
                fix, gfix_s, miss, hz, texts, loss_comp, loss_total,
                roll.get("rollout_backend", "raycast_flow_matching"), text_source,
                {"source_checkpoint": str(ckpt)})
            write_json(out / "items" / f"{base}.json", item)
            items.append({"id": base, "label": item["label"], "file": f"items/{base}.json",
                          "meshFile": item["meshFile"], "n_steps": item["n_steps"],
                          "duration_sec": item["duration_sec"], "metrics": item["metrics"]})
            log(f"[item {i+1}/{len(chosen)}] {base}: FDE0.5 {item['metrics'].get('fde_050',0):.1f} mm "
                f"· miss {item['metrics']['miss_rate']*100:.1f}%")
    return items, {"checkpoint": str(ckpt), "model": "jepa_text"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build results_site/ using the gallery mesh exporter.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bundle", type=Path)
    g.add_argument("--checkpoint", type=Path)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results_site")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--split_by", default="object", choices=["object", "utterance"])
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--num_objects", type=int, default=8)
    ap.add_argument("--text_source", default="resampler", choices=["resampler", "flow"])
    ap.add_argument("--mesh_dir", type=Path, default=None)
    ap.add_argument("--max_faces", type=int, default=0,
                    help="IGNORED — the gallery exporter always keeps every triangle.")
    args = ap.parse_args()
    if args.max_faces:
        log("[note] --max_faces ignored: full resolution is required for the texture atlas to align.")

    cfg = KinematicsConfig(dataset_version=args.version)
    out = args.out_dir
    if out.exists():
        shutil.rmtree(out)
    (out / "items").mkdir(parents=True)
    (out / "meshes").mkdir(parents=True)

    if args.bundle:
        items, src = from_bundle(args.bundle, cfg, out, args.mesh_dir)
    else:
        items, src = from_checkpoint(args.checkpoint, cfg, out, args.mesh_dir,
                                     args.steps, args.split_by, args.num_objects, args.text_source)
    if not items:
        raise RuntimeError("No items produced — check mesh paths and input data.")

    manifest = {
        "site_version": "2.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_version": args.version,
        "model": src.get("model", "jepa_text"),
        "checkpoint": src.get("checkpoint", ""),
        "source_bundle": src.get("bundle_dir", str(args.bundle) if args.bundle else ""),
        "mesh_exporter": "scripts/build_visitor_site.py::_export_vessel_mesh",
        "upright_z_up": True, "full_mesh": True, "centre_relative": True,
        "n_items": len(items), "items": items,
        "aggregate": {
            "fde_050_mm": round(float(np.mean([i["metrics"].get("fde_050", 0) for i in items])), 3),
            "ade_mm": round(float(np.mean([i["metrics"].get("ade", 0) for i in items])), 3),
            "miss_rate": round(float(np.mean([i["metrics"].get("miss_rate", 0) for i in items])), 4),
        },
    }
    write_json(out / "manifest.json", manifest)
    mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    log(f"\n[done] {len(items)} items · {mb:.1f} MB · {out}")
    log(f"       mean FDE0.5 {manifest['aggregate']['fde_050_mm']} mm · "
        f"miss {manifest['aggregate']['miss_rate']*100:.1f}%")


if __name__ == "__main__":
    main()