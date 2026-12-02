import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*Passing `repetition_penalty` with `inputs_embeds` and without `input_ids`.*",
    category=UserWarning,
)

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = (
    Path(__file__).resolve().parent.parent
    if Path(__file__).resolve().parent.name == "scripts"
    else Path(__file__).resolve().parent
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_model_no_fallback(checkpoint: Path, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    hparams: Dict[str, Any] = {}

    if isinstance(ckpt, dict):
        hparams = dict(ckpt.get("hyper_parameters") or {})
        if "state_dict" in ckpt:
            from training.train_jepa import GazeTrajectoryLightningModule

            lit = GazeTrajectoryLightningModule(**hparams)
            missing, unexpected = lit.load_state_dict(ckpt["state_dict"], strict=False)
            if missing or unexpected:
                print(f"[load_state_dict] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
            return lit.model.to(device).eval(), hparams
        if "model_state_dict" in ckpt:
            from training.train_jepa import build_model_from_name

            m = build_model_from_name(
                model_name=hparams.get("model_name", "jepa_text"),
                ctx_input_dim=int(hparams.get("ctx_input_dim", 27)),
                speech_dim=int(hparams.get("speech_dim", 64)),
                context_len=int(hparams.get("context_len", 30)),
                horizon_len=int(hparams.get("horizon_len", 15)),
                d_model=int(hparams.get("d_model", 64)),
                n_heads=int(hparams.get("n_heads", 4)),
                dropout=float(hparams.get("dropout", 0.1)),
                ema_decay=float(hparams.get("ema_decay", 0.996)),
                ptv3_backbone=str(hparams.get("ptv3_backbone", "ptv3_sonata")),
                use_ptv3=bool(hparams.get("use_ptv3", True)),
                slm_model_name=str(hparams.get("slm_model_name", "Qwen/Qwen2.5-1.5B-Instruct")),
                slm_use_lora=bool(hparams.get("slm_use_lora", True)),
            )
            m.load_state_dict(ckpt["model_state_dict"], strict=False)
            return m.to(device).eval(), hparams

    from training.train_jepa import GazeTrajectoryLightningModule

    lit = GazeTrajectoryLightningModule.load_from_checkpoint(str(checkpoint), map_location="cpu")
    return lit.model.to(device).eval(), dict(lit.hparams)


def _discover_pottery_meshes(repo_root: Path, max_count: int = 8) -> List[Path]:
    candidates: List[Path] = []
    search_roots = [
        repo_root / "data",
        repo_root / "models",
        Path("data"),
        Path("models"),
    ]
    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for ext in ("*.obj", "*.ply", "*.stl", "*.glb"):
            for p in sorted(root.rglob(ext)):
                rp = p.resolve()
                if rp in seen or "dogu" in str(rp).lower():
                    continue
                seen.add(rp)
                candidates.append(rp)
                if len(candidates) >= max_count:
                    return candidates
    return candidates


def _resolve_pottery_id(item_idx: int, mesh_path: Optional[Path]) -> str:
    if mesh_path is not None:
        return mesh_path.stem
    return f"pottery_{item_idx + 1}"


def _sample_surface_points_mm(
    mesh_path: Optional[Path],
    item_idx: int,
    num_pts: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    if mesh_path is not None and mesh_path.is_file():
        from processing.geometry_align import load_triangle_mesh_o3d

        mesh = load_triangle_mesh_o3d(mesh_path)
        mesh.compute_vertex_normals()
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        vcolors = (
            np.clip(np.asarray(mesh.vertex_colors, dtype=np.float32), 0.0, 1.0)
            if mesh.has_vertex_colors()
            else np.full_like(verts, 0.5, dtype=np.float32)
        )
        if len(verts) > 0:
            rng = np.random.default_rng(1000 + item_idx)
            idx = rng.choice(len(verts), size=num_pts, replace=(len(verts) < num_pts))
            pts = verts[idx].astype(np.float32)
            norms = normals[idx].astype(np.float32) if len(normals) == len(verts) else np.zeros_like(pts)
            cols = vcolors[idx].astype(np.float32) if len(vcolors) == len(verts) else np.full_like(pts, 0.5)
            radius = max(float(np.max(np.linalg.norm(pts, axis=-1))), 1.0)
            return pts, norms, cols, radius

    rng = np.random.default_rng(1000 + item_idx)
    n_theta = 16
    n_phi = max(num_pts // n_theta, 8)
    theta_1d = np.linspace(0.15, np.pi - 0.15, n_theta, dtype=np.float32)
    phi_1d = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False, dtype=np.float32) + 0.35 * item_idx
    theta_g, phi_g = np.meshgrid(theta_1d, phi_1d, indexing="ij")
    theta = theta_g.reshape(-1)[:num_pts]
    phi = phi_g.reshape(-1)[:num_pts]
    if len(theta) < num_pts:
        pad = num_pts - len(theta)
        theta = np.concatenate([theta, rng.uniform(0.15, np.pi - 0.15, size=pad).astype(np.float32)])
        phi = np.concatenate([phi, rng.uniform(0.0, 2.0 * np.pi, size=pad).astype(np.float32)])

    r = 75.0 + 10.0 * (item_idx % 4)
    pts = np.stack(
        [
            r * np.sin(theta) * np.cos(phi),
            r * np.sin(theta) * np.sin(phi),
            r * np.cos(theta) + rng.normal(0.0, 0.5, size=num_pts).astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    norms = pts / (np.linalg.norm(pts, axis=-1, keepdims=True) + 1e-8)
    cols = np.full_like(pts, 0.5, dtype=np.float32)
    return pts, norms.astype(np.float32), cols, r


def _compute_gaze_bias(
    surf_pts_mm: np.ndarray,
    ctx_pos_mm: np.ndarray,
    spatial_sigma_mm: float = 15.0,
    decay_tau_steps: float = 10.0,
) -> np.ndarray:
    n_ctx = len(ctx_pos_mm)
    ages = np.arange(n_ctx - 1, -1, -1, dtype=np.float32)
    temporal_w = np.exp(-ages / max(decay_tau_steps, 1e-4)).astype(np.float32)
    diff = surf_pts_mm[:, None, :] - ctx_pos_mm[None, :, :]
    sq_dist = np.sum(diff ** 2, axis=-1)
    spatial_w = np.exp(-sq_dist / (2.0 * (spatial_sigma_mm ** 2)))
    intensity = spatial_w @ temporal_w
    return np.log(intensity + 1e-6).astype(np.float32)


def _build_pottery_batch(
    item_idx: int,
    pottery_id: str,
    mesh_path: Optional[Path],
    context_len: int,
    horizon_len: int,
    ctx_input_dim: int,
    speech_dim: int,
    device: torch.device,
) -> Dict[str, Any]:
    surf_pts, surf_norms, surf_cols, radius_mm = _sample_surface_points_mm(
        mesh_path=mesh_path, item_idx=item_idx, num_pts=128
    )
    t_ctx = np.linspace(0.0, 1.0, context_len, dtype=np.float32)
    ang = 1.6 + 0.25 * item_idx
    ctx_pos = np.stack(
        [
            0.45 * radius_mm * np.cos(ang * t_ctx + item_idx),
            0.45 * radius_mm * np.sin(ang * t_ctx + item_idx),
            0.15 * radius_mm * np.sin(2.1 * t_ctx + 0.5 * item_idx),
        ],
        axis=-1,
    ).astype(np.float32)

    ctx_x = np.zeros((1, context_len, ctx_input_dim), dtype=np.float32)
    ctx_x[0, :, :3] = ctx_pos / radius_mm

    fut_pos_norm = np.stack(
        [
            0.40 * np.cos(ang * (1.0 + np.linspace(0.0, 0.5, horizon_len)) + item_idx),
            0.40 * np.sin(ang * (1.0 + np.linspace(0.0, 0.5, horizon_len)) + item_idx),
            0.12 * np.cos(2.0 * np.linspace(0.0, 1.0, horizon_len) + item_idx),
        ],
        axis=-1,
    ).astype(np.float32)[None, :, :]

    surf_norm = (surf_pts / radius_mm).astype(np.float32)
    is_foveal = np.zeros((len(surf_pts), 1), dtype=np.float32)
    cloud_feats = np.concatenate([surf_norm, surf_norms, surf_cols, is_foveal], axis=-1).astype(np.float32)[
        None, :, :
    ]
    log_gaze_bias = _compute_gaze_bias(surf_pts, ctx_pos)[None, :]
    last_ctx_pos_norm = ctx_x[:, -1, :3].astype(np.float32)

    return {
        "pottery_id": pottery_id,
        "ctx_x": torch.from_numpy(ctx_x).to(device),
        "ctx_pos_mm": torch.from_numpy(ctx_pos[None, :, :]).to(device),
        "last_ctx_pos_norm": torch.from_numpy(last_ctx_pos_norm).to(device),
        "fut_pos_norm": torch.from_numpy(fut_pos_norm).to(device),
        "fut_pos_mm": torch.from_numpy(fut_pos_norm * radius_mm).to(device),
        "fut_fixation": torch.ones((1, horizon_len), dtype=torch.float32, device=device),
        "vessel_radius_mm": torch.tensor([radius_mm], dtype=torch.float32, device=device),
        "mesh_points_norm": torch.from_numpy(surf_norm[None, :, :]).to(device),
        "cloud_xyz": torch.from_numpy(surf_norm[None, :, :]).to(device),
        "cloud_normals": torch.from_numpy(surf_norms[None, :, :]).to(device),
        "cloud_feats": torch.from_numpy(cloud_feats).to(device),
        "log_gaze_bias": torch.from_numpy(log_gaze_bias).to(device),
        "global_pc_xyz": torch.from_numpy(surf_pts[None, :, :]).to(device),
        "foveal_pc_xyz": torch.from_numpy(surf_pts[None, :, :]).to(device),
        "speech_emb": torch.zeros((1, speech_dim), dtype=torch.float32, device=device),
    }


def _generate_texts_strict(model: torch.nn.Module, outputs: Dict[str, Any], batch: Dict[str, Any]) -> List[str]:
    texts: List[str] = []
    text_head = outputs.get("text_head") if isinstance(outputs, dict) else None
    if isinstance(text_head, dict):
        if isinstance(text_head.get("generated_texts"), list):
            texts.extend([str(t).strip() for t in text_head["generated_texts"] if str(t).strip()])
        if text_head.get("predicted_text"):
            pt = str(text_head["predicted_text"]).strip()
            if pt and pt not in texts:
                texts.insert(0, pt)

    if not texts and hasattr(model, "generate_predictions"):
        preds = model.generate_predictions(batch, max_new_tokens=48)
        if isinstance(preds, list):
            for p in preds:
                s = str(p).strip()
                if s and s not in texts:
                    texts.append(s)

    if not texts:
        raise RuntimeError("Model produced no generated text (strict no-fallback mode).")
    return texts


def _extract_traj_mm_strict(outputs: Dict[str, Any], batch: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    radius = float(batch["vessel_radius_mm"][0].item())
    if not isinstance(outputs, dict):
        raise RuntimeError("Model forward returned non-dict outputs (strict no-fallback mode).")

    for key in ("snapped_pos_norm", "pred_pos_norm", "pred_pos_mm"):
        val = outputs.get(key)
        if isinstance(val, torch.Tensor) and val.numel() > 0:
            arr = val[0].detach().to(torch.float32).cpu().numpy()
            if arr.ndim == 3:
                arr = arr[0]
            if key.endswith("_norm"):
                arr = arr * radius
            return arr, key

    raise RuntimeError("Model outputs missing trajectory tensor ('snapped_pos_norm', 'pred_pos_norm', or 'pred_pos_mm').")


def _dump_outputs_diagnostics(outputs: Dict[str, Any]) -> None:
    if not isinstance(outputs, dict):
        print(f"  [diag] outputs type={type(outputs).__name__}", flush=True)
        return
    print(f"  [diag] output keys={list(outputs.keys())}", flush=True)
    for k, v in outputs.items():
        if isinstance(v, torch.Tensor) and v.numel() > 0:
            vf = v.detach().to(torch.float32)
            std_str = f"{vf.std().item():.6g}" if vf.numel() > 1 else "n/a"
            print(
                f"  [diag] {k}: shape={tuple(v.shape)} min={vf.min().item():.6g} "
                f"max={vf.max().item():.6g} std={std_str}",
                flush=True,
            )


def verify_trajectory_moving(traj_mm: np.ndarray, min_total_disp_mm: float = 1e-3) -> Dict[str, Any]:
    arr = np.asarray(traj_mm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return {
            "is_moving": False,
            "num_steps": int(arr.shape[0]) if arr.ndim >= 1 else 0,
            "total_displacement_mm": 0.0,
            "path_length_mm": 0.0,
            "max_step_mm": 0.0,
            "moving_step_count": 0,
        }

    step_dists = np.linalg.norm(np.diff(arr, axis=0), axis=-1)
    total_disp = float(np.linalg.norm(arr[-1] - arr[0]))
    path_len = float(np.sum(step_dists))
    max_step = float(np.max(step_dists))
    moving_steps = int(np.sum(step_dists > 1e-6))

    return {
        "is_moving": bool(total_disp > min_total_disp_mm or path_len > min_total_disp_mm),
        "num_steps": int(arr.shape[0]),
        "total_displacement_mm": round(total_disp, 4),
        "path_length_mm": round(path_len, 4),
        "max_step_mm": round(max_step, 4),
        "moving_step_count": moving_steps,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strict no-fallback generation and trajectory motion verification for 8 pottery items."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num_pottery", type=int, default=8)
    parser.add_argument("--context_len", type=int, default=30)
    parser.add_argument("--horizon_len", type=int, default=15)
    parser.add_argument("--min_disp_mm", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, hparams = _load_model_no_fallback(args.checkpoint, device=device)

    ctx_len = int(hparams.get("context_len", args.context_len))
    hor_len = int(hparams.get("horizon_len", args.horizon_len))
    ctx_dim = int(hparams.get("ctx_input_dim", 27))
    speech_dim = int(hparams.get("speech_dim", 64))

    meshes = _discover_pottery_meshes(REPO_ROOT, max_count=args.num_pottery)
    pottery_slots: List[Optional[Path]] = list(meshes)
    while len(pottery_slots) < args.num_pottery:
        pottery_slots.append(None)

    sep_line = "-" * 72
    for idx in range(args.num_pottery):
        m_path = pottery_slots[idx]
        pottery_id = _resolve_pottery_id(idx, m_path)
        source_str = str(m_path) if m_path is not None else "synthetic_surface"
        batch = _build_pottery_batch(
            item_idx=idx,
            pottery_id=pottery_id,
            mesh_path=m_path,
            context_len=ctx_len,
            horizon_len=hor_len,
            ctx_input_dim=ctx_dim,
            speech_dim=speech_dim,
            device=device,
        )
        outputs = model(batch)
        texts = _generate_texts_strict(model=model, outputs=outputs, batch=batch)
        traj_mm, traj_key = _extract_traj_mm_strict(outputs=outputs, batch=batch)
        motion = verify_trajectory_moving(traj_mm, min_total_disp_mm=args.min_disp_mm)

        print(f"\n{sep_line}", flush=True)
        print(f"[{idx + 1}/{args.num_pottery}] Pottery ID : {pottery_id}", flush=True)
        print(f"      Source     : {source_str} (traj_key={traj_key})", flush=True)
        for t_i, t_str in enumerate(texts, start=1):
            print(f"      Text [{t_i}]   : {t_str}", flush=True)
        print(
            f"      Motion     : moving={motion['is_moving']} | steps={motion['num_steps']} | "
            f"disp_mm={motion['total_displacement_mm']} | path_mm={motion['path_length_mm']} | "
            f"max_step_mm={motion['max_step_mm']} | moving_steps={motion['moving_step_count']}",
            flush=True,
        )
        print(sep_line, flush=True)

        if not motion["is_moving"]:
            _dump_outputs_diagnostics(outputs)
            raise RuntimeError(f"Trajectory is not moving for Pottery ID '{pottery_id}' [{idx + 1}/{args.num_pottery}]")


if __name__ == "__main__":
    main()