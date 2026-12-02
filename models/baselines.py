from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import (
    FoveatedSurfaceEncoder,
    GazeBiasCrossAttentionBlock,
    check_batch,
    check_finite,
    check_tensor,
    snap_to_surface_cloud,
)


def _build_next_step_feature_vector(
    prev_step_feat: torch.Tensor,
    snapped_pos_norm: torch.Tensor,
    prev_pos_norm: torch.Tensor,
    prev_vel_norm: torch.Tensor,
    eye_dir: torch.Tensor,
    head_fwd: torch.Tensor,
    fix_prob: torch.Tensor,
    dt: float = 1.0 / 30.0,
) -> torch.Tensor:
    check_tensor("prev_step_feat", prev_step_feat, 2)
    if prev_step_feat.size(-1) < 27:
        raise ValueError(f"prev_step_feat needs >=27 kinematic channels, got {prev_step_feat.size(-1)}")
    if dt <= 0:
        raise ValueError("dt must be > 0")
    nf = torch.zeros_like(prev_step_feat)
    vel = (snapped_pos_norm - prev_pos_norm) / dt
    acc = (vel - prev_vel_norm) / dt
    nf[:, 0:3] = snapped_pos_norm
    nf[:, 3:6] = prev_step_feat[:, 3:6]
    nf[:, 6:9] = vel
    nf[:, 9:12] = acc
    nf[:, 12:15] = prev_step_feat[:, 12:15]
    nf[:, 15:18] = eye_dir
    nf[:, 18:21] = prev_step_feat[:, 18:21]
    nf[:, 21:24] = head_fwd
    nf[:, 24:25] = vel.norm(dim=-1, keepdim=True)
    nf[:, 25:26] = prev_step_feat[:, 25:26]
    nf[:, 26:27] = (fix_prob >= 0.5).float().unsqueeze(-1)
    return nf


class FlowMatchingHead(nn.Module):
    """Velocity field v(x, t, cond) transporting N(0,I) -> data via rectified flow."""

    def __init__(self, input_dim: int, cond_dim: int, hidden_dim: int = 256, time_dim: int = 64) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.cond_dim = cond_dim
        self.time_mlp = nn.Sequential(nn.Linear(1, time_dim), nn.GELU(), nn.Linear(time_dim, time_dim))
        self.net = nn.Sequential(
            nn.Linear(input_dim + cond_dim + time_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        check_tensor("flow.x", x, 3, self.input_dim)
        check_tensor("flow.cond", cond, 3, self.cond_dim)
        if x.shape[:2] != cond.shape[:2]:
            raise ValueError(f"flow x/cond batch-time mismatch: {tuple(x.shape)} vs {tuple(cond.shape)}")
        dt = self.net[0].weight.dtype
        dev = self.net[0].weight.device
        x = x.to(device=dev, dtype=dt)
        cond = cond.to(device=dev, dtype=dt)
        if t.dim() == 2:
            t = t.unsqueeze(-1)
        check_tensor("flow.t", t, 3, 1)
        t = t.to(device=dev, dtype=dt)
        te = self.time_mlp(t)  # [B,1,td] or [B,T,td]
        if te.size(1) == 1:
            te = te.expand(-1, x.size(1), -1)
        out = self.net(torch.cat([x, cond, te], dim=-1))
        check_finite("flow.v", out)
        return out


def solve_flow(head: FlowMatchingHead, cond: torch.Tensor, out_dim: int, n_flow_steps: int, seed: int) -> torch.Tensor:
    """Euler-integrate the trained ODE. Returns float32 [B,T,out_dim]. No feedback => no fixed point."""
    if n_flow_steps < 1:
        raise ValueError("n_flow_steps must be >= 1")
    dt = next(head.parameters()).dtype
    dev = next(head.parameters()).device
    bsz, tlen, _ = cond.shape
    g = torch.Generator().manual_seed(int(seed))
    x = torch.randn(bsz, tlen, out_dim, generator=g, dtype=torch.float32).to(device=dev, dtype=dt)
    c = cond.to(device=dev, dtype=dt)
    h = 1.0 / n_flow_steps
    for i in range(n_flow_steps):
        t = torch.full((bsz, 1), i * h, device=dev, dtype=dt)
        x = x + head(x, t, c) * h
    x = x.to(torch.float32)
    check_finite("flow.sample", x)
    return x


def flow_x1_estimate(head: FlowMatchingHead, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    """One-step denoised endpoint estimate x1 = x_t + (1-t) v(x_t,t) (training-time positions)."""
    v = head(x_t, t, cond)
    return (x_t.to(v.dtype) + (1.0 - t.to(v.dtype)) * v).to(torch.float32)


class AuxKinematicHead(nn.Module):
    """Eye/head direction + fixation from latents. Positions come ONLY from the flow field."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.eye_dir_head = nn.Linear(d_model, 3)
        self.head_fwd_head = nn.Linear(d_model, 3)
        self.fixation_head = nn.Linear(d_model, 1)

    def forward(self, lat: torch.Tensor) -> Dict[str, torch.Tensor]:
        check_tensor("aux.lat", lat, 3)
        return {
            "eye_dir": F.normalize(self.eye_dir_head(lat), dim=-1),
            "head_fwd": F.normalize(self.head_fwd_head(lat), dim=-1),
            "fix_logits": self.fixation_head(lat).squeeze(-1),
        }


def advance_context_window(
    ctx_window: torch.Tensor, snapped: torch.Tensor, eye: torch.Tensor, head: torch.Tensor, fix_prob: torch.Tensor, dt: float
) -> torch.Tensor:
    w = ctx_window
    cur_pos = w[:, -1, 0:3].clone()
    cur_vel = w[:, -1, 6:9].clone()
    for j in range(snapped.size(1)):
        nxt = _build_next_step_feature_vector(
            w[:, -1, :], snapped[:, j], cur_pos, cur_vel, eye[:, j], head[:, j], fix_prob[:, j], dt
        )
        w = torch.cat([w[:, 1:, :], nxt.unsqueeze(1)], dim=1)
        cur_vel = (snapped[:, j] - cur_pos) / dt
        cur_pos = snapped[:, j]
    return w


def chunked_flow_rollout(
    model: nn.Module,
    batch: Dict[str, Any],
    steps: int,
    dt: float,
    n_flow_steps: int,
    seed: int,
    feedback: bool = True,
    on_chunk: Optional[Callable[[torch.Tensor, int], None]] = None,
) -> Dict[str, Any]:
    """Shared strict chunked rollout. `model` must implement _chunk(...) and expose horizon_len."""
    check_batch(batch, ("ctx_x", "cloud_feats", "log_gaze_bias", "mesh_points_norm"))
    if steps < 1:
        raise ValueError("steps must be >= 1")
    dev = next(model.parameters()).device
    ctx = batch["ctx_x"].to(device=dev, dtype=torch.float32).clone()
    cloud = batch["cloud_feats"].to(device=dev, dtype=torch.float32)
    bias = batch["log_gaze_bias"].to(device=dev, dtype=torch.float32)
    mesh = batch["mesh_points_norm"].to(device=dev, dtype=torch.float32)
    check_finite("rollout.ctx_x", ctx)
    check_finite("rollout.mesh", mesh)
    surf_tokens, _ = model.surface_enc(cloud, bias)
    horizon = int(model.horizon_len)
    raw_l, snap_l, eye_l, head_l, fix_l, lat_l = [], [], [], [], [], []
    done, c = 0, 0
    while done < steps:
        raw, snapped, aux, lat = model._chunk(ctx, surf_tokens, bias, mesh, seed + 1000 * c)
        take = min(horizon, steps - done)
        raw_l.append(raw[:, :take])
        snap_l.append(snapped[:, :take])
        eye_l.append(aux["eye_dir"][:, :take])
        head_l.append(aux["head_fwd"][:, :take])
        fix_l.append(aux["fix_logits"][:, :take])
        lat_l.append(lat[:, :take])
        if on_chunk is not None:
            on_chunk(lat[:, :take], done)
        if feedback:
            ctx = advance_context_window(
                ctx, snapped[:, :take], aux["eye_dir"][:, :take], aux["head_fwd"][:, :take],
                torch.sigmoid(aux["fix_logits"][:, :take]), dt,
            )
        done += take
        c += 1
    lat_all = torch.cat(lat_l, dim=1)
    out = {
        "raw_pos_norm": torch.cat(raw_l, dim=1),
        "snapped_pos_norm": torch.cat(snap_l, dim=1),
        "eye_dir": torch.cat(eye_l, dim=1),
        "head_fwd": torch.cat(head_l, dim=1),
        "fix_logits": torch.cat(fix_l, dim=1),
        "pred_latents": lat_all,
        "future_latents": lat_all,
        "pred_speech_emb": F.normalize(model.speech_align_head(lat_all.mean(dim=1)), dim=-1, eps=1e-8),
        "rollout_backend": "flow_matching",
    }
    for k in ("raw_pos_norm", "snapped_pos_norm", "fix_logits"):
        check_finite(f"rollout.{k}", out[k])
    return out


class FlowSeq2SeqBaseline(nn.Module):
    """Attention context encoder + conditional flow trajectory decoder (GRU-free)."""

    def __init__(self, input_dim: int, context_len: int = 30, horizon_len: int = 15, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.1, n_flow_steps: int = 16,
                 ptv3_backbone: str = "ptv3_sonata", use_ptv3: bool = True) -> None:
        super().__init__()
        self.horizon_len = horizon_len
        self.n_flow_steps = n_flow_steps
        self.in_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, context_len, d_model) * 0.02)
        self.surface_enc = FoveatedSurfaceEncoder(d_model=d_model, n_heads=n_heads, dropout=dropout,
                                                  ptv3_backbone=ptv3_backbone, use_ptv3=use_ptv3)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout, "gelu", batch_first=True, norm_first=True)
        self.temp_encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.horizon_queries = nn.Parameter(torch.randn(1, horizon_len, d_model) * 0.02)
        self.traj_flow = FlowMatchingHead(3, d_model * 2, d_model * 2)
        self.aux_head = AuxKinematicHead(d_model)
        self.speech_align_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 64))

    def set_ptv3_trainable(self, trainable: bool) -> None:
        self.surface_enc.set_ptv3_trainable(trainable)

    def _chunk(self, ctx_window, surf_tokens, bias, mesh, seed):
        t = ctx_window.size(1)
        h = self.temp_encoder(self.in_proj(ctx_window) + self.pos_emb[:, :t] + surf_tokens.mean(1, keepdim=True))
        lat = self.horizon_queries.expand(ctx_window.size(0), -1, -1) + h[:, -1:].expand(-1, self.horizon_len, -1)
        cond = torch.cat([lat, surf_tokens.mean(1, keepdim=True).expand(-1, self.horizon_len, -1)], dim=-1)
        raw = solve_flow(self.traj_flow, cond, 3, self.n_flow_steps, seed)
        return raw, snap_to_surface_cloud(raw, mesh), self.aux_head(lat), lat

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        check_batch(batch, ("ctx_x", "cloud_feats", "log_gaze_bias", "mesh_points_norm", "fut_pos_norm"))
        dev = next(self.parameters()).device
        ctx = batch["ctx_x"].to(dev)
        surf, _ = self.surface_enc(batch["cloud_feats"].to(dev), batch["log_gaze_bias"].to(dev))
        t = ctx.size(1)
        h = self.temp_encoder(self.in_proj(ctx) + self.pos_emb[:, :t] + surf.mean(1, keepdim=True))
        lat = self.horizon_queries.expand(ctx.size(0), -1, -1) + h[:, -1:].expand(-1, self.horizon_len, -1)
        cond = torch.cat([lat, surf.mean(1, keepdim=True).expand(-1, self.horizon_len, -1)], dim=-1)
        gt = batch["fut_pos_norm"].to(dev)
        tt = torch.rand(gt.size(0), 1, 1, device=dev)
        noise = torch.randn_like(gt)
        x_t = (1 - tt) * noise + tt * gt
        v = self.traj_flow(x_t, tt, cond)
        x1 = flow_x1_estimate(self.traj_flow, x_t, tt, cond)
        out = {"raw_pos_norm": x1, "snapped_pos_norm": snap_to_surface_cloud(x1, batch["mesh_points_norm"].to(dev)),
               "pred_latents": lat, "future_latents": lat,
               "traj_flow_loss": F.mse_loss(v, gt - noise),
               "pred_speech_emb": F.normalize(self.speech_align_head(lat.mean(1)), dim=-1, eps=1e-8)}
        out.update(self.aux_head(lat))
        return out

    @torch.no_grad()
    def rollout_autoregressive(self, batch, steps=None, dt=1.0 / 30.0, n_flow_steps=None, seed=0, feedback=True):
        return chunked_flow_rollout(self, batch, int(steps or self.horizon_len), dt,
                                    int(n_flow_steps or self.n_flow_steps), seed, feedback)


class ScanpathFormer3DBaseline(nn.Module):
    """Transformer + horizon queries + gaze-biased surface cross-attention + flow decoder."""

    def __init__(self, input_dim: int, context_len: int = 30, horizon_len: int = 15, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.1, n_flow_steps: int = 16,
                 ptv3_backbone: str = "ptv3_sonata", use_ptv3: bool = True) -> None:
        super().__init__()
        self.horizon_len = horizon_len
        self.n_flow_steps = n_flow_steps
        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, context_len, d_model) * 0.02)
        self.surface_enc = FoveatedSurfaceEncoder(d_model=d_model, n_heads=n_heads, dropout=dropout,
                                                  ptv3_backbone=ptv3_backbone, use_ptv3=use_ptv3)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout, "gelu", batch_first=True, norm_first=True)
        self.temp_encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.horizon_queries = nn.Parameter(torch.randn(1, horizon_len, d_model) * 0.02)
        self.temp_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.surf_cross_block = GazeBiasCrossAttentionBlock(d_model, n_heads, dropout)
        self.traj_flow = FlowMatchingHead(3, d_model * 2, d_model * 2)
        self.aux_head = AuxKinematicHead(d_model)
        self.speech_align_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 64))

    def set_ptv3_trainable(self, trainable: bool) -> None:
        self.surface_enc.set_ptv3_trainable(trainable)

    def _latents(self, ctx_window, surf_tokens, bias):
        t = ctx_window.size(1)
        h = self.temp_encoder(self.in_proj(ctx_window) + self.pos_emb[:, :t])
        q = self.horizon_queries.expand(ctx_window.size(0), -1, -1)
        a, _ = self.temp_cross_attn(q, h, h, need_weights=False)
        return self.surf_cross_block(self.norm_q(q + a), surf_tokens, bias)

    def _chunk(self, ctx_window, surf_tokens, bias, mesh, seed):
        lat = self._latents(ctx_window, surf_tokens, bias)
        cond = torch.cat([lat, surf_tokens.mean(1, keepdim=True).expand(-1, self.horizon_len, -1)], dim=-1)
        raw = solve_flow(self.traj_flow, cond, 3, self.n_flow_steps, seed)
        return raw, snap_to_surface_cloud(raw, mesh), self.aux_head(lat), lat

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        check_batch(batch, ("ctx_x", "cloud_feats", "log_gaze_bias", "mesh_points_norm", "fut_pos_norm"))
        dev = next(self.parameters()).device
        surf, _ = self.surface_enc(batch["cloud_feats"].to(dev), batch["log_gaze_bias"].to(dev))
        lat = self._latents(batch["ctx_x"].to(dev), surf, batch["log_gaze_bias"].to(dev))
        cond = torch.cat([lat, surf.mean(1, keepdim=True).expand(-1, self.horizon_len, -1)], dim=-1)
        gt = batch["fut_pos_norm"].to(dev)
        tt = torch.rand(gt.size(0), 1, 1, device=dev)
        noise = torch.randn_like(gt)
        x_t = (1 - tt) * noise + tt * gt
        v = self.traj_flow(x_t, tt, cond)
        x1 = flow_x1_estimate(self.traj_flow, x_t, tt, cond)
        out = {"raw_pos_norm": x1, "snapped_pos_norm": snap_to_surface_cloud(x1, batch["mesh_points_norm"].to(dev)),
               "pred_latents": lat, "future_latents": lat,
               "traj_flow_loss": F.mse_loss(v, gt - noise),
               "pred_speech_emb": F.normalize(self.speech_align_head(lat.mean(1)), dim=-1, eps=1e-8)}
        out.update(self.aux_head(lat))
        return out

    @torch.no_grad()
    def rollout_autoregressive(self, batch, steps=None, dt=1.0 / 30.0, n_flow_steps=None, seed=0, feedback=True):
        return chunked_flow_rollout(self, batch, int(steps or self.horizon_len), dt,
                                    int(n_flow_steps or self.n_flow_steps), seed, feedback)