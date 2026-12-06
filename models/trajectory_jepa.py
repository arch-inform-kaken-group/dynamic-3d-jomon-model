"""Surface-grounded Trajectory-JEPA.
6-D delta flow (delta_eye | delta_head_fwd) anchored to last observed directions;
bounded tanh head cumsum; incidence-gated raycast with temporal carry;
PLUS a Gaussian-mixture head predicting the NEXT foveated point-cloud distribution.
"""
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import (
    FoveatedSurfaceEncoder,
    GazeBiasCrossAttentionBlock,
    check_batch,
    check_finite,
    check_tensor,
    raycast_to_mesh,
)

__all__ = [
    "STATE_DIM", "R_HIT", "DIR_NOISE_SCALE", "HEAD_STEP_MAX",
    "FOVEA_COMPONENTS", "FOVEA_SIGMA_MIN", "FOVEA_SIGMA_MAX",
    "FlowMatchingHead", "solve_flow", "smooth_noise", "flow_x1_estimate",
    "AuxKinematicHead", "build_next_step_feature_vector", "advance_context_window",
    "chunked_flow_rollout", "SurfaceGroundedTrajectoryJEPA", "compute_vicreg_loss",
]

STATE_DIM = 6
R_HIT = 0.06
DIR_NOISE_SCALE = 0.35
HEAD_STEP_MAX = 0.03
FOVEA_COMPONENTS = 8
FOVEA_SIGMA_MIN = 0.02
FOVEA_SIGMA_MAX = 0.5


def smooth_noise(bsz: int, tlen: int, dim: int, device, ctrl: int = 4,
                 jitter: float = 0.15, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    g = torch.randn(bsz, ctrl, dim, generator=generator)
    idx = torch.linspace(0, ctrl - 1, tlen)
    lo = idx.floor().long().clamp(max=ctrl - 1)
    hi = (lo + 1).clamp(max=ctrl - 1)
    w = (idx - lo.float()).view(1, tlen, 1)
    base = g[:, lo] * (1 - w) + g[:, hi] * w
    out = base + jitter * torch.randn(bsz, tlen, dim, generator=generator)
    return out.to(device)


class FlowMatchingHead(nn.Module):
    def __init__(self, input_dim: int, cond_dim: int, hidden_dim: int = 128, time_dim: int = 64) -> None:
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
        if t.dim() == 2:
            t = t.unsqueeze(-1)
        check_tensor("flow.t", t, 3, 1)
        dev, dt = self.net[0].weight.device, self.net[0].weight.dtype
        x, cond, t = x.to(dev).to(dt), cond.to(dev).to(dt), t.to(dev).to(dt)
        te = self.time_mlp(t)
        if te.size(1) == 1:
            te = te.expand(-1, x.size(1), -1)
        elif te.size(1) != x.size(1):
            raise ValueError(f"flow t length {te.size(1)} != x length {x.size(1)}")
        out = self.net(torch.cat([x, cond, te], dim=-1))
        check_finite("flow.v", out)
        return out


def solve_flow(head: FlowMatchingHead, cond: torch.Tensor, out_dim: int, n_flow_steps: int,
               seed: int, noise_scale: float = 1.0, smooth: bool = True, ctrl: int = 4) -> torch.Tensor:
    if n_flow_steps < 1:
        raise ValueError("n_flow_steps must be >= 1")
    check_tensor("solve_flow.cond", cond, 3)
    dt, dev = next(head.parameters()).dtype, next(head.parameters()).device
    bsz, tlen, _ = cond.shape
    g = torch.Generator().manual_seed(int(seed))
    if smooth:
        x = noise_scale * smooth_noise(bsz, tlen, out_dim, dev, ctrl=ctrl, generator=g)
    else:
        x = noise_scale * torch.randn(bsz, tlen, out_dim, generator=g).to(dev)
    x = x.to(dtype=dt)
    c = cond.to(device=dev, dtype=dt)
    h = 1.0 / n_flow_steps
    for i in range(n_flow_steps):
        t = torch.full((bsz, 1), i * h, device=dev, dtype=dt)
        x = x + head(x, t, c) * h
    x = x.to(torch.float32)
    check_finite("flow.sample", x)
    return x


def flow_x1_estimate(head: FlowMatchingHead, x_t: torch.Tensor, t: torch.Tensor,
                     cond: torch.Tensor) -> torch.Tensor:
    v = head(x_t, t, cond)
    x1 = x_t.to(v.dtype) + (1.0 - t.to(v.dtype)) * v
    return x1.to(torch.float32)


class AuxKinematicHead(nn.Module):
    """Bounded head translation + fixation (directions come from the flow)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.head_delta_head = nn.Linear(d_model, 3)
        self.fixation_head = nn.Linear(d_model, 1)

    def forward(self, lat: torch.Tensor, last_head_pos_norm: torch.Tensor) -> Dict[str, torch.Tensor]:
        check_tensor("aux.lat", lat, 3)
        check_tensor("aux.last_head", last_head_pos_norm, 2, 3)
        delta = HEAD_STEP_MAX * torch.tanh(self.head_delta_head(lat))
        head_pos = last_head_pos_norm.unsqueeze(1) + torch.cumsum(delta, dim=1)
        return {"head_pos_norm": head_pos, "fix_logits": self.fixation_head(lat).squeeze(-1)}


def build_next_step_feature_vector(prev_step_feat: torch.Tensor, gaze_hit_norm: torch.Tensor,
                                   prev_pos_norm: torch.Tensor, prev_vel_norm: torch.Tensor,
                                   eye_dir: torch.Tensor, head_fwd: torch.Tensor,
                                   head_pos_norm: torch.Tensor, fix_prob: torch.Tensor,
                                   dt: float) -> torch.Tensor:
    check_tensor("prev_step_feat", prev_step_feat, 2)
    if prev_step_feat.size(-1) < 27:
        raise ValueError(f"prev_step_feat needs >=27 channels, got {prev_step_feat.size(-1)}")
    if dt <= 0:
        raise ValueError("dt must be > 0")
    nf = torch.zeros_like(prev_step_feat)
    vel = (gaze_hit_norm - prev_pos_norm) / dt
    acc = (vel - prev_vel_norm) / dt
    eye_in_head = prev_step_feat[:, 12:15] - prev_step_feat[:, 18:21]
    nf[:, 0:3] = gaze_hit_norm
    nf[:, 3:6] = prev_step_feat[:, 3:6]
    nf[:, 6:9] = vel
    nf[:, 9:12] = acc
    nf[:, 12:15] = head_pos_norm + eye_in_head
    nf[:, 15:18] = eye_dir
    nf[:, 18:21] = head_pos_norm
    nf[:, 21:24] = head_fwd
    nf[:, 24:25] = vel.norm(dim=-1, keepdim=True)
    nf[:, 25:26] = prev_step_feat[:, 25:26]
    nf[:, 26:27] = (fix_prob >= 0.5).float().unsqueeze(-1)
    return nf


_build_next_step_feature_vector = build_next_step_feature_vector


def advance_context_window(ctx_window: torch.Tensor, hit: torch.Tensor, eye: torch.Tensor,
                           head: torch.Tensor, head_pos: torch.Tensor,
                           fix_prob: torch.Tensor, dt: float) -> torch.Tensor:
    w = ctx_window
    cur_pos, cur_vel = w[:, -1, 0:3].clone(), w[:, -1, 6:9].clone()
    for j in range(hit.size(1)):
        nxt = build_next_step_feature_vector(
            w[:, -1, :], hit[:, j], cur_pos, cur_vel,
            eye[:, j], head[:, j], head_pos[:, j], fix_prob[:, j], dt)
        w = torch.cat([w[:, 1:, :], nxt.unsqueeze(1)], dim=1)
        cur_vel = (hit[:, j] - cur_pos) / dt
        cur_pos = hit[:, j]
    return w


def chunked_flow_rollout(model: nn.Module, batch: Dict[str, Any], steps: int, dt: float,
                         n_flow_steps: int, seed: int, feedback: bool = True,
                         on_chunk: Optional[Callable[[torch.Tensor, torch.Tensor, int], None]] = None,
                         ) -> Dict[str, Any]:
    """on_chunk contract: on_chunk(lat_chunk, surface_desc, start_step)."""
    check_batch(batch, ("ctx_x", "cloud_feats", "log_gaze_bias", "mesh_points_norm", "mesh_normals"))
    if steps < 1:
        raise ValueError("steps must be >= 1")
    dev = next(model.parameters()).device
    ctx = batch["ctx_x"].to(device=dev, dtype=torch.float32).clone()
    cloud = batch["cloud_feats"].to(device=dev, dtype=torch.float32)
    bias = batch["log_gaze_bias"].to(device=dev, dtype=torch.float32)
    mesh = batch["mesh_points_norm"].to(device=dev, dtype=torch.float32)
    nrms = batch["mesh_normals"].to(device=dev, dtype=torch.float32)
    check_finite("rollout.ctx_x", ctx)
    check_finite("rollout.mesh", mesh)

    surf_tokens, _ = model.surface_enc(cloud, bias)
    desc = model._surface_desc(surf_tokens, bias)
    horizon = int(model.horizon_len)
    hit_l, eye_l, head_l, hp_l, miss_l, mind_l, fix_l, lat_l = [], [], [], [], [], [], [], []
    done, c = 0, 0
    while done < steps:
        hit, miss, mind, ed, hf, hp, aux, lat = model._chunk(
            ctx, surf_tokens, bias, mesh, nrms, seed + 1000 * c)
        take = min(horizon, steps - done)
        hit_l.append(hit[:, :take]); miss_l.append(miss[:, :take]); mind_l.append(mind[:, :take])
        eye_l.append(ed[:, :take]); head_l.append(hf[:, :take]); hp_l.append(hp[:, :take])
        fix_l.append(aux["fix_logits"][:, :take]); lat_l.append(lat[:, :take])
        if on_chunk is not None:
            on_chunk(lat[:, :take], desc, done)
        if feedback:
            ctx = advance_context_window(
                ctx, hit[:, :take], ed[:, :take], hf[:, :take], hp[:, :take],
                torch.sigmoid(aux["fix_logits"][:, :take]), dt)
        done += take
        c += 1

    lat_all = torch.cat(lat_l, dim=1)
    hit_all = torch.cat(hit_l, dim=1)
    fmu, fls = model._fovea_params(lat_all, desc, ctx[:, -1, 0:3])
    out = {
        "gaze_hit_norm": hit_all, "snapped_pos_norm": hit_all, "raw_pos_norm": hit_all,
        "miss_prob": torch.cat(miss_l, 1), "ray_min_dist": torch.cat(mind_l, 1),
        "eye_dir": torch.cat(eye_l, 1), "head_fwd": torch.cat(head_l, 1),
        "head_pos_norm": torch.cat(hp_l, 1), "fix_logits": torch.cat(fix_l, 1),
        "pred_latents": lat_all, "future_latents": lat_all, "surface_desc": desc,
        "fovea_mu": fmu, "fovea_logstd": fls,
        "pred_speech_emb": F.normalize(model.speech_align_head(lat_all.mean(dim=1)), dim=-1, eps=1e-8),
        "rollout_backend": "raycast_flow_matching",
    }
    for k in ("gaze_hit_norm", "head_pos_norm", "fix_logits", "pred_speech_emb", "miss_prob"):
        check_finite(f"rollout.{k}", out[k])
    return out


class _StepContextEncoder(nn.Module):
    def __init__(self, in_dim: int, context_len: int, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.context_len = context_len
        self.step_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, context_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout, "gelu",
                                           batch_first=True, norm_first=True)
        self.temp_encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.gaze_cross = GazeBiasCrossAttentionBlock(d_model, n_heads, dropout)

    def forward(self, seq_x: torch.Tensor, surf_tokens: torch.Tensor,
                log_gaze_bias: torch.Tensor) -> torch.Tensor:
        check_tensor("ctx.seq_x", seq_x, 3)
        t = seq_x.size(1)
        if t > self.context_len:
            raise ValueError(f"context length {t} exceeds encoder capacity {self.context_len}")
        h = self.step_proj(seq_x) + self.pos_emb[:, :t]
        return self.gaze_cross(self.temp_encoder(h), surf_tokens, log_gaze_bias)


class SurfaceGroundedTrajectoryJEPA(nn.Module):
    def __init__(self, ctx_input_dim: int, kin_dim: int = 27, speech_dim: int = 1024,
                 horizon_len: int = 15, context_len: int = 30, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.1, ema_decay: float = 0.996,
                 ptv3_backbone: str = "ptv3_sonata", use_ptv3: bool = True,
                 n_flow_steps: int = 16) -> None:
        super().__init__()
        self.horizon_len, self.context_len, self.d_model, self.ema_decay = horizon_len, context_len, d_model, ema_decay
        self.ctx_input_dim, self.speech_dim, self.n_flow_steps = ctx_input_dim, speech_dim, n_flow_steps

        self.surface_enc = FoveatedSurfaceEncoder(
            in_feat_dim=10, d_model=d_model, n_heads=n_heads, dropout=dropout,
            gaze_bias_scale=0.5, ptv3_backbone=ptv3_backbone, use_ptv3=use_ptv3)
        self.context_encoder = _StepContextEncoder(ctx_input_dim, context_len, d_model, n_heads, dropout)
        self.target_encoder = _StepContextEncoder(ctx_input_dim, context_len, d_model, n_heads, dropout)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()

        self.slot_emb = nn.Parameter(torch.randn(1, horizon_len, d_model) * 0.02)
        self.global_shape_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.desc_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.horizon_queries = nn.Parameter(torch.randn(1, horizon_len, d_model) * 0.02)
        self.lat_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.lat_norm1, self.lat_norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.lat_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.traj_flow = FlowMatchingHead(STATE_DIM, d_model * 2 + 6, d_model * 2)
        self.aux_head = AuxKinematicHead(d_model)
        self.speech_align_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, speech_dim))
        # Gaussian-mixture foveation head: G components x (mean 3 + logstd 1)
        self.fovea_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(),
            nn.Linear(d_model, FOVEA_COMPONENTS * 4))

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def set_ptv3_trainable(self, trainable: bool) -> None:
        self.surface_enc.set_ptv3_trainable(trainable)

    def _surface_desc(self, surf_tokens: torch.Tensor, log_gaze_bias: torch.Tensor) -> torch.Tensor:
        w = F.softmax(log_gaze_bias / 0.5, dim=-1)
        pool = torch.bmm(w.unsqueeze(1), surf_tokens).squeeze(1)
        return self.desc_proj(pool).unsqueeze(1)

    def _fovea_params(self, lat: torch.Tensor, desc: torch.Tensor,
                      last_pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict next-fovea Gaussian mixture, anchored near the current gaze."""
        b = lat.size(0)
        feat = torch.cat([lat.mean(dim=1), desc.squeeze(1)], dim=-1)
        raw = self.fovea_head(feat).view(b, FOVEA_COMPONENTS, 4)
        mu = last_pos.unsqueeze(1) + 0.5 * torch.tanh(raw[..., 0:3])
        logstd = raw[..., 3:4].clamp(min=float(torch.log(torch.tensor(FOVEA_SIGMA_MIN))),
                                     max=float(torch.log(torch.tensor(FOVEA_SIGMA_MAX))))
        return mu, logstd

    @torch.no_grad()
    def update_ema_target(self) -> None:
        for po, pt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(self.ema_decay).add_(po.data, alpha=1.0 - self.ema_decay)
        for bo, bt in zip(self.context_encoder.buffers(), self.target_encoder.buffers()):
            bt.data.copy_(bo.data)

    def _predict_latents(self, ctx_latents: torch.Tensor) -> torch.Tensor:
        q = (self.horizon_queries + self.slot_emb).expand(ctx_latents.size(0), -1, -1)
        a, _ = self.lat_attn(q, ctx_latents, ctx_latents, need_weights=False)
        q = self.lat_norm1(q + a)
        return self.lat_norm2(q + self.lat_ffn(q))

    def _condition(self, lat: torch.Tensor, surf_tokens: torch.Tensor,
                   last_eye: torch.Tensor, last_hf: torch.Tensor) -> torch.Tensor:
        gs = self.global_shape_proj(surf_tokens.mean(dim=1))
        b, h, _ = lat.shape
        return torch.cat([
            lat + self.slot_emb,
            gs.unsqueeze(1).expand(b, h, self.d_model),
            last_eye.unsqueeze(1).expand(b, h, 3),
            last_hf.unsqueeze(1).expand(b, h, 3),
        ], dim=-1)

    @staticmethod
    def _split_dirs(state: torch.Tensor, last_eye: torch.Tensor, last_hf: torch.Tensor):
        ed = F.normalize(last_eye.unsqueeze(1) + state[..., 0:3], dim=-1, eps=1e-8)
        hf = F.normalize(last_hf.unsqueeze(1) + state[..., 3:6], dim=-1, eps=1e-8)
        return ed, hf

    def _raycast(self, ed: torch.Tensor, hp: torch.Tensor, eye_in_head: torch.Tensor,
                 mesh: torch.Tensor, nrms: torch.Tensor):
        b, h, _ = ed.shape
        origins = (hp + eye_in_head.unsqueeze(1)).reshape(-1, 3)
        bidx = torch.arange(b, device=ed.device).repeat_interleave(h)
        hit, miss, mind = raycast_to_mesh(origins, ed.reshape(-1, 3), mesh, nrms, bidx, r_hit=R_HIT)
        hit = hit.view(b, h, 3)
        miss = miss.view(b, h, 1)
        mind = mind.view(b, h)
        for j in range(1, h):
            carry = (miss[:, j, 0] > 0.5).unsqueeze(-1)
            hit[:, j] = torch.where(carry, hit[:, j - 1], hit[:, j])
        return hit, miss, mind

    def _chunk(self, ctx_window: torch.Tensor, surf_tokens: torch.Tensor, bias: torch.Tensor,
               mesh: torch.Tensor, nrms: torch.Tensor, seed: int):
        lat = self._predict_latents(self.context_encoder(ctx_window, surf_tokens, bias))
        last_eye = ctx_window[:, -1, 15:18]
        last_hf = ctx_window[:, -1, 21:24]
        last_head = ctx_window[:, -1, 18:21]
        cond = self._condition(lat, surf_tokens, last_eye, last_hf)
        state = solve_flow(self.traj_flow, cond, STATE_DIM, self.n_flow_steps, seed,
                           noise_scale=DIR_NOISE_SCALE, smooth=True)
        ed, hf = self._split_dirs(state, last_eye, last_hf)
        aux = self.aux_head(lat, last_head)
        hp = aux["head_pos_norm"]
        eye_in_head = ctx_window[:, -1, 12:15] - last_head
        hit, miss, mind = self._raycast(ed, hp, eye_in_head, mesh, nrms)
        return hit, miss, mind, ed, hf, hp, aux, lat

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        check_batch(batch, ("ctx_x", "ctx_kin", "cloud_feats", "log_gaze_bias", "mesh_points_norm",
                            "mesh_normals", "fut_pos_norm", "fut_kin", "fut_eye_dir", "fut_head_fwd"))
        dev = next(self.parameters()).device
        ctx = batch["ctx_x"].to(dev)
        check_finite("ctx_x", ctx)
        bias = batch["log_gaze_bias"].to(dev)
        surf, _ = self.surface_enc(batch["cloud_feats"].to(dev), bias)
        lat = self._predict_latents(self.context_encoder(ctx, surf, bias))
        ck = batch["ctx_kin"].to(dev)
        last_eye, last_hf, last_head = ck[:, -1, 15:18], ck[:, -1, 21:24], ck[:, -1, 18:21]
        cond = self._condition(lat, surf, last_eye, last_hf)

        gt_delta = torch.cat([
            batch["fut_eye_dir"].to(dev) - last_eye.unsqueeze(1),
            batch["fut_head_fwd"].to(dev) - last_hf.unsqueeze(1),
        ], dim=-1)
        t = torch.rand(gt_delta.size(0), 1, 1, device=dev)
        noise = DIR_NOISE_SCALE * smooth_noise(gt_delta.size(0), gt_delta.size(1), STATE_DIM, dev)
        x_t = (1 - t) * noise + t * gt_delta
        v = self.traj_flow(x_t, t, cond)
        x1 = flow_x1_estimate(self.traj_flow, x_t, t, cond)
        ed, hf = self._split_dirs(x1, last_eye, last_hf)

        aux = self.aux_head(lat, last_head)
        hp = aux["head_pos_norm"]
        eye_in_head = ck[:, -1, 12:15] - last_head
        mesh = batch["mesh_points_norm"].to(dev)
        nrms = batch["mesh_normals"].to(dev)
        hit, miss, mind = self._raycast(ed, hp, eye_in_head, mesh, nrms)

        desc = self._surface_desc(surf, bias)
        fmu, fls = self._fovea_params(lat, desc, ck[:, -1, 0:3])

        out: Dict[str, Any] = {
            "raw_state": x1,
            "gaze_hit_norm": hit, "snapped_pos_norm": hit, "raw_pos_norm": hit,
            "miss_prob": miss, "ray_min_dist": mind,
            "eye_dir": ed, "head_fwd": hf, "head_pos_norm": hp,
            "pred_latents": lat, "future_latents": lat,
            "surface_desc": desc,
            "fovea_mu": fmu, "fovea_logstd": fls,
            "traj_flow_loss": F.mse_loss(v.to(torch.float32), gt_delta - noise),
            "pred_speech_emb": F.normalize(self.speech_align_head(lat.mean(1)), dim=-1, eps=1e-8),
        }
        out["fix_logits"] = aux["fix_logits"]
        with torch.no_grad():
            fk = batch["fut_kin"].to(dev)
            if fk.size(-1) < self.ctx_input_dim:
                fk = torch.cat([fk, torch.zeros((*fk.shape[:-1], self.ctx_input_dim - fk.size(-1)),
                                                device=dev, dtype=fk.dtype)], -1)
            out["target_latents"] = self.target_encoder(fk[..., : self.ctx_input_dim], surf, bias)
        return out

    @torch.no_grad()
    def rollout_autoregressive(self, batch: Dict[str, Any], steps: Optional[int] = None,
                               dt: float = 1.0 / 30.0, n_flow_steps: Optional[int] = None,
                               seed: int = 0, feedback: bool = True) -> Dict[str, Any]:
        return chunked_flow_rollout(self, batch, int(steps or self.horizon_len), dt,
                                    int(n_flow_steps or self.n_flow_steps), seed, feedback)


def compute_vicreg_loss(z_pred: torch.Tensor, z_target: torch.Tensor, sim_coeff: float = 25.0,
                        std_coeff: float = 25.0, cov_coeff: float = 1.0,
                        std_target: float = 0.5) -> Dict[str, torch.Tensor]:
    zp = z_pred.reshape(-1, z_pred.size(-1))
    zt = z_target.to(device=zp.device, dtype=zp.dtype).detach().reshape(-1, z_target.size(-1))
    if zp.shape != zt.shape:
        raise ValueError(f"VICReg shape mismatch {tuple(zp.shape)} vs {tuple(zt.shape)}")
    sim = F.smooth_l1_loss(zp, zt, beta=0.5)
    sp = torch.sqrt(zp.var(dim=0, unbiased=False) + 1e-4)
    st = torch.sqrt(zt.var(dim=0, unbiased=False) + 1e-4)
    var_p = F.relu(std_target - sp).mean()
    var_t = F.relu(std_target - st).mean()
    var = 0.5 * (var_p + var_t)
    n, d = zp.shape
    if n > 1:
        zc = zp - zp.mean(0, keepdim=True)
        cov = (zc.T @ zc) / float(n - 1)
        cov_loss = ((cov - torch.diag(torch.diag(cov))) ** 2).sum() / float(d)
    else:
        cov_loss = torch.zeros((), device=zp.device)
    total = sim_coeff * sim + std_coeff * var + cov_coeff * cov_loss
    return {"jepa_total": total, "jepa_smooth_l1": sim, "vicreg_var": var, "vicreg_cov": cov_loss,
            "vicreg_var_pred": var_p.detach(), "vicreg_var_tgt": var_t.detach()}