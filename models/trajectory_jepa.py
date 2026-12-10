"""Surface-grounded Trajectory-JEPA (v2.2)."""
from typing import Any, Callable, Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from models.encoders import (
    FoveatedSurfaceEncoder, GazeBiasCrossAttentionBlock, MIN_COS_INC,
    check_batch, check_finite, check_tensor, raycast_to_mesh,
)

__all__ = [
    "STATE_DIM", "R_HIT", "DIR_NOISE_SCALE", "HEAD_V_MAX_MM_S", "HEAD_DRAG",
    "HEAD_ENVELOPE_CANON", "HEAD_SAT_EPS", "ONSET_BAND_SEC",
    "K_SAMPLE_TRAIN", "K_SAMPLE_EVAL", "FOVEA_COMPONENTS",
    "FOVEA_SIGMA_MIN", "FOVEA_SIGMA_MAX",
    "FlowMatchingHead", "solve_flow", "smooth_noise", "flow_x1_estimate",
    "AuxKinematicHead", "build_next_step_feature_vector", "advance_context_window",
    "chunked_flow_rollout", "SurfaceGroundedTrajectoryJEPA", "compute_vicreg_loss",
    "_surface_cache",
]

STATE_DIM = 6
R_HIT = 0.06
DIR_NOISE_SCALE = 0.12
HEAD_V_MAX_MM_S = 250.0
HEAD_DRAG = 0.85
HEAD_ENVELOPE_CANON = 0.9
HEAD_SAT_EPS = 0.98
ONSET_BAND_SEC = 0.4
K_SAMPLE_TRAIN = 8
K_SAMPLE_EVAL = 16
FOVEA_COMPONENTS = 8
FOVEA_SIGMA_MIN = 0.02
FOVEA_SIGMA_MAX = 0.25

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
        self.net[-1].weight.data.mul_(1e-2)
        nn.init.zeros_(self.net[-1].bias)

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
               seed: int, noise_scale: float = 1.0, smooth: bool = True, ctrl: int = 4,
               checkpoint_grad: bool = False) -> torch.Tensor:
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
        if checkpoint_grad and torch.is_grad_enabled():
            x = x + checkpoint(head, x, t, c, use_reentrant=False) * h
        else:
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
    def __init__(self, d_model: int, drag: float = HEAD_DRAG) -> None:
        super().__init__()
        if not (0.0 <= drag < 1.0):
            raise ValueError(f"drag must be in [0,1), got {drag}")
        self.drag = float(drag)
        self.head_vel = nn.Linear(d_model, 3)
        nn.init.zeros_(self.head_vel.weight)
        nn.init.zeros_(self.head_vel.bias)
        self.fixation_head = nn.Linear(d_model, 1)
        self.onset_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, lat: torch.Tensor, last_head_pos_norm: torch.Tensor,
                last_head_vel_norm: torch.Tensor, v_max_canon: torch.Tensor,
                dt: float) -> Dict[str, torch.Tensor]:
        check_tensor("aux.lat", lat, 3)
        check_tensor("aux.last_head", last_head_pos_norm, 2, 3)
        check_tensor("aux.last_head_vel", last_head_vel_norm, 2, 3)
        if dt <= 0:
            raise ValueError("dt must be > 0")
        raw = torch.tanh(self.head_vel(lat))
        cmd = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1.0)
        v_cmd = v_max_canon.reshape(-1, 1, 1) * cmd

        # clamp the IIR seed so ||v_k|| <= v_max for EVERY k
        prev = last_head_vel_norm
        pn = prev.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        prev = prev * (v_max_canon.reshape(-1, 1) / pn).clamp(max=1.0)

        vs: List[torch.Tensor] = []
        for k in range(cmd.size(1)):
            prev = self.drag * prev + (1.0 - self.drag) * v_cmd[:, k]
            vs.append(prev)
        vel = torch.stack(vs, dim=1)
        pos = last_head_pos_norm.unsqueeze(1) + dt * torch.cumsum(vel, dim=1)
        return {
            "head_cmd_raw": raw,        # pre-normalisation -> saturation metric
            "head_cmd": cmd,            # post-normalisation -> clip metric
            "head_pos_norm": pos,
            "head_vel_norm": vel,
            "fix_logits": self.fixation_head(lat).squeeze(-1),
            "onset_logits": self.onset_head(lat).squeeze(-1),
        }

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

class _StepContextEncoder(nn.Module):
    def __init__(self, in_dim: int, context_len: int, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.context_len = context_len
        self.step_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, context_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout, "gelu",
                                           batch_first=True, norm_first=True)
        self.temp_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.gaze_cross = GazeBiasCrossAttentionBlock(d_model, n_heads, dropout)

    def _pos(self, t: int) -> torch.Tensor:
        if t <= self.context_len:
            return self.pos_emb[:, self.context_len - t:]
        pe = F.interpolate(self.pos_emb.transpose(1, 2), size=t,
                           mode="linear", align_corners=False)
        return pe.transpose(1, 2)

    def _encode(self, seq_x: torch.Tensor, surf_tokens: torch.Tensor, token_bias: torch.Tensor, t: int) -> torch.Tensor:
        h = self.step_proj(seq_x) + self._pos(t)
        return self.gaze_cross(self.temp_encoder(h), surf_tokens, token_bias)

    def forward(self, seq_x: torch.Tensor, surf_tokens: torch.Tensor, token_bias: torch.Tensor) -> torch.Tensor:
        check_tensor("ctx.seq_x", seq_x, 3)
        t = seq_x.size(1)
        if t > self.context_len:
            raise ValueError(f"context length {t} exceeds encoder capacity {self.context_len}")
        return self._encode(seq_x, surf_tokens, token_bias, t)

    def encode_long(self, seq_x: torch.Tensor, surf_tokens: torch.Tensor, token_bias: torch.Tensor) -> torch.Tensor:
        check_tensor("ctx_long.seq_x", seq_x, 3)
        return self._encode(seq_x, surf_tokens, token_bias, seq_x.size(1))

def _surface_cache(batch, model: nn.Module, dev):
    if "surf_tokens" in batch and "token_bias" in batch:
        s = batch["surf_tokens"].to(device=dev, dtype=torch.float32)
        b = batch["token_bias"].to(device=dev, dtype=torch.float32)
        check_tensor("surf_tokens", s, 3); check_tensor("token_bias", b, 2)
        return s, b
    bb = getattr(model, "backbone", model)
    check_batch(batch, ("cloud_feats", "log_gaze_bias"))
    return bb.surface_enc(batch["cloud_feats"].to(dev), batch["log_gaze_bias"].to(dev),
                          batch.get("global_anchor_idx"), batch.get("foveal_anchor_idx"))

def _rig_distribution_outputs(eye_orig: torch.Tensor, hit: torch.Tensor,
                              head_pos: torch.Tensor, radius: torch.Tensor) -> Dict[str, torch.Tensor]:
    view = (eye_orig - hit).norm(dim=-1)
    radial = head_pos.norm(dim=-1)
    return {
        "eye_orig_norm": eye_orig, "view_dist_canon": view, "head_radial_canon": radial,
        "view_dist_mm": view * radius.reshape(-1, 1),
        "min_view_dist_mm": (view * radius.reshape(-1, 1)).min(),
        "head_radial_mm": radial * radius.reshape(-1, 1),
    }

@torch.no_grad()
def chunked_flow_rollout(model: nn.Module, batch: Dict[str, Any], steps: int, dt: float,
                         n_flow_steps: int, seed: int, feedback: bool = True,
                         on_chunk: Optional[Callable[[torch.Tensor, torch.Tensor, int, Dict[str, Any]], None]] = None,
                         ) -> Dict[str, Any]:
    check_batch(batch, ("ctx_x", "ctx_kin", "mesh_points_norm", "mesh_normals", "vessel_radius_mm"))
    if steps < 1:
        raise ValueError("steps must be >= 1")
    dev = next(model.parameters()).device
    ctx = batch["ctx_x"].to(device=dev, dtype=torch.float32).clone()
    check_finite("rollout.ctx_x", ctx)
    mesh = batch["mesh_points_norm"].to(device=dev, dtype=torch.float32)
    nrms = batch["mesh_normals"].to(device=dev, dtype=torch.float32)
    radius = batch["vessel_radius_mm"].to(dev).reshape(-1)
    v_max = model.head_v_max_mm_s / radius.clamp_min(1e-3)
    surf, tbias = _surface_cache(batch, model, dev)
    desc = model._surface_desc(surf, tbias)
    anchor = ctx[:, -1, 0:3].clone()
    horizon = int(model.horizon_len)
    lists = {k: [] for k in ("hit", "miss", "mind", "eye", "head", "head_pos", "head_vel",
                             "fix", "lat", "on", "cmd", "eye_orig")}
    done, c = 0, 0
    while done < steps:
        o = model._sample_chunk(ctx, surf, tbias, mesh, nrms, v_max, dt,
                                n_flow_steps, seed + 1000 * c, grad=False)
        take = min(horizon, steps - done)
        for k, src in (("hit", o["hit"]), ("miss", o["miss"]), ("mind", o["mind"]),
                       ("eye", o["eye"]), ("head", o["head"]), ("head_pos", o["head_pos"]),
                       ("head_vel", o["head_vel"]), ("fix", o["fix_logits"]),
                       ("lat", o["lat"]), ("on", o["onset_logits"]), ("cmd", o["cmd_raw"]),
                       ("eye_orig", o["eye_orig"])):
            lists[k].append(src[:, :take])
        if on_chunk is not None:
            info = {"onset_probs": torch.sigmoid(o["onset_logits"][:, :take]),
                    "miss": o["miss"][:, :take], "head_pos_norm": o["head_pos"][:, :take],
                    "end_step": done + take}
            on_chunk(o["lat"][:, :take], desc, done, info)
        if feedback:
            ctx = advance_context_window(ctx, o["hit"][:, :take], o["eye"][:, :take],
                                         o["head"][:, :take], o["head_pos"][:, :take],
                                         torch.sigmoid(o["fix_logits"][:, :take]), dt)
        done += take
        c += 1
    cat = {k: torch.cat(v, 1) for k, v in lists.items()}
    fmu, fls = model._fovea_params(cat["lat"], desc, anchor)
    out = {
        "gaze_hit_norm": cat["hit"], "snapped_pos_norm": cat["hit"], "raw_pos_norm": cat["hit"],
        "miss_prob": cat["miss"], "ray_min_dist": cat["mind"],
        "eye_dir": cat["eye"], "head_fwd": cat["head"],
        "head_pos_norm": cat["head_pos"], "head_vel_norm": cat["head_vel"],
        "fix_logits": cat["fix"], "onset_logits": cat["on"],
        "onset_probs": torch.sigmoid(cat["on"]),
        "pred_latents": cat["lat"], "future_latents": cat["lat"], "surface_desc": desc,
        "fovea_mu": fmu, "fovea_logstd": fls,
        "pred_speech_emb": F.normalize(model.speech_align_head(cat["lat"].mean(dim=1)), dim=-1, eps=1e-8),
        "rollout_backend": "raycast_flow_matching",
    }
    out.update(_rig_distribution_outputs(cat["eye_orig"], cat["hit"], cat["head_pos"], radius))
    h = out["gaze_hit_norm"]
    out["gaze_path_mm"] = ((h[:, 1:] - h[:, :-1]).norm(dim=-1).sum(1) * radius).mean()
    out.update(model._rig_diagnostics(cat["head_pos"], cat["head_vel"], cat["cmd"],
                                      batch["ctx_kin"].to(dev)[:, -1, 18:21], radius))
    for k in ("gaze_hit_norm", "head_pos_norm", "fix_logits", "pred_speech_emb", "miss_prob"):
        check_finite(f"rollout.{k}", out[k])
    return out

class SurfaceGroundedTrajectoryJEPA(nn.Module):
    def __init__(self, ctx_input_dim: int, kin_dim: int = 27, speech_dim: int = 1024,
                 horizon_len: int = 15, context_len: int = 30, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.1, ema_decay: float = 0.996,
                 ptv3_backbone: str = "ptv3_sonata", use_ptv3: bool = True,
                 n_flow_steps: int = 16, dt: float = 1.0 / 30.0,
                 k_sample_train: int = K_SAMPLE_TRAIN, k_sample_eval: int = K_SAMPLE_EVAL,
                 grad_checkpoint: bool = True, head_drag: float = HEAD_DRAG,
                 head_v_max_mm_s: float = HEAD_V_MAX_MM_S,
                 detach_every_chunks: int = 2, log_teacher_gap: bool = True,
                 global_pts: int = 12288, foveal_pts: int = 4096,
                 ctx_jitter: float = 0.01, feedback_noise: float = 0.02) -> None:
        super().__init__()
        self.horizon_len, self.context_len = horizon_len, context_len
        self.d_model, self.ema_decay = d_model, ema_decay
        self.ctx_input_dim, self.speech_dim, self.n_flow_steps = ctx_input_dim, speech_dim, n_flow_steps
        self.dt = float(dt)
        self.k_sample_train, self.k_sample_eval = int(k_sample_train), int(k_sample_eval)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.head_v_max_mm_s = float(head_v_max_mm_s)
        self.detach_every_chunks = int(detach_every_chunks)
        self.log_teacher_gap = bool(log_teacher_gap)
        self.surface_enc = FoveatedSurfaceEncoder(
            in_feat_dim=10, d_model=d_model, n_heads=n_heads, dropout=dropout,
            gaze_bias_scale=0.5, ptv3_backbone=ptv3_backbone, use_ptv3=use_ptv3,
            global_pts=global_pts, foveal_pts=foveal_pts)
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
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.traj_flow = FlowMatchingHead(STATE_DIM, d_model * 2 + 6, d_model * 2)
        self.aux_head = AuxKinematicHead(d_model, head_drag)
        self.speech_align_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, speech_dim))
        self.fovea_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(),
                                        nn.Linear(d_model, FOVEA_COMPONENTS * 4))
        self.ctx_jitter = float(ctx_jitter)
        self.feedback_noise = float(feedback_noise)
        self.origin_teacher_prob = 0.0

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def set_ptv3_trainable(self, trainable: bool) -> None:
        self.surface_enc.set_ptv3_trainable(trainable)

    @torch.no_grad()
    def update_ema_target(self) -> None:
        for po, pt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(self.ema_decay).add_(po.data, alpha=1.0 - self.ema_decay)
        for bo, bt in zip(self.context_encoder.buffers(), self.target_encoder.buffers()):
            bt.data.copy_(bo.data)

    def _surface_desc(self, surf_tokens: torch.Tensor, token_bias: torch.Tensor) -> torch.Tensor:
        w = F.softmax(token_bias / 0.5, dim=-1)
        pool = torch.bmm(w.unsqueeze(1), surf_tokens).squeeze(1)
        return self.desc_proj(pool).unsqueeze(1)

    def _fovea_params(self, lat: torch.Tensor, desc: torch.Tensor,
                      last_pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = lat.size(0)
        feat = torch.cat([lat.mean(dim=1), desc.squeeze(1)], dim=-1)
        raw = self.fovea_head(feat).view(b, FOVEA_COMPONENTS, 4)
        mu = last_pos.unsqueeze(1) + 0.5 * torch.tanh(raw[..., 0:3])
        logstd = raw[..., 3:4].clamp(min=math.log(FOVEA_SIGMA_MIN), max=math.log(FOVEA_SIGMA_MAX))
        return mu, logstd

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

    def _raycast(self, ed: torch.Tensor, origins: torch.Tensor,
                 mesh: torch.Tensor, nrms: torch.Tensor, use_ckpt: bool = False):
        b, h, _ = ed.shape
        flat_o = origins.reshape(-1, 3)
        dirs = ed.reshape(-1, 3)
        bidx = torch.arange(b, device=ed.device).repeat_interleave(h)
        if use_ckpt and torch.is_grad_enabled():
            fn = lambda o, d, m, n, i: raycast_to_mesh(o, d, m, n, i,
                                          r_hit=R_HIT, min_cos_inc=MIN_COS_INC)
            hit, miss, mind = checkpoint(fn, flat_o, dirs, mesh, nrms, bidx, use_reentrant=False)
        else:
            hit, miss, mind = raycast_to_mesh(flat_o, dirs, mesh, nrms, bidx,
                                  r_hit=R_HIT, min_cos_inc=MIN_COS_INC)
        hit, miss, mind = hit.view(b, h, 3), miss.view(b, h, 1), mind.view(b, h)
        cols = [hit[:, 0]]
        for j in range(1, h):
            carry = (miss[:, j, 0] > 0.5).unsqueeze(-1)
            cols.append(torch.where(carry, cols[-1], hit[:, j]))
        return torch.stack(cols, 1), miss, mind

    def _perturb_ctx(self, ctx: torch.Tensor, scale: float) -> torch.Tensor:
        """Constant-in-time offset on the 8 kinematic triples.

        A constant cancels EXACTLY in first and second finite differences, so it
        perturbs the position estimate without fabricating velocity (x1/dt) or
        acceleration (x1/dt^2). iid per-frame noise is amplified 30x / 900x at
        dt = 1/30 -- that is what produced head_speed_p95 = 399 mm/s.
        """
        if scale <= 0.0:
            return ctx
        b, t, _ = ctx.shape
        off = torch.randn(b, 1, 24, device=ctx.device, dtype=ctx.dtype) * scale
        scal = torch.randn(b, t, 3, device=ctx.device, dtype=ctx.dtype) * scale
        return torch.cat([ctx[..., :24] + off,
                          ctx[..., 24:27] + scal,
                          ctx[..., 27:]], dim=-1)
                          
    def _sample_chunk(self, ctx: torch.Tensor, surf: torch.Tensor, tbias: torch.Tensor,
                      mesh: torch.Tensor, nrms: torch.Tensor, v_max: torch.Tensor,
                      dt: float, k_sample: int, seed: int, grad: bool,
                      gt_eo: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if grad and self.training and self.ctx_jitter > 0:
            # constant-in-time offset on the 8 triples: cancels EXACTLY in the
            # first/second finite differences -> no fabricated velocity/accel.
            b_, t_, _ = ctx.shape
            off = torch.randn(b_, 1, 24, device=ctx.device, dtype=ctx.dtype) * self.ctx_jitter
            scal = torch.randn(b_, t_, 3, device=ctx.device, dtype=ctx.dtype) * self.ctx_jitter
            ctx = torch.cat([ctx[..., :24] + off, ctx[..., 24:27] + scal, ctx[..., 27:]], dim=-1)
        run = torch.enable_grad() if grad else torch.no_grad()
        with run:
            lat = self._predict_latents(self.context_encoder(ctx, surf, tbias))
            last_eye, last_hf = ctx[:, -1, 15:18], ctx[:, -1, 21:24]
            last_head = ctx[:, -1, 18:21]
            last_hvel = (ctx[:, -1, 18:21] - ctx[:, -2, 18:21]) / dt
            cond = self._condition(lat, surf, last_eye, last_hf)
            state = solve_flow(self.traj_flow, cond, STATE_DIM, k_sample, seed,
                               noise_scale=DIR_NOISE_SCALE, smooth=True,
                               checkpoint_grad=self.grad_checkpoint and grad)
            ed, hf = self._split_dirs(state, last_eye, last_hf)
            aux = self.aux_head(lat, last_head, last_hvel, v_max, dt)
            eye_in_head = ctx[:, -1, 12:15] - last_head
            eo = aux["head_pos_norm"] + eye_in_head.unsqueeze(1)
            origins, teacher = eo, 0.0
            if gt_eo is not None and self.training and self.origin_teacher_prob > 0.0:
                if torch.rand(1, device=ctx.device).item() < self.origin_teacher_prob:
                    origins, teacher = gt_eo, 1.0
            hit, miss, mind = self._raycast(ed, origins, mesh, nrms,
                                            use_ckpt=self.grad_checkpoint and grad)
        return {"lat": lat, "cond": cond, "state": state, "eye": ed, "head": hf,
                "head_pos": aux["head_pos_norm"], "head_vel": aux["head_vel_norm"],
                "cmd": aux["head_cmd"], "cmd_raw": aux["head_cmd_raw"],
                "eye_orig": eo, "origin_teacher": torch.tensor(teacher, device=ctx.device),
                "fix_logits": aux["fix_logits"],
                "onset_logits": aux["onset_logits"], "hit": hit, "miss": miss, "mind": mind}

    def _flow_velocity_loss(self, cond: torch.Tensor, gt_delta: torch.Tensor):
        b, h, _ = gt_delta.shape
        t = torch.rand(b, 1, 1, device=gt_delta.device)
        noise = DIR_NOISE_SCALE * smooth_noise(b, h, STATE_DIM, gt_delta.device)
        x_t = (1 - t) * noise + t * gt_delta
        v = self.traj_flow(x_t, t, cond)
        return F.mse_loss(v.to(torch.float32), (gt_delta - noise).to(torch.float32)), x_t, t

    def _rig_diagnostics(self, hp: torch.Tensor, hv: torch.Tensor, cmd: torch.Tensor,
                         last_head: torch.Tensor, radius: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            speed = hv.norm(dim=-1) * radius.reshape(-1, 1)
            drift = (hp - last_head.unsqueeze(1)).norm(dim=-1) * radius.reshape(-1, 1)
            return {
                "head_cmd_clip_frac": (cmd.norm(dim=-1) > 1.0).float().mean(),
                "head_speed_p95_mm": torch.quantile(speed.flatten().float(), 0.95),
                "head_speed_max_mm": speed.max(),
                "head_drift_mm": drift.max(dim=1).values.mean(),
                "tanh_saturation_frac": (cmd.abs() > HEAD_SAT_EPS).float().mean(),
            }

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        check_batch(batch, ("ctx_x", "ctx_kin", "mesh_points_norm", "mesh_normals",
                            "fut_pos_norm", "fut_kin", "fut_eye_dir", "fut_head_fwd",
                            "vessel_radius_mm"))
        dev = next(self.parameters()).device
        ctx = batch["ctx_x"].to(device=dev, dtype=torch.float32)
        check_finite("ctx_x", ctx)
        ck = batch["ctx_kin"].to(dev)
        mesh = batch["mesh_points_norm"].to(dev)
        nrms = batch["mesh_normals"].to(dev)
        radius = batch["vessel_radius_mm"].to(dev).reshape(-1)
        v_max = self.head_v_max_mm_s / radius.clamp_min(1e-3)
        gt_pos = batch["fut_pos_norm"].to(dev)
        gt_eye = batch["fut_eye_dir"].to(dev)
        gt_hf = batch["fut_head_fwd"].to(dev)
        fk = batch["fut_kin"].to(dev)
        fut_len, H, dt = gt_pos.size(1), self.horizon_len, self.dt
        n_chunks = int(math.ceil(fut_len / H))
        k_sample = self.k_sample_train if self.training else self.k_sample_eval
        surf, tbias = _surface_cache(batch, self, dev)
        desc = self._surface_desc(surf, tbias)
        anchor = ck[:, -1, 0:3]
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item()) if self.training else 0
        keys = ("hit", "eye", "head", "head_pos", "head_vel", "cmd", "cmd_raw",
                "eye_orig", "fix_logits", "onset_logits", "miss", "mind", "lat")
        acc: Dict[str, List[torch.Tensor]] = {k: [] for k in keys}
        tgt_l, flow_l, chunk_pos, chunk_miss, ot_l = [], [], [], [], []
        teacher_err_sum, sample_err_sum, n_err = 0.0, 0.0, 0
        for c in range(n_chunks):
            lo, hi = c * H, min((c + 1) * H, fut_len)
            take = hi - lo
            o = self._sample_chunk(ctx, surf, tbias, mesh, nrms, v_max, dt,
                                   k_sample, seed + 1000 * c, grad=True,
                                   gt_eo=fk[:, lo:hi, 12:15])
            cond = o["cond"][:, :take]
            gt_delta = torch.cat([
                gt_eye[:, lo:hi] - ctx[:, -1, 15:18].unsqueeze(1),
                gt_hf[:, lo:hi] - ctx[:, -1, 21:24].unsqueeze(1),
            ], dim=-1)
            fl, x_t, t = self._flow_velocity_loss(cond, gt_delta)
            flow_l.append(fl)
            for k in keys:
                acc[k].append(o[k][:, :take])
            ot_l.append(o["origin_teacher"])
            with torch.no_grad():
                fkc = fk[:, lo:hi]
                if fkc.size(-1) < self.ctx_input_dim:
                    fkc = torch.cat([fkc, torch.zeros((*fkc.shape[:-1], self.ctx_input_dim - fkc.size(-1)),
                                                      device=dev, dtype=fkc.dtype)], -1)
                tgt_l.append(self.target_encoder(fkc[..., :self.ctx_input_dim], surf, tbias))
                sp_err = (o["hit"][:, :take] - gt_pos[:, lo:hi]).norm(dim=-1)
                chunk_pos.append(sp_err.mean() * radius.mean())
                chunk_miss.append(o["miss"][:, :take].mean())
                if self.log_teacher_gap:
                    tx1 = flow_x1_estimate(self.traj_flow, x_t, t, cond)
                    ted, thf = self._split_dirs(tx1, ctx[:, -1, 15:18], ctx[:, -1, 21:24])
                    thit, _, _ = self._raycast(ted, o["eye_orig"][:, :take], mesh, nrms)
                    teacher_err_sum += float((thit - gt_pos[:, lo:hi]).norm(dim=-1).mean())
                    sample_err_sum += float(sp_err.mean())
                    n_err += 1
            ctx = advance_context_window(ctx, o["hit"][:, :take], o["eye"][:, :take],
                                         o["head"][:, :take], o["head_pos"][:, :take],
                                         torch.sigmoid(o["fix_logits"][:, :take]), dt)
            if self.training and self.feedback_noise > 0.0 and c > 0:
                ctx = self._perturb_ctx(ctx, self.feedback_noise * (0.5 + 0.5 * c))
            if self.detach_every_chunks > 0 and (c + 1) % self.detach_every_chunks == 0:
                ctx = ctx.detach()
        cat = {k: torch.cat(v, 1) for k, v in acc.items()}
        lat_all = cat["lat"]
        fmu, fls = self._fovea_params(lat_all, desc, anchor)
        out: Dict[str, Any] = {
            "gaze_hit_norm": cat["hit"], "snapped_pos_norm": cat["hit"], "raw_pos_norm": cat["hit"],
            "eye_dir": cat["eye"], "head_fwd": cat["head"],
            "head_pos_norm": cat["head_pos"], "head_vel_norm": cat["head_vel"],
            "miss_prob": cat["miss"], "ray_min_dist": cat["mind"],
            "fix_logits": cat["fix_logits"], "onset_logits": cat["onset_logits"],
            "onset_probs": torch.sigmoid(cat["onset_logits"]),
            "pred_latents": lat_all, "future_latents": lat_all,
            "target_latents": torch.cat(tgt_l, 1), "surface_desc": desc,
            "fovea_mu": fmu, "fovea_logstd": fls,
            "traj_flow_loss": torch.stack(flow_l).mean(),
            "pred_speech_emb": F.normalize(self.speech_align_head(lat_all.mean(1)), dim=-1, eps=1e-8),
            "raw_state": cat["cmd"],
            "origin_teacher_frac": torch.stack(ot_l).mean(),
            "per_chunk_pos_err_mm": torch.stack(chunk_pos),
            "per_chunk_miss": torch.stack(chunk_miss),
            "n_chunks": torch.tensor(float(n_chunks), device=dev),
            "rollout_backend": "raycast_flow_matching",
        }
        out.update(_rig_distribution_outputs(cat["eye_orig"], cat["hit"], cat["head_pos"], radius))
        out.update(self._rig_diagnostics(cat["head_pos"], cat["head_vel"], cat["cmd_raw"],
                                         ck[:, -1, 18:21], radius))
        h = cat["hit"]
        out["gaze_path_mm"] = ((h[:, 1:] - h[:, :-1]).norm(dim=-1).sum(1) * radius).mean().detach()
        if n_err:
            gap = (sample_err_sum - teacher_err_sum) / n_err
            out["sample_pos_err_mm"] = torch.tensor(sample_err_sum / n_err, device=dev) * radius.mean()
            out["teacher_pos_err_mm"] = torch.tensor(teacher_err_sum / n_err, device=dev) * radius.mean()
            out["sample_teacher_gap_mm"] = torch.tensor(gap, device=dev) * radius.mean()
        return out

    @torch.no_grad()
    def rollout_autoregressive(self, batch: Dict[str, Any], steps: Optional[int] = None,
                               dt: float = 1.0 / 30.0, n_flow_steps: Optional[int] = None,
                               seed: int = 0, feedback: bool = True) -> Dict[str, Any]:
        return chunked_flow_rollout(self, batch, int(steps or self.horizon_len), dt,
                                    int(n_flow_steps or self.k_sample_eval), seed, feedback)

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