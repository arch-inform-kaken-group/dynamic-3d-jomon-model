# from typing import Dict

# import torch
# import torch.nn as nn

# from models.encoders import (
#     ContextConditioningEncoder,
#     FoveatedSurfaceEncoder,
#     GazeBiasCrossAttentionBlock,
#     snap_to_surface_cloud,
# )


# def _to_param_device(module: nn.Module, tensor: torch.Tensor) -> torch.Tensor:
#     device = next(module.parameters()).device
#     return tensor.to(device=device)


# def _build_next_step_feature_vector(
#     prev_step_feat: torch.Tensor,
#     snapped_pos_norm: torch.Tensor,
#     prev_pos_norm: torch.Tensor,
#     prev_vel_norm: torch.Tensor,
#     eye_dir: torch.Tensor,
#     head_fwd: torch.Tensor,
#     fix_prob: torch.Tensor,
#     dt: float = 1.0 / 30.0,
# ) -> torch.Tensor:
#     """
#     Constructs the next closed-loop input frame (B, F_ctx) by updating position,
#     velocity, acceleration, eye/head directions, and fixation flag while zeroing
#     out speech channels during silent future rollout.
#     """
#     next_feat = torch.zeros_like(prev_step_feat)
#     vel_norm = (snapped_pos_norm - prev_pos_norm) / dt
#     acc_norm = (vel_norm - prev_vel_norm) / dt

#     # Layout in ctx_x:
#     # [0:3]=pos_norm, [3:6]=normals (carry), [6:9]=vel_norm, [9:12]=acc_norm,
#     # [12:15]=eye_orig_norm (carry), [15:18]=eye_dir, [18:21]=head_pos_norm (carry),
#     # [21:24]=head_fwd, [24:25]=ang_vel_norm, [25:26]=incidence_rad (carry), [26:27]=is_fixation
#     next_feat[:, 0:3] = snapped_pos_norm
#     next_feat[:, 3:6] = prev_step_feat[:, 3:6]
#     next_feat[:, 6:9] = vel_norm
#     next_feat[:, 9:12] = acc_norm
#     next_feat[:, 12:15] = prev_step_feat[:, 12:15]
#     next_feat[:, 15:18] = eye_dir
#     next_feat[:, 18:21] = prev_step_feat[:, 18:21]
#     next_feat[:, 21:24] = head_fwd
#     next_feat[:, 24:25] = torch.norm(vel_norm, dim=-1, keepdim=True)
#     next_feat[:, 25:26] = prev_step_feat[:, 25:26]
#     next_feat[:, 26:27] = (fix_prob >= 0.5).float().unsqueeze(-1)
#     return next_feat


# class _KinematicHead(nn.Module):
#     """Predicts future horizon surface positions (B, H, 3), eye/head directions, and fixation logits."""

#     def __init__(self, d_model: int = 256) -> None:
#         super().__init__()
#         self.delta_pos_head = nn.Linear(d_model, 3)
#         self.eye_dir_head = nn.Linear(d_model, 3)
#         self.head_fwd_head = nn.Linear(d_model, 3)
#         self.fixation_head = nn.Linear(d_model, 1)

#     def forward(
#         self,
#         h_fut: torch.Tensor,
#         last_pos_norm: torch.Tensor,
#         mesh_points_norm: torch.Tensor,
#     ) -> Dict[str, torch.Tensor]:
#         device = self.delta_pos_head.weight.device
#         h_fut = h_fut.to(device=device)
#         last_pos_norm = last_pos_norm.to(device=device)
#         mesh_points_norm = mesh_points_norm.to(device=device)

#         delta_step = self.delta_pos_head(h_fut)
#         raw_pos_norm = last_pos_norm.unsqueeze(1) + torch.cumsum(delta_step, dim=1)
#         snapped_pos_norm = snap_to_surface_cloud(raw_pos_norm, mesh_points_norm)

#         eye_dir = nn.functional.normalize(self.eye_dir_head(h_fut), dim=-1)
#         head_fwd = nn.functional.normalize(self.head_fwd_head(h_fut), dim=-1)
#         fix_logits = self.fixation_head(h_fut).squeeze(-1)

#         return {
#             "raw_pos_norm": raw_pos_norm,
#             "snapped_pos_norm": snapped_pos_norm,
#             "eye_dir": eye_dir,
#             "head_fwd": head_fwd,
#             "fix_logits": fix_logits,
#         }


# class GRUSeq2SeqBaseline(nn.Module):
#     """
#     Baseline 1: Causal GRU encoder-decoder forecasting future 30 Hz gaze trajectories
#     with closest-mesh surface snapping and speech modality dropout compatibility.
#     """

#     def __init__(
#         self,
#         input_dim: int,
#         horizon_len: int = 30,
#         d_model: int = 256,
#         num_layers: int = 2,
#         dropout: float = 0.1,
#     ) -> None:
#         super().__init__()
#         self.horizon_len = horizon_len
#         self.d_model = d_model

#         self.in_proj = nn.Sequential(
#             nn.Linear(input_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#         )
#         self.cond_enc = ContextConditioningEncoder(d_model=d_model)
#         self.surface_enc = FoveatedSurfaceEncoder(d_model=d_model, dropout=dropout)

#         self.enc_gru = nn.GRU(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=dropout if num_layers > 1 else 0.0,
#         )
#         self.dec_gru = nn.GRU(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=dropout if num_layers > 1 else 0.0,
#         )
#         self.kin_head = _KinematicHead(d_model=d_model)

#     def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
#         device = next(self.parameters()).device
#         ctx_x = batch["ctx_x"].to(device=device)
#         country_id = batch["country_id"].to(device=device)
#         artifact_type_id = batch["artifact_type_id"].to(device=device)
#         vessel_radius_mm = batch["vessel_radius_mm"].to(device=device)
#         cloud_feats = batch["cloud_feats"].to(device=device)
#         log_gaze_bias = batch["log_gaze_bias"].to(device=device)
#         last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
#         mesh_points_norm = batch["mesh_points_norm"].to(device=device)

#         bsz = ctx_x.size(0)
#         cond = self.cond_enc(country_id, artifact_type_id, vessel_radius_mm)
#         _, surf_summary = self.surface_enc(cloud_feats, log_gaze_bias)

#         seq_in = self.in_proj(ctx_x) + (cond + surf_summary).unsqueeze(1)
#         _, h_enc = self.enc_gru(seq_in)

#         dec_in = (cond + surf_summary).unsqueeze(1).expand(bsz, self.horizon_len, self.d_model)
#         h_dec, _ = self.dec_gru(dec_in, h_enc)

#         out = self.kin_head(h_dec, last_ctx_pos_norm, mesh_points_norm)
#         out["future_latents"] = h_dec
#         return out

#     @torch.no_grad()
#     def rollout_autoregressive(
#         self,
#         batch: Dict[str, torch.Tensor],
#         steps: int | None = None,
#         dt: float = 1.0 / 30.0,
#     ) -> Dict[str, torch.Tensor]:
#         """Closed-loop autoregressive rollout feeding each surface-snapped step back into the GRU."""
#         device = next(self.parameters()).device
#         n_steps = int(steps or self.horizon_len)

#         ctx_x = batch["ctx_x"].to(device=device).clone()
#         country_id = batch["country_id"].to(device=device)
#         artifact_type_id = batch["artifact_type_id"].to(device=device)
#         vessel_radius_mm = batch["vessel_radius_mm"].to(device=device)
#         cloud_feats = batch["cloud_feats"].to(device=device)
#         log_gaze_bias = batch["log_gaze_bias"].to(device=device)
#         last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
#         mesh_points_norm = batch["mesh_points_norm"].to(device=device)

#         cond = self.cond_enc(country_id, artifact_type_id, vessel_radius_mm)
#         _, surf_summary = self.surface_enc(cloud_feats, log_gaze_bias)
#         global_ctx = (cond + surf_summary).unsqueeze(1)

#         seq_in = self.in_proj(ctx_x) + global_ctx
#         _, h_state = self.enc_gru(seq_in)

#         cur_feat = ctx_x[:, -1, :].clone()
#         cur_pos = last_ctx_pos_norm.clone()
#         cur_vel = cur_feat[:, 6:9].clone()

#         pos_list, raw_list, eye_list, head_list, fix_list = [], [], [], [], []
#         for _ in range(n_steps):
#             step_in = self.in_proj(cur_feat.unsqueeze(1)) + global_ctx
#             h_out, h_state = self.dec_gru(step_in, h_state)
#             step_pred = self.kin_head(h_out, cur_pos, mesh_points_norm)

#             snapped_pos = step_pred["snapped_pos_norm"][:, 0, :]
#             raw_pos = step_pred["raw_pos_norm"][:, 0, :]
#             eye_dir = step_pred["eye_dir"][:, 0, :]
#             head_fwd = step_pred["head_fwd"][:, 0, :]
#             fix_logit = step_pred["fix_logits"][:, 0]

#             pos_list.append(snapped_pos)
#             raw_list.append(raw_pos)
#             eye_list.append(eye_dir)
#             head_list.append(head_fwd)
#             fix_list.append(fix_logit)

#             cur_feat = _build_next_step_feature_vector(
#                 prev_step_feat=cur_feat,
#                 snapped_pos_norm=snapped_pos,
#                 prev_pos_norm=cur_pos,
#                 prev_vel_norm=cur_vel,
#                 eye_dir=eye_dir,
#                 head_fwd=head_fwd,
#                 fix_prob=torch.sigmoid(fix_logit),
#                 dt=dt,
#             )
#             cur_vel = (snapped_pos - cur_pos) / dt
#             cur_pos = snapped_pos

#         return {
#             "raw_pos_norm": torch.stack(raw_list, dim=1),
#             "snapped_pos_norm": torch.stack(pos_list, dim=1),
#             "eye_dir": torch.stack(eye_list, dim=1),
#             "head_fwd": torch.stack(head_list, dim=1),
#             "fix_logits": torch.stack(fix_list, dim=1),
#         }


# class ScanpathFormer3DBaseline(nn.Module):
#     """
#     Baseline 2: Transformer encoder + learnable future horizon queries cross-attending
#     to temporal context and 4,096 foveated 3D mesh tokens with log(I_i + eps) gaze bias.
#     """

#     def __init__(
#         self,
#         input_dim: int,
#         context_len: int = 60,
#         horizon_len: int = 30,
#         d_model: int = 256,
#         n_heads: int = 8,
#         num_layers: int = 2,
#         dropout: float = 0.1,
#     ) -> None:
#         super().__init__()
#         self.horizon_len = horizon_len
#         self.d_model = d_model

#         self.in_proj = nn.Linear(input_dim, d_model)
#         self.pos_emb = nn.Parameter(torch.randn(1, context_len, d_model) * 0.02)
#         self.cond_enc = ContextConditioningEncoder(d_model=d_model)
#         self.surface_enc = FoveatedSurfaceEncoder(d_model=d_model, n_heads=n_heads, dropout=dropout)

#         enc_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=n_heads,
#             dim_feedforward=d_model * 2,
#             dropout=dropout,
#             activation="gelu",
#             batch_first=True,
#             norm_first=True,
#         )
#         self.temp_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

#         self.horizon_queries = nn.Parameter(torch.randn(1, horizon_len, d_model) * 0.02)
#         self.temp_cross_attn = nn.MultiheadAttention(
#             embed_dim=d_model,
#             num_heads=n_heads,
#             dropout=dropout,
#             batch_first=True,
#         )
#         self.norm_q = nn.LayerNorm(d_model)
#         self.surf_cross_block = GazeBiasCrossAttentionBlock(
#             d_model=d_model, n_heads=n_heads, dropout=dropout
#         )
#         self.kin_head = _KinematicHead(d_model=d_model)

#     def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
#         device = next(self.parameters()).device
#         ctx_x = batch["ctx_x"].to(device=device)
#         country_id = batch["country_id"].to(device=device)
#         artifact_type_id = batch["artifact_type_id"].to(device=device)
#         vessel_radius_mm = batch["vessel_radius_mm"].to(device=device)
#         cloud_feats = batch["cloud_feats"].to(device=device)
#         log_gaze_bias = batch["log_gaze_bias"].to(device=device)
#         last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
#         mesh_points_norm = batch["mesh_points_norm"].to(device=device)

#         bsz = ctx_x.size(0)
#         cond = self.cond_enc(country_id, artifact_type_id, vessel_radius_mm)
#         surf_tokens, _ = self.surface_enc(cloud_feats, log_gaze_bias)

#         t_len = ctx_x.size(1)
#         h_ctx = self.in_proj(ctx_x) + self.pos_emb[:, :t_len, :] + cond.unsqueeze(1)
#         h_ctx = self.temp_encoder(h_ctx)

#         q = self.horizon_queries.expand(bsz, -1, -1) + cond.unsqueeze(1)
#         q_ctx, _ = self.temp_cross_attn(query=q, key=h_ctx, value=h_ctx, need_weights=False)
#         q = self.norm_q(q + q_ctx)

#         h_fut = self.surf_cross_block(q, surf_tokens, log_gaze_bias)
#         out = self.kin_head(h_fut, last_ctx_pos_norm, mesh_points_norm)
#         out["future_latents"] = h_fut
#         return out

#     @torch.no_grad()
#     def rollout_autoregressive(
#         self,
#         batch: Dict[str, torch.Tensor],
#         steps: int | None = None,
#         dt: float = 1.0 / 30.0,
#     ) -> Dict[str, torch.Tensor]:
#         """Closed-loop sliding-window autoregressive rollout for 3D-ScanpathFormer."""
#         device = next(self.parameters()).device
#         n_steps = int(steps or self.horizon_len)

#         ctx_window = batch["ctx_x"].to(device=device).clone()
#         country_id = batch["country_id"].to(device=device)
#         artifact_type_id = batch["artifact_type_id"].to(device=device)
#         vessel_radius_mm = batch["vessel_radius_mm"].to(device=device)
#         cloud_feats = batch["cloud_feats"].to(device=device)
#         log_gaze_bias = batch["log_gaze_bias"].to(device=device)
#         last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
#         mesh_points_norm = batch["mesh_points_norm"].to(device=device)

#         bsz, t_len, _ = ctx_window.shape
#         cond = self.cond_enc(country_id, artifact_type_id, vessel_radius_mm)
#         surf_tokens, _ = self.surface_enc(cloud_feats, log_gaze_bias)

#         cur_pos = last_ctx_pos_norm.clone()
#         cur_vel = ctx_window[:, -1, 6:9].clone()

#         pos_list, raw_list, eye_list, head_list, fix_list = [], [], [], [], []
#         for _ in range(n_steps):
#             h_ctx = self.in_proj(ctx_window) + self.pos_emb[:, :t_len, :] + cond.unsqueeze(1)
#             h_ctx = self.temp_encoder(h_ctx)

#             q = self.horizon_queries[:, :1, :].expand(bsz, -1, -1) + cond.unsqueeze(1)
#             q_ctx, _ = self.temp_cross_attn(query=q, key=h_ctx, value=h_ctx, need_weights=False)
#             q = self.norm_q(q + q_ctx)
#             h_step = self.surf_cross_block(q, surf_tokens, log_gaze_bias)

#             step_pred = self.kin_head(h_step, cur_pos, mesh_points_norm)
#             snapped_pos = step_pred["snapped_pos_norm"][:, 0, :]
#             raw_pos = step_pred["raw_pos_norm"][:, 0, :]
#             eye_dir = step_pred["eye_dir"][:, 0, :]
#             head_fwd = step_pred["head_fwd"][:, 0, :]
#             fix_logit = step_pred["fix_logits"][:, 0]

#             pos_list.append(snapped_pos)
#             raw_list.append(raw_pos)
#             eye_list.append(eye_dir)
#             head_list.append(head_fwd)
#             fix_list.append(fix_logit)

#             next_feat = _build_next_step_feature_vector(
#                 prev_step_feat=ctx_window[:, -1, :],
#                 snapped_pos_norm=snapped_pos,
#                 prev_pos_norm=cur_pos,
#                 prev_vel_norm=cur_vel,
#                 eye_dir=eye_dir,
#                 head_fwd=head_fwd,
#                 fix_prob=torch.sigmoid(fix_logit),
#                 dt=dt,
#             )
#             ctx_window = torch.cat([ctx_window[:, 1:, :], next_feat.unsqueeze(1)], dim=1)
#             cur_vel = (snapped_pos - cur_pos) / dt
#             cur_pos = snapped_pos

#         return {
#             "raw_pos_norm": torch.stack(raw_list, dim=1),
#             "snapped_pos_norm": torch.stack(pos_list, dim=1),
#             "eye_dir": torch.stack(eye_list, dim=1),
#             "head_fwd": torch.stack(head_list, dim=1),
#             "fix_logits": torch.stack(fix_list, dim=1),
#         }

from typing import Dict

import torch
import torch.nn as nn

from models.encoders import (
    FoveatedSurfaceEncoder,
    GazeBiasCrossAttentionBlock,
    snap_to_surface_cloud,
)


def _to_param_device(module: nn.Module, tensor: torch.Tensor) -> torch.Tensor:
    device = next(module.parameters()).device
    return tensor.to(device=device)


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
    """
    Constructs the next closed-loop input frame (B, F_ctx) by updating position,
    velocity, acceleration, eye/head directions, and fixation flag while zeroing
    out speech channels during silent future rollout.
    """
    next_feat = torch.zeros_like(prev_step_feat)
    vel_norm = (snapped_pos_norm - prev_pos_norm) / dt
    acc_norm = (vel_norm - prev_vel_norm) / dt

    # Layout in ctx_x:
    # [0:3]=pos_norm, [3:6]=normals (carry), [6:9]=vel_norm, [9:12]=acc_norm,
    # [12:15]=eye_orig_norm (carry), [15:18]=eye_dir, [18:21]=head_pos_norm (carry),
    # [21:24]=head_fwd, [24:25]=ang_vel_norm, [25:26]=incidence_rad (carry), [26:27]=is_fixation
    next_feat[:, 0:3] = snapped_pos_norm
    next_feat[:, 3:6] = prev_step_feat[:, 3:6]
    next_feat[:, 6:9] = vel_norm
    next_feat[:, 9:12] = acc_norm
    next_feat[:, 12:15] = prev_step_feat[:, 12:15]
    next_feat[:, 15:18] = eye_dir
    next_feat[:, 18:21] = prev_step_feat[:, 18:21]
    next_feat[:, 21:24] = head_fwd
    next_feat[:, 24:25] = torch.norm(vel_norm, dim=-1, keepdim=True)
    next_feat[:, 25:26] = prev_step_feat[:, 25:26]
    next_feat[:, 26:27] = (fix_prob >= 0.5).float().unsqueeze(-1)
    return next_feat


class _KinematicHead(nn.Module):
    """Predicts future horizon surface positions (B, H, 3), eye/head directions, and fixation logits."""

    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.delta_pos_head = nn.Linear(d_model, 3)
        self.eye_dir_head = nn.Linear(d_model, 3)
        self.head_fwd_head = nn.Linear(d_model, 3)
        self.fixation_head = nn.Linear(d_model, 1)

    def forward(
        self,
        h_fut: torch.Tensor,
        last_pos_norm: torch.Tensor,
        mesh_points_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        device = self.delta_pos_head.weight.device
        h_fut = h_fut.to(device=device)
        last_pos_norm = last_pos_norm.to(device=device)
        mesh_points_norm = mesh_points_norm.to(device=device)

        delta_step = self.delta_pos_head(h_fut)
        raw_pos_norm = last_pos_norm.unsqueeze(1) + torch.cumsum(delta_step, dim=1)
        snapped_pos_norm = snap_to_surface_cloud(raw_pos_norm, mesh_points_norm)

        eye_dir = nn.functional.normalize(self.eye_dir_head(h_fut), dim=-1)
        head_fwd = nn.functional.normalize(self.head_fwd_head(h_fut), dim=-1)
        fix_logits = self.fixation_head(h_fut).squeeze(-1)

        return {
            "raw_pos_norm": raw_pos_norm,
            "snapped_pos_norm": snapped_pos_norm,
            "eye_dir": eye_dir,
            "head_fwd": head_fwd,
            "fix_logits": fix_logits,
        }


class GRUSeq2SeqBaseline(nn.Module):
    """
    Baseline 1: Causal GRU encoder-decoder forecasting future 30 Hz gaze trajectories
    with closest-mesh surface snapping and speech modality dropout compatibility.
    """

    def __init__(
        self,
        input_dim: int,
        horizon_len: int = 30,
        d_model: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.horizon_len = horizon_len
        self.d_model = d_model

        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.surface_enc = FoveatedSurfaceEncoder(d_model=d_model, dropout=dropout)

        self.enc_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dec_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.kin_head = _KinematicHead(d_model=d_model)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        ctx_x = batch["ctx_x"].to(device=device)
        cloud_feats = batch["cloud_feats"].to(device=device)
        log_gaze_bias = batch["log_gaze_bias"].to(device=device)
        last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
        mesh_points_norm = batch["mesh_points_norm"].to(device=device)

        bsz = ctx_x.size(0)
        _, surf_summary = self.surface_enc(cloud_feats, log_gaze_bias)

        seq_in = self.in_proj(ctx_x) + surf_summary.unsqueeze(1)
        _, h_enc = self.enc_gru(seq_in)

        dec_in = surf_summary.unsqueeze(1).expand(bsz, self.horizon_len, self.d_model)
        h_dec, _ = self.dec_gru(dec_in, h_enc)

        out = self.kin_head(h_dec, last_ctx_pos_norm, mesh_points_norm)
        out["future_latents"] = h_dec
        return out

    @torch.no_grad()
    def rollout_autoregressive(
        self,
        batch: Dict[str, torch.Tensor],
        steps: int | None = None,
        dt: float = 1.0 / 30.0,
    ) -> Dict[str, torch.Tensor]:
        """Closed-loop autoregressive rollout feeding each surface-snapped step back into the GRU."""
        device = next(self.parameters()).device
        n_steps = int(steps or self.horizon_len)

        ctx_x = batch["ctx_x"].to(device=device).clone()
        cloud_feats = batch["cloud_feats"].to(device=device)
        log_gaze_bias = batch["log_gaze_bias"].to(device=device)
        last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
        mesh_points_norm = batch["mesh_points_norm"].to(device=device)

        _, surf_summary = self.surface_enc(cloud_feats, log_gaze_bias)
        global_ctx = surf_summary.unsqueeze(1)

        seq_in = self.in_proj(ctx_x) + global_ctx
        _, h_state = self.enc_gru(seq_in)

        cur_feat = ctx_x[:, -1, :].clone()
        cur_pos = last_ctx_pos_norm.clone()
        cur_vel = cur_feat[:, 6:9].clone()

        pos_list, raw_list, eye_list, head_list, fix_list = [], [], [], [], []
        for _ in range(n_steps):
            step_in = self.in_proj(cur_feat.unsqueeze(1)) + global_ctx
            h_out, h_state = self.dec_gru(step_in, h_state)
            step_pred = self.kin_head(h_out, cur_pos, mesh_points_norm)

            snapped_pos = step_pred["snapped_pos_norm"][:, 0, :]
            raw_pos = step_pred["raw_pos_norm"][:, 0, :]
            eye_dir = step_pred["eye_dir"][:, 0, :]
            head_fwd = step_pred["head_fwd"][:, 0, :]
            fix_logit = step_pred["fix_logits"][:, 0]

            pos_list.append(snapped_pos)
            raw_list.append(raw_pos)
            eye_list.append(eye_dir)
            head_list.append(head_fwd)
            fix_list.append(fix_logit)

            cur_feat = _build_next_step_feature_vector(
                prev_step_feat=cur_feat,
                snapped_pos_norm=snapped_pos,
                prev_pos_norm=cur_pos,
                prev_vel_norm=cur_vel,
                eye_dir=eye_dir,
                head_fwd=head_fwd,
                fix_prob=torch.sigmoid(fix_logit),
                dt=dt,
            )
            cur_vel = (snapped_pos - cur_pos) / dt
            cur_pos = snapped_pos

        return {
            "raw_pos_norm": torch.stack(raw_list, dim=1),
            "snapped_pos_norm": torch.stack(pos_list, dim=1),
            "eye_dir": torch.stack(eye_list, dim=1),
            "head_fwd": torch.stack(head_list, dim=1),
            "fix_logits": torch.stack(fix_list, dim=1),
        }


class ScanpathFormer3DBaseline(nn.Module):
    """
    Baseline 2: Transformer encoder + learnable future horizon queries cross-attending
    to temporal context and 4,096 foveated 3D mesh tokens with log(I_i + eps) gaze bias.
    """

    def __init__(
        self,
        input_dim: int,
        context_len: int = 60,
        horizon_len: int = 30,
        d_model: int = 256,
        n_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.horizon_len = horizon_len
        self.d_model = d_model

        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, context_len, d_model) * 0.02)
        self.surface_enc = FoveatedSurfaceEncoder(d_model=d_model, n_heads=n_heads, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temp_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.horizon_queries = nn.Parameter(torch.randn(1, horizon_len, d_model) * 0.02)
        self.temp_cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_q = nn.LayerNorm(d_model)
        self.surf_cross_block = GazeBiasCrossAttentionBlock(
            d_model=d_model, n_heads=n_heads, dropout=dropout
        )
        self.kin_head = _KinematicHead(d_model=d_model)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        ctx_x = batch["ctx_x"].to(device=device)
        cloud_feats = batch["cloud_feats"].to(device=device)
        log_gaze_bias = batch["log_gaze_bias"].to(device=device)
        last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
        mesh_points_norm = batch["mesh_points_norm"].to(device=device)

        bsz = ctx_x.size(0)
        surf_tokens, _ = self.surface_enc(cloud_feats, log_gaze_bias)

        t_len = ctx_x.size(1)
        h_ctx = self.in_proj(ctx_x) + self.pos_emb[:, :t_len, :]
        h_ctx = self.temp_encoder(h_ctx)

        q = self.horizon_queries.expand(bsz, -1, -1)
        q_ctx, _ = self.temp_cross_attn(query=q, key=h_ctx, value=h_ctx, need_weights=False)
        q = self.norm_q(q + q_ctx)

        h_fut = self.surf_cross_block(q, surf_tokens, log_gaze_bias)
        out = self.kin_head(h_fut, last_ctx_pos_norm, mesh_points_norm)
        out["future_latents"] = h_fut
        return out

    @torch.no_grad()
    def rollout_autoregressive(
        self,
        batch: Dict[str, torch.Tensor],
        steps: int | None = None,
        dt: float = 1.0 / 30.0,
    ) -> Dict[str, torch.Tensor]:
        """Closed-loop sliding-window autoregressive rollout for 3D-ScanpathFormer."""
        device = next(self.parameters()).device
        n_steps = int(steps or self.horizon_len)

        ctx_window = batch["ctx_x"].to(device=device).clone()
        cloud_feats = batch["cloud_feats"].to(device=device)
        log_gaze_bias = batch["log_gaze_bias"].to(device=device)
        last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
        mesh_points_norm = batch["mesh_points_norm"].to(device=device)

        bsz, t_len, _ = ctx_window.shape
        surf_tokens, _ = self.surface_enc(cloud_feats, log_gaze_bias)

        cur_pos = last_ctx_pos_norm.clone()
        cur_vel = ctx_window[:, -1, 6:9].clone()

        pos_list, raw_list, eye_list, head_list, fix_list = [], [], [], [], []
        for _ in range(n_steps):
            h_ctx = self.in_proj(ctx_window) + self.pos_emb[:, :t_len, :]
            h_ctx = self.temp_encoder(h_ctx)

            q = self.horizon_queries[:, :1, :].expand(bsz, -1, -1)
            q_ctx, _ = self.temp_cross_attn(query=q, key=h_ctx, value=h_ctx, need_weights=False)
            q = self.norm_q(q + q_ctx)
            h_step = self.surf_cross_block(q, surf_tokens, log_gaze_bias)

            step_pred = self.kin_head(h_step, cur_pos, mesh_points_norm)
            snapped_pos = step_pred["snapped_pos_norm"][:, 0, :]
            raw_pos = step_pred["raw_pos_norm"][:, 0, :]
            eye_dir = step_pred["eye_dir"][:, 0, :]
            head_fwd = step_pred["head_fwd"][:, 0, :]
            fix_logit = step_pred["fix_logits"][:, 0]

            pos_list.append(snapped_pos)
            raw_list.append(raw_pos)
            eye_list.append(eye_dir)
            head_list.append(head_fwd)
            fix_list.append(fix_logit)

            next_feat = _build_next_step_feature_vector(
                prev_step_feat=ctx_window[:, -1, :],
                snapped_pos_norm=snapped_pos,
                prev_pos_norm=cur_pos,
                prev_vel_norm=cur_vel,
                eye_dir=eye_dir,
                head_fwd=head_fwd,
                fix_prob=torch.sigmoid(fix_logit),
                dt=dt,
            )
            ctx_window = torch.cat([ctx_window[:, 1:, :], next_feat.unsqueeze(1)], dim=1)
            cur_vel = (snapped_pos - cur_pos) / dt
            cur_pos = snapped_pos

        return {
            "raw_pos_norm": torch.stack(raw_list, dim=1),
            "snapped_pos_norm": torch.stack(pos_list, dim=1),
            "eye_dir": torch.stack(eye_list, dim=1),
            "head_fwd": torch.stack(head_list, dim=1),
            "fix_logits": torch.stack(fix_list, dim=1),
        }