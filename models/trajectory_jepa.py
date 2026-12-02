# from typing import Dict, Tuple

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from models.baselines import _KinematicHead, _build_next_step_feature_vector
# from models.encoders import ContextConditioningEncoder, FoveatedSurfaceEncoder, GazeBiasCrossAttentionBlock


# class _StepContextEncoder(nn.Module):
#     def __init__(self, in_dim: int, d_model: int = 256, n_heads: int = 8, dropout: float = 0.1) -> None:
#         super().__init__()
#         self.step_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
#         self.gru = nn.GRU(input_size=d_model, hidden_size=d_model, num_layers=2, batch_first=True, dropout=dropout)
#         self.gaze_cross = GazeBiasCrossAttentionBlock(d_model=d_model, n_heads=n_heads, dropout=dropout)

#     def forward(self, seq_x, cond_vec, surf_tokens, log_gaze_bias):
#         h = self.step_proj(seq_x) + cond_vec.unsqueeze(1)
#         h_seq, _ = self.gru(h)
#         return self.gaze_cross(h_seq, surf_tokens, log_gaze_bias)


# class SurfaceGroundedTrajectoryJEPA(nn.Module):
#     def __init__(self, ctx_input_dim: int, kin_dim: int = 27, speech_dim: int = 1024, horizon_len: int = 30,
#                  d_model: int = 256, n_heads: int = 8, dropout: float = 0.1, ema_decay: float = 0.996) -> None:
#         super().__init__()
#         self.horizon_len = horizon_len
#         self.d_model = d_model
#         self.ema_decay = ema_decay
#         self.ctx_input_dim = ctx_input_dim
#         self.cond_enc = ContextConditioningEncoder(d_model=d_model)
#         self.surface_enc = FoveatedSurfaceEncoder(d_model=d_model, n_heads=n_heads, dropout=dropout)
#         self.context_encoder = _StepContextEncoder(ctx_input_dim, d_model, n_heads, dropout)
#         self.target_encoder = _StepContextEncoder(ctx_input_dim, d_model, n_heads, dropout)
#         self.target_encoder.load_state_dict(self.context_encoder.state_dict())
#         for p in self.target_encoder.parameters():
#             p.requires_grad_(False)
#         self.horizon_step_emb = nn.Parameter(torch.randn(1, horizon_len, d_model) * 0.02)
#         self.predictor_gru = nn.GRU(input_size=d_model * 2, hidden_size=d_model, num_layers=2,
#                                     batch_first=True, dropout=dropout)
#         self.predictor_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
#                                             nn.GELU(), nn.Linear(d_model, d_model))
#         self.kin_head = _KinematicHead(d_model=d_model)
#         self.speech_align_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, speech_dim))

#     @torch.no_grad()
#     def update_ema_target(self) -> None:
#         for pq, pk in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
#             pk.data.mul_(self.ema_decay).add_(pq.data, alpha=1.0 - self.ema_decay)

#     def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
#         device = next(self.parameters()).device
#         ctx_x = batch["ctx_x"].to(device)
#         cond_vec = self.cond_enc(batch["country_id"].to(device), batch["artifact_type_id"].to(device),
#                                  batch["vessel_radius_mm"].to(device))
#         cloud_feats = batch["cloud_feats"].to(device)
#         log_gaze_bias = batch["log_gaze_bias"].to(device)
#         last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device)
#         mesh_points_norm = batch["mesh_points_norm"].to(device)
#         bsz = ctx_x.size(0)
#         surf_tokens, _ = self.surface_enc(cloud_feats, log_gaze_bias)
#         ctx_latents = self.context_encoder(ctx_x, cond_vec, surf_tokens, log_gaze_bias)
#         z_anchor = ctx_latents[:, -1, :]
#         rollout_in = torch.cat([z_anchor.unsqueeze(1).expand(bsz, self.horizon_len, self.d_model),
#                                 self.horizon_step_emb.expand(bsz, -1, -1) + cond_vec.unsqueeze(1)], dim=-1)
#         pred_seq, _ = self.predictor_gru(rollout_in)
#         pred_latents = self.predictor_proj(pred_seq)
#         out = self.kin_head(pred_latents, last_ctx_pos_norm, mesh_points_norm)
#         out["pred_latents"] = pred_latents
#         out["future_latents"] = pred_latents
#         out["pred_speech_emb"] = F.normalize(self.speech_align_head(pred_latents.mean(dim=1)), dim=-1, eps=1e-8)
#         if batch.get("fut_kin") is not None:
#             with torch.no_grad():
#                 fut_kin = batch["fut_kin"].to(device)
#                 if fut_kin.size(-1) < self.ctx_input_dim:
#                     pad = torch.zeros((*fut_kin.shape[:-1], self.ctx_input_dim - fut_kin.size(-1)),
#                                       device=device, dtype=fut_kin.dtype)
#                     fut_x = torch.cat([fut_kin, pad], dim=-1)
#                 else:
#                     fut_x = fut_kin[..., : self.ctx_input_dim]
#                 out["target_latents"] = self.target_encoder(fut_x, cond_vec, surf_tokens, log_gaze_bias)
#         return out

#     @torch.no_grad()
#     def rollout_autoregressive(self, batch: Dict[str, torch.Tensor], steps: int | None = None,
#                                dt: float = 1.0 / 30.0) -> Dict[str, torch.Tensor]:
#         device = next(self.parameters()).device
#         n_steps = int(steps or self.horizon_len)
#         ctx_window = batch["ctx_x"].to(device).clone()
#         cond_vec = self.cond_enc(batch["country_id"].to(device), batch["artifact_type_id"].to(device),
#                                  batch["vessel_radius_mm"].to(device))
#         cloud_feats = batch["cloud_feats"].to(device)
#         log_gaze_bias = batch["log_gaze_bias"].to(device)
#         mesh_points_norm = batch["mesh_points_norm"].to(device)
#         bsz = ctx_window.size(0)
#         surf_tokens, _ = self.surface_enc(cloud_feats, log_gaze_bias)
#         cur_pos = batch["last_ctx_pos_norm"].to(device).clone()
#         cur_vel = ctx_window[:, -1, 6:9].clone()
#         pos_list, raw_list, eye_list, head_list, fix_list, lat_list, sp_list = [], [], [], [], [], [], []
#         for s_idx in range(n_steps):
#             ctx_latents = self.context_encoder(ctx_window, cond_vec, surf_tokens, log_gaze_bias)
#             z_anchor = ctx_latents[:, -1, :]
#             emb_idx = min(s_idx, self.horizon_len - 1)
#             step_emb = self.horizon_step_emb[:, emb_idx:emb_idx + 1, :].expand(bsz, -1, -1)
#             rollout_in = torch.cat([z_anchor.unsqueeze(1), step_emb + cond_vec.unsqueeze(1)], dim=-1)
#             pred_seq, _ = self.predictor_gru(rollout_in)
#             z_next = self.predictor_proj(pred_seq)
#             sp_pred = self.kin_head(z_next, cur_pos, mesh_points_norm)
#             snapped = sp_pred["snapped_pos_norm"][:, 0, :]
#             fix_logit = sp_pred["fix_logits"][:, 0]
#             eye_dir = sp_pred["eye_dir"][:, 0, :]
#             head_fwd = sp_pred["head_fwd"][:, 0, :]
#             pos_list.append(snapped)
#             raw_list.append(sp_pred["raw_pos_norm"][:, 0, :])
#             eye_list.append(eye_dir)
#             head_list.append(head_fwd)
#             fix_list.append(fix_logit)
#             lat_list.append(z_next[:, 0, :])
#             sp_list.append(F.normalize(self.speech_align_head(z_next[:, 0, :]), dim=-1, eps=1e-8))
#             nxt = _build_next_step_feature_vector(ctx_window[:, -1, :], snapped, cur_pos, cur_vel,
#                                                   eye_dir, head_fwd, torch.sigmoid(fix_logit), dt)
#             ctx_window = torch.cat([ctx_window[:, 1:, :], nxt.unsqueeze(1)], dim=1)
#             cur_vel = (snapped - cur_pos) / dt
#             cur_pos = snapped
#         pred_latents = torch.stack(lat_list, dim=1)
#         return {"raw_pos_norm": torch.stack(raw_list, dim=1), "snapped_pos_norm": torch.stack(pos_list, dim=1),
#                 "eye_dir": torch.stack(eye_list, dim=1), "head_fwd": torch.stack(head_list, dim=1),
#                 "fix_logits": torch.stack(fix_list, dim=1), "pred_latents": pred_latents,
#                 "future_latents": pred_latents,
#                 "pred_speech_emb": F.normalize(torch.stack(sp_list, dim=1).mean(dim=1), dim=-1, eps=1e-8)}


# def compute_vicreg_loss(z_pred: torch.Tensor, z_target: torch.Tensor, sim_coeff: float = 25.0,
#                         std_coeff: float = 25.0, cov_coeff: float = 1.0) -> Dict[str, torch.Tensor]:
#     z_p = z_pred.reshape(-1, z_pred.size(-1))
#     z_t = z_target.to(device=z_p.device, dtype=z_p.dtype).detach().reshape(-1, z_target.size(-1))
#     jepa_loss = F.smooth_l1_loss(z_p, z_t, beta=0.5)
#     std_p = torch.sqrt(z_p.var(dim=0, unbiased=False) + 1e-4)
#     std_t = torch.sqrt(z_t.var(dim=0, unbiased=False) + 1e-4)
#     var_loss = 0.5 * (F.relu(1.0 - std_p).mean() + F.relu(1.0 - std_t).mean())
#     n, dim = z_p.shape
#     if n > 1:
#         zc = z_p - z_p.mean(dim=0, keepdim=True)
#         cov = (zc.T @ zc) / float(n - 1)
#         off = cov - torch.diag(torch.diag(cov))
#         cov_loss = (off ** 2).sum() / float(dim)
#     else:
#         cov_loss = torch.tensor(0.0, device=z_p.device)
#     total = sim_coeff * jepa_loss + std_coeff * var_loss + cov_coeff * cov_loss
#     return {"jepa_total": total, "jepa_smooth_l1": jepa_loss, "vicreg_var": var_loss, "vicreg_cov": cov_loss}


# def compute_trajectory_losses(
#     model_name: str, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor],
#     pos_weight: float = 10.0, dir_weight: float = 1.0, fix_weight: float = 0.5,
#     jepa_weight: float = 1.0, speech_weight: float = 0.2,
# ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
#     snapped_pos = outputs["snapped_pos_norm"]
#     device = snapped_pos.device
#     gt_pos = batch["fut_pos_norm"].to(device)
#     l2_pos = torch.norm(snapped_pos - gt_pos, dim=-1).mean()
#     huber_pos = F.smooth_l1_loss(snapped_pos, gt_pos, beta=0.02)
#     pos_loss = pos_weight * (l2_pos + huber_pos)
#     eye_cos = 1.0 - F.cosine_similarity(outputs["eye_dir"], batch["fut_eye_dir"].to(device), dim=-1, eps=1e-8).mean()
#     head_cos = 1.0 - F.cosine_similarity(outputs["head_fwd"], batch["fut_head_fwd"].to(device), dim=-1, eps=1e-8).mean()
#     dir_loss = dir_weight * (0.5 * eye_cos + 0.5 * head_cos)
#     fix_loss = fix_weight * F.binary_cross_entropy_with_logits(outputs["fix_logits"], batch["fut_fixation"].to(device))
#     total = pos_loss + dir_loss + fix_loss
#     metrics: Dict[str, torch.Tensor] = {"pos_loss": pos_loss.detach(), "dir_loss": dir_loss.detach(),
#         "fix_loss": fix_loss.detach(), "jepa_loss": torch.tensor(0.0, device=device),
#         "speech_loss": torch.tensor(0.0, device=device)}
#     if model_name == "jepa" and "pred_latents" in outputs and "target_latents" in outputs:
#         jd = compute_vicreg_loss(outputs["pred_latents"], outputs["target_latents"])
#         j_term = jepa_weight * jd["jepa_total"]
#         total = total + j_term
#         metrics["jepa_loss"] = j_term.detach()
#         metrics["vicreg_var"] = jd["vicreg_var"].detach()
#         metrics["vicreg_cov"] = jd["vicreg_cov"].detach()
#     has_speech = batch["has_speech_target"].to(device) > 0.5
#     if torch.any(has_speech) and "pred_speech_emb" in outputs:
#         raw_tgt = batch["target_speech_emb"].to(device)[has_speech]
#         raw_pred = outputs["pred_speech_emb"][has_speech]
#         valid = raw_tgt.norm(dim=-1) > 1e-6
#         if torch.any(valid):
#             tgt = F.normalize(raw_tgt[valid], dim=-1, eps=1e-8)
#             pred = F.normalize(raw_pred[valid], dim=-1, eps=1e-8)
#             sp_loss = speech_weight * (1.0 - F.cosine_similarity(pred, tgt, dim=-1, eps=1e-8).mean())
#             total = total + sp_loss
#             metrics["speech_loss"] = sp_loss.detach()
#     metrics["loss"] = total
#     return total, metrics


from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines import _KinematicHead, _build_next_step_feature_vector
from models.encoders import FoveatedSurfaceEncoder, GazeBiasCrossAttentionBlock


class _StepContextEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 256, n_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.step_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            dropout=dropout if d_model > 0 else 0.0,
        )
        self.gaze_cross = GazeBiasCrossAttentionBlock(d_model=d_model, n_heads=n_heads, dropout=dropout)

    def forward(
        self,
        seq_x: torch.Tensor,
        surf_tokens: torch.Tensor,
        log_gaze_bias: torch.Tensor,
    ) -> torch.Tensor:
        h = self.step_proj(seq_x)
        h_seq, _ = self.gru(h)
        return self.gaze_cross(h_seq, surf_tokens, log_gaze_bias)


class SurfaceGroundedTrajectoryJEPA(nn.Module):
    """
    Trajectory model + JEPA latent predictor grounded on PTv3 + foveated 3D surface tokens.
    """

    def __init__(
        self,
        ctx_input_dim: int,
        kin_dim: int = 27,
        speech_dim: int = 1024,
        horizon_len: int = 30,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1,
        ema_decay: float = 0.996,
        ptv3_backbone: str = "ptv3_sonata",
        use_ptv3: bool = True,
    ) -> None:
        super().__init__()
        self.horizon_len = horizon_len
        self.d_model = d_model
        self.ema_decay = ema_decay
        self.ctx_input_dim = ctx_input_dim
        self.kin_dim = kin_dim
        self.ptv3_backbone = ptv3_backbone
        self.use_ptv3 = use_ptv3

        self.surface_enc = FoveatedSurfaceEncoder(
            in_feat_dim=10,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            ptv3_backbone=ptv3_backbone,
            use_ptv3=use_ptv3,
        )
        self.context_encoder = _StepContextEncoder(ctx_input_dim, d_model, n_heads, dropout)
        self.target_encoder = _StepContextEncoder(ctx_input_dim, d_model, n_heads, dropout)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.horizon_step_emb = nn.Parameter(torch.randn(1, horizon_len, d_model) * 0.02)
        self.predictor_gru = nn.GRU(
            input_size=d_model * 2,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.predictor_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.kin_head = _KinematicHead(d_model=d_model)
        self.speech_align_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, speech_dim),
        )

    def set_ptv3_trainable(self, trainable: bool) -> None:
        self.surface_enc.set_ptv3_trainable(trainable)

    @torch.no_grad()
    def update_ema_target(self) -> None:
        for pq, pk in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            pk.data.mul_(self.ema_decay).add_(pq.data, alpha=1.0 - self.ema_decay)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        ctx_x = batch["ctx_x"].to(device)
        cloud_feats = batch["cloud_feats"].to(device)
        log_gaze_bias = batch["log_gaze_bias"].to(device)
        last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device)
        mesh_points_norm = batch["mesh_points_norm"].to(device)
        bsz = ctx_x.size(0)

        surf_tokens, _ = self.surface_enc(cloud_feats, log_gaze_bias)
        ctx_latents = self.context_encoder(ctx_x, surf_tokens, log_gaze_bias)
        z_anchor = ctx_latents[:, -1, :]

        rollout_in = torch.cat(
            [
                z_anchor.unsqueeze(1).expand(bsz, self.horizon_len, self.d_model),
                self.horizon_step_emb.expand(bsz, -1, -1),
            ],
            dim=-1,
        )
        pred_seq, _ = self.predictor_gru(rollout_in)
        pred_latents = self.predictor_proj(pred_seq)

        out = self.kin_head(pred_latents, last_ctx_pos_norm, mesh_points_norm)
        out["pred_latents"] = pred_latents
        out["future_latents"] = pred_latents
        out["pred_speech_emb"] = F.normalize(
            self.speech_align_head(pred_latents.mean(dim=1)), dim=-1, eps=1e-8
        )

        if batch.get("fut_kin") is not None:
            with torch.no_grad():
                fut_kin = batch["fut_kin"].to(device)
                if fut_kin.size(-1) < self.ctx_input_dim:
                    pad = torch.zeros(
                        (*fut_kin.shape[:-1], self.ctx_input_dim - fut_kin.size(-1)),
                        device=device,
                        dtype=fut_kin.dtype,
                    )
                    fut_x = torch.cat([fut_kin, pad], dim=-1)
                else:
                    fut_x = fut_kin[..., : self.ctx_input_dim]
                out["target_latents"] = self.target_encoder(fut_x, surf_tokens, log_gaze_bias)
        return out

    @torch.no_grad()
    def rollout_autoregressive(
        self,
        batch: Dict[str, torch.Tensor],
        steps: int | None = None,
        dt: float = 1.0 / 30.0,
    ) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        n_steps = int(steps or self.horizon_len)
        ctx_window = batch["ctx_x"].to(device).clone()
        cloud_feats = batch["cloud_feats"].to(device)
        log_gaze_bias = batch["log_gaze_bias"].to(device)
        mesh_points_norm = batch["mesh_points_norm"].to(device)
        bsz = ctx_window.size(0)

        surf_tokens, _ = self.surface_enc(cloud_feats, log_gaze_bias)
        cur_pos = batch["last_ctx_pos_norm"].to(device).clone()
        cur_vel = ctx_window[:, -1, 6:9].clone()

        pos_list, raw_list, eye_list, head_list, fix_list, lat_list, sp_list = [], [], [], [], [], [], []
        for s_idx in range(n_steps):
            ctx_latents = self.context_encoder(ctx_window, surf_tokens, log_gaze_bias)
            z_anchor = ctx_latents[:, -1, :]
            emb_idx = min(s_idx, self.horizon_len - 1)
            step_emb = self.horizon_step_emb[:, emb_idx : emb_idx + 1, :].expand(bsz, -1, -1)
            rollout_in = torch.cat([z_anchor.unsqueeze(1), step_emb], dim=-1)
            pred_seq, _ = self.predictor_gru(rollout_in)
            z_next = self.predictor_proj(pred_seq)

            sp_pred = self.kin_head(z_next, cur_pos, mesh_points_norm)
            snapped = sp_pred["snapped_pos_norm"][:, 0, :]
            fix_logit = sp_pred["fix_logits"][:, 0]
            eye_dir = sp_pred["eye_dir"][:, 0, :]
            head_fwd = sp_pred["head_fwd"][:, 0, :]

            pos_list.append(snapped)
            raw_list.append(sp_pred["raw_pos_norm"][:, 0, :])
            eye_list.append(eye_dir)
            head_list.append(head_fwd)
            fix_list.append(fix_logit)
            lat_list.append(z_next[:, 0, :])
            sp_list.append(F.normalize(self.speech_align_head(z_next[:, 0, :]), dim=-1, eps=1e-8))

            nxt = _build_next_step_feature_vector(
                ctx_window[:, -1, :],
                snapped,
                cur_pos,
                cur_vel,
                eye_dir,
                head_fwd,
                torch.sigmoid(fix_logit),
                dt,
            )
            ctx_window = torch.cat([ctx_window[:, 1:, :], nxt.unsqueeze(1)], dim=1)
            cur_vel = (snapped - cur_pos) / dt
            cur_pos = snapped

        pred_latents = torch.stack(lat_list, dim=1)
        return {
            "raw_pos_norm": torch.stack(raw_list, dim=1),
            "snapped_pos_norm": torch.stack(pos_list, dim=1),
            "eye_dir": torch.stack(eye_list, dim=1),
            "head_fwd": torch.stack(head_list, dim=1),
            "fix_logits": torch.stack(fix_list, dim=1),
            "pred_latents": pred_latents,
            "future_latents": pred_latents,
            "pred_speech_emb": F.normalize(torch.stack(sp_list, dim=1).mean(dim=1), dim=-1, eps=1e-8),
        }


def compute_vicreg_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
) -> Dict[str, torch.Tensor]:
    z_p = z_pred.reshape(-1, z_pred.size(-1))
    z_t = z_target.to(device=z_p.device, dtype=z_p.dtype).detach().reshape(-1, z_target.size(-1))
    jepa_loss = F.smooth_l1_loss(z_p, z_t, beta=0.5)
    std_p = torch.sqrt(z_p.var(dim=0, unbiased=False) + 1e-4)
    std_t = torch.sqrt(z_t.var(dim=0, unbiased=False) + 1e-4)
    var_loss = 0.5 * (F.relu(1.0 - std_p).mean() + F.relu(1.0 - std_t).mean())
    n, dim = z_p.shape
    if n > 1:
        zc = z_p - z_p.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / float(n - 1)
        off = cov - torch.diag(torch.diag(cov))
        cov_loss = (off ** 2).sum() / float(dim)
    else:
        cov_loss = torch.tensor(0.0, device=z_p.device)
    total = sim_coeff * jepa_loss + std_coeff * var_loss + cov_coeff * cov_loss
    return {"jepa_total": total, "jepa_smooth_l1": jepa_loss, "vicreg_var": var_loss, "vicreg_cov": cov_loss}


def compute_trajectory_losses(
    model_name: str,
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    pos_weight: float = 10.0,
    dir_weight: float = 1.0,
    fix_weight: float = 0.5,
    jepa_weight: float = 1.0,
    speech_weight: float = 0.2,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    snapped_pos = outputs["snapped_pos_norm"]
    device = snapped_pos.device
    gt_pos = batch["fut_pos_norm"].to(device)
    l2_pos = torch.norm(snapped_pos - gt_pos, dim=-1).mean()
    huber_pos = F.smooth_l1_loss(snapped_pos, gt_pos, beta=0.02)
    pos_loss = pos_weight * (l2_pos + huber_pos)

    eye_cos = 1.0 - F.cosine_similarity(outputs["eye_dir"], batch["fut_eye_dir"].to(device), dim=-1, eps=1e-8).mean()
    head_cos = 1.0 - F.cosine_similarity(outputs["head_fwd"], batch["fut_head_fwd"].to(device), dim=-1, eps=1e-8).mean()
    dir_loss = dir_weight * (0.5 * eye_cos + 0.5 * head_cos)

    fix_loss = fix_weight * F.binary_cross_entropy_with_logits(outputs["fix_logits"], batch["fut_fixation"].to(device))
    total = pos_loss + dir_loss + fix_loss
    metrics: Dict[str, torch.Tensor] = {
        "pos_loss": pos_loss.detach(),
        "dir_loss": dir_loss.detach(),
        "fix_loss": fix_loss.detach(),
        "jepa_loss": torch.tensor(0.0, device=device),
        "speech_loss": torch.tensor(0.0, device=device),
    }
    if model_name in ("jepa", "jepa_text", "ptv3_jepa_qwen") and "pred_latents" in outputs and "target_latents" in outputs:
        jd = compute_vicreg_loss(outputs["pred_latents"], outputs["target_latents"])
        j_term = jepa_weight * jd["jepa_total"]
        total = total + j_term
        metrics["jepa_loss"] = j_term.detach()
        metrics["vicreg_var"] = jd["vicreg_var"].detach()
        metrics["vicreg_cov"] = jd["vicreg_cov"].detach()

    has_speech = batch["has_speech_target"].to(device) > 0.5
    if torch.any(has_speech) and "pred_speech_emb" in outputs:
        raw_tgt = batch["target_speech_emb"].to(device)[has_speech]
        raw_pred = outputs["pred_speech_emb"][has_speech]
        valid = raw_tgt.norm(dim=-1) > 1e-6
        if torch.any(valid):
            tgt = F.normalize(raw_tgt[valid], dim=-1, eps=1e-8)
            pred = F.normalize(raw_pred[valid], dim=-1, eps=1e-8)
            sp_loss = speech_weight * (1.0 - F.cosine_similarity(pred, tgt, dim=-1, eps=1e-8).mean())
            total = total + sp_loss
            metrics["speech_loss"] = sp_loss.detach()

    metrics["loss"] = total
    return total, metrics