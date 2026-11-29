import copy
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines import _KinematicHead, _build_next_step_feature_vector
from models.encoders import (
    ContextConditioningEncoder,
    FoveatedSurfaceEncoder,
    GazeBiasCrossAttentionBlock,
)


class _StepContextEncoder(nn.Module):
    """Encodes a sequence of frames (B, T, F_in) + 3D surface context into step latents (B, T, D)."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.step_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.gaze_cross = GazeBiasCrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )

    def forward(
        self,
        seq_x: torch.Tensor,
        cond_vec: torch.Tensor,
        surf_tokens: torch.Tensor,
        log_gaze_bias: torch.Tensor,
    ) -> torch.Tensor:
        h = self.step_proj(seq_x) + cond_vec.unsqueeze(1)
        h_seq, _ = self.gru(h)
        h_grounded = self.gaze_cross(h_seq, surf_tokens, log_gaze_bias)
        return h_grounded


class SurfaceGroundedTrajectoryJEPA(nn.Module):
    """
    Primary Stage 5 Model: Surface-Grounded Trajectory-JEPA.
    - Context encoder f_theta over history window + foveated 3D surface tokens with log(I_i + eps) bias
    - EMA target encoder f_{theta_bar} over future horizon kinematics
    - Continuous latent rollout predictor g_phi forecasting future horizon latents Z_hat_{t+1..t+H}
    - Surface-snapped kinematic head + optional speech-embedding alignment head on spoken train windows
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
    ) -> None:
        super().__init__()
        self.horizon_len = horizon_len
        self.d_model = d_model
        self.ema_decay = ema_decay

        self.cond_enc = ContextConditioningEncoder(d_model=d_model)
        self.surface_enc = FoveatedSurfaceEncoder(d_model=d_model, n_heads=n_heads, dropout=dropout)

        self.ctx_input_dim = ctx_input_dim
        self.context_encoder = _StepContextEncoder(
            in_dim=ctx_input_dim,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.target_encoder = _StepContextEncoder(
            in_dim=ctx_input_dim,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        # Continuous latent rollout predictor g_phi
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

    @torch.no_grad()
    def update_ema_target(self) -> None:
        for param_q, param_k in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.mul_(self.ema_decay).add_(param_q.data, alpha=1.0 - self.ema_decay)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        ctx_x = batch["ctx_x"]  # (B, T_ctx, F_ctx)
        bsz = ctx_x.size(0)

        cond_vec = self.cond_enc(
            batch["country_id"],
            batch["artifact_type_id"],
            batch["vessel_radius_mm"],
        )
        surf_tokens, _ = self.surface_enc(batch["cloud_feats"], batch["log_gaze_bias"])

        ctx_latents = self.context_encoder(
            ctx_x, cond_vec, surf_tokens, batch["log_gaze_bias"]
        )  # (B, T_ctx, D)
        z_anchor = ctx_latents[:, -1, :]  # (B, D)

        rollout_in = torch.cat(
            [
                z_anchor.unsqueeze(1).expand(bsz, self.horizon_len, self.d_model),
                self.horizon_step_emb.expand(bsz, -1, -1) + cond_vec.unsqueeze(1),
            ],
            dim=-1,
        )
        pred_seq, _ = self.predictor_gru(rollout_in)
        pred_latents = self.predictor_proj(pred_seq)  # (B, H, D)

        out = self.kin_head(pred_latents, batch["last_ctx_pos_norm"], batch["mesh_points_norm"])
        out["pred_latents"] = pred_latents
        out["future_latents"] = pred_latents
        out["pred_speech_emb"] = F.normalize(self.speech_align_head(pred_latents.mean(dim=1)), dim=-1)

        if "fut_kin" in batch:
            with torch.no_grad():
                fut_kin = batch["fut_kin"]
                if fut_kin.size(-1) < self.ctx_input_dim:
                    pad = torch.zeros(
                        (*fut_kin.shape[:-1], self.ctx_input_dim - fut_kin.size(-1)),
                        device=fut_kin.device,
                        dtype=fut_kin.dtype,
                    )
                    fut_x = torch.cat([fut_kin, pad], dim=-1)
                else:
                    fut_x = fut_kin[..., : self.ctx_input_dim]
                target_latents = self.target_encoder(
                    fut_x, cond_vec, surf_tokens, batch["log_gaze_bias"]
                )
            out["target_latents"] = target_latents

        return out

    @torch.no_grad()
    def rollout_autoregressive(
        self,
        batch: Dict[str, torch.Tensor],
        steps: int | None = None,
        dt: float = 1.0 / 30.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Closed-loop autoregressive rollout for Trajectory-JEPA:
        encodes the sliding context window through f_theta + surface cross-attention,
        predicts the next latent step via g_phi, decodes & snaps onto the 3D mesh,
        and feeds the snapped kinematic state back into the context window.
        """
        n_steps = int(steps or self.horizon_len)
        ctx_window = batch["ctx_x"].clone()
        bsz = ctx_window.size(0)

        cond_vec = self.cond_enc(
            batch["country_id"],
            batch["artifact_type_id"],
            batch["vessel_radius_mm"],
        )
        surf_tokens, _ = self.surface_enc(batch["cloud_feats"], batch["log_gaze_bias"])

        cur_pos = batch["last_ctx_pos_norm"].clone()
        cur_vel = ctx_window[:, -1, 6:9].clone()

        pos_list, raw_list, eye_list, head_list, fix_list, lat_list = [], [], [], [], [], []
        for s_idx in range(n_steps):
            ctx_latents = self.context_encoder(
                ctx_window, cond_vec, surf_tokens, batch["log_gaze_bias"]
            )
            z_anchor = ctx_latents[:, -1, :]

            emb_idx = min(s_idx, self.horizon_len - 1)
            step_emb = self.horizon_step_emb[:, emb_idx : emb_idx + 1, :].expand(bsz, -1, -1)
            rollout_in = torch.cat(
                [z_anchor.unsqueeze(1), step_emb + cond_vec.unsqueeze(1)],
                dim=-1,
            )
            pred_seq, _ = self.predictor_gru(rollout_in)
            z_next = self.predictor_proj(pred_seq)  # (B, 1, D)

            step_pred = self.kin_head(z_next, cur_pos, batch["mesh_points_norm"])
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
            lat_list.append(z_next[:, 0, :])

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

        pred_latents = torch.stack(lat_list, dim=1)
        return {
            "raw_pos_norm": torch.stack(raw_list, dim=1),
            "snapped_pos_norm": torch.stack(pos_list, dim=1),
            "eye_dir": torch.stack(eye_list, dim=1),
            "head_fwd": torch.stack(head_list, dim=1),
            "fix_logits": torch.stack(fix_list, dim=1),
            "pred_latents": pred_latents,
            "future_latents": pred_latents,
        }

def compute_vicreg_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    Computes CF-JEPA Smooth-L1 latent alignment plus VICReg variance and covariance terms
    over flattened horizon latents (N, D).
    """
    z_p = z_pred.reshape(-1, z_pred.size(-1))
    z_t = z_target.detach().reshape(-1, z_target.size(-1))

    jepa_loss = F.smooth_l1_loss(z_p, z_t, beta=0.5)

    # Variance hinge loss around target std = 1.0
    std_p = torch.sqrt(z_p.var(dim=0, unbiased=False) + 1e-4)
    std_t = torch.sqrt(z_t.var(dim=0, unbiased=False) + 1e-4)
    var_loss = 0.5 * (F.relu(1.0 - std_p).mean() + F.relu(1.0 - std_t).mean())

    # Covariance off-diagonal penalty
    n_samples, dim = z_p.shape
    if n_samples > 1:
        z_centered = z_p - z_p.mean(dim=0, keepdim=True)
        cov = (z_centered.T @ z_centered) / float(n_samples - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag ** 2).sum() / float(dim)
    else:
        cov_loss = torch.tensor(0.0, device=z_p.device)

    total_jepa = sim_coeff * jepa_loss + std_coeff * var_loss + cov_coeff * cov_loss
    return {
        "jepa_total": total_jepa,
        "jepa_smooth_l1": jepa_loss,
        "vicreg_var": var_loss,
        "vicreg_cov": cov_loss,
    }


def compute_trajectory_losses(
    model_name: str,
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    pos_weight: float = 10.0,
    dir_weight: float = 1.0,
    fix_weight: float = 0.5,
    jepa_weight: float = 1.0,
    speech_weight: float = 0.2,
) -> Dict[str, torch.Tensor]:
    """
    Computes combined surface-snapped trajectory/kinematic loss + JEPA/VICReg + optional
    auxiliary speech alignment loss on windows with active speech targets.
    """
    snapped_pos = outputs["snapped_pos_norm"]  # (B, H, 3)
    gt_pos = batch["fut_pos_norm"]  # (B, H, 3)

    # Normalized Euclidean error + smooth L1
    l2_pos = torch.norm(snapped_pos - gt_pos, dim=-1).mean()
    huber_pos = F.smooth_l1_loss(snapped_pos, gt_pos, beta=0.02)
    pos_loss = pos_weight * (l2_pos + huber_pos)

    # Eye ray & head forward direction cosine loss
    eye_cos = 1.0 - F.cosine_similarity(outputs["eye_dir"], batch["fut_eye_dir"], dim=-1).mean()
    head_cos = 1.0 - F.cosine_similarity(outputs["head_fwd"], batch["fut_head_fwd"], dim=-1).mean()
    dir_loss = dir_weight * (0.5 * eye_cos + 0.5 * head_cos)

    # Fixation binary cross-entropy
    fix_loss = fix_weight * F.binary_cross_entropy_with_logits(
        outputs["fix_logits"], batch["fut_fixation"]
    )

    total = pos_loss + dir_loss + fix_loss
    metrics = {
        "pos_loss": pos_loss.detach(),
        "dir_loss": dir_loss.detach(),
        "fix_loss": fix_loss.detach(),
        "jepa_loss": torch.tensor(0.0, device=gt_pos.device),
        "speech_loss": torch.tensor(0.0, device=gt_pos.device),
    }

    if model_name == "jepa" and "pred_latents" in outputs and "target_latents" in outputs:
        jepa_dict = compute_vicreg_loss(outputs["pred_latents"], outputs["target_latents"])
        j_term = jepa_weight * jepa_dict["jepa_total"]
        total = total + j_term
        metrics["jepa_loss"] = j_term.detach()
        metrics["vicreg_var"] = jepa_dict["vicreg_var"].detach()
        metrics["vicreg_cov"] = jepa_dict["vicreg_cov"].detach()

    # Optional auxiliary speech alignment only on train windows with active speech target
    has_speech = batch["has_speech_target"] > 0.5
    if torch.any(has_speech) and "pred_speech_emb" in outputs:
        tgt_speech = F.normalize(batch["target_speech_emb"][has_speech], dim=-1)
        pred_speech = outputs["pred_speech_emb"][has_speech]
        sp_loss = speech_weight * (1.0 - F.cosine_similarity(pred_speech, tgt_speech, dim=-1).mean())
        total = total + sp_loss
        metrics["speech_loss"] = sp_loss.detach()

    metrics["loss"] = total
    return total, metrics