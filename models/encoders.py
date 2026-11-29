import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FoveatedSurfaceEncoder(nn.Module):
    """
    Encodes the 4,096-point foveated surface cloud (2,048 global + 2,048 foveal <= 30mm)
    and computes gaze-intensity-biased spatial attention over 3D mesh tokens.
    """

    def __init__(
        self,
        in_feat_dim: int = 10,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1,
        gaze_bias_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.gaze_bias_scale = gaze_bias_scale

        self.point_mlp = nn.Sequential(
            nn.Linear(in_feat_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Local neighborhood context aggregation via k-NN / pooled spatial summary
        self.local_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        cloud_feats: torch.Tensor,
        log_gaze_bias: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            cloud_feats: (B, 4096, 10) -> [x_norm, y_norm, z_norm, nx, ny, nz, r, g, b, is_foveal]
            log_gaze_bias: (B, 4096) -> log(I_i(t_0) + eps)

        Returns:
            spatial_tokens: (B, 4096, D)
            gaze_pooled_ctx: (B, D) gaze-weighted surface summary vector
        """
        h = self.point_mlp(cloud_feats)  # (B, 4096, D)

        # Gaze-intensity-weighted global + foveal pooling
        w_gaze = F.softmax(log_gaze_bias / max(self.gaze_bias_scale, 1e-3), dim=-1)  # (B, 4096)
        gaze_ctx = torch.bmm(w_gaze.unsqueeze(1), h).squeeze(1)  # (B, D)
        mean_ctx = h.mean(dim=1)
        h = self.local_proj(
            torch.cat([h, gaze_ctx.unsqueeze(1).expand_as(h)], dim=-1)
        )

        # Additive log(I_i + eps) attention bias across spatial tokens
        bias_1d = torch.clamp(log_gaze_bias * self.gaze_bias_scale, min=-12.0, max=6.0)
        attn_bias = bias_1d.unsqueeze(1).expand(h.size(0), h.size(1), h.size(1))
        attn_bias = attn_bias.repeat_interleave(self.self_attn.num_heads, dim=0)

        attn_out, _ = self.self_attn(h, h, h, attn_mask=attn_bias, need_weights=False)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.ffn(h))

        gaze_summary = 0.5 * (gaze_ctx + mean_ctx)
        return h, gaze_summary


class ContextConditioningEncoder(nn.Module):
    """
    Encodes discrete [country] and [artifact_type] tokens plus continuous vessel
    bounding radius R_vessel (in mm) into a conditioning embedding.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_countries: int = 3,
        num_artifact_types: int = 3,
    ) -> None:
        super().__init__()
        self.country_emb = nn.Embedding(num_countries, d_model // 3)
        self.artifact_emb = nn.Embedding(num_artifact_types, d_model // 3)
        self.radius_mlp = nn.Sequential(
            nn.Linear(1, d_model // 3),
            nn.GELU(),
            nn.Linear(d_model // 3, d_model // 3),
        )
        in_dim = (d_model // 3) * 3
        self.out_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(
        self,
        country_id: torch.Tensor,
        artifact_type_id: torch.Tensor,
        vessel_radius_mm: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns:
            cond_vec: (B, D)
        """
        c_e = self.country_emb(country_id)
        a_e = self.artifact_emb(artifact_type_id)
        # Log-scaled radius in mm normalized around ~150 mm typical vessel scale
        r_feat = ((torch.log(torch.clamp(vessel_radius_mm, min=1.0)) - math.log(150.0)) / 1.0).unsqueeze(-1)
        r_e = self.radius_mlp(r_feat)
        return self.out_proj(torch.cat([c_e, a_e, r_e], dim=-1))


class GazeBiasCrossAttentionBlock(nn.Module):
    """
    Cross-attends temporal query/state tokens (B, T_q, D) to foveated 3D surface tokens
    (B, 4096, D) using log(I_i(t_0) + eps) as an additive attention bias.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1,
        gaze_bias_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.gaze_bias_scale = gaze_bias_scale
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        queries: torch.Tensor,
        surface_tokens: torch.Tensor,
        log_gaze_bias: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            queries: (B, T_q, D)
            surface_tokens: (B, N_pts, D)
            log_gaze_bias: (B, N_pts)
        """
        bsz, t_q, _ = queries.shape
        n_pts = surface_tokens.size(1)

        bias_1d = torch.clamp(log_gaze_bias * self.gaze_bias_scale, min=-12.0, max=6.0)
        attn_mask = bias_1d.unsqueeze(1).expand(bsz, t_q, n_pts).repeat_interleave(self.n_heads, dim=0)

        attn_out, _ = self.cross_attn(
            query=queries,
            key=surface_tokens,
            value=surface_tokens,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = self.norm1(queries + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


def snap_to_surface_cloud(
    pred_pos_norm: torch.Tensor,
    mesh_points_norm: torch.Tensor,
    soft_temp: float = 0.05,
) -> torch.Tensor:
    """
    Projects predicted normalized 3D gaze coordinates (B, H, 3) onto the vessel's
    canonical surface point cloud (B, M, 3) via differentiable soft-minimum + hard nearest fallback.
    """
    # pred_pos_norm: (B, H, 3), mesh_points_norm: (B, M, 3)
    diff = pred_pos_norm.unsqueeze(2) - mesh_points_norm.unsqueeze(1)  # (B, H, M, 3)
    dist_sq = torch.sum(diff ** 2, dim=-1)  # (B, H, M)
    weights = F.softmax(-dist_sq / max(soft_temp, 1e-4), dim=-1)  # (B, H, M)
    soft_snapped = torch.matmul(weights, mesh_points_norm)  # (B, H, 3)

    with torch.no_grad():
        nn_idx = torch.argmin(dist_sq, dim=-1)  # (B, H)
        hard_snapped = torch.gather(
            mesh_points_norm,
            dim=1,
            index=nn_idx.unsqueeze(-1).expand(-1, -1, 3),
        )

    # Straight-through estimator: forward uses hard mesh snap, backward flows through soft snap
    return hard_snapped + (soft_snapped - soft_snapped.detach())