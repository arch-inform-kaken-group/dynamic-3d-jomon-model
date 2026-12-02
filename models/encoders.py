# import math
# from typing import Tuple

# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class FoveatedSurfaceEncoder(nn.Module):
#     """
#     Encodes the 4,096-point foveated surface cloud (2,048 global + 2,048 foveal <= 30mm)
#     and computes gaze-intensity-biased spatial attention over 3D mesh tokens.
#     """

#     def __init__(
#         self,
#         in_feat_dim: int = 10,
#         d_model: int = 256,
#         n_heads: int = 8,
#         dropout: float = 0.1,
#         gaze_bias_scale: float = 0.5,
#     ) -> None:
#         super().__init__()
#         self.gaze_bias_scale = gaze_bias_scale

#         self.point_mlp = nn.Sequential(
#             nn.Linear(in_feat_dim, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Linear(d_model // 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#         )
#         self.local_proj = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#         )
#         self.self_attn = nn.MultiheadAttention(
#             embed_dim=d_model,
#             num_heads=n_heads,
#             dropout=dropout,
#             batch_first=True,
#         )
#         self.norm1 = nn.LayerNorm(d_model)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_model, d_model * 2),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_model * 2, d_model),
#         )
#         self.norm2 = nn.LayerNorm(d_model)

#     def forward(
#         self,
#         cloud_feats: torch.Tensor,
#         log_gaze_bias: torch.Tensor,
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         dev = self.point_mlp[0].weight.device
#         cloud_feats = cloud_feats.to(dev)
#         log_gaze_bias = log_gaze_bias.to(dev)

#         h = self.point_mlp(cloud_feats)

#         w_gaze = F.softmax(log_gaze_bias / max(self.gaze_bias_scale, 1e-3), dim=-1)
#         gaze_ctx = torch.bmm(w_gaze.unsqueeze(1), h).squeeze(1)
#         mean_ctx = h.mean(dim=1)
#         h = self.local_proj(
#             torch.cat([h, gaze_ctx.unsqueeze(1).expand_as(h)], dim=-1)
#         )

#         bias_1d = torch.clamp(log_gaze_bias * self.gaze_bias_scale, min=-12.0, max=6.0)
#         attn_bias = bias_1d.unsqueeze(1).expand(h.size(0), h.size(1), h.size(1))
#         attn_bias = attn_bias.repeat_interleave(self.self_attn.num_heads, dim=0)

#         attn_out, _ = self.self_attn(h, h, h, attn_mask=attn_bias, need_weights=False)
#         h = self.norm1(h + attn_out)
#         h = self.norm2(h + self.ffn(h))

#         gaze_summary = 0.5 * (gaze_ctx + mean_ctx)
#         return h, gaze_summary


# class ContextConditioningEncoder(nn.Module):
#     """
#     Encodes discrete [country] and [artifact_type] tokens plus continuous vessel
#     bounding radius R_vessel (in mm) into a conditioning embedding.
#     """

#     def __init__(
#         self,
#         d_model: int = 256,
#         num_countries: int = 3,
#         num_artifact_types: int = 3,
#     ) -> None:
#         super().__init__()
#         self.country_emb = nn.Embedding(num_countries, d_model // 3)
#         self.artifact_emb = nn.Embedding(num_artifact_types, d_model // 3)
#         self.radius_mlp = nn.Sequential(
#             nn.Linear(1, d_model // 3),
#             nn.GELU(),
#             nn.Linear(d_model // 3, d_model // 3),
#         )
#         in_dim = (d_model // 3) * 3
#         self.out_proj = nn.Sequential(
#             nn.Linear(in_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#         )

#     def forward(
#         self,
#         country_id: torch.Tensor,
#         artifact_type_id: torch.Tensor,
#         vessel_radius_mm: torch.Tensor,
#     ) -> torch.Tensor:
#         dev = self.country_emb.weight.device
#         country_id = country_id.to(device=dev, dtype=torch.long)
#         artifact_type_id = artifact_type_id.to(device=dev, dtype=torch.long)
#         vessel_radius_mm = vessel_radius_mm.to(device=dev, dtype=torch.float32)

#         c_e = self.country_emb(country_id)
#         a_e = self.artifact_emb(artifact_type_id)
#         r_feat = ((torch.log(torch.clamp(vessel_radius_mm, min=1.0)) - math.log(150.0)) / 1.0).unsqueeze(-1)
#         r_e = self.radius_mlp(r_feat)
#         return self.out_proj(torch.cat([c_e, a_e, r_e], dim=-1))


# class GazeBiasCrossAttentionBlock(nn.Module):
#     """
#     Cross-attends temporal query/state tokens (B, T_q, D) to foveated 3D surface tokens
#     (B, 4096, D) using log(I_i(t_0) + eps) as an additive attention bias.
#     """

#     def __init__(
#         self,
#         d_model: int = 256,
#         n_heads: int = 8,
#         dropout: float = 0.1,
#         gaze_bias_scale: float = 0.5,
#     ) -> None:
#         super().__init__()
#         self.n_heads = n_heads
#         self.gaze_bias_scale = gaze_bias_scale
#         self.cross_attn = nn.MultiheadAttention(
#             embed_dim=d_model,
#             num_heads=n_heads,
#             dropout=dropout,
#             batch_first=True,
#         )
#         self.norm1 = nn.LayerNorm(d_model)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_model, d_model * 2),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_model * 2, d_model),
#         )
#         self.norm2 = nn.LayerNorm(d_model)

#     def forward(
#         self,
#         queries: torch.Tensor,
#         surface_tokens: torch.Tensor,
#         log_gaze_bias: torch.Tensor,
#     ) -> torch.Tensor:
#         dev = self.cross_attn.in_proj_weight.device
#         queries = queries.to(dev)
#         surface_tokens = surface_tokens.to(dev)
#         log_gaze_bias = log_gaze_bias.to(dev)

#         bsz, t_q, _ = queries.shape
#         n_pts = surface_tokens.size(1)

#         bias_1d = torch.clamp(log_gaze_bias * self.gaze_bias_scale, min=-12.0, max=6.0)
#         attn_mask = bias_1d.unsqueeze(1).expand(bsz, t_q, n_pts).repeat_interleave(self.n_heads, dim=0)

#         attn_out, _ = self.cross_attn(
#             query=queries,
#             key=surface_tokens,
#             value=surface_tokens,
#             attn_mask=attn_mask,
#             need_weights=False,
#         )
#         x = self.norm1(queries + attn_out)
#         x = self.norm2(x + self.ffn(x))
#         return x


# def snap_to_surface_cloud(
#     pred_pos_norm: torch.Tensor,
#     mesh_points_norm: torch.Tensor,
#     soft_temp: float = 0.05,
# ) -> torch.Tensor:
#     """
#     Projects predicted normalized 3D gaze coordinates (B, H, 3) onto the vessel's
#     canonical surface point cloud (B, M, 3) via differentiable soft-minimum + hard nearest fallback.
#     """
#     mesh_points_norm = mesh_points_norm.to(device=pred_pos_norm.device, dtype=pred_pos_norm.dtype)
#     diff = pred_pos_norm.unsqueeze(2) - mesh_points_norm.unsqueeze(1)
#     dist_sq = torch.sum(diff ** 2, dim=-1)
#     weights = F.softmax(-dist_sq / max(soft_temp, 1e-4), dim=-1)
#     soft_snapped = torch.matmul(weights, mesh_points_norm)

#     with torch.no_grad():
#         nn_idx = torch.argmin(dist_sq, dim=-1)
#         hard_snapped = torch.gather(
#             mesh_points_norm,
#             dim=1,
#             index=nn_idx.unsqueeze(-1).expand(-1, -1, 3),
#         )

#     return hard_snapped + (soft_snapped - soft_snapped.detach())


import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PretrainedPTv3ObjectEncoder(nn.Module):
    """
    Wraps pretrained PointTransformerV3 (Sonata, Concerto, or Utonia) to extract
    per-point geometric & color features [B, N, latent_dim].
    """

    def __init__(self, backbone_type: str = "ptv3_sonata", latent_dim: int = 256) -> None:
        super().__init__()
        self.backbone_type = backbone_type
        self.latent_dim = latent_dim
        self.ptv3_model = None
        self.proj = None
        self.fallback = None

        if backbone_type in ("ptv3_sonata", "ptv3_concerto", "ptv3_utonia"):
            try:
                import point_transformer_v3 as ptv3

                weight_map = {
                    "ptv3_sonata": "sonata",
                    "ptv3_concerto": "concerto",
                    "ptv3_utonia": "utonia",
                }
                weight_name = weight_map.get(backbone_type, "sonata")
                self.ptv3_model = ptv3.load(weight_name)

                probe_dev = next(self.ptv3_model.parameters()).device
                with torch.no_grad():
                    dummy_c = torch.zeros((16, 3), device=probe_dev)
                    dummy_col = torch.zeros((16, 3), device=probe_dev)
                    dummy_n = torch.zeros((16, 3), device=probe_dev)
                    in_feat_dim = int(self.ptv3_model.embed(dummy_c, dummy_col, dummy_n).shape[-1])

                self.proj = nn.Sequential(
                    nn.Linear(in_feat_dim, latent_dim),
                    nn.LayerNorm(latent_dim),
                    nn.GELU(),
                )
                print(f"[Encoder] Loaded pretrained PTv3 ({weight_name}, dim={in_feat_dim}).")
            except Exception as e:
                print(f"[Encoder] Could not load pretrained PTv3 ({e}). Using fallback encoder.")
                self.ptv3_model = None

    def set_backbone_trainable(self, trainable: bool) -> None:
        if self.ptv3_model is not None:
            for p in self.ptv3_model.parameters():
                p.requires_grad = trainable
        elif self.fallback is not None:
            for p in self.fallback.parameters():
                p.requires_grad = trainable

    def forward(self, coord: torch.Tensor, color: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
        if self.ptv3_model is not None:
            dev = next(self.ptv3_model.parameters()).device
            coord_d = coord.to(device=dev, dtype=torch.float32)
            color_d = color.to(device=dev, dtype=torch.float32)
            normal_d = normal.to(device=dev, dtype=torch.float32)

            bsz, n_pts, _ = coord_d.shape
            coord_list = [coord_d[b] for b in range(bsz)]
            color_list = [(color_d[b] * 255.0).clamp(0.0, 255.0) for b in range(bsz)]
            normal_list = [normal_d[b] for b in range(bsz)]

            raw_feats = self.ptv3_model.embed(coord_list, color_list, normal_list)
            if isinstance(raw_feats, list):
                feats_tensor = torch.stack(raw_feats, dim=0)
            else:
                feats_tensor = raw_feats.view(bsz, n_pts, -1)

            proj_dev = self.proj[0].weight.device
            return self.proj(feats_tensor.to(device=proj_dev, dtype=torch.float32))

        assert self.fallback is not None
        return self.fallback(coord, color, normal)


class FoveatedSurfaceEncoder(nn.Module):
    """
    Encodes the foveated surface cloud (optionally augmented with PTv3 point features)
    and computes gaze-intensity-biased spatial attention over 3D mesh tokens.
    """

    def __init__(
        self,
        in_feat_dim: int = 10,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.1,
        gaze_bias_scale: float = 0.5,
        ptv3_backbone: str = "ptv3_sonata",
        use_ptv3: bool = True,
    ) -> None:
        super().__init__()
        self.gaze_bias_scale = gaze_bias_scale
        self.use_ptv3 = use_ptv3
        self.ptv3_encoder = (
            PretrainedPTv3ObjectEncoder(backbone_type=ptv3_backbone, latent_dim=d_model)
            if use_ptv3
            else None
        )

        self.point_mlp = nn.Sequential(
            nn.Linear(in_feat_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        fused_in_dim = d_model * 2 if use_ptv3 else d_model
        self.ptv3_fuse = nn.Sequential(
            nn.Linear(fused_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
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

    def set_ptv3_trainable(self, trainable: bool) -> None:
        if self.ptv3_encoder is not None:
            self.ptv3_encoder.set_backbone_trainable(trainable)

    def forward(
        self,
        cloud_feats: torch.Tensor,
        log_gaze_bias: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = self.point_mlp[0].weight.device
        cloud_feats = cloud_feats.to(device=dev, dtype=torch.float32)
        log_gaze_bias = log_gaze_bias.to(device=dev, dtype=torch.float32)

        h = self.point_mlp(cloud_feats)
        if self.use_ptv3 and self.ptv3_encoder is not None:
            # cloud_feats layout: [0:3]=pos_norm, [3:6]=normals, [6:9]=colors, [9:10]=is_foveal
            ptv3_feats = self.ptv3_encoder(
                coord=cloud_feats[..., 0:3],
                color=cloud_feats[..., 6:9],
                normal=cloud_feats[..., 3:6],
            ).to(device=dev, dtype=h.dtype)
            h = self.ptv3_fuse(torch.cat([h, ptv3_feats], dim=-1))

        w_gaze = F.softmax(log_gaze_bias / max(self.gaze_bias_scale, 1e-3), dim=-1)
        gaze_ctx = torch.bmm(w_gaze.unsqueeze(1), h).squeeze(1)
        mean_ctx = h.mean(dim=1)
        h = self.local_proj(torch.cat([h, gaze_ctx.unsqueeze(1).expand_as(h)], dim=-1))

        bias_1d = torch.clamp(log_gaze_bias * self.gaze_bias_scale, min=-12.0, max=6.0)
        attn_bias = bias_1d.unsqueeze(1).expand(h.size(0), h.size(1), h.size(1))
        attn_bias = attn_bias.repeat_interleave(self.self_attn.num_heads, dim=0)

        attn_out, _ = self.self_attn(h, h, h, attn_mask=attn_bias, need_weights=False)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.ffn(h))

        gaze_summary = 0.5 * (gaze_ctx + mean_ctx)
        return h, gaze_summary


class GazeBiasCrossAttentionBlock(nn.Module):
    """Cross-attends temporal query/state tokens to surface tokens with log gaze bias."""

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
        dev = self.cross_attn.in_proj_weight.device
        queries = queries.to(dev)
        surface_tokens = surface_tokens.to(dev)
        log_gaze_bias = log_gaze_bias.to(dev)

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
    """Projects predicted normalized 3D gaze coordinates onto the vessel surface point cloud."""
    mesh_points_norm = mesh_points_norm.to(device=pred_pos_norm.device, dtype=pred_pos_norm.dtype)
    diff = pred_pos_norm.unsqueeze(2) - mesh_points_norm.unsqueeze(1)
    dist_sq = torch.sum(diff ** 2, dim=-1)
    weights = F.softmax(-dist_sq / max(soft_temp, 1e-4), dim=-1)
    soft_snapped = torch.matmul(weights, mesh_points_norm)

    with torch.no_grad():
        nn_idx = torch.argmin(dist_sq, dim=-1)
        hard_snapped = torch.gather(
            mesh_points_norm,
            dim=1,
            index=nn_idx.unsqueeze(-1).expand(-1, -1, 3),
        )

    return hard_snapped + (soft_snapped - soft_snapped.detach())