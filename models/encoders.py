"""Strict encoders: PTv3 surface features, gaze-biased attention, incidence-gated raycast, STE snap."""
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def check_tensor(name: str, t: Any, ndim: int = None, last_dim: int = None) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"[{name}] expected torch.Tensor, got {type(t).__name__}")
    if ndim is not None and t.dim() != ndim:
        raise ValueError(f"[{name}] expected {ndim}D, got shape {tuple(t.shape)}")
    if last_dim is not None and t.size(-1) != last_dim:
        raise ValueError(f"[{name}] expected last dim {last_dim}, got shape {tuple(t.shape)}")
    return t


def check_finite(name: str, t: torch.Tensor) -> None:
    if not torch.isfinite(t).all():
        raise FloatingPointError(f"[{name}] contains NaN/Inf (shape={tuple(t.shape)})")


def check_batch(batch: Dict[str, Any], keys: Tuple[str, ...]) -> None:
    if not isinstance(batch, dict):
        raise TypeError(f"batch must be dict, got {type(batch).__name__}")
    missing = [k for k in keys if k not in batch]
    if missing:
        raise KeyError(f"batch missing required keys: {missing}")


class PretrainedPTv3ObjectEncoder(nn.Module):
    def __init__(self, backbone_type: str = "ptv3_sonata", latent_dim: int = 64) -> None:
        super().__init__()
        weight_map = {"ptv3_sonata": "sonata", "ptv3_concerto": "concerto", "ptv3_utonia": "utonia"}
        if backbone_type not in weight_map:
            raise ValueError(f"Unknown ptv3 backbone {backbone_type!r}; choose from {list(weight_map)}")
        import point_transformer_v3 as ptv3
        self.backbone_type = backbone_type
        self.ptv3_model = ptv3.load(weight_map[backbone_type])
        probe_dev = next(self.ptv3_model.parameters()).device
        with torch.no_grad():
            z = torch.zeros((16, 3), device=probe_dev)
            in_dim = int(self.ptv3_model.embed(z, z, z).shape[-1])
        self.in_dim = in_dim
        self.proj = nn.Sequential(nn.Linear(in_dim, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.set_backbone_trainable(False)
        print(f"[Encoder] PTv3 {weight_map[backbone_type]} loaded (feat_dim={in_dim}).", flush=True)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.ptv3_model.parameters():
            p.requires_grad = trainable
        self.ptv3_model.train(trainable)

    def forward(self, coord: torch.Tensor, color: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
        check_tensor("ptv3.coord", coord, 3, 3)
        check_tensor("ptv3.color", color, 3, 3)
        check_tensor("ptv3.normal", normal, 3, 3)
        if coord.shape != color.shape or coord.shape != normal.shape:
            raise ValueError("ptv3 coord/color/normal shapes must match")
        check_finite("ptv3.coord", coord)
        dev = next(self.ptv3_model.parameters()).device
        c = coord.to(device=dev, dtype=torch.float32)
        col = (color.to(device=dev, dtype=torch.float32) * 255.0).clamp(0.0, 255.0)
        n = normal.to(device=dev, dtype=torch.float32)
        bsz, n_pts, _ = c.shape
        feats = self.ptv3_model.embed([c[b] for b in range(bsz)],
                                      [col[b] for b in range(bsz)],
                                      [n[b] for b in range(bsz)])
        feats = torch.stack(feats, dim=0) if isinstance(feats, list) else feats.view(bsz, n_pts, -1)
        if feats.size(-1) != self.in_dim:
            raise ValueError(f"ptv3 feature dim {feats.size(-1)} != probed {self.in_dim}")
        pdev, pdt = self.proj[0].weight.device, self.proj[0].weight.dtype
        out = self.proj(feats.to(device=pdev, dtype=pdt))
        check_finite("ptv3.out", out)
        return out


class FoveatedSurfaceEncoder(nn.Module):
    """cloud_feats: [0:3]=pos_norm, [3:6]=normal, [6:9]=rgb, [9]=is_foveal."""

    def __init__(self, in_feat_dim: int = 10, d_model: int = 64, n_heads: int = 4,
                 dropout: float = 0.1, gaze_bias_scale: float = 0.5,
                 ptv3_backbone: str = "ptv3_sonata", use_ptv3: bool = True) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.gaze_bias_scale = gaze_bias_scale
        self.use_ptv3 = use_ptv3
        self.ptv3_encoder = PretrainedPTv3ObjectEncoder(ptv3_backbone, d_model) if use_ptv3 else None
        self.point_mlp = nn.Sequential(
            nn.Linear(in_feat_dim, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2 if use_ptv3 else d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.local_proj = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def set_ptv3_trainable(self, trainable: bool) -> None:
        if self.ptv3_encoder is not None:
            self.ptv3_encoder.set_backbone_trainable(trainable)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.ptv3_encoder is not None and not any(p.requires_grad for p in self.ptv3_encoder.parameters()):
            self.ptv3_encoder.ptv3_model.eval()
        return self

    def forward(self, cloud_feats: torch.Tensor, log_gaze_bias: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        check_tensor("cloud_feats", cloud_feats, 3, 10)
        check_tensor("log_gaze_bias", log_gaze_bias, 2)
        if cloud_feats.size(1) != log_gaze_bias.size(1):
            raise ValueError("cloud point count != gaze-bias length")
        dev, dt = self.point_mlp[0].weight.device, self.point_mlp[0].weight.dtype
        cloud_feats = cloud_feats.to(device=dev, dtype=dt)
        log_gaze_bias = log_gaze_bias.to(device=dev, dtype=dt)
        check_finite("cloud_feats", cloud_feats)
        check_finite("log_gaze_bias", log_gaze_bias)
        h = self.point_mlp(cloud_feats)
        if self.ptv3_encoder is not None:
            pf = self.ptv3_encoder(cloud_feats[..., 0:3], cloud_feats[..., 6:9], cloud_feats[..., 3:6])
            h = self.fuse(torch.cat([h, pf.to(device=dev, dtype=dt)], dim=-1))
        else:
            h = self.fuse(h)
        w = F.softmax(log_gaze_bias / max(self.gaze_bias_scale, 1e-3), dim=-1)
        gaze_ctx = torch.bmm(w.unsqueeze(1), h).squeeze(1)
        h = self.local_proj(torch.cat([h, gaze_ctx.unsqueeze(1).expand_as(h)], dim=-1))
        bias = torch.clamp(log_gaze_bias * self.gaze_bias_scale, -12.0, 6.0)
        attn_bias = bias.unsqueeze(1).expand(h.size(0), h.size(1), h.size(1))
        attn_bias = attn_bias.repeat_interleave(self.self_attn.num_heads, dim=0)
        a, _ = self.self_attn(h, h, h, attn_mask=attn_bias, need_weights=False)
        h = self.norm1(h + a)
        h = self.norm2(h + self.ffn(h))
        check_finite("surface_tokens", h)
        return h, 0.5 * (gaze_ctx + h.mean(dim=1))


class GazeBiasCrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.1,
                 gaze_bias_scale: float = 0.5) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.gaze_bias_scale = gaze_bias_scale
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, queries: torch.Tensor, surface_tokens: torch.Tensor,
                log_gaze_bias: torch.Tensor) -> torch.Tensor:
        check_tensor("gaze_cross.queries", queries, 3)
        check_tensor("gaze_cross.surface_tokens", surface_tokens, 3)
        check_tensor("gaze_cross.log_gaze_bias", log_gaze_bias, 2)
        dev = self.cross_attn.in_proj_weight.device
        dt = self.cross_attn.in_proj_weight.dtype
        q = queries.to(device=dev, dtype=dt)
        s = surface_tokens.to(device=dev, dtype=dt)
        b = log_gaze_bias.to(device=dev, dtype=dt)
        if s.size(1) != b.size(1):
            raise ValueError("surface token count != gaze-bias length")
        bias = torch.clamp(b * self.gaze_bias_scale, -12.0, 6.0)
        mask = bias.unsqueeze(1).expand(q.size(0), q.size(1), s.size(1)).repeat_interleave(self.n_heads, dim=0)
        a, _ = self.cross_attn(q, s, s, attn_mask=mask, need_weights=False)
        x = self.norm1(q + a)
        out = self.norm2(x + self.ffn(x))
        check_finite("gaze_cross.out", out)
        return out


def snap_to_surface_cloud(pred_pos_norm: torch.Tensor, mesh_points_norm: torch.Tensor,
                          soft_temp: float = 0.05) -> torch.Tensor:
    check_tensor("snap.pred", pred_pos_norm, 3, 3)
    check_tensor("snap.mesh", mesh_points_norm, 3, 3)
    if pred_pos_norm.size(0) != mesh_points_norm.size(0):
        raise ValueError("snap batch size mismatch")
    mesh = mesh_points_norm.to(device=pred_pos_norm.device, dtype=pred_pos_norm.dtype)
    d2 = ((pred_pos_norm.unsqueeze(2) - mesh.unsqueeze(1)) ** 2).sum(-1)
    w = F.softmax(-d2 / max(soft_temp, 1e-4), dim=-1)
    soft = torch.matmul(w, mesh)
    with torch.no_grad():
        idx = torch.argmin(d2, dim=-1)
        hard = torch.gather(mesh, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
    out = hard + (soft - soft.detach())
    check_finite("snap.out", out)
    return out


def raycast_to_mesh(origins: torch.Tensor, dirs: torch.Tensor, mesh_pts: torch.Tensor,
                    mesh_nrms: torch.Tensor, batch_idx: torch.Tensor,
                    t_near: float = 0.05, t_far: float = 4.0, n_samples: int = 64,
                    r_hit: float = 0.06, min_cos_inc: float = 0.35,
                    stride: int = 4, chunk: int = 16) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable ray-march with a transversality gate: a sample counts as a hit only
    if it is close to the surface AND the ray crosses it (|cos incidence| > min_cos_inc)."""
    M = mesh_pts[batch_idx][:, ::stride]
    N = mesh_nrms[batch_idx][:, ::stride]
    ts = torch.linspace(t_near, t_far, n_samples, device=origins.device, dtype=origins.dtype)
    P = origins.unsqueeze(1) + dirs.unsqueeze(1) * ts.view(1, -1, 1)
    dlist, ilist = [], []
    for i in range(0, n_samples, chunk):
        D2 = ((P[:, i:i + chunk, None, :] - M[:, None, :, :]) ** 2).sum(-1)
        d2m, im = D2.min(dim=-1)
        dlist.append(d2m.clamp_min(1e-8).sqrt())
        ilist.append(im)
    d = torch.cat(dlist, 1)
    idx = torch.cat(ilist, 1)
    nrm = torch.gather(N, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
    cos_inc = (nrm * dirs.unsqueeze(1)).sum(-1).abs()
    occ = ((d < r_hit) & (cos_inc > min_cos_inc)).to(P.dtype)
    surv = torch.cumprod(1.0 - occ, dim=1)
    first = occ * torch.cat([torch.ones_like(surv[:, :1]), surv[:, :-1]], dim=1)
    w = first.sum(1, keepdim=True)
    hit_soft = (first[:, :, None] * P).sum(1) / w.clamp_min(1e-6)
    k = d.argmin(1, keepdim=True)
    near_pt = torch.gather(M, 1, idx.gather(1, k).unsqueeze(-1).expand(-1, -1, 3)).squeeze(1)
    hit = torch.where(w > 0.5, hit_soft, near_pt)
    miss = 1.0 - w.clamp(0.0, 1.0)
    return hit, miss, d.min(1).values