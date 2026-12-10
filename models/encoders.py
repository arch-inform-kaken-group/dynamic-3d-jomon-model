"""Strict encoders: dual-branch PTv3 surface features, token-pooled gaze-biased
attention, incidence-gated raycast, STE snap.

v2 CONTRACT
  cloud_feats  = [GLOBAL_PTS=12288 global | FOVEAL_PTS=4096 foveal] x 10 feats
  log_gaze_bias over the same 16384 raw points.
  forward() -> (tokens [B, 576, D], token_bias [B, 576]).  Attention is NEVER
  run over raw points (16384^2 x heads would be ~1 GB/sample).
  mesh_points_norm / mesh_normals = decimated raycast proxy (<= 16384 pts).
"""
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

__all__ = [
    "GLOBAL_PTS", "FOVEAL_PTS", "CLOUD_PTS", "GLOBAL_TOKENS", "FOVEAL_TOKENS",
    "SURFACE_TOKENS", "CLOUD_FEAT_DIM", "RAYCAST_PROXY_PTS",
    "check_tensor", "check_finite", "check_batch",
    "PretrainedPTv3ObjectEncoder", "FoveatedSurfaceEncoder",
    "GazeBiasCrossAttentionBlock", "snap_to_surface_cloud", "raycast_to_mesh",
    "batched_fps", "stride_anchors", "voronoi_pool",
]

GLOBAL_PTS = 12288
FOVEAL_PTS = 4096
CLOUD_PTS = GLOBAL_PTS + FOVEAL_PTS
GLOBAL_TOKENS = 384
FOVEAL_TOKENS = 192
SURFACE_TOKENS = GLOBAL_TOKENS + FOVEAL_TOKENS
CLOUD_FEAT_DIM = 10
RAYCAST_PROXY_PTS = 16384
MIN_COS_INC = 0.20


# --------------------------------------------------------------------- checks
def check_tensor(name: str, t: Any, ndim: Optional[int] = None,
                 last_dim: Optional[int] = None) -> torch.Tensor:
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


# ------------------------------------------------------------------ token pool
@torch.no_grad()
def batched_fps(xyz: torch.Tensor, n: int) -> torch.Tensor:
    """Deterministic batched FPS. xyz [B,P,3] -> anchors [B,n] (int64)."""
    check_tensor("fps.xyz", xyz, 3, 3)
    b, p, _ = xyz.shape
    if n > p:
        raise ValueError(f"fps n={n} > points={p}")
    idx = torch.zeros(b, n, dtype=torch.long, device=xyz.device)
    md = ((xyz - xyz[:, :1, :]) ** 2).sum(-1)
    for i in range(1, n):
        j = md.argmax(-1)
        idx[:, i] = j
        sel = xyz.gather(1, j.view(b, 1, 1).expand(b, 1, 3))
        md = torch.minimum(md, ((xyz - sel) ** 2).sum(-1))
    return idx


def stride_anchors(n_pts: int, n_tok: int, bsz: int, device) -> torch.Tensor:
    """Even stride over an FPS-ordered cloud (global branch). [B,n_tok]."""
    if n_tok > n_pts:
        raise ValueError(f"anchors {n_tok} > points {n_pts}")
    a = (torch.arange(n_tok, device=device) * n_pts // n_tok).clamp(max=n_pts - 1)
    return a.unsqueeze(0).expand(bsz, -1)


def voronoi_pool(feats: torch.Tensor, xyz: torch.Tensor, anchor_idx: torch.Tensor,
                 log_bias: torch.Tensor, chunk: int = 1024
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assign every raw point to its nearest anchor, mean-pool feature AND bias.
    Each anchor owns itself, so no token is ever empty. Differentiable in feats/bias."""
    b, p, d = feats.shape
    a = anchor_idx.size(1)
    if xyz.size(1) != p or log_bias.size(1) != p:
        raise ValueError("voronoi_pool: point count mismatch")
    anchors = xyz.gather(1, anchor_idx.unsqueeze(-1).expand(b, a, 3))
    with torch.no_grad():
        parts = []
        for i in range(0, p, chunk):
            d2 = ((xyz[:, i:i + chunk, None, :] - anchors[:, None, :, :]) ** 2).sum(-1)
            parts.append(d2.argmin(-1))
        assign = torch.cat(parts, 1)                                   # [B,P]
    cnt = torch.zeros(b, a, device=feats.device, dtype=feats.dtype)
    cnt.scatter_add_(1, assign, torch.ones(b, p, device=feats.device, dtype=feats.dtype))
    cnt = cnt.clamp_min(1.0)
    summed = torch.zeros(b, a, d, device=feats.device, dtype=feats.dtype)
    summed.scatter_add_(1, assign.unsqueeze(-1).expand(b, p, d), feats)
    tok = summed / cnt.unsqueeze(-1)
    # REPLACE the last three lines of voronoi_pool
    bmax = torch.full((b, a), -1e4, device=feats.device, dtype=feats.dtype)
    bmax.scatter_reduce_(1, assign, log_bias.to(feats.dtype), reduce="amax", include_self=True)
    bsum = torch.zeros(b, a, device=feats.device, dtype=feats.dtype)
    bsum.scatter_add_(1, assign, (log_bias.to(feats.dtype) - bmax.gather(1, assign)).exp())
    return tok, bmax + (bsum / cnt).log()          # log-mean-exp, not mean-of-logs


# ------------------------------------------------------------------------ PTv3
class PretrainedPTv3ObjectEncoder(nn.Module):
    """Frozen (by default) PTv3. Micro-batched; no_grad when frozen."""

    def __init__(self, backbone_type: str = "ptv3_sonata", latent_dim: int = 64,
                 micro_batch: int = 1) -> None:
        super().__init__()
        weight_map = {"ptv3_sonata": "sonata", "ptv3_concerto": "concerto",
                      "ptv3_utonia": "utonia"}
        if backbone_type not in weight_map:
            raise ValueError(f"Unknown ptv3 backbone {backbone_type!r}; choose from {list(weight_map)}")
        import point_transformer_v3 as ptv3
        self.backbone_type = backbone_type
        self.micro_batch = max(1, int(micro_batch))
        self.ptv3_model = ptv3.load(weight_map[backbone_type])
        probe_dev = next(self.ptv3_model.parameters()).device
        with torch.no_grad():
            z = torch.zeros((16, 3), device=probe_dev)
            in_dim = int(self.ptv3_model.embed(z, z, z).shape[-1])
        self.in_dim = in_dim
        self.proj = nn.Sequential(nn.Linear(in_dim, latent_dim),
                                  nn.LayerNorm(latent_dim), nn.GELU())
        self.set_backbone_trainable(False)
        print(f"[Encoder] PTv3 {weight_map[backbone_type]} loaded (feat_dim={in_dim}).", flush=True)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.ptv3_model.parameters():
            p.requires_grad = trainable
        self.ptv3_model.train(trainable)

    def _trainable(self) -> bool:
        return any(p.requires_grad for p in self.ptv3_model.parameters())

    def forward(self, coord: torch.Tensor, color: torch.Tensor,
                normal: torch.Tensor) -> torch.Tensor:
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
        ctx = torch.enable_grad() if self._trainable() else torch.no_grad()
        outs = []
        with ctx:
            for i in range(0, bsz, self.micro_batch):
                j = min(i + self.micro_batch, bsz)
                f = self.ptv3_model.embed([c[b] for b in range(i, j)],
                                          [col[b] for b in range(i, j)],
                                          [n[b] for b in range(i, j)])
                f = torch.stack(f, 0) if isinstance(f, list) else f.view(j - i, n_pts, -1)
                outs.append(f)
        feats = torch.cat(outs, 0)
        if feats.size(-1) != self.in_dim:
            raise ValueError(f"ptv3 feature dim {feats.size(-1)} != probed {self.in_dim}")
        pdev, pdt = self.proj[0].weight.device, self.proj[0].weight.dtype
        out = self.proj(feats.to(device=pdev, dtype=pdt))
        check_finite("ptv3.out", out)
        return out


# ------------------------------------------------------------- surface encoder
class FoveatedSurfaceEncoder(nn.Module):
    """cloud_feats: [0:3]=pos_norm, [3:6]=normal, [6:9]=rgb, [9]=is_foveal.
    global 12288 --PTv3+MLP--> Voronoi pool (384 tokens, stride anchors)
    foveal  4096 --PTv3+MLP--> Voronoi pool (192 tokens, FPS anchors)
    576 tokens -> gaze-biased self-attention.  Returns (tokens, token_bias).

    v2.3: surface-token dropout (default 0.2, TRAIN ONLY). Whole tokens are
    zeroed with inverted scaling AND their additive attention bias is floored,
    so the gaze pool, the self-attention and desc_proj all see the same partial
    surface evidence. Parameter-free regulariser against object overfitting
    (train miss 0.07 vs val miss 0.65); no capacity is added.
    """

    def __init__(self, in_feat_dim: int = CLOUD_FEAT_DIM, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.1, gaze_bias_scale: float = 0.5,
                 ptv3_backbone: str = "ptv3_sonata", use_ptv3: bool = True,
                 global_pts: int = GLOBAL_PTS, foveal_pts: int = FOVEAL_PTS,
                 global_tokens: int = GLOBAL_TOKENS, foveal_tokens: int = FOVEAL_TOKENS,
                 ptv3_micro_batch: int = 1, pool_chunk: int = 1024,
                 token_dropout: float = 0.2) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if global_tokens > global_pts or foveal_tokens > foveal_pts:
            raise ValueError("token count cannot exceed point count")
        if not (0.0 <= token_dropout < 0.9):
            raise ValueError(f"token_dropout must be in [0, 0.9), got {token_dropout}")
        self.gaze_bias_scale = gaze_bias_scale
        self.use_ptv3 = use_ptv3
        self.global_pts, self.foveal_pts = int(global_pts), int(foveal_pts)
        self.global_tokens, self.foveal_tokens = int(global_tokens), int(foveal_tokens)
        self.num_tokens = self.global_tokens + self.foveal_tokens
        self.pool_chunk = int(pool_chunk)
        self.token_dropout = float(token_dropout)
        # ONE shared PTv3 (loading two copies would double backbone memory).
        self.ptv3_encoder = (PretrainedPTv3ObjectEncoder(ptv3_backbone, d_model, ptv3_micro_batch)
                             if use_ptv3 else None)
        self.point_mlp = nn.Sequential(
            nn.Linear(in_feat_dim, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )
        fuse_in = d_model * 2 if use_ptv3 else d_model
        self.fuse_global = nn.Sequential(nn.Linear(fuse_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.fuse_foveal = nn.Sequential(nn.Linear(fuse_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.local_proj = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def set_ptv3_trainable(self, trainable: bool) -> None:
        if self.ptv3_encoder is not None:
            self.ptv3_encoder.set_backbone_trainable(trainable)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.ptv3_encoder is not None and not self.ptv3_encoder._trainable():
            self.ptv3_encoder.ptv3_model.eval()
        return self

    def _trunk(self, feats: torch.Tensor, fuse: nn.Module) -> torch.Tensor:
        h = self.point_mlp(feats)
        if self.ptv3_encoder is not None:
            pf = self.ptv3_encoder(feats[..., 0:3], feats[..., 6:9], feats[..., 3:6])
            h = fuse(torch.cat([h, pf.to(device=h.device, dtype=h.dtype)], dim=-1))
        else:
            h = fuse(h)
        return h

    def _drop_tokens(self, h: torch.Tensor, bias_tok: torch.Tensor):
        """Train-only whole-token dropout. Content is inverted-scaled to zero;
        the token's bias is floored so every downstream softmax ignores it
        (gaze pool, self-attention keys, desc_proj). No parameters involved."""
        if not self.training or self.token_dropout <= 0.0:
            return h, bias_tok
        keep = (torch.rand(h.size(0), h.size(1), 1, device=h.device, dtype=h.dtype)
                >= self.token_dropout)
        h = h * keep / (1.0 - self.token_dropout)
        floor = torch.full_like(bias_tok, -12.0 / max(self.gaze_bias_scale, 1e-3))
        bias_tok = torch.where(keep.squeeze(-1) > 0.5, bias_tok, floor)
        return h, bias_tok

    def forward(self, cloud_feats: torch.Tensor, log_gaze_bias: torch.Tensor,
                global_anchor_idx: Optional[torch.Tensor] = None,
                foveal_anchor_idx: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        check_tensor("cloud_feats", cloud_feats, 3, CLOUD_FEAT_DIM)
        check_tensor("log_gaze_bias", log_gaze_bias, 2)
        b, p, _ = cloud_feats.shape
        if p != self.global_pts + self.foveal_pts:
            raise ValueError(f"cloud points {p} != global {self.global_pts} + foveal {self.foveal_pts}")
        if log_gaze_bias.size(1) != p:
            raise ValueError("cloud point count != gaze-bias length")
        dev, dt = self.point_mlp[0].weight.device, self.point_mlp[0].weight.dtype
        cloud_feats = cloud_feats.to(device=dev, dtype=dt)
        log_gaze_bias = log_gaze_bias.to(device=dev, dtype=dt)
        check_finite("cloud_feats", cloud_feats)
        check_finite("log_gaze_bias", log_gaze_bias)
        g = cloud_feats[:, :self.global_pts]
        f = cloud_feats[:, self.global_pts:]
        bg, bf = log_gaze_bias[:, :self.global_pts], log_gaze_bias[:, self.global_pts:]
        hg = self._trunk(g, self.fuse_global)
        hf = self._trunk(f, self.fuse_foveal)
        ga = (global_anchor_idx.to(dev) if global_anchor_idx is not None
              else stride_anchors(self.global_pts, self.global_tokens, b, dev))
        fa = (foveal_anchor_idx.to(dev) if foveal_anchor_idx is not None
              else batched_fps(f[..., 0:3].detach().float(), self.foveal_tokens))
        tg, tbg = voronoi_pool(hg, g[..., 0:3], ga, bg, self.pool_chunk)
        tf, tbf = voronoi_pool(hf, f[..., 0:3], fa, bf, self.pool_chunk)
        h = torch.cat([tg, tf], dim=1)
        bias_tok = torch.cat([tbg, tbf], dim=1)
        h, bias_tok = self._drop_tokens(h, bias_tok)          # <-- v2.3, train-only
        w = F.softmax(bias_tok / max(self.gaze_bias_scale, 1e-3), dim=-1)
        gaze_ctx = torch.bmm(w.unsqueeze(1), h).squeeze(1)
        h = self.local_proj(torch.cat([h, gaze_ctx.unsqueeze(1).expand_as(h)], dim=-1))
        bias = torch.clamp(bias_tok * self.gaze_bias_scale, -12.0, 6.0)
        attn_bias = bias.unsqueeze(1).expand(b, h.size(1), h.size(1))
        attn_bias = attn_bias.repeat_interleave(self.self_attn.num_heads, dim=0)
        a, _ = self.self_attn(h, h, h, attn_mask=attn_bias, need_weights=False)
        h = self.norm1(h + a)
        h = self.norm2(h + self.ffn(h))
        check_finite("surface_tokens", h)
        return h, bias_tok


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
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, queries: torch.Tensor, surface_tokens: torch.Tensor,
                token_log_gaze_bias: torch.Tensor) -> torch.Tensor:
        check_tensor("gaze_cross.queries", queries, 3)
        check_tensor("gaze_cross.surface_tokens", surface_tokens, 3)
        check_tensor("gaze_cross.token_bias", token_log_gaze_bias, 2)
        dev = self.cross_attn.in_proj_weight.device
        dt = self.cross_attn.in_proj_weight.dtype
        q = queries.to(device=dev, dtype=dt)
        s = surface_tokens.to(device=dev, dtype=dt)
        b = token_log_gaze_bias.to(device=dev, dtype=dt)
        if s.size(1) != b.size(1):
            raise ValueError("surface token count != token-bias length (use the POOLED bias)")
        bias = torch.clamp(b * self.gaze_bias_scale, -12.0, 6.0)
        mask = bias.unsqueeze(1).expand(q.size(0), q.size(1), s.size(1))
        mask = mask.repeat_interleave(self.n_heads, dim=0)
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


def raycast_to_mesh(origins, dirs, mesh_pts, mesh_nrms, batch_idx,
                    t_near: float = 0.05, t_far: float = 4.0, n_samples: int = 64,
                    r_hit: float = 0.06, min_cos_inc: float = MIN_COS_INC,
                    stride: int = 4, chunk: int = 16):
    """UNCHANGED. Differentiable ray-march with a transversality gate: a sample counts
    as a hit only if it is close to the surface AND the ray crosses it."""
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