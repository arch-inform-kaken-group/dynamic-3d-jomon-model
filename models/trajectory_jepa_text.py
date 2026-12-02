"""JEPA + flow-matching trajectory + K-token flow-matching text with a frozen Qwen decoder.
Head pose is supervised and fed back through the rollout.
"""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import check_batch, check_finite
from models.text_heads import PretrainedSLMTextHead
from models.trajectory_jepa import (
    FlowMatchingHead,
    SurfaceGroundedTrajectoryJEPA,
    chunked_flow_rollout,
    compute_vicreg_loss,
    solve_flow,
)


class SurfaceGroundedTrajectoryJEPAWithText(nn.Module):
    def __init__(self, ctx_input_dim: int, kin_dim: int = 27, speech_dim: int = 1024,
                 horizon_len: int = 15, context_len: int = 30, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.1, ema_decay: float = 0.996,
                 ptv3_backbone: str = "ptv3_sonata", use_ptv3: bool = True,
                 n_flow_steps: int = 16, slm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
                 slm_use_lora: bool = False, slm_lora_r: int = 16, slm_lora_alpha: int = 32,
                 max_text_len: int = 128, num_text_latents: int = 16) -> None:
        super().__init__()
        if slm_use_lora:
            raise ValueError("LoRA removed; set slm_use_lora=False and retrain.")
        self.backbone = SurfaceGroundedTrajectoryJEPA(
            ctx_input_dim, kin_dim, speech_dim, horizon_len, context_len, d_model, n_heads,
            dropout, ema_decay, ptv3_backbone, use_ptv3, n_flow_steps,
        )
        self.horizon_len = horizon_len
        self.d_model = d_model
        self.speech_dim = speech_dim
        self.n_flow_steps = n_flow_steps
        self.num_text_tokens = num_text_latents
        self.text_head = PretrainedSLMTextHead(
            latent_dim=d_model, model_name=slm_model_name, num_latents=num_text_latents,
            num_heads=min(4, n_heads), max_text_len=max_text_len, dropout=dropout, use_lora=False,
        )
        self.text_flow = FlowMatchingHead(self.text_head.lm_hidden, d_model, d_model * 2)
        # Per-slot condition offset: without this, all K flow tokens receive an identical
        # condition and the field generates a bag-of-embeddings with no token order.
        self.text_slot_emb = nn.Parameter(torch.randn(1, num_text_latents, d_model) * 0.02)

    def train(self, mode: bool = True):
        super().train(mode)
        self.text_head.lm.eval()
        self.backbone.target_encoder.eval()
        return self

    def set_ptv3_trainable(self, trainable: bool) -> None:
        self.backbone.set_ptv3_trainable(trainable)

    @torch.no_grad()
    def update_ema_target(self) -> None:
        self.backbone.update_ema_target()

    def _extract_batch_texts(self, batch: Dict[str, Any], bsz: int) -> Tuple[List[str], torch.Tensor]:
        if "utterance_text" not in batch:
            raise KeyError("batch missing 'utterance_text' (real transcript windows required)")
        raw = batch["utterance_text"]
        if not isinstance(raw, list) or len(raw) != bsz:
            raise ValueError("utterance_text must be a list matching batch size")
        dev = next(self.parameters()).device
        texts = [("" if t is None else str(t).strip()) for t in raw]
        mask = torch.tensor([float(bool(t)) for t in texts], device=dev, dtype=torch.float32)
        return texts, mask

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = self.backbone(batch)
        lat = out["pred_latents"]
        bsz, dev = lat.size(0), lat.device
        texts, mask = self._extract_batch_texts(batch, bsz)

        out["text_loss"] = self.text_head.forward_loss(lat, texts, mask)
        out["has_speech_text_mask"] = mask

        jepa_cond = lat.mean(dim=1)
        K = self.num_text_tokens
        text_flow_loss = torch.zeros((), device=dev)
        n_active = int((mask > 0.5).sum().item())
        if n_active > 0:
            idx = torch.where(mask > 0.5)[0]
            act = [texts[i] for i in idx.tolist()]
            with torch.no_grad():
                enc = self.text_head.tokenizer(
                    act, padding="max_length", truncation=True, max_length=K,
                    add_special_tokens=False, return_tensors="pt",
                ).to(self.text_head.lm_device())
                emb = self.text_head.lm.get_input_embeddings()(enc["input_ids"]).to(torch.float32)
                tgt = (emb / self.text_head.emb_rms).to(dev)          # [A, K, H] unit-RMS
            cond = jepa_cond[idx].unsqueeze(1) + self.text_slot_emb     # [A, K, D] per-slot distinct
            t = torch.rand(tgt.size(0), 1, 1, device=dev)
            noise = torch.randn_like(tgt)
            x_t = (1 - t) * noise + t * tgt
            v = self.text_flow(x_t, t, cond).to(torch.float32)
            text_flow_loss = F.mse_loss(v, tgt - noise)
        out["text_flow_loss"] = text_flow_loss
        out["text_active_count"] = torch.tensor(float(n_active), device=dev)
        check_finite("text_flow_loss", text_flow_loss)
        return out

    @torch.no_grad()
    def generate_predictions(self, batch: Dict[str, Any], max_new_tokens: int = 48,
                             temperature: float = 0.7, top_p: float = 0.9) -> List[str]:
        out = self.backbone(batch)
        return self.text_head.generate_text(out["pred_latents"], max_new_tokens=max_new_tokens,
                                            temperature=temperature, top_p=top_p)

    @torch.no_grad()
    def rollout_autoregressive(self, batch: Dict[str, Any], steps: Optional[int] = None,
                               dt: float = 1.0 / 30.0, generate_text: bool = True,
                               n_flow_steps: Optional[int] = None, chunk_sec: float = 5.0,
                               max_new_tokens: int = 48, temperature: float = 0.7,
                               top_p: float = 0.9, seed: int = 0, feedback: bool = True,
                               text_source: str = "resampler", save_both_texts: bool = True,) -> Dict[str, Any]:
        check_batch(batch, ("ctx_x", "cloud_feats", "log_gaze_bias", "mesh_points_norm"))
        if text_source not in ("resampler", "flow"):
            raise ValueError(f"text_source must be 'resampler' or 'flow', got {text_source!r}")
        n_steps = int(steps or self.horizon_len)
        nfs = int(n_flow_steps or self.n_flow_steps)
        text_every = max(1, int(round(chunk_sec / max(dt, 1e-6) / self.horizon_len)))
        texts_ts: List[Dict[str, Any]] = []
        texts_res: List[Dict[str, Any]] = []
        texts_flow: List[Dict[str, Any]] = []
        pending: List[Tuple[int, torch.Tensor]] = []

        def _decode(prefix: torch.Tensor) -> str:
            return self.text_head.generate_from_prefix(
                prefix.to(dtype=self.text_head.lm_dtype()),
                max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
            )[0].strip()

        def emit(end_step: int) -> None:
            if not pending:
                return
            t0 = pending[0][0]
            keep = torch.cat([l for _, l in pending], dim=1)          # [B, steps, D]

            # branch A: CE-trained resampler over the latent sequence
            s_res = _decode(self.text_head.resampler(keep))

            # branch B: K-token flow with per-slot distinct conditions
            s_flow = ""
            if save_both_texts or text_source == "flow":
                jc = keep.mean(dim=1).unsqueeze(1) + self.text_slot_emb   # [B, K, D]
                x = solve_flow(self.text_flow, jc, self.text_head.lm_hidden,
                               nfs, seed + 7_000_000 + t0)
                s_flow = _decode(x * self.text_head.emb_rms)

            base = {
                "timestamp_sec": round(t0 * dt, 3),
                "end_sec": round(min(end_step, n_steps) * dt, 3),
                "step": int(t0),
                "text_resampler": s_res,
                "text_flow": s_flow,
                "text_source": text_source,
            }
            texts_ts.append({**base, "text": s_flow if text_source == "flow" else s_res})
            texts_res.append({**base, "text": s_res})
            if s_flow:
                texts_flow.append({**base, "text": s_flow})
            pending.clear()

        def on_chunk(lat: torch.Tensor, start_step: int) -> None:
            if not generate_text:
                return
            pending.append((start_step, lat))
            if len(pending) >= text_every:
                emit(start_step + lat.size(1))

        out = chunked_flow_rollout(self.backbone, batch, n_steps, dt, nfs, seed, feedback, on_chunk=on_chunk)
        if generate_text:
            emit(n_steps)
            if not texts_ts:
                raise RuntimeError("Rollout produced no timestamped utterances (unexpected output).")
        out["generated_texts_with_ts"] = texts_ts
        out["generated_texts_resampler"] = texts_res
        out["generated_texts_flow"] = texts_flow
        out["text_source"] = text_source
        out["rollout_backend"] = "flow_matching"
        return out


def compute_jepa_text_losses(
    outputs: Dict[str, Any], batch: Dict[str, Any],
    pos_weight: float = 2.0, dir_weight: float = 1.0, fix_weight: float = 0.5,
    jepa_weight: float = 0.3, speech_weight: float = 0.2, text_weight: float = 1.0,
    flow_weight: float = 5.0, head_pos_weight: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    check_batch(batch, ("fut_pos_norm", "fut_kin", "fut_eye_dir", "fut_head_fwd", "fut_fixation"))
    for k in ("snapped_pos_norm", "eye_dir", "head_fwd", "head_pos_norm", "fix_logits",
              "traj_flow_loss", "text_loss", "text_flow_loss"):
        if k not in outputs:
            raise KeyError(f"outputs missing '{k}'")
    dev = outputs["snapped_pos_norm"].device
    gt = batch["fut_pos_norm"].to(dev)
    fk = batch["fut_kin"].to(dev)

    pos = pos_weight * (torch.norm(outputs["snapped_pos_norm"] - gt, dim=-1).mean()
                        + F.smooth_l1_loss(outputs["snapped_pos_norm"], gt, beta=0.02))
    eye = 1.0 - F.cosine_similarity(outputs["eye_dir"], batch["fut_eye_dir"].to(dev), dim=-1, eps=1e-8).mean()
    head = 1.0 - F.cosine_similarity(outputs["head_fwd"], batch["fut_head_fwd"].to(dev), dim=-1, eps=1e-8).mean()
    dir_l = dir_weight * (0.3 * eye + 0.7 * head)          # head no longer drowned by eye
    hp = head_pos_weight * F.smooth_l1_loss(outputs["head_pos_norm"], fk[..., 18:21], beta=0.02)
    fix = fix_weight * F.binary_cross_entropy_with_logits(outputs["fix_logits"], batch["fut_fixation"].to(dev))
    traj_flow = flow_weight * outputs["traj_flow_loss"].to(dev)
    text_flow = flow_weight * outputs["text_flow_loss"].to(dev)
    text = text_weight * outputs["text_loss"].to(dev)
    total = pos + dir_l + hp + fix + traj_flow + text_flow + text

    metrics: Dict[str, torch.Tensor] = {
        "pos_loss": pos.detach(), "dir_loss": dir_l.detach(), "head_pos_loss": hp.detach(),
        "fix_loss": fix.detach(), "traj_flow_loss": traj_flow.detach(),
        "text_flow_loss": text_flow.detach(), "text_loss": text.detach(),
        "jepa_loss": torch.zeros((), device=dev), "speech_loss": torch.zeros((), device=dev),
        "text_active_count": outputs.get("text_active_count", torch.zeros((), device=dev)).detach().float(),
    }

    if "pred_latents" not in outputs or "target_latents" not in outputs:
        raise KeyError("JEPA requires both 'pred_latents' and 'target_latents'")
    jd = compute_vicreg_loss(outputs["pred_latents"], outputs["target_latents"])
    total = total + jepa_weight * jd["jepa_total"]
    metrics["jepa_loss"] = (jepa_weight * jd["jepa_total"]).detach()
    metrics["vicreg_var"] = jd["vicreg_var"].detach()
    metrics["vicreg_cov"] = jd["vicreg_cov"].detach()
    metrics["vicreg_var_pred"] = jd["vicreg_var_pred"]
    metrics["vicreg_var_tgt"] = jd["vicreg_var_tgt"]

    if "has_speech_target" in batch:
        hs = batch["has_speech_target"].to(dev) > 0.5
        if torch.any(hs) and "pred_speech_emb" in outputs:
            tr = batch["target_speech_emb"].to(dev)[hs]
            pr = outputs["pred_speech_emb"][hs]
            if tr.shape != pr.shape:
                raise ValueError(f"speech emb shape mismatch {tuple(pr.shape)} vs {tuple(tr.shape)}")
            valid = tr.norm(dim=-1) > 1e-6
            if torch.any(valid):
                sp = speech_weight * (1.0 - F.cosine_similarity(
                    F.normalize(pr[valid], dim=-1, eps=1e-8),
                    F.normalize(tr[valid], dim=-1, eps=1e-8), dim=-1, eps=1e-8).mean())
                total = total + sp
                metrics["speech_loss"] = sp.detach()

    if not torch.isfinite(total):
        raise FloatingPointError(
            "Non-finite jepa_text loss: " + ", ".join(f"{k}={float(v):.4g}" for k, v in metrics.items())
        )
    metrics["loss"] = total
    return total, metrics