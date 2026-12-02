# from typing import Any, Dict, List, Optional, Tuple

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from models.baselines import _build_next_step_feature_vector
# from models.text_heads import PretrainedSLMTextHead
# from models.trajectory_jepa import SurfaceGroundedTrajectoryJEPA, compute_vicreg_loss


# class SurfaceGroundedTrajectoryJEPAWithText(nn.Module):
#     """Full Surface-Grounded Trajectory-JEPA + pretrained lightweight SLM text head."""

#     def __init__(
#         self,
#         ctx_input_dim: int,
#         kin_dim: int = 27,
#         speech_dim: int = 64,
#         horizon_len: int = 15,
#         d_model: int = 64,
#         n_heads: int = 4,
#         dropout: float = 0.1,
#         ema_decay: float = 0.996,
#         slm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
#         slm_use_lora: bool = True,
#         slm_lora_r: int = 16,
#         slm_lora_alpha: int = 32,
#         max_text_len: int = 128,
#         num_text_latents: int = 16,
#     ) -> None:
#         super().__init__()
#         self.backbone = SurfaceGroundedTrajectoryJEPA(
#             ctx_input_dim=ctx_input_dim,
#             kin_dim=kin_dim,
#             speech_dim=speech_dim,
#             horizon_len=horizon_len,
#             d_model=d_model,
#             n_heads=n_heads,
#             dropout=dropout,
#             ema_decay=ema_decay,
#         )
#         self.horizon_len = horizon_len
#         self.d_model = d_model
#         self.text_head = PretrainedSLMTextHead(
#             latent_dim=d_model,
#             model_name=slm_model_name,
#             num_latents=num_text_latents,
#             num_heads=min(4, n_heads),
#             use_lora=slm_use_lora,
#             lora_r=slm_lora_r,
#             lora_alpha=slm_lora_alpha,
#             max_text_len=max_text_len,
#             dropout=dropout,
#         )

#     @torch.no_grad()
#     def update_ema_target(self) -> None:
#         self.backbone.update_ema_target()

#     def _extract_batch_texts(
#         self,
#         batch: Dict[str, Any],
#         batch_size: int,
#     ) -> Tuple[List[str], torch.Tensor]:
#         device = next(self.parameters()).device
#         texts: List[str] = []
#         has_speech = torch.zeros((batch_size,), device=device, dtype=torch.float32)

#         raw_texts = batch.get("utterance_texts") or batch.get("target_texts") or batch.get("texts")
#         if isinstance(raw_texts, list) and len(raw_texts) == batch_size:
#             for i, t in enumerate(raw_texts):
#                 s = "" if t is None else str(t).strip()
#                 texts.append(s)
#                 if s:
#                     has_speech[i] = 1.0
#             if "has_speech_target" in batch:
#                 hs = batch["has_speech_target"].to(device=device, dtype=torch.float32).reshape(-1)
#                 has_speech = torch.maximum(has_speech, hs[:batch_size])
#             return texts, has_speech

#         if "has_speech_target" in batch:
#             hs = batch["has_speech_target"].to(device=device, dtype=torch.float32).reshape(-1)
#             for i in range(batch_size):
#                 if i < len(hs) and hs[i].item() > 0.5:
#                     has_speech[i] = 1.0
#                     texts.append("視線対象の細部を観察している。")
#                 else:
#                     texts.append("")
#         else:
#             texts = ["" for _ in range(batch_size)]

#         return texts, has_speech

#     def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
#         out = self.backbone(batch)
#         pred_latents = out["pred_latents"]
#         bsz = pred_latents.size(0)

#         countries, artifacts = self.text_head.decode_ids_to_strings(
#             country_ids=batch.get("country_id"),
#             artifact_ids=batch.get("artifact_type_id"),
#             batch_size=bsz,
#         )
#         texts, has_speech_mask = self._extract_batch_texts(batch, bsz)

#         out["text_loss"] = self.text_head.forward_loss(
#             latent_tokens=pred_latents,
#             texts=texts,
#             countries=countries,
#             artifact_types=artifacts,
#             has_speech_mask=has_speech_mask,
#         )
#         out["has_speech_text_mask"] = has_speech_mask
#         return out

#     @torch.no_grad()
#     def generate_predictions(
#         self,
#         batch: Dict[str, Any],
#         max_new_tokens: int = 64,
#         temperature: float = 0.7,
#         top_p: float = 0.9,
#     ) -> List[str]:
#         out = self.backbone(batch)
#         pred_latents = out["pred_latents"]
#         countries, artifacts = self.text_head.decode_ids_to_strings(
#             country_ids=batch.get("country_id"),
#             artifact_ids=batch.get("artifact_type_id"),
#             batch_size=pred_latents.size(0),
#         )
#         return self.text_head.generate_text(
#             latent_tokens=pred_latents,
#             countries=countries,
#             artifact_types=artifacts,
#             max_new_tokens=max_new_tokens,
#             temperature=temperature,
#             top_p=top_p,
#         )

#     @torch.no_grad()
#     def rollout_autoregressive(
#         self,
#         batch: Dict[str, Any],
#         steps: Optional[int] = None,
#         dt: float = 1.0 / 30.0,
#         generate_text: bool = True,
#         max_new_tokens: int = 64,
#         temperature: float = 0.7,
#         top_p: float = 0.9,
#     ) -> Dict[str, Any]:
#         device = next(self.parameters()).device
#         n_steps = int(steps or self.horizon_len)

#         bb = self.backbone
#         ctx_window = batch["ctx_x"].to(device=device).clone()
#         cond_vec = bb.cond_enc(
#             batch["country_id"].to(device=device),
#             batch["artifact_type_id"].to(device=device),
#             batch["vessel_radius_mm"].to(device=device),
#         )
#         cloud_feats = batch["cloud_feats"].to(device=device)
#         log_gaze_bias = batch["log_gaze_bias"].to(device=device)
#         mesh_points_norm = batch["mesh_points_norm"].to(device=device)

#         bsz = ctx_window.size(0)
#         surf_tokens, _ = bb.surface_enc(cloud_feats, log_gaze_bias)
#         cur_pos = batch["last_ctx_pos_norm"].to(device=device).clone()
#         cur_vel = ctx_window[:, -1, 6:9].clone()

#         pos_list, raw_list, eye_list, head_list, fix_list, lat_list, sp_list = [], [], [], [], [], [], []
#         for s_idx in range(n_steps):
#             ctx_latents = bb.context_encoder(ctx_window, cond_vec, surf_tokens, log_gaze_bias)
#             z_anchor = ctx_latents[:, -1, :]
#             emb_idx = min(s_idx, bb.horizon_len - 1)
#             step_emb = bb.horizon_step_emb[:, emb_idx : emb_idx + 1, :].expand(bsz, -1, -1)
#             rollout_in = torch.cat([z_anchor.unsqueeze(1), step_emb + cond_vec.unsqueeze(1)], dim=-1)
#             pred_seq, _ = bb.predictor_gru(rollout_in)
#             z_next = bb.predictor_proj(pred_seq)

#             sp_pred = bb.kin_head(z_next, cur_pos, mesh_points_norm)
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
#             sp_list.append(F.normalize(bb.speech_align_head(z_next[:, 0, :]), dim=-1, eps=1e-8))

#             nxt = _build_next_step_feature_vector(
#                 prev_step_feat=ctx_window[:, -1, :],
#                 snapped_pos_norm=snapped,
#                 prev_pos_norm=cur_pos,
#                 prev_vel_norm=cur_vel,
#                 eye_dir=eye_dir,
#                 head_fwd=head_fwd,
#                 fix_prob=torch.sigmoid(fix_logit),
#                 dt=dt,
#             )
#             ctx_window = torch.cat([ctx_window[:, 1:, :], nxt.unsqueeze(1)], dim=1)
#             cur_vel = (snapped - cur_pos) / dt
#             cur_pos = snapped

#         pred_latents = torch.stack(lat_list, dim=1)
#         result: Dict[str, Any] = {
#             "raw_pos_norm": torch.stack(raw_list, dim=1),
#             "snapped_pos_norm": torch.stack(pos_list, dim=1),
#             "eye_dir": torch.stack(eye_list, dim=1),
#             "head_fwd": torch.stack(head_list, dim=1),
#             "fix_logits": torch.stack(fix_list, dim=1),
#             "pred_latents": pred_latents,
#             "future_latents": pred_latents,
#             "pred_speech_emb": F.normalize(torch.stack(sp_list, dim=1).mean(dim=1), dim=-1, eps=1e-8),
#         }
#         if generate_text:
#             countries, artifacts = self.text_head.decode_ids_to_strings(
#                 country_ids=batch["country_id"],
#                 artifact_ids=batch["artifact_type_id"],
#                 batch_size=bsz,
#             )
#             result["predicted_texts"] = self.text_head.generate_text(
#                 latent_tokens=pred_latents,
#                 countries=countries,
#                 artifact_types=artifacts,
#                 max_new_tokens=max_new_tokens,
#                 temperature=temperature,
#                 top_p=top_p,
#             )
#         return result


# def compute_jepa_text_losses(
#     outputs: Dict[str, Any],
#     batch: Dict[str, Any],
#     pos_weight: float = 10.0,
#     dir_weight: float = 1.0,
#     fix_weight: float = 0.5,
#     jepa_weight: float = 1.0,
#     speech_weight: float = 0.2,
#     text_weight: float = 0.3,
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

#     fix_loss = fix_weight * F.binary_cross_entropy_with_logits(
#         outputs["fix_logits"], batch["fut_fixation"].to(device)
#     )

#     total = pos_loss + dir_loss + fix_loss
#     metrics: Dict[str, torch.Tensor] = {
#         "pos_loss": pos_loss.detach(),
#         "dir_loss": dir_loss.detach(),
#         "fix_loss": fix_loss.detach(),
#         "jepa_loss": torch.tensor(0.0, device=device),
#         "speech_loss": torch.tensor(0.0, device=device),
#         "text_loss": torch.tensor(0.0, device=device),
#     }

#     if "pred_latents" in outputs and "target_latents" in outputs:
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

#     raw_text_loss = outputs.get("text_loss")
#     if isinstance(raw_text_loss, torch.Tensor):
#         t_loss = text_weight * raw_text_loss.to(device=device, dtype=torch.float32)
#         total = total + t_loss
#         metrics["text_loss"] = t_loss.detach()

#     metrics["loss"] = total
#     return total, metrics


from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines import _build_next_step_feature_vector
from models.text_heads import PretrainedSLMTextHead
from models.trajectory_jepa import SurfaceGroundedTrajectoryJEPA, compute_vicreg_loss


class SurfaceGroundedTrajectoryJEPAWithText(nn.Module):
    """
    Unified model:
      1. PTv3 pretrained feature extractor + foveated 3D surface encoder
      2. GRU + gaze-biased cross-attention trajectory predictor
      3. JEPA predictive latent alignment (EMA target encoder + VICReg)
      4. Qwen + LoRA text head via PerceiverResampler
    """

    def __init__(
        self,
        ctx_input_dim: int,
        kin_dim: int = 27,
        speech_dim: int = 64,
        horizon_len: int = 15,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
        ema_decay: float = 0.996,
        ptv3_backbone: str = "ptv3_sonata",
        use_ptv3: bool = True,
        slm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        slm_use_lora: bool = True,
        slm_lora_r: int = 16,
        slm_lora_alpha: int = 32,
        max_text_len: int = 128,
        num_text_latents: int = 16,
    ) -> None:
        super().__init__()
        self.backbone = SurfaceGroundedTrajectoryJEPA(
            ctx_input_dim=ctx_input_dim,
            kin_dim=kin_dim,
            speech_dim=speech_dim,
            horizon_len=horizon_len,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            ema_decay=ema_decay,
            ptv3_backbone=ptv3_backbone,
            use_ptv3=use_ptv3,
        )
        self.horizon_len = horizon_len
        self.d_model = d_model
        self.ptv3_backbone = ptv3_backbone
        self.text_head = PretrainedSLMTextHead(
            latent_dim=d_model,
            model_name=slm_model_name,
            num_latents=num_text_latents,
            num_heads=min(4, n_heads),
            use_lora=slm_use_lora,
            lora_r=slm_lora_r,
            lora_alpha=slm_lora_alpha,
            max_text_len=max_text_len,
            dropout=dropout,
        )

    def set_ptv3_trainable(self, trainable: bool) -> None:
        self.backbone.set_ptv3_trainable(trainable)

    @torch.no_grad()
    def update_ema_target(self) -> None:
        self.backbone.update_ema_target()

    def _extract_batch_texts(
        self,
        batch: Dict[str, Any],
        batch_size: int,
    ) -> Tuple[List[str], torch.Tensor]:
        device = next(self.parameters()).device
        texts: List[str] = ["" for _ in range(batch_size)]
        has_speech = torch.zeros((batch_size,), device=device, dtype=torch.float32)

        raw_texts = (
            batch.get("utterance_text")
            if batch.get("utterance_text") is not None
            else (batch.get("utterance_texts") or batch.get("target_texts") or batch.get("texts"))
        )
        if isinstance(raw_texts, list) and len(raw_texts) == batch_size:
            for i, t in enumerate(raw_texts):
                s = "" if t is None else str(t).strip()
                texts[i] = s
                if s:
                    has_speech[i] = 1.0
        elif isinstance(raw_texts, str) and batch_size == 1:
            s = raw_texts.strip()
            texts[0] = s
            if s:
                has_speech[0] = 1.0

        return texts, has_speech

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = self.backbone(batch)
        pred_latents = out["pred_latents"]
        bsz = pred_latents.size(0)
        texts, has_speech_mask = self._extract_batch_texts(batch, bsz)

        out["text_loss"] = self.text_head.forward_loss(
            latent_tokens=pred_latents,
            texts=texts,
            has_speech_mask=has_speech_mask,
        )
        out["has_speech_text_mask"] = has_speech_mask
        return out

    @torch.no_grad()
    def generate_predictions(
        self,
        batch: Dict[str, Any],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> List[str]:
        out = self.backbone(batch)
        pred_latents = out["pred_latents"]
        return self.text_head.generate_text(
            latent_tokens=pred_latents,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    @torch.no_grad()
    def rollout_autoregressive(
        self,
        batch: Dict[str, Any],
        steps: Optional[int] = None,
        dt: float = 1.0 / 30.0,
        generate_text: bool = True,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Dict[str, Any]:
        device = next(self.parameters()).device
        n_steps = int(steps or self.horizon_len)

        bb = self.backbone
        ctx_window = batch["ctx_x"].to(device=device).clone()
        cloud_feats = batch["cloud_feats"].to(device=device)
        log_gaze_bias = batch["log_gaze_bias"].to(device=device)
        mesh_points_norm = batch["mesh_points_norm"].to(device=device)

        bsz = ctx_window.size(0)
        surf_tokens, _ = bb.surface_enc(cloud_feats, log_gaze_bias)
        cur_pos = batch["last_ctx_pos_norm"].to(device=device).clone()
        cur_vel = ctx_window[:, -1, 6:9].clone()

        pos_list, raw_list, eye_list, head_list, fix_list, lat_list, sp_list = [], [], [], [], [], [], []
        for s_idx in range(n_steps):
            ctx_latents = bb.context_encoder(ctx_window, surf_tokens, log_gaze_bias)
            z_anchor = ctx_latents[:, -1, :]
            emb_idx = min(s_idx, bb.horizon_len - 1)
            step_emb = bb.horizon_step_emb[:, emb_idx : emb_idx + 1, :].expand(bsz, -1, -1)
            rollout_in = torch.cat([z_anchor.unsqueeze(1), step_emb], dim=-1)
            pred_seq, _ = bb.predictor_gru(rollout_in)
            z_next = bb.predictor_proj(pred_seq)

            sp_pred = bb.kin_head(z_next, cur_pos, mesh_points_norm)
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
            sp_list.append(F.normalize(bb.speech_align_head(z_next[:, 0, :]), dim=-1, eps=1e-8))

            nxt = _build_next_step_feature_vector(
                prev_step_feat=ctx_window[:, -1, :],
                snapped_pos_norm=snapped,
                prev_pos_norm=cur_pos,
                prev_vel_norm=cur_vel,
                eye_dir=eye_dir,
                head_fwd=head_fwd,
                fix_prob=torch.sigmoid(fix_logit),
                dt=dt,
            )
            ctx_window = torch.cat([ctx_window[:, 1:, :], nxt.unsqueeze(1)], dim=1)
            cur_vel = (snapped - cur_pos) / dt
            cur_pos = snapped

        pred_latents = torch.stack(lat_list, dim=1)
        result: Dict[str, Any] = {
            "raw_pos_norm": torch.stack(raw_list, dim=1),
            "snapped_pos_norm": torch.stack(pos_list, dim=1),
            "eye_dir": torch.stack(eye_list, dim=1),
            "head_fwd": torch.stack(head_list, dim=1),
            "fix_logits": torch.stack(fix_list, dim=1),
            "pred_latents": pred_latents,
            "future_latents": pred_latents,
            "pred_speech_emb": F.normalize(torch.stack(sp_list, dim=1).mean(dim=1), dim=-1, eps=1e-8),
        }
        if generate_text:
            result["predicted_texts"] = self.text_head.generate_text(
                latent_tokens=pred_latents,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        return result


def compute_jepa_text_losses(
    outputs: Dict[str, Any],
    batch: Dict[str, Any],
    pos_weight: float = 10.0,
    dir_weight: float = 1.0,
    fix_weight: float = 0.5,
    jepa_weight: float = 1.0,
    speech_weight: float = 0.2,
    text_weight: float = 1.0,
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

    fix_loss = fix_weight * F.binary_cross_entropy_with_logits(
        outputs["fix_logits"], batch["fut_fixation"].to(device)
    )

    total = pos_loss + dir_loss + fix_loss
    metrics: Dict[str, torch.Tensor] = {
        "pos_loss": pos_loss.detach(),
        "dir_loss": dir_loss.detach(),
        "fix_loss": fix_loss.detach(),
        "jepa_loss": torch.tensor(0.0, device=device),
        "speech_loss": torch.tensor(0.0, device=device),
        "text_loss": torch.tensor(0.0, device=device),
    }

    if "pred_latents" in outputs and "target_latents" in outputs:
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

    raw_text_loss = outputs.get("text_loss")
    if isinstance(raw_text_loss, torch.Tensor):
        t_loss = text_weight * raw_text_loss.to(device=device, dtype=torch.float32)
        total = total + t_loss
        metrics["text_loss"] = t_loss.detach()

    metrics["loss"] = total
    return total, metrics