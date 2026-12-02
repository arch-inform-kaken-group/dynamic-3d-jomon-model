# from typing import Any, Dict, List, Optional, Tuple

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from models.baselines import ScanpathFormer3DBaseline, _build_next_step_feature_vector
# from models.text_heads import PretrainedSLMTextHead


# class ScanpathFormer3DWithText(nn.Module):
#     """Full 3D-ScanpathFormer + pretrained lightweight SLM text head."""

#     def __init__(
#         self,
#         input_dim: int,
#         context_len: int = 30,
#         horizon_len: int = 15,
#         d_model: int = 64,
#         n_heads: int = 4,
#         num_layers: int = 2,
#         dropout: float = 0.1,
#         slm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
#         slm_use_lora: bool = True,
#         slm_lora_r: int = 16,
#         slm_lora_alpha: int = 32,
#         max_text_len: int = 128,
#         num_text_latents: int = 16,
#     ) -> None:
#         super().__init__()
#         self.backbone = ScanpathFormer3DBaseline(
#             input_dim=input_dim,
#             context_len=context_len,
#             horizon_len=horizon_len,
#             d_model=d_model,
#             n_heads=n_heads,
#             num_layers=num_layers,
#             dropout=dropout,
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
#         h_fut = out["future_latents"]
#         bsz = h_fut.size(0)

#         countries, artifacts = self.text_head.decode_ids_to_strings(
#             country_ids=batch.get("country_id"),
#             artifact_ids=batch.get("artifact_type_id"),
#             batch_size=bsz,
#         )
#         texts, has_speech_mask = self._extract_batch_texts(batch, bsz)

#         out["text_loss"] = self.text_head.forward_loss(
#             latent_tokens=h_fut,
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
#         h_fut = out["future_latents"]
#         countries, artifacts = self.text_head.decode_ids_to_strings(
#             country_ids=batch.get("country_id"),
#             artifact_ids=batch.get("artifact_type_id"),
#             batch_size=h_fut.size(0),
#         )
#         return self.text_head.generate_text(
#             latent_tokens=h_fut,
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

#         ctx_window = batch["ctx_x"].to(device=device).clone()
#         country_id = batch["country_id"].to(device=device)
#         artifact_type_id = batch["artifact_type_id"].to(device=device)
#         vessel_radius_mm = batch["vessel_radius_mm"].to(device=device)
#         cloud_feats = batch["cloud_feats"].to(device=device)
#         log_gaze_bias = batch["log_gaze_bias"].to(device=device)
#         last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
#         mesh_points_norm = batch["mesh_points_norm"].to(device=device)

#         bb = self.backbone
#         bsz, t_len, _ = ctx_window.shape
#         cond = bb.cond_enc(country_id, artifact_type_id, vessel_radius_mm)
#         surf_tokens, _ = bb.surface_enc(cloud_feats, log_gaze_bias)

#         cur_pos = last_ctx_pos_norm.clone()
#         cur_vel = ctx_window[:, -1, 6:9].clone()

#         pos_list, raw_list, eye_list, head_list, fix_list, lat_list = [], [], [], [], [], []
#         for _ in range(n_steps):
#             h_ctx = bb.in_proj(ctx_window) + bb.pos_emb[:, :t_len, :] + cond.unsqueeze(1)
#             h_ctx = bb.temp_encoder(h_ctx)

#             q = bb.horizon_queries[:, :1, :].expand(bsz, -1, -1) + cond.unsqueeze(1)
#             q_ctx, _ = bb.temp_cross_attn(query=q, key=h_ctx, value=h_ctx, need_weights=False)
#             q = bb.norm_q(q + q_ctx)
#             h_step = bb.surf_cross_block(q, surf_tokens, log_gaze_bias)

#             step_pred = bb.kin_head(h_step, cur_pos, mesh_points_norm)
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
#             lat_list.append(h_step[:, 0, :])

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

#         future_latents = torch.stack(lat_list, dim=1)
#         result: Dict[str, Any] = {
#             "raw_pos_norm": torch.stack(raw_list, dim=1),
#             "snapped_pos_norm": torch.stack(pos_list, dim=1),
#             "eye_dir": torch.stack(eye_list, dim=1),
#             "head_fwd": torch.stack(head_list, dim=1),
#             "fix_logits": torch.stack(fix_list, dim=1),
#             "future_latents": future_latents,
#         }
#         if generate_text:
#             countries, artifacts = self.text_head.decode_ids_to_strings(
#                 country_ids=country_id,
#                 artifact_ids=artifact_type_id,
#                 batch_size=bsz,
#             )
#             result["predicted_texts"] = self.text_head.generate_text(
#                 latent_tokens=future_latents,
#                 countries=countries,
#                 artifact_types=artifacts,
#                 max_new_tokens=max_new_tokens,
#                 temperature=temperature,
#                 top_p=top_p,
#             )
#         return result


# def compute_scanpathformer_text_losses(
#     outputs: Dict[str, Any],
#     batch: Dict[str, Any],
#     pos_weight: float = 10.0,
#     dir_weight: float = 1.0,
#     fix_weight: float = 0.5,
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

#     raw_text_loss = outputs.get("text_loss")
#     t_loss = (
#         text_weight * raw_text_loss.to(device=device, dtype=torch.float32)
#         if isinstance(raw_text_loss, torch.Tensor)
#         else torch.tensor(0.0, device=device, dtype=torch.float32)
#     )

#     total = pos_loss + dir_loss + fix_loss + t_loss
#     metrics: Dict[str, torch.Tensor] = {
#         "pos_loss": pos_loss.detach(),
#         "dir_loss": dir_loss.detach(),
#         "fix_loss": fix_loss.detach(),
#         "jepa_loss": torch.tensor(0.0, device=device),
#         "speech_loss": t_loss.detach(),
#         "text_loss": t_loss.detach(),
#         "loss": total,
#     }
#     return total, metrics


from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines import ScanpathFormer3DBaseline, _build_next_step_feature_vector
from models.text_heads import PretrainedSLMTextHead


class ScanpathFormer3DWithText(nn.Module):
    """Full 3D-ScanpathFormer + pretrained lightweight SLM text head."""

    def __init__(
        self,
        input_dim: int,
        context_len: int = 30,
        horizon_len: int = 15,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        slm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        slm_use_lora: bool = True,
        slm_lora_r: int = 16,
        slm_lora_alpha: int = 32,
        max_text_len: int = 128,
        num_text_latents: int = 16,
    ) -> None:
        super().__init__()
        self.backbone = ScanpathFormer3DBaseline(
            input_dim=input_dim,
            context_len=context_len,
            horizon_len=horizon_len,
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.horizon_len = horizon_len
        self.d_model = d_model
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

    def _extract_batch_texts(
        self,
        batch: Dict[str, Any],
        batch_size: int,
    ) -> Tuple[List[str], torch.Tensor]:
        device = next(self.parameters()).device
        texts: List[str] = []
        has_speech = torch.zeros((batch_size,), device=device, dtype=torch.float32)

        raw_texts = batch.get("utterance_texts") or batch.get("target_texts") or batch.get("texts")
        if isinstance(raw_texts, list) and len(raw_texts) == batch_size:
            for i, t in enumerate(raw_texts):
                s = "" if t is None else str(t).strip()
                texts.append(s)
                if s:
                    has_speech[i] = 1.0
            if "has_speech_target" in batch:
                hs = batch["has_speech_target"].to(device=device, dtype=torch.float32).reshape(-1)
                has_speech = torch.maximum(has_speech, hs[:batch_size])
            return texts, has_speech

        if "has_speech_target" in batch:
            hs = batch["has_speech_target"].to(device=device, dtype=torch.float32).reshape(-1)
            for i in range(batch_size):
                if i < len(hs) and hs[i].item() > 0.5:
                    has_speech[i] = 1.0
                    texts.append("視線対象の細部を観察している。")
                else:
                    texts.append("")
        else:
            texts = ["" for _ in range(batch_size)]

        return texts, has_speech

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out = self.backbone(batch)
        h_fut = out["future_latents"]
        bsz = h_fut.size(0)
        texts, has_speech_mask = self._extract_batch_texts(batch, bsz)

        out["text_loss"] = self.text_head.forward_loss(
            latent_tokens=h_fut,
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
        h_fut = out["future_latents"]
        return self.text_head.generate_text(
            latent_tokens=h_fut,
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

        ctx_window = batch["ctx_x"].to(device=device).clone()
        cloud_feats = batch["cloud_feats"].to(device=device)
        log_gaze_bias = batch["log_gaze_bias"].to(device=device)
        last_ctx_pos_norm = batch["last_ctx_pos_norm"].to(device=device)
        mesh_points_norm = batch["mesh_points_norm"].to(device=device)

        bb = self.backbone
        bsz, t_len, _ = ctx_window.shape
        surf_tokens, _ = bb.surface_enc(cloud_feats, log_gaze_bias)

        cur_pos = last_ctx_pos_norm.clone()
        cur_vel = ctx_window[:, -1, 6:9].clone()

        pos_list, raw_list, eye_list, head_list, fix_list, lat_list = [], [], [], [], [], []
        for _ in range(n_steps):
            h_ctx = bb.in_proj(ctx_window) + bb.pos_emb[:, :t_len, :]
            h_ctx = bb.temp_encoder(h_ctx)

            q = bb.horizon_queries[:, :1, :].expand(bsz, -1, -1)
            q_ctx, _ = bb.temp_cross_attn(query=q, key=h_ctx, value=h_ctx, need_weights=False)
            q = bb.norm_q(q + q_ctx)
            h_step = bb.surf_cross_block(q, surf_tokens, log_gaze_bias)

            step_pred = bb.kin_head(h_step, cur_pos, mesh_points_norm)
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
            lat_list.append(h_step[:, 0, :])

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

        future_latents = torch.stack(lat_list, dim=1)
        result: Dict[str, Any] = {
            "raw_pos_norm": torch.stack(raw_list, dim=1),
            "snapped_pos_norm": torch.stack(pos_list, dim=1),
            "eye_dir": torch.stack(eye_list, dim=1),
            "head_fwd": torch.stack(head_list, dim=1),
            "fix_logits": torch.stack(fix_list, dim=1),
            "future_latents": future_latents,
        }
        if generate_text:
            result["predicted_texts"] = self.text_head.generate_text(
                latent_tokens=future_latents,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        return result


def compute_scanpathformer_text_losses(
    outputs: Dict[str, Any],
    batch: Dict[str, Any],
    pos_weight: float = 10.0,
    dir_weight: float = 1.0,
    fix_weight: float = 0.5,
    text_weight: float = 0.3,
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

    raw_text_loss = outputs.get("text_loss")
    t_loss = (
        text_weight * raw_text_loss.to(device=device, dtype=torch.float32)
        if isinstance(raw_text_loss, torch.Tensor)
        else torch.tensor(0.0, device=device, dtype=torch.float32)
    )

    total = pos_loss + dir_loss + fix_loss + t_loss
    metrics: Dict[str, torch.Tensor] = {
        "pos_loss": pos_loss.detach(),
        "dir_loss": dir_loss.detach(),
        "fix_loss": fix_loss.detach(),
        "jepa_loss": torch.tensor(0.0, device=device),
        "speech_loss": t_loss.detach(),
        "text_loss": t_loss.detach(),
        "loss": total,
    }
    return total, metrics