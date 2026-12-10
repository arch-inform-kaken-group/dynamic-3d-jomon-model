# """JEPA + true-flow raycast + Gaussian foveation + onset-triggered frozen-Qwen text."""
# from typing import Any, Dict, List, Optional, Tuple
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from models.encoders import check_batch, check_finite
# from models.text_heads import PretrainedSLMTextHead, content_word_rate, sanitize_completion
# from models.trajectory_jepa import (
#     R_HIT, STATE_DIM, HEAD_ENVELOPE_CANON, HEAD_DRAG, HEAD_V_MAX_MM_S, FlowMatchingHead,
#     SurfaceGroundedTrajectoryJEPA, _surface_cache, chunked_flow_rollout,
#     compute_vicreg_loss, solve_flow,
# )

# def _ang_rad(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
#     cos = F.cosine_similarity(pred, gt, dim=-1, eps=1e-8).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
#     return torch.acos(cos)

# def compute_foveation_loss(mu: torch.Tensor, logstd: torch.Tensor, target: torch.Tensor,
#                            cover_weight: float = 0.5, sigma_reg: float = 0.10
#                            ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
#     sigma = logstd.exp()
#     sig2 = (sigma * sigma).squeeze(-1)
#     diff = target.unsqueeze(2) - mu.unsqueeze(1)
#     d2 = (diff * diff).sum(-1) / sig2.unsqueeze(1)
#     logp = -0.5 * d2 - logstd.sum(-1).unsqueeze(1)
#     nll = -torch.logsumexp(logp, dim=-1).mean()
#     dm = ((mu.unsqueeze(2) - target.unsqueeze(1)) ** 2).sum(-1)
#     cover = dm.min(-1).values.mean()
#     reg = sigma.mean()
#     total = nll + cover_weight * cover + sigma_reg * reg
#     return total, {"fovea_nll": nll.detach(), "fovea_cover": cover.detach(), "fovea_sigma": reg.detach()}

# class PreContextAdapter(nn.Module):
#     def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1) -> None:
#         super().__init__()
#         layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout, "gelu",
#                                            batch_first=True, norm_first=True)
#         self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
#         self.norm = nn.LayerNorm(d_model)
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return self.norm(self.enc(x))

# def _unfreeze(m: nn.Module) -> None:
#     for p in m.parameters():
#         p.requires_grad_(True)

# class SurfaceGroundedTrajectoryJEPAWithText(nn.Module):
#     def __init__(self, ctx_input_dim: int, kin_dim: int = 27, speech_dim: int = 1024,
#                  horizon_len: int = 15, context_len: int = 30, d_model: int = 64,
#                  n_heads: int = 4, dropout: float = 0.1, ema_decay: float = 0.996,
#                  ptv3_backbone: str = "ptv3_sonata", use_ptv3: bool = True,
#                  n_flow_steps: int = 16, slm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
#                  slm_use_lora: bool = False, max_text_len: int = 256,
#                  num_text_latents: int = 16, dt: float = 1.0 / 30.0,
#                  k_sample_train: int = 4, k_sample_eval: int = 16,
#                  grad_checkpoint: bool = True, detach_every_chunks: int = 2,
#                  head_drag: float = HEAD_DRAG, head_v_max_mm_s: float = HEAD_V_MAX_MM_S,
#                  log_teacher_gap: bool = True,
#                  use_text_flow: bool = False, global_pts: int = 12288,
#                  foveal_pts: int = 4096, feedback_noise: float = 0.02) -> None:
#         super().__init__()
#         if slm_use_lora:
#             raise ValueError("LoRA removed; set slm_use_lora=False and retrain.")
#         self.backbone = SurfaceGroundedTrajectoryJEPA(
#             ctx_input_dim, kin_dim, speech_dim, horizon_len, context_len, d_model, n_heads,
#             dropout, ema_decay, ptv3_backbone, use_ptv3, n_flow_steps, dt,
#             k_sample_train, k_sample_eval, grad_checkpoint,
#             head_drag=head_drag, head_v_max_mm_s=head_v_max_mm_s,
#             detach_every_chunks=detach_every_chunks, log_teacher_gap=log_teacher_gap,
#             global_pts=global_pts, foveal_pts=foveal_pts, feedback_noise=feedback_noise)
#         self.horizon_len = horizon_len
#         self.d_model = d_model
#         self.speech_dim = speech_dim
#         self.n_flow_steps = n_flow_steps
#         self.dt = float(dt)
#         self.num_text_tokens = num_text_latents
#         self.use_text_flow = bool(use_text_flow)
#         self.text_head = PretrainedSLMTextHead(
#             latent_dim=d_model, model_name=slm_model_name, num_latents=num_text_latents,
#             num_heads=min(4, n_heads), max_text_len=max_text_len, dropout=dropout, use_lora=False)
#         self.text_flow = FlowMatchingHead(self.text_head.lm_hidden, d_model, d_model * 2)
#         self.text_slot_emb = nn.Parameter(torch.randn(1, num_text_latents, d_model) * 0.02)
#         self.pre_adapter = PreContextAdapter(d_model, min(4, n_heads), dropout)
#         self.phase = "a"
#         self.set_phase("a")

#     def set_phase(self, phase: str) -> Dict[str, int]:
#         phase = str(phase).lower()
#         if phase not in ("a", "b", "c"):
#             raise ValueError(f"phase must be a/b/c, got {phase!r}")
#         self.phase = phase
#         for p in self.parameters():
#             p.requires_grad_(False)
#         if phase in ("a", "c"):
#             _unfreeze(self.backbone)
#             for p in self.backbone.target_encoder.parameters():
#                 p.requires_grad_(False)
#         if phase in ("b", "c"):
#             _unfreeze(self.text_head.resampler)
#             _unfreeze(self.pre_adapter)
#             _unfreeze(self.backbone.desc_proj)
#             _unfreeze(self.backbone.aux_head.onset_head)
#         if phase == "c" and self.use_text_flow:
#             _unfreeze(self.text_flow)
#             self.text_slot_emb.requires_grad_(True)
#         for p in self.text_head.lm.parameters():
#             p.requires_grad_(False)
#         counts = {k: sum(p.numel() for p in g.parameters() if p.requires_grad)
#                   for k, g in self.param_groups().items()}
#         print(f"[phase {phase}] trainable params: {counts}", flush=True)
#         return counts

#     def param_groups(self) -> Dict[str, nn.Module]:
#         return {"traj": self.backbone, "text": self.text_head.resampler,
#                 "onset": self.backbone.aux_head.onset_head, "adapter": self.pre_adapter,
#                 "desc": self.backbone.desc_proj, "text_flow": self.text_flow}

#     def trainable_parameters(self) -> List[nn.Parameter]:
#         return [p for p in self.parameters() if p.requires_grad]

#     def train(self, mode: bool = True):
#         super().train(mode)
#         self.text_head.lm.eval()
#         self.backbone.target_encoder.eval()
#         if mode and self.phase == "b":
#             self.backbone.eval()
#             self.backbone.desc_proj.train()
#             self.backbone.aux_head.onset_head.train()
#         return self

#     def set_ptv3_trainable(self, trainable: bool) -> None:
#         self.backbone.set_ptv3_trainable(trainable)

#     @torch.no_grad()
#     def update_ema_target(self) -> None:
#         if self.phase != "b":
#             self.backbone.update_ema_target()

#     def _extract_batch_texts(self, batch: Dict[str, Any], bsz: int) -> Tuple[List[str], torch.Tensor]:
#         if "utterance_text" not in batch:
#             raise KeyError("batch missing 'utterance_text'")
#         raw = batch["utterance_text"]
#         if not isinstance(raw, list) or len(raw) != bsz:
#             raise ValueError("utterance_text must be a list matching batch size")
#         dev = next(self.parameters()).device
#         texts = [("" if t is None else str(t).strip()) for t in raw]
#         mask = torch.tensor([float(bool(t)) for t in texts], device=dev, dtype=torch.float32)
#         return texts, mask

#     def _lat_with_desc(self, out: Dict[str, Any]) -> torch.Tensor:
#         return torch.cat([out["pred_latents"], out["surface_desc"]], dim=1)

#     def _zeros(self, dev) -> Dict[str, torch.Tensor]:
#         z = torch.zeros((), device=dev)
#         return {"text_loss": z, "text_flow_loss": z.clone(),
#                 "text_active_count": z.clone(), "has_speech_text_mask": z.clone()}

#     def _forward_text(self, batch: Dict[str, Any]) -> Dict[str, Any]:
#         check_batch(batch, ("pre_x", "post_x", "utterance_text"))
#         dev = next(self.parameters()).device
#         surf, tbias = _surface_cache(batch, self.backbone, dev)
#         pre = batch["pre_x"].to(device=dev, dtype=torch.float32)
#         post = batch["post_x"].to(device=dev, dtype=torch.float32)
#         with torch.no_grad():
#             pre_tok = self.backbone.context_encoder.encode_long(pre, surf, tbias)
#             post_tok = self.backbone.context_encoder.encode_long(post, surf, tbias)
#         pre_tok = self.pre_adapter(pre_tok)
#         post_tok = self.pre_adapter(post_tok)
#         desc = self.backbone._surface_desc(surf, tbias)
#         lat = torch.cat([pre_tok, post_tok, desc], dim=1)
#         texts, mask = self._extract_batch_texts(batch, lat.size(0))
#         out: Dict[str, Any] = {
#             "pred_latents": lat, "surface_desc": desc,
#             "text_loss": self.text_head.forward_loss(lat, texts, mask),
#             "has_speech_text_mask": mask,
#             "text_active_count": mask.sum(),
#             "text_flow_loss": torch.zeros((), device=dev),
#             "phase": "b",
#         }
#         if "onset_ctx_x" in batch:
#             with torch.no_grad():
#                 ct = self.backbone.context_encoder(batch["onset_ctx_x"].to(dev), surf, tbias)
#                 ol = self.backbone._predict_latents(ct)
#             out["onset_logits"] = self.backbone.aux_head.onset_head(ol).squeeze(-1)
#         check_finite("text_loss", out["text_loss"])
#         return out

#     def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
#         if self.phase == "b":
#             return self._forward_text(batch)
#         out = self.backbone(batch)
#         dev = out["pred_latents"].device
#         out["phase"] = self.phase
#         out.update(self._zeros(dev))
#         if self.phase == "a":
#             return out
#         bsz = out["pred_latents"].size(0)
#         texts, mask = self._extract_batch_texts(batch, bsz)
#         out["text_loss"] = self.text_head.forward_loss(self._lat_with_desc(out), texts, mask)
#         out["has_speech_text_mask"] = mask
#         out["text_active_count"] = mask.sum()
#         if self.use_text_flow:
#             out["text_flow_loss"] = self._text_flow_loss(out, texts, mask)
#         check_finite("text_loss", out["text_loss"])
#         return out

#     def _text_flow_loss(self, out: Dict[str, Any], texts: List[str], mask: torch.Tensor) -> torch.Tensor:
#         dev = out["pred_latents"].device
#         n_active = int((mask > 0.5).sum().item())
#         if n_active == 0:
#             return torch.zeros((), device=dev)
#         idx = torch.where(mask > 0.5)[0]
#         act = [texts[i] for i in idx.tolist()]
#         K = self.num_text_tokens
#         with torch.no_grad():
#             enc = self.text_head.tokenizer(act, padding="max_length", truncation=True,
#                                            max_length=K, add_special_tokens=False,
#                                            return_tensors="pt").to(self.text_head.lm_device())
#             emb = self.text_head.lm.get_input_embeddings()(enc["input_ids"]).to(torch.float32)
#             tgt = (emb / self.text_head.emb_rms).to(dev)
#         cond = out["pred_latents"].mean(dim=1)[idx].unsqueeze(1) + self.text_slot_emb
#         t = torch.rand(tgt.size(0), 1, 1, device=dev)
#         noise = torch.randn_like(tgt)
#         x_t = (1 - t) * noise + t * tgt
#         v = self.text_flow(x_t, t, cond).to(torch.float32)
#         return F.mse_loss(v, tgt - noise)

#     @torch.no_grad()
#     def generate_predictions(self, batch: Dict[str, Any], max_new_tokens: int = 24,
#                              temperature: float = 0.7, top_p: float = 0.9) -> List[str]:
#         out = self.backbone(batch)
#         return self.text_head.generate_text(self._lat_with_desc(out), max_new_tokens=max_new_tokens,
#                                             temperature=temperature, top_p=top_p)

#     @torch.no_grad()
#     def rollout_autoregressive(self, batch: Dict[str, Any], steps: Optional[int] = None,
#                                dt: float = 1.0 / 30.0, generate_text: bool = True,
#                                n_flow_steps: Optional[int] = None,
#                                max_new_tokens: int = 24, temperature: float = 0.7,
#                                top_p: float = 0.9, seed: int = 0, feedback: bool = True,
#                                text_source: str = "resampler", save_both_texts: bool = False,
#                                text_trigger: str = "onset", onset_threshold: float = 0.60,
#                                onset_consecutive: int = 2, min_gap_sec: float = 2.5,
#                                refractory_sec: float = 2.0, chunk_sec: float = 5.0,
#                                max_pre_sec: float = 8.0, stream_refill_sec: float = 0.0,
#                                stream_max_sec: float = 2.0,
#                                emit_untriggered_at_end: bool = True) -> Dict[str, Any]:
#         check_batch(batch, ("ctx_x", "mesh_points_norm", "mesh_normals", "vessel_radius_mm"))
#         if text_source not in ("resampler", "flow"):
#             raise ValueError(f"text_source must be 'resampler' or 'flow', got {text_source!r}")
#         if text_trigger not in ("onset", "interval"):
#             raise ValueError(f"text_trigger must be 'onset' or 'interval', got {text_trigger!r}")
#         n_steps = int(steps or self.horizon_len)
#         nfs = int(n_flow_steps or self.backbone.k_sample_eval)
#         bsz = batch["ctx_x"].size(0)
#         H = self.horizon_len
#         gap_steps = int(round(min_gap_sec / dt))
#         refr_steps = int(round(refractory_sec / dt))
#         interval_steps = max(1, int(round(chunk_sec / dt)))
#         max_pre_chunks = max(1, int(round(max_pre_sec / dt / H)))
#         refill_steps = int(round(stream_refill_sec / dt)) if stream_refill_sec > 0 else 0
#         stream_max_steps = int(round(stream_max_sec / dt))
#         texts_ts: List[Dict[str, Any]] = []
#         texts_res: List[Dict[str, Any]] = []
#         texts_flow: List[Dict[str, Any]] = []
#         pending: List[List[Tuple[int, torch.Tensor]]] = [[] for _ in range(bsz)]
#         last_emit = [-10 ** 9] * bsz
#         open_rec: List[Optional[Dict[str, Any]]] = [None] * bsz
#         open_step = [-10 ** 9] * bsz
#         last_refill = [-10 ** 9] * bsz
#         desc_holder: List[torch.Tensor] = []
#         onset_trace: List[Dict[str, Any]] = []

#         def _decode(prefix: torch.Tensor, continuation: Optional[str] = None,
#                     stop_at_period: bool = True) -> str:
#             try:
#                 return self.text_head.generate_from_prefix(
#                     prefix.to(dtype=self.text_head.lm_dtype()),
#                     max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
#                     continuation=continuation, stop_at_period=stop_at_period,
#                     strict=False)[0].strip()
#             except RuntimeError:
#                 return ""      # untrained prefix emitted nothing usable — not fatal

#         def _prefix(row: int) -> torch.Tensor:
#             keep = torch.cat([l for _, l in pending[row]], dim=1)   # [1, T, D]
#             desc = desc_holder[0][row:row + 1]                      # [1, 1, D]
#             if desc.size(0) != keep.size(0):
#                 desc = desc.expand(keep.size(0), -1, -1)
#             return self.text_head.resampler(torch.cat([keep, desc], dim=1))

#         def emit(row: int, t0: int, end_step: int, trigger: str) -> None:
#             if not pending[row]:
#                 return
#             pref = _prefix(row)
#             s_res = _decode(pref, stop_at_period=refill_steps == 0)
#             s_flow = ""
#             if save_both_texts or text_source == "flow":
#                 keep = torch.cat([l for _, l in pending[row]], dim=1)
#                 jc = keep.mean(dim=1).unsqueeze(1) + self.text_slot_emb
#                 x = solve_flow(self.text_flow, jc, self.text_head.lm_hidden, nfs,
#                                seed + 7_000_000 + t0, noise_scale=1.0, smooth=False)
#                 s_flow = _decode(x * self.text_head.emb_rms)
#             if not (s_res or s_flow):
#                 pending[row].clear()
#                 last_emit[row] = t0          # keep gap/refractory bookkeeping consistent
#                 return
#             rec = {"timestamp_sec": round(t0 * dt, 3), "end_sec": round(end_step * dt, 3),
#                    "step": int(t0), "batch_index": int(row), "trigger": trigger,
#                    "text_resampler": s_res, "text_flow": s_flow, "text_source": text_source,
#                    "text": s_flow if text_source == "flow" else s_res, "revisions": 0}
#             texts_ts.append(rec)
#             texts_res.append({**rec, "text": s_res})
#             if s_flow:
#                 texts_flow.append({**rec, "text": s_flow})
#             pending[row].clear()
#             last_emit[row] = t0
#             open_rec[row] = rec if refill_steps > 0 else None
#             open_step[row] = t0
#             last_refill[row] = t0

#         def on_chunk(lat: torch.Tensor, desc: torch.Tensor, start_step: int,
#                      info: Dict[str, Any]) -> None:
#             if not desc_holder:
#                 desc_holder.append(desc)
#             if not generate_text:
#                 return
#             probs = info["onset_probs"]
#             onset_trace.append({"step": int(start_step),
#                                 "p_max": probs.max().item(),
#                                 "p_mean": probs.mean().item()})
#             fired = torch.zeros(bsz, dtype=torch.bool, device=lat.device)
#             if text_trigger == "onset":
#                 k = max(1, int(onset_consecutive))
#                 if probs.size(1) >= k:
#                     win = (probs > onset_threshold).float().unfold(1, k, 1).min(-1).values
#                     fired = win.max(dim=1).values > 0.5
#             else:
#                 fired = torch.tensor([(start_step - last_emit[b]) >= interval_steps
#                                       for b in range(bsz)], device=lat.device)
#             for b in range(bsz):
#                 pending[b].append((start_step, lat[b:b + 1]))
#                 if len(pending[b]) > max_pre_chunks:
#                     pending[b].pop(0)
#                 ready = (start_step - last_emit[b]) >= gap_steps and \
#                         (start_step - last_emit[b]) >= refr_steps
#                 if bool(fired[b]) and ready:
#                     emit(b, start_step, start_step + lat.size(1), text_trigger)
#                     continue
#                 rec = open_rec[b]
#                 if rec is not None and refill_steps > 0:
#                     elapsed = start_step - open_step[b]
#                     if elapsed > stream_max_steps or rec["text"].endswith("。"):
#                         open_rec[b] = None
#                     elif (start_step - last_refill[b]) >= refill_steps and pending[b]:
#                         rec["text"] = _decode(_prefix(b), continuation=rec["text"],
#                                               stop_at_period=True)
#                         rec["text_resampler"] = rec["text"]
#                         rec["revisions"] += 1
#                         rec["end_sec"] = round((start_step + lat.size(1)) * dt, 3)
#                         last_refill[b] = start_step
#                         pending[b].clear()

#         out = chunked_flow_rollout(self.backbone, batch, n_steps, dt, nfs, seed, feedback,
#                                    on_chunk=on_chunk)
#         if generate_text:
#             for b in range(bsz):
#                 if pending[b] and emit_untriggered_at_end and last_emit[b] < 0:
#                     emit(b, pending[b][0][0], n_steps, "fallback_end")
#             out["onset_trigger_count"] = torch.tensor(
#                 float(sum(1 for r in texts_ts if r["trigger"] == "onset")))
#         out["generated_texts_with_ts"] = texts_ts
#         out["generated_texts_resampler"] = texts_res
#         out["generated_texts_flow"] = texts_flow
#         out["onset_trace"] = onset_trace
#         out["text_source"] = text_source
#         out["text_trigger"] = text_trigger
#         out["text_content_word_rate"] = torch.tensor(
#             content_word_rate([r["text"] for r in texts_ts]) if texts_ts else 0.0)
#         out["rollout_backend"] = "raycast_flow_matching"
#         return out

# def compute_jepa_text_losses(
#     outputs, batch, dt: float = 1.0 / 30.0,
#     pos_weight: float = 2.0, dir_weight: float = 2.0, fix_weight: float = 0.5,
#     jepa_weight: float = 0.3, speech_weight: float = 0.2, text_weight: float = 1.0,
#     flow_weight: float = 5.0, head_vel_weight: float = 2.0, head_pos_weight: float = 0.5,
#     head_env_weight: float = 1.0, miss_weight: float = 3.0, fovea_weight: float = 1.0,
#     onset_weight: float = 0.3, onset_pos_weight: float = 8.0, text_flow_weight: float = 0.0,
#     view_weight: float = 2.0, radial_weight: float = 1.0, shell_weight: float = 2.0,
#     shell_lo: float = 0.90, shell_hi: float = 1.15,
#     speed_weight: float = 1.0, head_disp_weight: float = 2.0, head_speed_weight: float = 1.0,
#     hug_weight: float = 2.0, hug_min_mm: float = 150.0,
# ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
#     for k in ("text_loss", "text_flow_loss"):
#         if k not in outputs:
#             raise KeyError(f"outputs missing '{k}'")
#     dev = outputs["text_loss"].device
#     z = torch.zeros((), device=dev)
#     metrics: Dict[str, torch.Tensor] = {}
#     total = z.clone()

#     text = text_weight * outputs["text_loss"].to(dev)
#     total = total + text
#     metrics["text_loss"] = text.detach()
#     tf = text_flow_weight * outputs["text_flow_loss"].to(dev)
#     total = total + tf
#     metrics["text_flow_loss"] = tf.detach()
#     metrics["text_active_count"] = outputs.get("text_active_count", z).detach().float()

#     traj_keys = ("gaze_hit_norm", "eye_dir", "head_fwd", "head_pos_norm", "head_vel_norm",
#                  "fix_logits", "ray_min_dist", "traj_flow_loss")
#     have_traj = all(k in outputs for k in traj_keys)
#     if have_traj:
#         check_batch(batch, ("fut_pos_norm", "fut_kin", "fut_eye_dir", "fut_head_fwd",
#                             "fut_fixation", "ctx_kin", "vessel_radius_mm"))
#         gt = batch["fut_pos_norm"].to(dev)
#         fk = batch["fut_kin"].to(dev)
#         ck = batch["ctx_kin"].to(dev)
#         R = batch["vessel_radius_mm"].to(dev).reshape(-1).mean()
#         hit = outputs["gaze_hit_norm"]
#         pos = pos_weight * (torch.norm(hit - gt, dim=-1).mean()
#                             + F.smooth_l1_loss(hit, gt, beta=0.02))
#         spd_p = (hit[:, 1:] - hit[:, :-1]).norm(dim=-1)
#         spd_g = (gt[:, 1:] - gt[:, :-1]).norm(dim=-1)
#         speed_l = speed_weight * F.smooth_l1_loss(spd_p, spd_g, beta=0.01)
#         eye_ang = _ang_rad(outputs["eye_dir"], batch["fut_eye_dir"].to(dev)).mean()
#         head_ang = _ang_rad(outputs["head_fwd"], batch["fut_head_fwd"].to(dev)).mean()
#         ang_l = dir_weight * (0.3 * eye_ang + 0.7 * head_ang)
#         hp_gt = fk[..., 18:21]
#         prev = torch.cat([ck[:, -1:, 18:21], hp_gt[:, :-1]], dim=1)
#         gt_vel = (hp_gt - prev) / dt
#         hv = head_vel_weight * F.smooth_l1_loss(outputs["head_vel_norm"], gt_vel, beta=0.02)
#         hp = head_pos_weight * F.smooth_l1_loss(outputs["head_pos_norm"], hp_gt, beta=0.02)
#         env = head_env_weight * F.relu(
#             (outputs["head_pos_norm"] - ck[:, -1:, 18:21]).norm(dim=-1) - HEAD_ENVELOPE_CANON).mean()
#         miss_pen = miss_weight * F.relu(outputs["ray_min_dist"] - R_HIT).mean()
#         fix = fix_weight * F.binary_cross_entropy_with_logits(
#             outputs["fix_logits"], batch["fut_fixation"].to(dev))
#         traj_flow = flow_weight * outputs["traj_flow_loss"].to(dev)

#         eo_pred = outputs.get("eye_orig_norm")
#         if eo_pred is None:
#             eo_pred = outputs["head_pos_norm"] + (ck[:, -1, 12:15] - ck[:, -1, 18:21]).unsqueeze(1)
#         eo_gt = fk[..., 12:15]
#         view_pred = (eo_pred - hit).norm(dim=-1)
#         view_gt = (eo_gt - gt).norm(dim=-1)
#         view_l = view_weight * F.smooth_l1_loss(view_pred, view_gt, beta=0.05)
#         rad_pred = outputs["head_pos_norm"].norm(dim=-1)
#         rad_gt = hp_gt.norm(dim=-1)
#         rad_l = radial_weight * F.smooth_l1_loss(rad_pred, rad_gt, beta=0.05)
#         shell_l = shell_weight * (F.relu(shell_lo * rad_gt - rad_pred)
#                                   + F.relu(rad_pred - shell_hi * rad_gt)).mean()
#         hug_l = hug_weight * F.relu((hug_min_mm / R) - view_pred).mean()

#         pred_disp = outputs["head_pos_norm"][:, -1] - outputs["head_pos_norm"][:, 0]
#         gt_disp = hp_gt[:, -1] - hp_gt[:, 0]
#         head_disp_l = head_disp_weight * F.smooth_l1_loss(pred_disp, gt_disp, beta=0.05)
#         pred_spd = outputs["head_vel_norm"].norm(dim=-1).mean(dim=1)
#         gt_spd = gt_vel.norm(dim=-1).mean(dim=1)
#         head_spd_l = head_speed_weight * F.smooth_l1_loss(pred_spd, gt_spd, beta=0.05)

#         total = total + pos + ang_l + hv + hp + env + miss_pen + fix + traj_flow \
#             + view_l + rad_l + shell_l + speed_l + head_disp_l + head_spd_l + hug_l
#         metrics.update({
#             "pos_loss": pos.detach(), "ang_loss": ang_l.detach(),
#             "eye_ang_deg": eye_ang.detach() * 180.0 / torch.pi,
#             "head_ang_deg": head_ang.detach() * 180.0 / torch.pi,
#             "head_vel_loss": hv.detach(), "head_pos_loss": hp.detach(),
#             "head_env_loss": env.detach(), "miss_loss": miss_pen.detach(),
#             "miss_rate": outputs["miss_prob"].detach().mean(),
#             "fix_loss": fix.detach(), "traj_flow_loss": traj_flow.detach(),
#             "view_loss": view_l.detach(), "radial_loss": rad_l.detach(),
#             "shell_loss": shell_l.detach(), "speed_loss": speed_l.detach(),
#             "head_disp_loss": head_disp_l.detach(), "head_speed_loss": head_spd_l.detach(),
#             "hug_loss": hug_l.detach(),
#         })
#         with torch.no_grad():
#             metrics["view_dist_err_mm"] = (view_pred - view_gt).abs().mean() * R
#             metrics["head_radial_err_mm"] = (rad_pred - rad_gt).abs().mean() * R
#             metrics["min_view_dist_mm"] = view_pred.min() * R
#             metrics["mean_view_dist_mm"] = view_pred.mean() * R
#         for k in ("head_speed_p95_mm", "head_speed_max_mm", "head_drift_mm",
#                   "tanh_saturation_frac", "head_cmd_clip_frac", "gaze_path_mm",
#                   "sample_pos_err_mm", "teacher_pos_err_mm", "sample_teacher_gap_mm"):
#             if k in outputs:
#                 metrics[k] = outputs[k].detach().float()
#     else:
#         for k in ("pos_loss", "ang_loss", "head_vel_loss", "head_pos_loss", "head_env_loss",
#                   "miss_loss", "miss_rate", "fix_loss", "traj_flow_loss",
#                   "view_loss", "radial_loss", "shell_loss", "speed_loss",
#                   "head_disp_loss", "head_speed_loss", "hug_loss",
#                   "view_dist_err_mm", "head_radial_err_mm", "min_view_dist_mm",
#                   "mean_view_dist_mm"):
#             metrics[k] = z

#     metrics.update({"jepa_loss": z, "speech_loss": z.clone(), "fovea_loss": z.clone(),
#                     "onset_loss": z.clone()})

#     if "fovea_mu" in outputs and "fovea_logstd" in outputs and "fut_foveal_pos_norm" in batch:
#         floss, fmets = compute_foveation_loss(
#             outputs["fovea_mu"], outputs["fovea_logstd"], batch["fut_foveal_pos_norm"].to(dev))
#         total = total + fovea_weight * floss
#         metrics["fovea_loss"] = (fovea_weight * floss).detach()
#         metrics.update(fmets)

#     if "pred_latents" in outputs and "target_latents" in outputs:
#         jd = compute_vicreg_loss(outputs["pred_latents"], outputs["target_latents"])
#         total = total + jepa_weight * jd["jepa_total"]
#         metrics["jepa_loss"] = (jepa_weight * jd["jepa_total"]).detach()
#         metrics["vicreg_var"] = jd["vicreg_var"].detach()
#         metrics["vicreg_cov"] = jd["vicreg_cov"].detach()
#         metrics["vicreg_var_pred"] = jd["vicreg_var_pred"]
#         metrics["vicreg_var_tgt"] = jd["vicreg_var_tgt"]

#     if "has_speech_target" in batch and "pred_speech_emb" in outputs:
#         hs = batch["has_speech_target"].to(dev) > 0.5
#         if torch.any(hs):
#             tr = batch["target_speech_emb"].to(dev)[hs]
#             pr = outputs["pred_speech_emb"][hs]
#             if tr.shape != pr.shape:
#                 raise ValueError(f"speech emb shape mismatch {tuple(pr.shape)} vs {tuple(tr.shape)}")
#             valid = tr.norm(dim=-1) > 1e-6
#             if torch.any(valid):
#                 sp = speech_weight * (1.0 - F.cosine_similarity(
#                     F.normalize(pr[valid], dim=-1, eps=1e-8),
#                     F.normalize(tr[valid], dim=-1, eps=1e-8), dim=-1, eps=1e-8).mean())
#                 total = total + sp
#                 metrics["speech_loss"] = sp.detach()

#     if "onset_logits" in outputs and "onset_labels" in batch:
#         ol = outputs["onset_logits"]
#         lb = batch["onset_labels"].to(dev).float()
#         if ol.shape != lb.shape:
#             raise ValueError(f"onset shape mismatch {tuple(ol.shape)} vs {tuple(lb.shape)}")
#         pw = torch.tensor(float(onset_pos_weight), device=dev)
#         on = onset_weight * F.binary_cross_entropy_with_logits(ol, lb, pos_weight=pw)
#         total = total + on
#         metrics["onset_loss"] = on.detach()
#         with torch.no_grad():
#             pred = torch.sigmoid(ol) > 0.5
#             gt_b = lb > 0.5
#             tp = (pred & gt_b).sum().float()
#             prec = tp / pred.sum().clamp_min(1).float()
#             rec = tp / gt_b.sum().clamp_min(1).float()
#             metrics["onset_precision"] = prec
#             metrics["onset_recall"] = rec
#             metrics["onset_f1"] = 2 * prec * rec / (prec + rec).clamp_min(1e-6)
#             metrics["onset_pos_frac"] = gt_b.float().mean()

#     if not torch.isfinite(total):
#         raise FloatingPointError(
#             "Non-finite jepa_text loss: " + ", ".join(f"{k}={float(v):.4g}" for k, v in metrics.items()))
#     metrics["loss"] = total.detach()
#     return total, metrics


"""JEPA + true-flow raycast + Gaussian foveation + onset-triggered frozen-Qwen text.

v2.3 emission contract:
  * onset head is evaluated EVERY frame at the data rate (30 Hz)
  * text is emitted on the RISING EDGE of p > onset_threshold, at that frame index
  * NO adjacency requirement, NO min-gap, NO refractory timer, NO end fallback
  * prefix = last max_pre_sec of per-frame latents + surface_desc
    (5.0 s -> 150 + 1 = 151 tokens, exactly the Phase-C training length)

Phases a/b/c unchanged. Loss terms unchanged.
"""
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import check_batch, check_finite
from models.text_heads import PretrainedSLMTextHead, content_word_rate
from models.trajectory_jepa import (
    R_HIT, STATE_DIM, HEAD_ENVELOPE_CANON, HEAD_DRAG, HEAD_V_MAX_MM_S, FlowMatchingHead,
    SurfaceGroundedTrajectoryJEPA, _surface_cache, chunked_flow_rollout,
    compute_vicreg_loss, solve_flow,
)


def _ang_rad(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    cos = F.cosine_similarity(pred, gt, dim=-1, eps=1e-8).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    return torch.acos(cos)


def compute_foveation_loss(mu: torch.Tensor, logstd: torch.Tensor, target: torch.Tensor,
                           cover_weight: float = 0.5, sigma_reg: float = 0.10
                           ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    sigma = logstd.exp()
    sig2 = (sigma * sigma).squeeze(-1)
    diff = target.unsqueeze(2) - mu.unsqueeze(1)
    d2 = (diff * diff).sum(-1) / sig2.unsqueeze(1)
    logp = -0.5 * d2 - logstd.sum(-1).unsqueeze(1)
    nll = -torch.logsumexp(logp, dim=-1).mean()
    dm = ((mu.unsqueeze(2) - target.unsqueeze(1)) ** 2).sum(-1)
    cover = dm.min(-1).values.mean()
    reg = sigma.mean()
    total = nll + cover_weight * cover + sigma_reg * reg
    return total, {"fovea_nll": nll.detach(), "fovea_cover": cover.detach(),
                   "fovea_sigma": reg.detach()}


class PreContextAdapter(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout, "gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.enc(x))


def _unfreeze(m: nn.Module) -> None:
    for p in m.parameters():
        p.requires_grad_(True)


class SurfaceGroundedTrajectoryJEPAWithText(nn.Module):
    def __init__(self, ctx_input_dim: int, kin_dim: int = 27, speech_dim: int = 1024,
                 horizon_len: int = 15, context_len: int = 30, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.1, ema_decay: float = 0.996,
                 ptv3_backbone: str = "ptv3_sonata", use_ptv3: bool = True,
                 n_flow_steps: int = 16, slm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
                 slm_use_lora: bool = False, max_text_len: int = 256,
                 num_text_latents: int = 16, dt: float = 1.0 / 30.0,
                 k_sample_train: int = 4, k_sample_eval: int = 16,
                 grad_checkpoint: bool = True, detach_every_chunks: int = 2,
                 head_drag: float = HEAD_DRAG, head_v_max_mm_s: float = HEAD_V_MAX_MM_S,
                 log_teacher_gap: bool = True,
                 use_text_flow: bool = False, global_pts: int = 12288,
                 foveal_pts: int = 4096, feedback_noise: float = 0.02) -> None:
        super().__init__()
        if slm_use_lora:
            raise ValueError("LoRA removed; set slm_use_lora=False and retrain.")
        self.backbone = SurfaceGroundedTrajectoryJEPA(
            ctx_input_dim, kin_dim, speech_dim, horizon_len, context_len, d_model, n_heads,
            dropout, ema_decay, ptv3_backbone, use_ptv3, n_flow_steps, dt,
            k_sample_train, k_sample_eval, grad_checkpoint,
            head_drag=head_drag, head_v_max_mm_s=head_v_max_mm_s,
            detach_every_chunks=detach_every_chunks, log_teacher_gap=log_teacher_gap,
            global_pts=global_pts, foveal_pts=foveal_pts, feedback_noise=feedback_noise)
        self.horizon_len = horizon_len
        self.d_model = d_model
        self.speech_dim = speech_dim
        self.n_flow_steps = n_flow_steps
        self.dt = float(dt)
        self.num_text_tokens = num_text_latents
        self.use_text_flow = bool(use_text_flow)
        self.text_head = PretrainedSLMTextHead(
            latent_dim=d_model, model_name=slm_model_name, num_latents=num_text_latents,
            num_heads=min(4, n_heads), max_text_len=max_text_len, dropout=dropout, use_lora=False)
        self.text_flow = FlowMatchingHead(self.text_head.lm_hidden, d_model, d_model * 2)
        self.text_slot_emb = nn.Parameter(torch.randn(1, num_text_latents, d_model) * 0.02)
        self.pre_adapter = PreContextAdapter(d_model, min(4, n_heads), dropout)
        self.phase = "a"
        self.set_phase("a")

    # ------------------------------------------------------------------- phases
    def set_phase(self, phase: str) -> Dict[str, int]:
        phase = str(phase).lower()
        if phase not in ("a", "b", "c"):
            raise ValueError(f"phase must be a/b/c, got {phase!r}")
        self.phase = phase
        for p in self.parameters():
            p.requires_grad_(False)
        if phase in ("a", "c"):
            _unfreeze(self.backbone)
            for p in self.backbone.target_encoder.parameters():
                p.requires_grad_(False)
        if phase in ("b", "c"):
            _unfreeze(self.text_head.resampler)
            _unfreeze(self.pre_adapter)
            _unfreeze(self.backbone.desc_proj)
            _unfreeze(self.backbone.aux_head.onset_head)
        if phase == "c" and self.use_text_flow:
            _unfreeze(self.text_flow)
            self.text_slot_emb.requires_grad_(True)
        for p in self.text_head.lm.parameters():
            p.requires_grad_(False)
        counts = {k: sum(p.numel() for p in g.parameters() if p.requires_grad)
                  for k, g in self.param_groups().items()}
        print(f"[phase {phase}] trainable params: {counts}", flush=True)
        return counts

    def param_groups(self) -> Dict[str, nn.Module]:
        return {"traj": self.backbone, "text": self.text_head.resampler,
                "onset": self.backbone.aux_head.onset_head, "adapter": self.pre_adapter,
                "desc": self.backbone.desc_proj, "text_flow": self.text_flow}

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def train(self, mode: bool = True):
        super().train(mode)
        self.text_head.lm.eval()
        self.backbone.target_encoder.eval()
        if mode and self.phase == "b":
            self.backbone.eval()
            self.backbone.desc_proj.train()
            self.backbone.aux_head.onset_head.train()
        return self

    def set_ptv3_trainable(self, trainable: bool) -> None:
        self.backbone.set_ptv3_trainable(trainable)

    @torch.no_grad()
    def update_ema_target(self) -> None:
        if self.phase != "b":
            self.backbone.update_ema_target()

    # ------------------------------------------------------------------ helpers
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

    def _lat_with_desc(self, out: Dict[str, Any]) -> torch.Tensor:
        return torch.cat([out["pred_latents"], out["surface_desc"]], dim=1)

    def _zeros(self, dev) -> Dict[str, torch.Tensor]:
        z = torch.zeros((), device=dev)
        return {"text_loss": z, "text_flow_loss": z.clone(),
                "text_active_count": z.clone(), "has_speech_text_mask": z.clone()}

    # ----------------------------------------------------------- phase B: text
    def _forward_text(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        check_batch(batch, ("pre_x", "post_x", "utterance_text"))
        dev = next(self.parameters()).device
        surf, tbias = _surface_cache(batch, self.backbone, dev)
        pre = batch["pre_x"].to(device=dev, dtype=torch.float32)
        post = batch["post_x"].to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            pre_tok = self.backbone.context_encoder.encode_long(pre, surf, tbias)
            post_tok = self.backbone.context_encoder.encode_long(post, surf, tbias)
        pre_tok = self.pre_adapter(pre_tok)
        post_tok = self.pre_adapter(post_tok)
        desc = self.backbone._surface_desc(surf, tbias)
        lat = torch.cat([pre_tok, post_tok, desc], dim=1)
        texts, mask = self._extract_batch_texts(batch, lat.size(0))
        out: Dict[str, Any] = {
            "pred_latents": lat, "surface_desc": desc,
            "text_loss": self.text_head.forward_loss(lat, texts, mask),
            "has_speech_text_mask": mask,
            "text_active_count": mask.sum(),
            "text_flow_loss": torch.zeros((), device=dev),
            "phase": "b",
        }
        if "onset_ctx_x" in batch:
            with torch.no_grad():
                ct = self.backbone.context_encoder(batch["onset_ctx_x"].to(dev), surf, tbias)
            ol = self.backbone._predict_latents(self.pre_adapter(ct))
            out["onset_logits"] = self.backbone.aux_head.onset_head(ol).squeeze(-1)
        check_finite("text_loss", out["text_loss"])
        return out

    # ------------------------------------------------------------------ forward
    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        if self.phase == "b":
            return self._forward_text(batch)
        out = self.backbone(batch)
        dev = out["pred_latents"].device
        out["phase"] = self.phase
        out.update(self._zeros(dev))
        if self.phase == "a":
            return out
        bsz = out["pred_latents"].size(0)
        texts, mask = self._extract_batch_texts(batch, bsz)
        out["text_loss"] = self.text_head.forward_loss(self._lat_with_desc(out), texts, mask)
        out["has_speech_text_mask"] = mask
        out["text_active_count"] = mask.sum()
        if self.use_text_flow:
            out["text_flow_loss"] = self._text_flow_loss(out, texts, mask)
        check_finite("text_loss", out["text_loss"])
        return out

    def _text_flow_loss(self, out: Dict[str, Any], texts: List[str],
                        mask: torch.Tensor) -> torch.Tensor:
        dev = out["pred_latents"].device
        n_active = int((mask > 0.5).sum().item())
        if n_active == 0:
            return torch.zeros((), device=dev)
        idx = torch.where(mask > 0.5)[0]
        act = [texts[i] for i in idx.tolist()]
        K = self.num_text_tokens
        with torch.no_grad():
            enc = self.text_head.tokenizer(act, padding="max_length", truncation=True,
                                           max_length=K, add_special_tokens=False,
                                           return_tensors="pt").to(self.text_head.lm_device())
            emb = self.text_head.lm.get_input_embeddings()(enc["input_ids"]).to(torch.float32)
            tgt = (emb / self.text_head.emb_rms).to(dev)
        cond = out["pred_latents"].mean(dim=1)[idx].unsqueeze(1) + self.text_slot_emb
        t = torch.rand(tgt.size(0), 1, 1, device=dev)
        noise = torch.randn_like(tgt)
        x_t = (1 - t) * noise + t * tgt
        v = self.text_flow(x_t, t, cond).to(torch.float32)
        return F.mse_loss(v, tgt - noise)

    @torch.no_grad()
    def generate_predictions(self, batch: Dict[str, Any], max_new_tokens: int = 24,
                             temperature: float = 0.7, top_p: float = 0.9) -> List[str]:
        out = self.backbone(batch)
        return self.text_head.generate_text(self._lat_with_desc(out), max_new_tokens=max_new_tokens,
                                            temperature=temperature, top_p=top_p)

    # ------------------------------------------- 30 Hz onset-triggered rollout
    @torch.no_grad()
    def rollout_autoregressive(self, batch: Dict[str, Any], steps: Optional[int] = None,
                               dt: float = 1.0 / 30.0, generate_text: bool = True,
                               n_flow_steps: Optional[int] = None,
                               max_new_tokens: int = 24, temperature: float = 0.7,
                               top_p: float = 0.9, seed: int = 0, feedback: bool = True,
                               text_source: str = "resampler", save_both_texts: bool = False,
                               onset_threshold: float = 0.50,
                               max_pre_sec: float = 5.0,
                               text_trigger: str = "onset",
                               interval_sec: float = 5.0,
                               emit_untriggered_at_end: bool = False,
                               **_ignored) -> Dict[str, Any]:
        """Emit text on the RISING EDGE of p > onset_threshold, at the exact frame.

        No adjacency requirement, no min-gap, no refractory timer. `**_ignored`
        absorbs legacy kwargs (onset_consecutive / min_gap_sec / refractory_sec /
        chunk_sec / stream_*) so older callers keep working without gating.
        """
        check_batch(batch, ("ctx_x", "mesh_points_norm", "mesh_normals", "vessel_radius_mm"))
        if text_source not in ("resampler", "flow"):
            raise ValueError(f"text_source must be 'resampler' or 'flow', got {text_source!r}")
        if text_trigger not in ("onset", "interval"):
            raise ValueError(f"text_trigger must be 'onset' or 'interval', got {text_trigger!r}")

        n_steps = int(steps or self.horizon_len)
        nfs = int(n_flow_steps or self.backbone.k_sample_eval)
        bsz = batch["ctx_x"].size(0)
        # prefix length in FRAMES, matching the training window (5 s -> 150 + 1 desc)
        max_pre_frames = max(1, int(round(float(max_pre_sec) / dt)))
        interval_frames = max(1, int(round(float(interval_sec) / dt)))

        texts_ts: List[Dict[str, Any]] = []
        texts_res: List[Dict[str, Any]] = []
        texts_flow: List[Dict[str, Any]] = []
        # per-FRAME latent ring buffer, one entry per 30 Hz step
        pending: List[List[Tuple[int, torch.Tensor]]] = [[] for _ in range(bsz)]
        prev_above = [False] * bsz
        last_emit = [-10 ** 9] * bsz
        desc_holder: List[torch.Tensor] = []
        onset_trace: List[Dict[str, Any]] = []
        crossings: List[Dict[str, Any]] = []
        empty_decodes = [0] * bsz

        def _decode(prefix: torch.Tensor) -> str:
            try:
                return self.text_head.generate_from_prefix(
                    prefix.to(dtype=self.text_head.lm_dtype()),
                    max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                    stop_at_period=True, strict=False)[0].strip()
            except TypeError:
                # older text_heads without `strict`
                try:
                    return self.text_head.generate_from_prefix(
                        prefix.to(dtype=self.text_head.lm_dtype()),
                        max_new_tokens=max_new_tokens, temperature=temperature,
                        top_p=top_p, stop_at_period=True)[0].strip()
                except RuntimeError:
                    return ""
            except RuntimeError:
                return ""

        def _prefix(row: int) -> torch.Tensor:
            keep = torch.cat([l for _, l in pending[row]], dim=1)   # [1, T<=150, D]
            desc = desc_holder[0][row:row + 1]                      # [1, 1, D]
            return self.text_head.resampler(torch.cat([keep, desc], dim=1))

        def emit(row: int, frame: int, p_at: float, trigger: str) -> None:
            if not pending[row]:
                return
            pref = _prefix(row)
            n_pre = pref.numel() // max(1, self.d_model)
            s_res = _decode(pref)
            s_flow = ""
            if save_both_texts or text_source == "flow":
                keep = torch.cat([l for _, l in pending[row]], dim=1)
                jc = keep.mean(dim=1).unsqueeze(1) + self.text_slot_emb
                x = solve_flow(self.text_flow, jc, self.text_head.lm_hidden, nfs,
                               seed + 7_000_000 + frame, noise_scale=1.0, smooth=False)
                s_flow = _decode(x * self.text_head.emb_rms)
            if not (s_res or s_flow):
                empty_decodes[row] += 1
                pending[row].clear()
                last_emit[row] = frame
                return
            rec = {"timestamp_sec": round(frame * dt, 4),
                   "end_sec": round((frame + 1) * dt, 4),
                   "step": int(frame), "batch_index": int(row), "trigger": trigger,
                   "onset_prob": round(float(p_at), 4),
                   "prefix_frames": int(len(pending[row])),
                   "text_resampler": s_res, "text_flow": s_flow, "text_source": text_source,
                   "text": s_flow if text_source == "flow" else s_res, "revisions": 0}
            texts_ts.append(rec)
            texts_res.append({**rec, "text": s_res})
            if s_flow:
                texts_flow.append({**rec, "text": s_flow})
            pending[row].clear()
            last_emit[row] = frame

        def on_chunk(lat: torch.Tensor, desc: torch.Tensor, start_step: int,
                     info: Dict[str, Any]) -> None:
            if not desc_holder:
                desc_holder.append(desc)
            if not generate_text:
                return
            probs = info["onset_probs"]                     # [B, take] @ 30 Hz
            take = probs.size(1)
            above = probs > float(onset_threshold)
            onset_trace.append({
                "step": int(start_step), "frames": int(take),
                "p_max": float(probs.max().item()), "p_min": float(probs.min().item()),
                "p_mean": float(probs.mean().item()),
                "n_above": int(above.sum().item()),
            })
            for b in range(bsz):
                for j in range(take):
                    frame = start_step + j
                    # causal: only frames up to `frame` are in the prefix
                    pending[b].append((frame, lat[b:b + 1, j:j + 1]))
                    if len(pending[b]) > max_pre_frames:
                        pending[b].pop(0)
                    cur = bool(above[b, j].item())
                    p_at = float(probs[b, j].item())
                    if text_trigger == "onset":
                        fire = cur and not prev_above[b]     # RISING EDGE, no timer
                    else:
                        fire = (frame - last_emit[b]) >= interval_frames
                    if fire:
                        crossings.append({"step": int(frame), "batch_index": int(b),
                                          "p": round(p_at, 4),
                                          "sec": round(frame * dt, 4)})
                        emit(b, frame, p_at, text_trigger)
                    prev_above[b] = cur

        out = chunked_flow_rollout(self.backbone, batch, n_steps, dt, nfs, seed, feedback,
                                   on_chunk=on_chunk)

        if generate_text and emit_untriggered_at_end:
            for b in range(bsz):
                if pending[b] and last_emit[b] < 0:
                    emit(b, pending[b][0][0], 0.0, "fallback_end")

        out["generated_texts_with_ts"] = texts_ts
        out["generated_texts_resampler"] = texts_res
        out["generated_texts_flow"] = texts_flow
        out["onset_trace"] = onset_trace
        out["onset_crossings"] = crossings
        out["onset_threshold"] = float(onset_threshold)
        out["onset_trigger_count"] = torch.tensor(
            float(sum(1 for r in texts_ts if r["trigger"] == "onset")))
        out["onset_crossing_count"] = torch.tensor(float(len(crossings)))
        out["onset_empty_decodes"] = torch.tensor(float(sum(empty_decodes)))
        out["prefix_max_frames"] = torch.tensor(float(max_pre_frames))
        out["text_source"] = text_source
        out["text_trigger"] = text_trigger
        out["text_content_word_rate"] = torch.tensor(
            content_word_rate([r["text"] for r in texts_ts]) if texts_ts else 0.0)
        out["rollout_backend"] = "raycast_flow_matching"
        return out


# --------------------------------------------------------------------- losses
def compute_jepa_text_losses(
    outputs: Dict[str, Any], batch: Dict[str, Any], dt: float = 1.0 / 30.0,
    pos_weight: float = 2.0, dir_weight: float = 3.0, fix_weight: float = 0.5,
    jepa_weight: float = 0.3, speech_weight: float = 0.2, text_weight: float = 1.0,
    flow_weight: float = 5.0, head_vel_weight: float = 2.0, head_pos_weight: float = 1.5,
    head_env_weight: float = 1.0, miss_weight: float = 2.0, fovea_weight: float = 1.0,
    onset_weight: float = 0.3, onset_pos_weight: float = 8.0, text_flow_weight: float = 0.0,
    view_weight: float = 2.0, radial_weight: float = 1.0, shell_weight: float = 2.0,
    shell_lo: float = 0.90, shell_hi: float = 1.15,
    speed_weight: float = 2.0, head_disp_weight: float = 2.0, head_speed_weight: float = 1.0,
    hug_weight: float = 2.0, hug_min_mm: float = 150.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    for k in ("text_loss", "text_flow_loss"):
        if k not in outputs:
            raise KeyError(f"outputs missing '{k}'")
    dev = outputs["text_loss"].device
    z = torch.zeros((), device=dev)
    metrics: Dict[str, torch.Tensor] = {}
    total = z.clone()

    text = text_weight * outputs["text_loss"].to(dev)
    total = total + text
    metrics["text_loss"] = text.detach()
    tf = text_flow_weight * outputs["text_flow_loss"].to(dev)
    total = total + tf
    metrics["text_flow_loss"] = tf.detach()
    metrics["text_active_count"] = outputs.get("text_active_count", z).detach().float()

    traj_keys = ("gaze_hit_norm", "eye_dir", "head_fwd", "head_pos_norm", "head_vel_norm",
                 "fix_logits", "ray_min_dist", "traj_flow_loss")
    have_traj = all(k in outputs for k in traj_keys)
    if have_traj:
        check_batch(batch, ("fut_pos_norm", "fut_kin", "fut_eye_dir", "fut_head_fwd",
                            "fut_fixation", "ctx_kin", "vessel_radius_mm"))
        gt = batch["fut_pos_norm"].to(dev)
        fk = batch["fut_kin"].to(dev)
        ck = batch["ctx_kin"].to(dev)
        R = batch["vessel_radius_mm"].to(dev).reshape(-1).mean()
        hit = outputs["gaze_hit_norm"]
        pos = pos_weight * (torch.norm(hit - gt, dim=-1).mean()
                            + F.smooth_l1_loss(hit, gt, beta=0.02))
        spd_p = (hit[:, 1:] - hit[:, :-1]).norm(dim=-1)
        spd_g = (gt[:, 1:] - gt[:, :-1]).norm(dim=-1)
        speed_l = speed_weight * F.smooth_l1_loss(spd_p, spd_g, beta=0.01)
        eye_ang = _ang_rad(outputs["eye_dir"], batch["fut_eye_dir"].to(dev)).mean()
        head_ang = _ang_rad(outputs["head_fwd"], batch["fut_head_fwd"].to(dev)).mean()
        ang_l = dir_weight * (0.3 * eye_ang + 0.7 * head_ang)
        hp_gt = fk[..., 18:21]
        prev = torch.cat([ck[:, -1:, 18:21], hp_gt[:, :-1]], dim=1)
        gt_vel = (hp_gt - prev) / dt
        hv = head_vel_weight * F.smooth_l1_loss(outputs["head_vel_norm"], gt_vel, beta=0.02)
        hp = head_pos_weight * F.smooth_l1_loss(outputs["head_pos_norm"], hp_gt, beta=0.02)
        env = head_env_weight * F.relu(
            (outputs["head_pos_norm"] - ck[:, -1:, 18:21]).norm(dim=-1) - HEAD_ENVELOPE_CANON).mean()
        miss_pen = miss_weight * F.relu(outputs["ray_min_dist"] - R_HIT).mean()
        fix = fix_weight * F.binary_cross_entropy_with_logits(
            outputs["fix_logits"], batch["fut_fixation"].to(dev))
        traj_flow = flow_weight * outputs["traj_flow_loss"].to(dev)

        eo_pred = outputs.get("eye_orig_norm")
        if eo_pred is None:
            eo_pred = outputs["head_pos_norm"] + (ck[:, -1, 12:15] - ck[:, -1, 18:21]).unsqueeze(1)
        eo_gt = fk[..., 12:15]
        view_pred = (eo_pred - hit).norm(dim=-1)
        view_gt = (eo_gt - gt).norm(dim=-1)
        view_l = view_weight * F.smooth_l1_loss(view_pred, view_gt, beta=0.05)
        rad_pred = outputs["head_pos_norm"].norm(dim=-1)
        rad_gt = hp_gt.norm(dim=-1)
        rad_l = radial_weight * F.smooth_l1_loss(rad_pred, rad_gt, beta=0.05)
        shell_l = shell_weight * (F.relu(shell_lo * rad_gt - rad_pred)
                                  + F.relu(rad_pred - shell_hi * rad_gt)).mean()
        hug_l = hug_weight * F.relu((hug_min_mm / R) - view_pred).mean()

        pred_disp = outputs["head_pos_norm"][:, -1] - outputs["head_pos_norm"][:, 0]
        gt_disp = hp_gt[:, -1] - hp_gt[:, 0]
        head_disp_l = head_disp_weight * F.smooth_l1_loss(pred_disp, gt_disp, beta=0.05)
        pred_spd = outputs["head_vel_norm"].norm(dim=-1).mean(dim=1)
        gt_spd = gt_vel.norm(dim=-1).mean(dim=1)
        head_spd_l = head_speed_weight * F.smooth_l1_loss(pred_spd, gt_spd, beta=0.05)

        total = total + pos + ang_l + hv + hp + env + miss_pen + fix + traj_flow \
            + view_l + rad_l + shell_l + speed_l + head_disp_l + head_spd_l + hug_l
        metrics.update({
            "pos_loss": pos.detach(), "ang_loss": ang_l.detach(),
            "eye_ang_deg": eye_ang.detach() * 180.0 / torch.pi,
            "head_ang_deg": head_ang.detach() * 180.0 / torch.pi,
            "head_vel_loss": hv.detach(), "head_pos_loss": hp.detach(),
            "head_env_loss": env.detach(), "miss_loss": miss_pen.detach(),
            "miss_rate": outputs["miss_prob"].detach().mean(),
            "fix_loss": fix.detach(), "traj_flow_loss": traj_flow.detach(),
            "view_loss": view_l.detach(), "radial_loss": rad_l.detach(),
            "shell_loss": shell_l.detach(), "speed_loss": speed_l.detach(),
            "head_disp_loss": head_disp_l.detach(), "head_speed_loss": head_spd_l.detach(),
            "hug_loss": hug_l.detach(),
        })
        with torch.no_grad():
            metrics["view_dist_err_mm"] = (view_pred - view_gt).abs().mean() * R
            metrics["head_radial_err_mm"] = (rad_pred - rad_gt).abs().mean() * R
            metrics["min_view_dist_mm"] = view_pred.min() * R
            metrics["mean_view_dist_mm"] = view_pred.mean() * R
        for k in ("head_speed_p95_mm", "head_speed_max_mm", "head_drift_mm",
                  "tanh_saturation_frac", "head_cmd_clip_frac", "gaze_path_mm",
                  "sample_pos_err_mm", "teacher_pos_err_mm", "sample_teacher_gap_mm",
                  "origin_teacher_frac"):
            if k in outputs:
                metrics[k] = outputs[k].detach().float()
    else:
        for k in ("pos_loss", "ang_loss", "head_vel_loss", "head_pos_loss", "head_env_loss",
                  "miss_loss", "miss_rate", "fix_loss", "traj_flow_loss",
                  "view_loss", "radial_loss", "shell_loss", "speed_loss",
                  "head_disp_loss", "head_speed_loss", "hug_loss",
                  "view_dist_err_mm", "head_radial_err_mm", "min_view_dist_mm",
                  "mean_view_dist_mm"):
            metrics[k] = z

    metrics.update({"jepa_loss": z, "speech_loss": z.clone(), "fovea_loss": z.clone(),
                    "onset_loss": z.clone()})

    if "fovea_mu" in outputs and "fovea_logstd" in outputs and "fut_foveal_pos_norm" in batch:
        floss, fmets = compute_foveation_loss(
            outputs["fovea_mu"], outputs["fovea_logstd"], batch["fut_foveal_pos_norm"].to(dev))
        total = total + fovea_weight * floss
        metrics["fovea_loss"] = (fovea_weight * floss).detach()
        metrics.update(fmets)

    if "pred_latents" in outputs and "target_latents" in outputs:
        jd = compute_vicreg_loss(outputs["pred_latents"], outputs["target_latents"])
        total = total + jepa_weight * jd["jepa_total"]
        metrics["jepa_loss"] = (jepa_weight * jd["jepa_total"]).detach()
        metrics["vicreg_var"] = jd["vicreg_var"].detach()
        metrics["vicreg_cov"] = jd["vicreg_cov"].detach()
        metrics["vicreg_var_pred"] = jd["vicreg_var_pred"]
        metrics["vicreg_var_tgt"] = jd["vicreg_var_tgt"]

    if "has_speech_target" in batch and "pred_speech_emb" in outputs:
        hs = batch["has_speech_target"].to(dev) > 0.5
        if torch.any(hs):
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

    if "onset_logits" in outputs and "onset_labels" in batch:
        ol = outputs["onset_logits"]
        lb = batch["onset_labels"].to(dev).float()
        if ol.shape != lb.shape:
            raise ValueError(f"onset shape mismatch {tuple(ol.shape)} vs {tuple(lb.shape)}")
        pw = torch.tensor(float(onset_pos_weight), device=dev)
        on = onset_weight * F.binary_cross_entropy_with_logits(ol, lb, pos_weight=pw)
        total = total + on
        metrics["onset_loss"] = on.detach()
        with torch.no_grad():
            pred = torch.sigmoid(ol) > 0.5
            gt_b = lb > 0.5
            tp = (pred & gt_b).sum().float()
            prec = tp / pred.sum().clamp_min(1).float()
            rec = tp / gt_b.sum().clamp_min(1).float()
            metrics["onset_precision"] = prec
            metrics["onset_recall"] = rec
            metrics["onset_f1"] = 2 * prec * rec / (prec + rec).clamp_min(1e-6)
            metrics["onset_pos_frac"] = gt_b.float().mean()

    if not torch.isfinite(total):
        raise FloatingPointError(
            "Non-finite jepa_text loss: " + ", ".join(f"{k}={float(v):.4g}" for k, v in metrics.items()))
    metrics["loss"] = total.detach()
    return total, metrics