"""Frozen Qwen decoder conditioned on JEPA latents. No LoRA, no byte fallback.
Prefix order and RMS calibration are IDENTICAL in training and generation.
"""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import check_finite, check_tensor

MAX_GEN_TOKENS = 32
MIN_GEN_TOKENS = 4


class PerceiverResampler(nn.Module):
    """[B, T, D_in] latent tokens -> [B, K, D_out] prefix tokens in the SLM hidden space."""

    def __init__(self, in_dim: int, out_dim: int, num_latents: int = 16,
                 num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError(f"out_dim={out_dim} must be divisible by num_heads={num_heads}")
        self.num_latents = num_latents
        self.latents = nn.Parameter(torch.randn(1, num_latents, out_dim) * 0.02)
        self.in_proj = nn.Linear(in_dim, out_dim)
        self.attn = nn.MultiheadAttention(out_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(out_dim)
        self.norm_kv = nn.LayerNorm(out_dim)
        self.ffn = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(out_dim * 2, out_dim)
        )
        self.norm_ffn = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        check_tensor("resampler.x", x, 3)
        dev, dt = self.in_proj.weight.device, self.in_proj.weight.dtype
        kv = self.norm_kv(self.in_proj(x.to(device=dev, dtype=dt)))
        q = self.latents.expand(x.size(0), -1, -1).to(device=dev, dtype=dt)
        a, _ = self.attn(self.norm_q(q), kv, kv, need_weights=False)
        q = q + a
        q = q + self.ffn(self.norm_ffn(q))
        check_finite("resampler.out", q)
        return q


class PretrainedSLMTextHead(nn.Module):
    """Frozen causal SLM. use_lora=True raises; load failures raise; empty output raises."""

    def __init__(
        self,
        latent_dim: int = 64,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        num_latents: int = 16,
        num_heads: int = 4,
        max_text_len: int = 128,
        dropout: float = 0.1,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        default_prompt: Optional[str] = None,
    ) -> None:
        super().__init__()
        if use_lora:
            raise ValueError("LoRA has been removed; retrain with slm_use_lora=False.")
        from transformers import AutoModelForCausalLM, AutoTokenizer  # errors propagate

        self.model_name = model_name
        self.max_text_len = max_text_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        for p in self.lm.parameters():
            p.requires_grad = False
        self.lm.eval()
        self.lm_hidden = int(self.lm.config.hidden_size)

        # Reference scale of real Qwen token embeddings.
        with torch.no_grad():
            w = self.lm.get_input_embeddings().weight.detach().float()
            self.emb_rms = float(w.pow(2).mean().sqrt().clamp(min=1e-6))
        self._scale_warned = False

        self.instruction = default_prompt or (
            "あなたは土器・土偶を観察している参加者の発話を予測します。"
            "観察した感想を日本語の話し言葉で述べてください。"
            "括弧・改行・見出し・記号・コード・日付・外国語は使わないでください。"
        )
        self.resampler = PerceiverResampler(latent_dim, self.lm_hidden, num_latents, num_heads, dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        self.lm.eval()
        return self

    def lm_dtype(self) -> torch.dtype:
        return self.lm.get_input_embeddings().weight.dtype

    def lm_device(self) -> torch.device:
        return self.lm.get_input_embeddings().weight.device

    def _chat_prompt(self) -> str:
        return f"<|im_start|>user\n{self.instruction}<|im_end|>\n<|im_start|>assistant\n"

    def build_prompts(self, batch_size: int) -> List[str]:
        return [self._chat_prompt() for _ in range(batch_size)]

    def build_prompt_embeds(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        dev, dt = self.lm_device(), self.lm_dtype()
        enc = self.tokenizer(self.build_prompts(batch_size), padding=True,
                             add_special_tokens=False, return_tensors="pt").to(dev)
        return self.lm.get_input_embeddings()(enc["input_ids"]).to(dtype=dt), enc["attention_mask"]

    def _calibrate_prefix(self, prefix: torch.Tensor) -> torch.Tensor:
        """Per-token RMS match. Used in TRAIN and INFER so the functions are identical."""
        p = prefix.to(torch.float32)
        rms = p.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        return p * (self.emb_rms / rms)

    @staticmethod
    def _has_japanese(s: str) -> bool:
        return any(("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff") for ch in s)

    # =====================================================================
    # CRITICAL: The methods below MUST be indented inside PretrainedSLMTextHead
    # =====================================================================

    def forward_loss(self, latent_tokens: torch.Tensor, texts: List[str],
                     has_speech_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if len(texts) != latent_tokens.size(0):
            raise ValueError("texts length != batch size")
        prefix = self.resampler(latent_tokens)
        dev = prefix.device
        ne = [bool(t and str(t).strip()) for t in texts]
        if has_speech_mask is not None:
            mb = (has_speech_mask.to(dev).reshape(-1) > 0.5).tolist()
            active = torch.tensor([m and n for m, n in zip(mb, ne)], device=dev, dtype=torch.bool)
        else:
            active = torch.tensor(ne, device=dev, dtype=torch.bool)
        if not torch.any(active):
            return torch.zeros((), device=dev, dtype=torch.float32)

        idx = torch.where(active)[0]
        p_act = prefix[idx]
        t_act = [str(texts[i]).strip() for i in idx.tolist()]
        prompts = self.build_prompts(len(t_act))
        eos = self.tokenizer.eos_token or ""
        prompt_lens = [len(self.tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        enc = self.tokenizer([f"{p}{t}{eos}<|im_end|>" for p, t in zip(prompts, t_act)],
                             padding=True, truncation=True, max_length=self.max_text_len,
                             add_special_tokens=False, return_tensors="pt").to(self.lm_device())
        tok = self.lm.get_input_embeddings()(enc["input_ids"])
        p_cast = self._calibrate_prefix(p_act).to(device=tok.device, dtype=tok.dtype)
        
        # layout: [PREFIX][PROMPT][TEXT]
        inputs_embeds = torch.cat([p_cast, tok], dim=1)
        mask = torch.cat([
            torch.ones((p_cast.size(0), p_cast.size(1)), device=tok.device, dtype=enc["attention_mask"].dtype),
            enc["attention_mask"]], dim=1)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for r, pl in enumerate(prompt_lens):
            labels[r, : min(pl, labels.size(1))] = -100
        full_labels = torch.cat([
            torch.full((p_cast.size(0), p_cast.size(1)), -100, device=tok.device, dtype=labels.dtype),
            labels], dim=1)
        loss = self.lm(inputs_embeds=inputs_embeds, attention_mask=mask,
                       labels=full_labels).loss.to(torch.float32)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite SLM text loss")
        if p_cast.size(0) > 1:
            loss = loss + 0.5 * F.relu(0.25 - p_cast.to(torch.float32).std(dim=0).mean())
        return loss.to(dev)

    @torch.no_grad()
    def generate_from_prefix(self, prefix_embeds: torch.Tensor, max_new_tokens: int = 48,
                             min_new_tokens: int = 6, repetition_penalty: float = 1.15,
                             temperature: float = 0.7, top_p: float = 0.9) -> List[str]:
        check_tensor("prefix_embeds", prefix_embeds, 3, self.lm_hidden)
        dev, dt = self.lm_device(), self.lm_dtype()
        bsz = prefix_embeds.size(0)
        head, head_mask = self.build_prompt_embeds(bsz)
        raw_rms = float(prefix_embeds.detach().float().pow(2).mean().sqrt())
        p = self._calibrate_prefix(prefix_embeds.to(dev)).to(dtype=dt)
        if not torch.isfinite(p).all():
            raise FloatingPointError("Non-finite soft prefix after calibration")
        if not self._scale_warned and (raw_rms > 5.0 * self.emb_rms or raw_rms < 0.2 * self.emb_rms):
            print(f"[TextHead] prefix RMS {raw_rms:.4f} -> token RMS {self.emb_rms:.4f} "
                  f"(calibrated; text branch not yet converged)", flush=True)
            self._scale_warned = True

        # layout MUST match forward_loss: [PREFIX][PROMPT]
        inputs_embeds = torch.cat([p, head], dim=1)
        mask = torch.cat([
            torch.ones((bsz, p.size(1)), device=dev, dtype=head_mask.dtype), head_mask], dim=1)
        eff_min = min(max(1, int(min_new_tokens)), max(1, int(max_new_tokens)))

        def _run(do_sample: bool, rep: float) -> List[str]:
            gen = self.lm.generate(
                inputs_embeds=inputs_embeds, attention_mask=mask,
                max_new_tokens=int(max_new_tokens), min_new_tokens=eff_min,
                repetition_penalty=rep, do_sample=do_sample,
                temperature=max(temperature, 1e-3) if do_sample else 1.0,
                top_p=top_p if do_sample else 1.0,
                no_repeat_ngram_size=3 if do_sample else 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            return [c.strip() for c in self.tokenizer.batch_decode(gen, skip_special_tokens=True)]

        outs = _run(True, repetition_penalty)
        if any((not o) or (not self._has_japanese(o)) for o in outs):
            outs = _run(False, 1.0)   # deterministic retry
        bad = [o for o in outs if not o or not self._has_japanese(o)]
        if bad:
            raise RuntimeError(f"SLM completion empty/non-Japanese after retry: {bad[0][:80]!r}")
        return outs

    @torch.no_grad()
    def generate_text(self, latent_tokens: torch.Tensor, max_new_tokens: int = 48,
                      min_new_tokens: int = 6, repetition_penalty: float = 1.15,
                      temperature: float = 0.7, top_p: float = 0.9) -> List[str]:
        return self.generate_from_prefix(self.resampler(latent_tokens), max_new_tokens,
                                         min_new_tokens, repetition_penalty, temperature, top_p)