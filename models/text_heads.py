"""Frozen Qwen decoder conditioned on JEPA latents. No LoRA, no byte fallback.
Prefix order and RMS calibration IDENTICAL in training and generation.
forward_loss NEVER truncates the prompt and guarantees >=1 supervised token per row.
v2 adds: first-sentence sanitiser, content-word lexicon metric, streaming continuation.
"""
from typing import List, Optional, Tuple
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import check_finite, check_tensor

MAX_GEN_TOKENS = 24
MIN_GEN_TOKENS = 4
MAX_CHARS = 48

_IM_START = "<" + "|im_start|" + ">"
_IM_END = "<" + "|im_end|" + ">"

CONTENT_LEXICON: Tuple[str, ...] = (
    # colour
    "色", "赤", "紅", "朱", "茶", "褐", "黒", "白", "灰", "黄", "橙", "緑", "青", "紫",
    "ベージュ", "クリーム", "肌色", "焦げ", "くすん", "濃い", "淡い", "明るい", "暗い",
    # pattern
    "模様", "文様", "縄文", "渦巻", "波", "線", "筋", "刻み", "押捺", "刺突", "貝殻",
    "櫛目", "点", "渦", "幾何", "無文", "装飾",
    # shape
    "形", "丸", "円", "楕円", "四角", "角", "尖", "膨ら", "くびれ", "反り", "傾",
    "厚", "薄", "深", "浅", "広", "狭", "細", "太", "大き", "小さ", "高", "低",
    "平ら", "いびつ", "対称", "口縁", "胴", "底", "縁", "脚",
    # texture / damage
    "質感", "ざら", "さら", "滑らか", "粗", "粒", "砂", "ひび", "割れ", "欠け", "傷",
    "擦れ", "剥がれ", "艶", "光沢", "マット", "焼", "穴", "窪み", "凹凸", "でこぼこ",
)
_BANNED = ("土器", "土偶", "観察")
_ASCII = re.compile(r"[A-Za-z0-9_]+")
_BRACKETS = re.compile(r"[「」『』（）\[\]【】《》〈〉'\"`]+")


def has_content_word(s: str) -> bool:
    return any(w in s for w in CONTENT_LEXICON)


def content_word_rate(texts: List[str]) -> float:
    if not texts:
        return 0.0
    return float(sum(has_content_word(t) for t in texts)) / float(len(texts))


def banned_word_rate(texts: List[str]) -> float:
    if not texts:
        return 0.0
    return float(sum(any(w in t for w in _BANNED) for t in texts)) / float(len(texts))


def sanitize_completion(s: str, max_chars: int = MAX_CHARS) -> str:
    """First line, no brackets/ASCII, first sentence only, hard char cap."""
    s = (s or "").strip().splitlines()[0] if (s or "").strip() else ""
    s = _BRACKETS.sub("", s)
    s = _ASCII.sub("", s)
    s = s.strip(" 、・/｜|*#-")
    i = s.find("。")
    if i >= 0:
        s = s[:i + 1]
    elif s:
        s = s[:max_chars].rstrip("、 ") + "。"
    return s.strip()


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
        self.ffn = nn.Sequential(nn.Linear(out_dim, out_dim * 2), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(out_dim * 2, out_dim))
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

    def __init__(self, latent_dim: int = 64, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
                 num_latents: int = 16, num_heads: int = 4, max_text_len: int = 256,
                 dropout: float = 0.1, use_lora: bool = False, lora_r: int = 16,
                 lora_alpha: int = 32, default_prompt: Optional[str] = None,
                 prefix_diversity_weight: float = 0.5) -> None:
        super().__init__()
        if use_lora:
            raise ValueError("LoRA has been removed; retrain with slm_use_lora=False.")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name = model_name
        self.max_text_len = max_text_len
        self.prefix_diversity_weight = float(prefix_diversity_weight)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        for p in self.lm.parameters():
            p.requires_grad = False
        self.lm.eval()
        self.lm_hidden = int(self.lm.config.hidden_size)
        with torch.no_grad():
            w = self.lm.get_input_embeddings().weight.detach().float()
            self.emb_rms = float(w.pow(2).mean().sqrt().clamp(min=1e-6))
        self._scale_warned = False
        self._empty_warned = False
        self.instruction = default_prompt or (
            "あなたは博物館で土器や土偶を眺めている見学者です。"
            "今目の前の実物を見て気付いたことを、日本語の話し言葉で一文だけ言ってください。"
            "色・模様・形・質感・傷・厚みなど、目に見える特徴を必ず一つ入れてください。"
            "質問や疑問形、前置き、言い訳、括弧、改行、見出し、記号、コード、日付、外国語は禁止。"
            "『土器・土偶』『観察』という語をそのまま使うことも禁止です。"
            "文は句点で終えてください。"
        )
        self.resampler = PerceiverResampler(latent_dim, self.lm_hidden,
                                            num_latents, num_heads, dropout)

    # ------------------------------------------------------------------ state
    def train(self, mode: bool = True):
        super().train(mode)
        self.lm.eval()
        return self

    def lm_dtype(self) -> torch.dtype:
        return self.lm.get_input_embeddings().weight.dtype

    def lm_device(self) -> torch.device:
        return self.lm.get_input_embeddings().weight.device

    # ---------------------------------------------------------------- prompts
    def _chat_prompt(self) -> str:
        return (_IM_START + "user\n" + self.instruction + _IM_END + "\n"
                + _IM_START + "assistant\n")

    def build_prompts(self, batch_size: int) -> List[str]:
        return [self._chat_prompt() for _ in range(batch_size)]

    def build_prompt_embeds(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        dev, dt = self.lm_device(), self.lm_dtype()
        enc = self.tokenizer(self.build_prompts(batch_size), padding=True,
                             add_special_tokens=False, return_tensors="pt").to(dev)
        return self.lm.get_input_embeddings()(enc["input_ids"]).to(dtype=dt), enc["attention_mask"]

    def _calibrate_prefix(self, prefix: torch.Tensor) -> torch.Tensor:
        p = prefix.to(torch.float32)
        rms = p.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        return p * (self.emb_rms / rms)

    @staticmethod
    def _has_japanese(s: str) -> bool:
        return any(("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff") for ch in s)

    # ------------------------------------------------------------------ loss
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

        prompt_ids = self.tokenizer(self._chat_prompt(), add_special_tokens=False)["input_ids"]
        pl = len(prompt_ids)                                   # NEVER truncated
        eos = self.tokenizer.eos_token or ""
        budget = max(8, int(self.max_text_len) - pl)

        rows_ids, rows_labels, keep = [], [], []
        for j, t in enumerate(t_act):
            t_ids = self.tokenizer(t + eos + _IM_END,
                                   add_special_tokens=False)["input_ids"][:budget]
            if not t_ids:
                t_ids = self.tokenizer(eos or "。", add_special_tokens=False)["input_ids"][:1]
            if not t_ids:
                continue
            rows_ids.append(prompt_ids + t_ids)
            rows_labels.append([-100] * pl + t_ids)
            keep.append(j)
        if not keep:
            return torch.zeros((), device=dev, dtype=torch.float32)

        maxlen = max(len(r) for r in rows_ids)
        pad = self.tokenizer.pad_token_id or 0
        input_ids = torch.full((len(rows_ids), maxlen), pad, dtype=torch.long)
        labels = torch.full((len(rows_ids), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(rows_ids), maxlen), dtype=torch.long)
        for r, (ids, lab) in enumerate(zip(rows_ids, rows_labels)):
            input_ids[r, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            labels[r, :len(lab)] = torch.tensor(lab, dtype=torch.long)
            attn[r, :len(ids)] = 1
        input_ids, labels, attn = (x.to(self.lm_device()) for x in (input_ids, labels, attn))

        tok = self.lm.get_input_embeddings()(input_ids)
        sel = torch.tensor(keep, device=dev, dtype=torch.long)
        p_cast = self._calibrate_prefix(p_act[sel]).to(device=tok.device, dtype=tok.dtype)

        # layout: [PREFIX][PROMPT][TEXT]  (matches generate_from_prefix)
        inputs_embeds = torch.cat([p_cast, tok], dim=1)
        mask = torch.cat([torch.ones((p_cast.size(0), p_cast.size(1)),
                                     device=tok.device, dtype=attn.dtype), attn], dim=1)
        full_labels = torch.cat([torch.full((p_cast.size(0), p_cast.size(1)), -100,
                                            device=tok.device, dtype=labels.dtype), labels], dim=1)
        loss = self.lm(inputs_embeds=inputs_embeds, attention_mask=mask,
                       labels=full_labels).loss.to(torch.float32)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite SLM text loss")
        if p_cast.size(0) > 1 and self.prefix_diversity_weight > 0:
            loss = loss + self.prefix_diversity_weight * F.relu(
                0.25 - p_cast.to(torch.float32).std(dim=0).mean())
        return loss.to(dev)

    # ------------------------------------------------------------- generation
    @torch.no_grad()
    def generate_from_prefix(self, prefix_embeds: torch.Tensor,
                             max_new_tokens: int = MAX_GEN_TOKENS,
                             min_new_tokens: int = MIN_GEN_TOKENS,
                             repetition_penalty: float = 1.15,
                             temperature: float = 0.7, top_p: float = 0.9,
                             continuation: Optional[str] = None,
                             stop_at_period: bool = True,
                             strict: bool = True) -> List[str]:
        """continuation != None -> re-prefill [PREFIX][PROMPT][SO FAR] and continue."""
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

        tail = ""
        if continuation:
            tail = str(continuation)
            if stop_at_period and "。" in tail:
                return [sanitize_completion(tail)] * bsz
            ids = self.tokenizer([tail] * bsz, add_special_tokens=False,
                                 return_tensors="pt")["input_ids"].to(dev)
            temb = self.lm.get_input_embeddings()(ids).to(dtype=dt)
            head = torch.cat([head, temb], dim=1)
            head_mask = torch.cat([head_mask, torch.ones_like(ids)], dim=1)

        inputs_embeds = torch.cat([p, head], dim=1)      # MUST match forward_loss
        mask = torch.cat([torch.ones((bsz, p.size(1)), device=dev, dtype=head_mask.dtype),
                          head_mask], dim=1)
        eff_max = max(1, int(max_new_tokens))
        eff_min = min(max(1, int(min_new_tokens)), eff_max)

        def _run(do_sample: bool, rep: float) -> List[str]:
            gen = self.lm.generate(
                inputs_embeds=inputs_embeds, attention_mask=mask,
                max_new_tokens=eff_max, min_new_tokens=eff_min,
                repetition_penalty=rep, do_sample=do_sample,
                temperature=max(temperature, 1e-3) if do_sample else 1.0,
                top_p=top_p if do_sample else 1.0,
                no_repeat_ngram_size=3 if do_sample else 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            return [c.strip() for c in self.tokenizer.batch_decode(gen, skip_special_tokens=True)]

        outs = [tail + o for o in _run(True, repetition_penalty)]
        if any((not o) or (not self._has_japanese(o)) for o in outs):
            outs = [tail + o for o in _run(False, 1.0)]
        if stop_at_period:
            outs = [sanitize_completion(o) for o in outs]
        bad = [o for o in outs if not o or not self._has_japanese(o)]
        if bad:
            if strict:
                raise RuntimeError(f"SLM completion empty/non-Japanese after retry: {bad[0][:80]!r}")
            if not self._empty_warned:
                print("[TextHead] empty/non-Japanese completion tolerated (strict=False); "
                      "text branch not yet converged", flush=True)
                self._empty_warned = True
            outs = ["" if (not o or not self._has_japanese(o)) else o for o in outs]
        return outs

    @torch.no_grad()
    def generate_text(self, latent_tokens: torch.Tensor,
                      max_new_tokens: int = MAX_GEN_TOKENS,
                      min_new_tokens: int = MIN_GEN_TOKENS,
                      repetition_penalty: float = 1.15,
                      temperature: float = 0.7, top_p: float = 0.9) -> List[str]:
        return self.generate_from_prefix(self.resampler(latent_tokens), max_new_tokens,
                                         min_new_tokens, repetition_penalty, temperature, top_p)