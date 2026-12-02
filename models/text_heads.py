# from typing import Dict, List, Optional

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from models.sequence_dataset import ARTIFACT_TYPE_TO_ID, COUNTRY_TO_ID

# ID_TO_COUNTRY: Dict[int, str] = {v: k for k, v in COUNTRY_TO_ID.items()}
# ID_TO_ARTIFACT: Dict[int, str] = {v: k for k, v in ARTIFACT_TYPE_TO_ID.items()}


# class PerceiverResampler(nn.Module):
#     """Compresses variable-length spatio-temporal latent tokens [B, T, D_in] into [B, K, D_out]."""

#     def __init__(
#         self,
#         in_dim: int,
#         out_dim: int,
#         num_latents: int = 16,
#         num_heads: int = 4,
#         dropout: float = 0.1,
#     ) -> None:
#         super().__init__()
#         self.num_latents = num_latents
#         self.latents = nn.Parameter(torch.randn(1, num_latents, out_dim) * 0.02)
#         self.in_proj = nn.Linear(in_dim, out_dim)
#         self.attn = nn.MultiheadAttention(
#             embed_dim=out_dim,
#             num_heads=num_heads,
#             dropout=dropout,
#             batch_first=True,
#         )
#         self.norm_q = nn.LayerNorm(out_dim)
#         self.norm_kv = nn.LayerNorm(out_dim)
#         self.ffn = nn.Sequential(
#             nn.Linear(out_dim, out_dim * 2),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(out_dim * 2, out_dim),
#         )
#         self.norm_ffn = nn.LayerNorm(out_dim)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         dev = self.in_proj.weight.device
#         x = x.to(device=dev)
#         kv = self.norm_kv(self.in_proj(x))
#         q = self.latents.expand(x.size(0), -1, -1).to(device=dev, dtype=kv.dtype)
#         q_norm = self.norm_q(q)
#         attn_out, _ = self.attn(q_norm, kv, kv, need_weights=False)
#         q = q + attn_out
#         q = q + self.ffn(self.norm_ffn(q))
#         return q


# class PretrainedSLMTextHead(nn.Module):
#     """
#     Pretrained lightweight causal SLM head (default: Qwen/Qwen2.5-1.5B-Instruct)
#     with optional LoRA adapters conditioned on 3D trajectory/JEPA tokens via PerceiverResampler.
#     Includes a byte-level GRU fallback when HuggingFace weights are unavailable offline.
#     """

#     def __init__(
#         self,
#         latent_dim: int = 256,
#         model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
#         num_latents: int = 16,
#         num_heads: int = 4,
#         use_lora: bool = True,
#         lora_r: int = 16,
#         lora_alpha: int = 32,
#         max_text_len: int = 128,
#         dropout: float = 0.1,
#     ) -> None:
#         super().__init__()
#         self.latent_dim = latent_dim
#         self.model_name = model_name
#         self.max_text_len = max_text_len
#         self.lm: Optional[nn.Module] = None
#         self.tokenizer = None
#         self._fallback_mode = False

#         try:
#             from transformers import AutoModelForCausalLM, AutoTokenizer

#             self.tokenizer = AutoTokenizer.from_pretrained(model_name)
#             if self.tokenizer.pad_token is None:
#                 self.tokenizer.pad_token = self.tokenizer.eos_token

#             dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
#             self.lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)

#             if use_lora:
#                 try:
#                     from peft import LoraConfig, TaskType, get_peft_model

#                     lora_cfg = LoraConfig(
#                         r=lora_r,
#                         lora_alpha=lora_alpha,
#                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
#                         lora_dropout=0.05,
#                         bias="none",
#                         task_type=TaskType.CAUSAL_LM,
#                     )
#                     self.lm = get_peft_model(self.lm, lora_cfg)
#                 except Exception as peft_err:
#                     print(f"[TextHead] LoRA unavailable ({peft_err}); freezing pretrained SLM backbone.")
#                     for p in self.lm.parameters():
#                         p.requires_grad = False
#             else:
#                 for p in self.lm.parameters():
#                     p.requires_grad = False

#             lm_hidden = int(self.lm.config.hidden_size)
#         except Exception as e:
#             print(f"[TextHead] Could not load '{model_name}' ({e}); using byte-GRU fallback.")
#             self._fallback_mode = True
#             lm_hidden = 256
#             self.fallback_vocab = 260
#             self.fallback_emb = nn.Embedding(self.fallback_vocab, lm_hidden)
#             self.fallback_gru = nn.GRU(lm_hidden, lm_hidden, num_layers=2, batch_first=True)
#             self.fallback_out = nn.Linear(lm_hidden, self.fallback_vocab)

#         self.lm_hidden = lm_hidden
#         self.resampler = PerceiverResampler(
#             in_dim=latent_dim,
#             out_dim=lm_hidden,
#             num_latents=num_latents,
#             num_heads=num_heads,
#             dropout=dropout,
#         )

#     @staticmethod
#     def decode_ids_to_strings(
#         country_ids: Optional[torch.Tensor],
#         artifact_ids: Optional[torch.Tensor],
#         batch_size: int,
#     ) -> tuple[List[str], List[str]]:
#         c_list: List[str] = []
#         a_list: List[str] = []
#         for i in range(batch_size):
#             c_val = int(country_ids[i].item()) if country_ids is not None else 0
#             a_val = int(artifact_ids[i].item()) if artifact_ids is not None else 0
#             c_list.append(ID_TO_COUNTRY.get(c_val, "japan"))
#             a_list.append(ID_TO_ARTIFACT.get(a_val, "pottery"))
#         return c_list, a_list

#     @staticmethod
#     def build_prompts(countries: List[str], artifact_types: List[str]) -> List[str]:
#         prompts: List[str] = []
#         for c, a in zip(countries, artifact_types):
#             if c.lower() == "japan":
#                 prompts.append(f"遺物種別: {a}。視線と感情の反応に基づく観察コメント: ")
#             else:
#                 prompts.append(f"Artifact: {a}. Observation comment based on gaze and emotion: ")
#         return prompts

#     def _encode_bytes(self, texts: List[str], device: torch.device, max_len: int = 64) -> torch.Tensor:
#         bsz = len(texts)
#         ids = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
#         for b, txt in enumerate(texts):
#             raw = [int(byte) + 2 for byte in (txt or " ").encode("utf-8")[: max_len - 2]]
#             seq = [1] + raw + [259]
#             ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
#         return ids

#     def forward_loss(
#         self,
#         latent_tokens: torch.Tensor,
#         texts: List[str],
#         countries: List[str],
#         artifact_types: List[str],
#         has_speech_mask: Optional[torch.Tensor] = None,
#     ) -> torch.Tensor:
#         """
#         Computes next-token cross-entropy loss conditioned on 3D spatio-temporal latent tokens.
#         """
#         prefix_embeds = self.resampler(latent_tokens)
#         device = prefix_embeds.device
#         bsz = prefix_embeds.size(0)

#         if has_speech_mask is not None:
#             active = has_speech_mask.to(device=device).reshape(-1) > 0.5
#         else:
#             active = torch.tensor([bool(t and t.strip()) for t in texts], device=device, dtype=torch.bool)

#         if not torch.any(active):
#             return torch.tensor(0.0, device=device, dtype=torch.float32)

#         active_idx = torch.where(active)[0]
#         p_act = prefix_embeds[active_idx]
#         t_act = [texts[i] for i in active_idx.tolist()]
#         c_act = [countries[i] for i in active_idx.tolist()]
#         a_act = [artifact_types[i] for i in active_idx.tolist()]

#         if self._fallback_mode or self.lm is None or self.tokenizer is None:
#             prompts = self.build_prompts(c_act, a_act)
#             full_act = [f"{p}{t if t else 'no comment'}" for p, t in zip(prompts, t_act)]
#             byte_ids = self._encode_bytes(full_act, device=device, max_len=min(self.max_text_len, 64))
#             h0 = p_act.mean(dim=1, keepdim=False).to(torch.float32).unsqueeze(0).repeat(2, 1, 1)
#             emb = self.fallback_emb(byte_ids[:, :-1])
#             out, _ = self.fallback_gru(emb, h0)
#             logits = self.fallback_out(out)
#             return F.cross_entropy(
#                 logits.reshape(-1, self.fallback_vocab),
#                 byte_ids[:, 1:].reshape(-1),
#                 ignore_index=0,
#             )

#         prompts = self.build_prompts(c_act, a_act)
#         eos = self.tokenizer.eos_token or ""
#         full_texts = [f"{p}{t if t else '特になし'}{eos}" for p, t in zip(prompts, t_act)]

#         enc = self.tokenizer(
#             full_texts,
#             padding=True,
#             truncation=True,
#             max_length=self.max_text_len,
#             return_tensors="pt",
#         ).to(device)

#         input_ids = enc["input_ids"]
#         attn_mask = enc["attention_mask"]
#         emb_layer = self.lm.get_input_embeddings()
#         tok_embeds = emb_layer(input_ids)

#         p_cast = p_act.to(dtype=tok_embeds.dtype)
#         inputs_embeds = torch.cat([p_cast, tok_embeds], dim=1)

#         prefix_mask = torch.ones(
#             (inputs_embeds.size(0), p_cast.size(1)),
#             device=device,
#             dtype=attn_mask.dtype,
#         )
#         full_mask = torch.cat([prefix_mask, attn_mask], dim=1)

#         labels = input_ids.clone()
#         labels[attn_mask == 0] = -100
#         prefix_labels = torch.full(
#             (inputs_embeds.size(0), p_cast.size(1)),
#             -100,
#             device=device,
#             dtype=labels.dtype,
#         )
#         full_labels = torch.cat([prefix_labels, labels], dim=1)

#         outputs = self.lm(
#             inputs_embeds=inputs_embeds,
#             attention_mask=full_mask,
#             labels=full_labels,
#         )
#         loss = outputs.loss.to(torch.float32)

#         if p_cast.size(0) > 1:
#             prefix_std = p_cast.to(torch.float32).std(dim=0).mean()
#             diversity_penalty = F.relu(0.25 - prefix_std)
#             loss = loss + 0.5 * diversity_penalty

#         return loss

#     @torch.no_grad()
#     def generate_text(
#         self,
#         latent_tokens: torch.Tensor,
#         countries: List[str],
#         artifact_types: List[str],
#         max_new_tokens: int = 64,
#         temperature: float = 0.7,
#         top_p: float = 0.9,
#     ) -> List[str]:
#         """Generates observation text conditioned on 3D latent tokens."""
#         prefix_embeds = self.resampler(latent_tokens)
#         device = prefix_embeds.device
#         bsz = prefix_embeds.size(0)

#         if self._fallback_mode or self.lm is None or self.tokenizer is None:
#             prompts = self.build_prompts(countries, artifact_types)
#             h = prefix_embeds.mean(dim=1).to(torch.float32).unsqueeze(0).repeat(2, 1, 1)
#             cur = torch.ones((bsz, 1), dtype=torch.long, device=device)
#             byte_lists: List[List[int]] = [[] for _ in range(bsz)]
#             done = [False] * bsz
#             for _ in range(max_new_tokens):
#                 out, h = self.fallback_gru(self.fallback_emb(cur), h)
#                 logits = self.fallback_out(out[:, -1, :]) / max(temperature, 1e-3)
#                 logits[:, 0:2] = -float("inf")
#                 logits[:, 258:259] = -float("inf")
#                 probs = F.softmax(logits, dim=-1)
#                 nxt = (
#                     torch.multinomial(probs, num_samples=1)
#                     if temperature > 0.05
#                     else logits.argmax(dim=-1, keepdim=True)
#                 )
#                 cur = nxt
#                 for b in range(bsz):
#                     if done[b]:
#                         continue
#                     tid = int(nxt[b, 0].item())
#                     if tid == 259 or tid == 0:
#                         done[b] = True
#                     elif 2 <= tid < 258:
#                         byte_lists[b].append(tid - 2)
#             decoded_tails = [bytes(bl).decode("utf-8", errors="ignore") for bl in byte_lists]
#             return [f"{p}{tail}" for p, tail in zip(prompts, decoded_tails)]

#         prompts = self.build_prompts(countries, artifact_types)
#         enc = self.tokenizer(prompts, padding=True, return_tensors="pt").to(device)
#         tok_embeds = self.lm.get_input_embeddings()(enc["input_ids"])
#         p_cast = prefix_embeds.to(dtype=tok_embeds.dtype)
#         inputs_embeds = torch.cat([p_cast, tok_embeds], dim=1)

#         prefix_mask = torch.ones(
#             (bsz, p_cast.size(1)),
#             device=device,
#             dtype=enc["attention_mask"].dtype,
#         )
#         full_mask = torch.cat([prefix_mask, enc["attention_mask"]], dim=1)

#         do_sample = temperature > 0.05
#         gen_ids = self.lm.generate(
#             inputs_embeds=inputs_embeds,
#             attention_mask=full_mask,
#             max_new_tokens=max_new_tokens,
#             do_sample=do_sample,
#             temperature=max(temperature, 1e-3),
#             top_p=top_p,
#             pad_token_id=self.tokenizer.pad_token_id,
#             eos_token_id=self.tokenizer.eos_token_id,
#         )
#         return self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)


from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceiverResampler(nn.Module):
    """Compresses spatio-temporal latent tokens [B, T, D_in] into [B, K, D_out]."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_latents: int = 16,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_latents = num_latents
        self.latents = nn.Parameter(torch.randn(1, num_latents, out_dim) * 0.02)
        self.in_proj = nn.Linear(in_dim, out_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=out_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_q = nn.LayerNorm(out_dim)
        self.norm_kv = nn.LayerNorm(out_dim)
        self.ffn = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim),
        )
        self.norm_ffn = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = self.in_proj.weight.device
        x = x.to(device=dev, dtype=self.in_proj.weight.dtype)
        kv = self.norm_kv(self.in_proj(x))
        q = self.latents.expand(x.size(0), -1, -1).to(device=dev, dtype=kv.dtype)
        q_norm = self.norm_q(q)
        attn_out, _ = self.attn(q_norm, kv, kv, need_weights=False)
        q = q + attn_out
        q = q + self.ffn(self.norm_ffn(q))
        return q


class PretrainedSLMTextHead(nn.Module):
    """
    Qwen + LoRA text head conditioned purely on 3D trajectory/JEPA tokens via PerceiverResampler,
    with a byte-level GRU fallback when offline.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        num_latents: int = 16,
        num_heads: int = 4,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        max_text_len: int = 128,
        dropout: float = 0.1,
        default_prompt: str = "Observation comment: ",
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.model_name = model_name
        self.max_text_len = max_text_len
        self.use_lora = use_lora
        self.default_prompt = default_prompt
        self.lm: Optional[nn.Module] = None
        self.tokenizer = None
        self._fallback_mode = False

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            base_lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)

            if use_lora:
                from peft import LoraConfig, TaskType, get_peft_model

                lora_cfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    lora_dropout=0.05,
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                )
                self.lm = get_peft_model(base_lm, lora_cfg)
            else:
                for p in base_lm.parameters():
                    p.requires_grad = False
                self.lm = base_lm

            lm_hidden = int(self.lm.config.hidden_size)
        except Exception as e:
            print(f"[TextHead] Could not load '{model_name}' ({e}); using byte-GRU fallback.")
            self._fallback_mode = True
            lm_hidden = 256
            self.fallback_vocab = 260
            self.fallback_emb = nn.Embedding(self.fallback_vocab, lm_hidden)
            self.fallback_gru = nn.GRU(lm_hidden, lm_hidden, num_layers=2, batch_first=True)
            self.fallback_out = nn.Linear(lm_hidden, self.fallback_vocab)

        self.lm_hidden = lm_hidden
        self.resampler = PerceiverResampler(
            in_dim=latent_dim,
            out_dim=lm_hidden,
            num_latents=num_latents,
            num_heads=num_heads,
            dropout=dropout,
        )

    def build_prompts(self, batch_size: int) -> List[str]:
        return [self.default_prompt for _ in range(batch_size)]

    def _encode_bytes(self, texts: List[str], device: torch.device, max_len: int = 64) -> torch.Tensor:
        bsz = len(texts)
        ids = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for b, txt in enumerate(texts):
            raw = [int(byte) + 2 for byte in (txt or " ").encode("utf-8")[: max_len - 2]]
            seq = [1] + raw + [259]
            ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        return ids

    def forward_loss(
        self,
        latent_tokens: torch.Tensor,
        texts: List[str],
        has_speech_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        prefix_embeds = self.resampler(latent_tokens)
        device = prefix_embeds.device

        non_empty_bool = [bool(t and str(t).strip()) for t in texts]
        if has_speech_mask is not None:
            mask_bool = (has_speech_mask.to(device=device).reshape(-1) > 0.5).tolist()
            active = torch.tensor(
                [bool(m and ne) for m, ne in zip(mask_bool, non_empty_bool)],
                device=device,
                dtype=torch.bool,
            )
        else:
            active = torch.tensor(non_empty_bool, device=device, dtype=torch.bool)

        if not torch.any(active):
            return torch.tensor(0.0, device=device, dtype=torch.float32)

        active_idx = torch.where(active)[0]
        p_act = prefix_embeds[active_idx]
        t_act = [str(texts[i]).strip() for i in active_idx.tolist()]
        prompts = self.build_prompts(len(t_act))

        if self._fallback_mode or self.lm is None or self.tokenizer is None:
            full_act = [f"{p}{t}" for p, t in zip(prompts, t_act)]
            byte_ids = self._encode_bytes(full_act, device=device, max_len=min(self.max_text_len, 64))
            h0 = p_act.mean(dim=1, keepdim=False).to(torch.float32).unsqueeze(0).repeat(2, 1, 1)
            emb = self.fallback_emb(byte_ids[:, :-1])
            out, _ = self.fallback_gru(emb, h0)
            logits = self.fallback_out(out)
            return F.cross_entropy(
                logits.reshape(-1, self.fallback_vocab),
                byte_ids[:, 1:].reshape(-1),
                ignore_index=0,
            )

        eos = self.tokenizer.eos_token or ""
        prompt_lens = [
            len(self.tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts
        ]
        full_texts = [f"{p}{t}{eos}" for p, t in zip(prompts, t_act)]

        enc = self.tokenizer(
            full_texts,
            padding=True,
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        ).to(device)

        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]
        tok_embeds = self.lm.get_input_embeddings()(input_ids)

        p_cast = p_act.to(dtype=tok_embeds.dtype)
        inputs_embeds = torch.cat([p_cast, tok_embeds], dim=1)

        prefix_mask = torch.ones(
            (inputs_embeds.size(0), p_cast.size(1)),
            device=device,
            dtype=attn_mask.dtype,
        )
        full_mask = torch.cat([prefix_mask, attn_mask], dim=1)

        labels = input_ids.clone()
        labels[attn_mask == 0] = -100
        for row_i, p_len in enumerate(prompt_lens):
            labels[row_i, : min(p_len, labels.size(1))] = -100

        prefix_labels = torch.full(
            (inputs_embeds.size(0), p_cast.size(1)),
            -100,
            device=device,
            dtype=labels.dtype,
        )
        full_labels = torch.cat([prefix_labels, labels], dim=1)

        outputs = self.lm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            labels=full_labels,
        )
        loss = outputs.loss.to(torch.float32)

        if p_cast.size(0) > 1:
            prefix_std = p_cast.to(torch.float32).std(dim=0).mean()
            diversity_penalty = F.relu(0.25 - prefix_std)
            loss = loss + 0.5 * diversity_penalty

        return loss

    @torch.no_grad()
    def generate_text(
        self,
        latent_tokens: torch.Tensor,
        max_new_tokens: int = 64,
        min_new_tokens: int = 8,
        repetition_penalty: float = 1.15,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> List[str]:
        prefix_embeds = self.resampler(latent_tokens)
        device = prefix_embeds.device
        bsz = prefix_embeds.size(0)
        prompts = self.build_prompts(bsz)

        if self._fallback_mode or self.lm is None or self.tokenizer is None:
            h = prefix_embeds.mean(dim=1).to(torch.float32).unsqueeze(0).repeat(2, 1, 1)
            cur = torch.ones((bsz, 1), dtype=torch.long, device=device)
            byte_lists: List[List[int]] = [[] for _ in range(bsz)]
            done = [False] * bsz
            for step_i in range(max_new_tokens):
                out, h = self.fallback_gru(self.fallback_emb(cur), h)
                logits = self.fallback_out(out[:, -1, :]) / max(temperature, 1e-3)
                logits[:, 0:2] = -float("inf")
                logits[:, 258:259] = -float("inf")
                if step_i < min_new_tokens:
                    logits[:, 259] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                nxt = (
                    torch.multinomial(probs, num_samples=1)
                    if temperature > 0.05
                    else logits.argmax(dim=-1, keepdim=True)
                )
                cur = nxt
                for b in range(bsz):
                    if done[b]:
                        continue
                    tid = int(nxt[b, 0].item())
                    if (tid == 259 and step_i >= min_new_tokens) or tid == 0:
                        done[b] = True
                    elif 2 <= tid < 258:
                        byte_lists[b].append(tid - 2)
            decoded_tails = [bytes(bl).decode("utf-8", errors="ignore").strip() for bl in byte_lists]
            return [f"{p}{tail if tail else '(empty)'}" for p, tail in zip(prompts, decoded_tails)]

        enc = self.tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        tok_embeds = self.lm.get_input_embeddings()(enc["input_ids"])
        p_cast = prefix_embeds.to(dtype=tok_embeds.dtype)
        inputs_embeds = torch.cat([p_cast, tok_embeds], dim=1)

        prefix_mask = torch.ones(
            (bsz, p_cast.size(1)),
            device=device,
            dtype=enc["attention_mask"].dtype,
        )
        full_mask = torch.cat([prefix_mask, enc["attention_mask"]], dim=1)

        do_sample = temperature > 0.05
        eff_min_new = min(max(0, int(min_new_tokens)), max(1, int(max_new_tokens)))
        gen_ids = self.lm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            max_new_tokens=max_new_tokens,
            min_new_tokens=eff_min_new,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
            temperature=max(temperature, 1e-3),
            top_p=top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        completions = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        cleaned: List[str] = []
        for p, c in zip(prompts, completions):
            c_str = c.strip()
            p_str = p.strip()
            if p_str and c_str.startswith(p_str):
                c_str = c_str[len(p_str) :].strip()
            cleaned.append(f"{p}{c_str if c_str else '(empty)'}")
        return cleaned