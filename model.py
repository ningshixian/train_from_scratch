"""
Modern Decoder LLM (Qwen3 / SmolLM3 / Llama-3 style):
- Pre-RMSNorm + SwiGLU MLP (no bias)
- Grouped-Query Attention (GQA) + QK-Norm (stabilizes RL / long training)
- RoPE (Rotary Position Embeddings)
- Tied Input/Output Embeddings (critical parameter savings on small LLMs)
- Built-in KV Cache + forward_hidden() for Reward/Value heads
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModernLLMConfig:
    vocab_size: int = 512
    context_length: int = 256
    n_embed: int = 192
    n_head: int = 6
    n_kv_head: int = 2
    n_layers: int = 4
    ffn_hidden: int | None = None
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6
    qk_norm: bool = True
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        assert self.n_embed % self.n_head == 0, "n_embed must be divisible by n_head"
        assert self.n_head % self.n_kv_head == 0, "n_head must be divisible by n_kv_head"
        assert (self.n_embed // self.n_head) % 2 == 0, "head_dim must be even for RoPE"
        if self.ffn_hidden is None:
            raw = int(8 * self.n_embed / 3)
            self.ffn_hidden = ((raw + 63) // 64) * 64

    @property
    def head_dim(self) -> int:
        return self.n_embed // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def precompute_rope(head_dim: int, max_len: int, theta: float = 10_000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (T, D//2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos[None, None, :, :].to(x.dtype)
    s = sin[None, None, :, :].to(x.dtype)
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class KVCache:
    def __init__(self, n_layers: int) -> None:
        self.keys: list[torch.Tensor | None] = [None] * n_layers
        self.values: list[torch.Tensor | None] = [None] * n_layers
        self.length: int = 0

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prev_k, prev_v = self.keys[layer_idx], self.values[layer_idx]
        if prev_k is not None and prev_v is not None:
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        self.keys[layer_idx] = k
        self.values[layer_idx] = v
        return k, v


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModernLLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_head // cfg.n_kv_head

        self.q_proj = nn.Linear(cfg.n_embed, self.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.n_embed, self.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embed, self.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, cfg.n_embed, bias=False)

        self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps) if cfg.qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        is_causal = (cache is None) or (cache.length == 0 and T > 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, self.n_head * self.head_dim))


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModernLLMConfig) -> None:
        super().__init__()
        assert cfg.ffn_hidden is not None
        self.gate = nn.Linear(cfg.n_embed, cfg.ffn_hidden, bias=False)
        self.up = nn.Linear(cfg.n_embed, cfg.ffn_hidden, bias=False)
        self.down = nn.Linear(cfg.ffn_hidden, cfg.n_embed, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ModernBlock(nn.Module):
    def __init__(self, cfg: ModernLLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embed, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg, layer_idx)
        self.norm2 = RMSNorm(cfg.n_embed, cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, cache)
        x = x + self.mlp(self.norm2(x))
        return x


class ModernLLM(nn.Module):
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, cfg: ModernLLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.n_embed)
        self.blocks = nn.ModuleList([ModernBlock(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.n_embed, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embed.weight

        cos, sin = precompute_rope(cfg.head_dim, cfg.context_length, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        res_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down.weight")):
                nn.init.normal_(p, mean=0.0, std=res_std)
            elif p.dim() >= 2:
                nn.init.normal_(p, mean=0.0, std=std)

    def forward_hidden(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        T = idx.size(1)
        start = cache.length if cache is not None else 0
        assert start + T <= self.cfg.context_length, "Sequence exceeds context_length"
        cos = self.rope_cos[start : start + T]
        sin = self.rope_sin[start : start + T]
        x = self.token_embed(idx)
        for block in self.blocks:
            x = block(x, cos, sin, cache)
        if cache is not None:
            cache.length += T
        return self.final_norm(x)

    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(idx, cache))

    @torch.no_grad()
    def generate_with_logprobs(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_id: int,
        pad_id: int,
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        KV-cached batched generation returning:
        - sequences: (B, P + G)
        - response_mask: (B, P + G) bool (True only on real generated tokens incl. first eos)
        - gen_logprobs: (B, G) float32 log-prob under sampling distribution
        """
        self.eval()
        device = prompt_ids.device
        B, P = prompt_ids.shape
        steps = min(max_new_tokens, self.cfg.context_length - P)
        cache = KVCache(self.cfg.n_layers)

        seqs = prompt_ids.clone()
        gen_mask = torch.zeros((B, steps), dtype=torch.bool, device=device)
        gen_logp = torch.zeros((B, steps), dtype=torch.float32, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        logits = self.forward(prompt_ids, cache=cache)[:, -1, :]
        for t in range(steps):
            scaled = logits.float() / max(temperature, 1e-6)
            log_probs = F.log_softmax(scaled, dim=-1)
            if greedy:
                next_tok = torch.argmax(log_probs, dim=-1)
            else:
                next_tok = torch.multinomial(log_probs.exp(), num_samples=1).squeeze(-1)
            tok_logp = log_probs.gather(1, next_tok.unsqueeze(-1)).squeeze(-1)

            active = ~finished
            gen_mask[:, t] = active
            gen_logp[:, t] = torch.where(active, tok_logp, 0.0)
            out_tok = torch.where(active, next_tok, torch.full_like(next_tok, pad_id))
            seqs = torch.cat([seqs, out_tok.unsqueeze(1)], dim=1)

            finished = finished | (next_tok == eos_id)
            if finished.all():
                pad_rem = steps - 1 - t
                if pad_rem > 0:
                    seqs = torch.cat([seqs, torch.full((B, pad_rem), pad_id, dtype=seqs.dtype, device=device)], dim=1)
                break
            logits = self.forward(out_tok.unsqueeze(1), cache=cache)[:, -1, :]

        full_mask = torch.cat([torch.zeros((B, P), dtype=torch.bool, device=device), gen_mask], dim=1)
        return seqs, full_mask, gen_logp
