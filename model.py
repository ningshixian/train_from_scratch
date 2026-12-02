"""
Modern Decoder LLM (Qwen3 / SmolLM3 / Llama-3 style):
- Pre-RMSNorm + SwiGLU MLP (no bias) + optional Sparse MoE
- Grouped-Query Attention (GQA) + QK-Norm (stabilizes RL / long training)
- RoPE (Rotary Position Embeddings)
- Tied Input/Output Embeddings (critical parameter savings on small LLMs)
- Built-in KV Cache + forward_hidden() for RewardHead / ValueHead
- From-scratch LoRA adapters (apply_lora / merge_lora) + Checkpoint I/O
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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
    # Optional Mixture-of-Experts (0 = dense SwiGLU MLP)
    n_experts: int = 0
    moe_top_k: int = 2
    moe_aux_loss_coef: float = 0.01

    def __post_init__(self) -> None:
        assert self.n_embed % self.n_head == 0, "n_embed must be divisible by n_head"
        assert self.n_head % self.n_kv_head == 0, "n_head must be divisible by n_kv_head"
        assert (self.n_embed // self.n_head) % 2 == 0, "head_dim must be even for RoPE"
        if self.n_experts > 0:
            assert 1 <= self.moe_top_k <= self.n_experts, "moe_top_k must be in [1, n_experts]"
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
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = (cos[:, None, :, :] if cos.ndim == 3 else cos[None, None, :, :]).to(x.dtype)
    s = (sin[:, None, :, :] if sin.ndim == 3 else sin[None, None, :, :]).to(x.dtype)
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
        attn_mask: torch.Tensor | None = None,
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

        if attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        elif cache is not None and cache.length > 0 and T > 1:
            # Incremental multi-token prefill: preserve causal order over past + new tokens
            past = cache.length
            q_pos = torch.arange(past, past + T, device=q.device)[:, None]
            k_pos = torch.arange(0, past + T, device=q.device)[None, :]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=(k_pos <= q_pos))
        else:
            is_causal = (cache is None and T > 1) or (cache is not None and cache.length == 0 and T > 1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, self.n_head * self.head_dim))


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModernLLMConfig, hidden_dim: int | None = None) -> None:
        super().__init__()
        h = hidden_dim or cfg.ffn_hidden
        assert h is not None
        self.gate = nn.Linear(cfg.n_embed, h, bias=False)
        self.up = nn.Linear(cfg.n_embed, h, bias=False)
        self.down = nn.Linear(h, cfg.n_embed, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class SparseMoE(nn.Module):
    """Top-K Sparse Mixture-of-Experts with Switch-style load balancing auxiliary loss."""

    def __init__(self, cfg: ModernLLMConfig) -> None:
        super().__init__()
        self.top_k = cfg.moe_top_k
        self.n_experts = cfg.n_experts
        self.router = nn.Linear(cfg.n_embed, cfg.n_experts, bias=False)
        expert_dim = max(64, (cfg.ffn_hidden or cfg.n_embed * 2) // 2)
        self.experts = nn.ModuleList([SwiGLUMLP(cfg, hidden_dim=expert_dim) for _ in range(cfg.n_experts)])
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        probs = F.softmax(self.router(x_flat).float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(x.dtype)

        # Load-balancing loss: N * sum_i (fraction_tokens_i * mean_prob_i)
        one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).float().sum(dim=1) / self.top_k
        f_i = one_hot.mean(dim=0)
        p_i = probs.mean(dim=0)
        self.last_aux_loss = self.n_experts * (f_i * p_i).sum()

        out = torch.zeros_like(x_flat)
        for k_pos in range(self.top_k):
            idx_k = topk_idx[:, k_pos]
            w_k = topk_w[:, k_pos].unsqueeze(-1)
            for e_id, expert in enumerate(self.experts):
                mask = idx_k == e_id
                if mask.any():
                    out[mask] += w_k[mask] * expert(x_flat[mask])
        return out.view(B, T, D)


class ModernBlock(nn.Module):
    def __init__(self, cfg: ModernLLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embed, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg, layer_idx)
        self.norm2 = RMSNorm(cfg.n_embed, cfg.norm_eps)
        self.mlp: nn.Module = SparseMoE(cfg) if cfg.n_experts > 0 else SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, cache, attn_mask=attn_mask)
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
        self.aux_loss: torch.Tensor | None = None
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        res_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down.weight")):
                nn.init.normal_(p, mean=0.0, std=res_std)
            elif p.dim() >= 2:
                nn.init.normal_(p, mean=0.0, std=std)

    def forward_hidden(
        self,
        idx: torch.Tensor,
        cache: KVCache | None = None,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T = idx.size(1)
        start = cache.length if cache is not None else 0
        if position_ids is not None:
            assert int(position_ids.max().item()) < self.cfg.context_length, "Position ID exceeds context_length"
            cos = self.rope_cos[position_ids]
            sin = self.rope_sin[position_ids]
        else:
            assert start + T <= self.cfg.context_length, "Sequence exceeds context_length"
            cos = self.rope_cos[start : start + T]
            sin = self.rope_sin[start : start + T]
        x = self.token_embed(idx)
        for block in self.blocks:
            x = block(x, cos, sin, cache, attn_mask=attn_mask)
        if cache is not None:
            cache.length += T
        if self.cfg.n_experts > 0:
            losses = [b.mlp.last_aux_loss for b in self.blocks if isinstance(b.mlp, SparseMoE) and b.mlp.last_aux_loss is not None]
            self.aux_loss = sum(losses) / len(losses) if losses else None
        else:
            self.aux_loss = None
        return self.final_norm(x)

    def forward(
        self,
        idx: torch.Tensor,
        cache: KVCache | None = None,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(idx, cache, position_ids=position_ids, attn_mask=attn_mask))

    def moe_aux_loss(self) -> torch.Tensor:
        if self.aux_loss is None:
            return torch.tensor(0.0, device=self.token_embed.weight.device)
        return self.cfg.moe_aux_loss_coef * self.aux_loss

    @torch.no_grad()
    def generate_with_logprobs(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_id: int,
        pad_id: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        KV-cached batched generation returning:
        - sequences: (B, P + G)
        - response_mask: (B, P + G) bool (True only on real generated tokens incl. first eos)
        - gen_logprobs: (B, G) float32 log-prob under full distribution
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
            full_log_probs = F.log_softmax(scaled, dim=-1)

            sample_logits = scaled
            if top_k is not None and 0 < top_k < sample_logits.size(-1):
                v, _ = torch.topk(sample_logits, top_k)
                sample_logits = sample_logits.masked_fill(sample_logits < v[:, [-1]], float("-inf"))
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(sample_logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                sample_logits = torch.zeros_like(sample_logits).scatter_(1, sorted_idx, sorted_logits)

            if greedy:
                next_tok = torch.argmax(full_log_probs, dim=-1)
            else:
                sample_probs = F.softmax(sample_logits, dim=-1)
                next_tok = torch.multinomial(sample_probs, num_samples=1).squeeze(-1)
            tok_logp = full_log_probs.gather(1, next_tok.unsqueeze(-1)).squeeze(-1)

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


# ---------------------------------------------------------------------------
# Reward Model & Actor-Critic Value Head (Week 1/2: RM + PPO)
# ---------------------------------------------------------------------------

class RewardModel(nn.Module):
    """Scalar Reward Head on top of ModernLLM hidden states (reads last real token)."""

    def __init__(self, backbone: ModernLLM) -> None:
        super().__init__()
        self.backbone = backbone
        self.reward_head = nn.Linear(backbone.cfg.n_embed, 1, bias=False)
        nn.init.zeros_(self.reward_head.weight)

    def forward(self, idx: torch.Tensor, seq_lengths: torch.Tensor | None = None) -> torch.Tensor:
        hidden = self.backbone.forward_hidden(idx)
        scores = self.reward_head(hidden).squeeze(-1)  # (B, T)
        if seq_lengths is None:
            return scores[:, -1]
        pos = (seq_lengths - 1).clamp(min=0, max=idx.size(1) - 1)
        return scores.gather(1, pos.unsqueeze(1)).squeeze(1)


class ActorCritic(nn.Module):
    """Shared-backbone Actor-Critic for PPO (returns logits + scalar V(s_t))."""

    def __init__(self, backbone: ModernLLM) -> None:
        super().__init__()
        self.backbone = backbone
        self.value_head = nn.Linear(backbone.cfg.n_embed, 1, bias=False)
        nn.init.zeros_(self.value_head.weight)

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone.forward_hidden(idx)
        logits = self.backbone.lm_head(hidden)
        values = self.value_head(hidden).squeeze(-1)
        return logits, values


# ---------------------------------------------------------------------------
# From-Scratch LoRA (Week 1: Full SFT vs LoRA ablation)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen nn.Linear: y = W x + (alpha/r) B (A x)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)

    def merge(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self.base.weight + self.scale * (self.lora_B @ self.lora_A))
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down"),
) -> int:
    """Freeze base weights and inject LoRALinear on matching linear layers. Returns trainable param count."""
    for p in model.parameters():
        p.requires_grad_(False)
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.endswith(target_suffixes):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, LoRALinear(module, rank=rank, alpha=alpha))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def merge_lora(model: nn.Module) -> nn.Module:
    """Fold all LoRALinear adapters back into standard nn.Linear weights (returns merged copy)."""
    merged = copy.deepcopy(model)
    for name, module in list(merged.named_modules()):
        if isinstance(module, LoRALinear):
            parent_name, _, attr = name.rpartition(".")
            parent = merged.get_submodule(parent_name) if parent_name else merged
            setattr(parent, attr, module.merge())
    for p in merged.parameters():
        p.requires_grad_(True)
    return merged


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------

def save_checkpoint(model: ModernLLM, path: str | Path, stage: str = "", extra: dict[str, Any] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean_model = merge_lora(model) if any(isinstance(m, LoRALinear) for m in model.modules()) else model
    payload: dict[str, Any] = {
        "cfg": asdict(clean_model.cfg),
        "state_dict": {k: v.detach().cpu() for k, v in clean_model.state_dict().items()},
        "stage": stage,
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, p)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[ModernLLM, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModernLLMConfig(**ckpt["cfg"])
    model = ModernLLM(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(device), ckpt
