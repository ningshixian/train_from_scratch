"""
Industrial Post-Training Losses (Pure PyTorch, fp32 log-prob hygiene):
1. SFT: Prompt-masked next-token Cross-Entropy
2. Preference Alignment: DPO (with label smoothing) + SimPO (reference-free, length-normalized)
3. Reward Modeling: Bradley-Terry pairwise loss
4. RLVR / Reasoning RL: GRPO + Dr. GRPO + DAPO + GSPO with Schulman k3 KL
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

AdvNorm = Literal["std", "none"]
LossAgg = Literal["token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"]
RatioLevel = Literal["token", "sequence"]


def compute_token_logprobs(
    model: torch.nn.Module,
    sequences: torch.Tensor,
    response_mask: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-token fp32 log-probs on shifted action positions t -> t+1.
    Always runs log_softmax in fp32 to prevent bf16/fp16 subtraction drift.
    Returns (token_logps, action_mask) of shape (B, T-1).
    """
    logits = model(sequences)[:, :-1, :].float() / max(temperature, 1e-6)
    targets = sequences[:, 1:]
    action_mask = response_mask[:, 1:].bool()
    log_probs = F.log_softmax(logits, dim=-1)
    tok_logp = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
    return tok_logp * action_mask.float(), action_mask


def sequence_logprobs(
    model: torch.nn.Module,
    sequences: torch.Tensor,
    response_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (summed_response_logps, response_token_counts) of shape (B,)."""
    tok_logp, mask = compute_token_logprobs(model, sequences, response_mask)
    return tok_logp.sum(dim=1), mask.sum(dim=1).float()


def sft_loss(logits: torch.Tensor, tokens: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Prompt-masked next-token Cross-Entropy loss."""
    shift_logits = logits[:, :-1, :].float()
    shift_targets = tokens[:, 1:].long()
    shift_mask = loss_mask[:, 1:].float()
    ce = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_targets.reshape(-1),
        reduction="none",
    ).view_as(shift_targets)
    return (ce * shift_mask).sum() / shift_mask.sum().clamp(min=1.0)


def bradley_terry_loss(chosen_rewards: torch.Tensor, rejected_rewards: torch.Tensor) -> torch.Tensor:
    """Pairwise Reward Model loss: -log sigmoid(r_chosen - r_rejected)."""
    return -F.logsigmoid(chosen_rewards - rejected_rewards).mean()


def dpo_loss(
    pi_chosen_logp: torch.Tensor,
    pi_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standard / Conservative DPO loss on summed response log-probs."""
    logits = beta * ((pi_chosen_logp - pi_rejected_logp) - (ref_chosen_logp - ref_rejected_logp))
    if label_smoothing > 0.0:
        loss = (-(1.0 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)).mean()
    else:
        loss = -F.logsigmoid(logits).mean()
    chosen_rew = (beta * (pi_chosen_logp - ref_chosen_logp)).detach()
    rejected_rew = (beta * (pi_rejected_logp - ref_rejected_logp)).detach()
    return loss, chosen_rew, rejected_rew


def simpo_loss(
    pi_chosen_logp: torch.Tensor,
    pi_rejected_logp: torch.Tensor,
    chosen_len: torch.Tensor,
    rejected_len: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference-free SimPO: uses length-normalized average log-prob + target margin gamma."""
    chosen_rew = beta * pi_chosen_logp / chosen_len.clamp(min=1.0)
    rejected_rew = beta * pi_rejected_logp / rejected_len.clamp(min=1.0)
    loss = -F.logsigmoid(chosen_rew - rejected_rew - gamma).mean()
    return loss, chosen_rew.detach(), rejected_rew.detach()


def k3_kl(new_logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Schulman's non-negative unbiased KL estimator: exp(ref - new) - (ref - new) - 1."""
    diff = ref_logp - new_logp
    return torch.exp(diff) - diff - 1.0


def group_advantages(rewards: torch.Tensor, group_size: int, scale: AdvNorm = "std", eps: float = 1e-4) -> torch.Tensor:
    """Group-relative advantage: (r - mean) / std (GRPO) or (r - mean) (Dr. GRPO)."""
    r = rewards.view(-1, group_size)
    adv = r - r.mean(dim=1, keepdim=True)
    if scale == "std":
        adv = adv / (r.std(dim=1, unbiased=False, keepdim=True) + eps)
    return adv.reshape(-1)


def grpo_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    resp_mask: torch.Tensor,
    *,
    clip: float = 0.2,
    clip_high: float | None = None,
    kl_coef: float = 0.04,
    loss_agg: LossAgg = "token-mean",
    ratio_level: RatioLevel = "token",
    max_len: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Unified GRPO / Dr. GRPO / DAPO / GSPO objective:
    - GRPO:     adv_norm="std",  loss_agg="seq-mean-token-mean", ratio_level="token"
    - Dr. GRPO: adv_norm="none", loss_agg="seq-mean-token-sum-norm"
    - DAPO:     clip_high=0.28,  kl_coef=0.0, loss_agg="token-mean", + dynamic group filtering
    - GSPO:     ratio_level="sequence", clip=3e-4, clip_high=4e-4
    """
    high = clip if clip_high is None else clip_high
    m = resp_mask.float()
    kl = k3_kl(new_logp, ref_logp)
    active_rows = resp_mask.any(dim=-1).float()

    if ratio_level == "sequence":
        tok_counts = m.sum(dim=-1).clamp(min=1.0)
        seq_log_ratio = ((new_logp - old_logp) * m).sum(dim=-1) / tok_counts
        ratio = torch.exp(seq_log_ratio)
        surr = torch.min(ratio * advantages, torch.clamp(ratio, 1.0 - clip, 1.0 + high) * advantages)
        seq_kl = (kl * m).sum(dim=-1) / tok_counts
        per_seq = surr - kl_coef * seq_kl
        loss = -(per_seq * active_rows).sum() / active_rows.sum().clamp(min=1.0)
        clipfrac = (((ratio < 1.0 - clip) | (ratio > 1.0 + high)).float() * active_rows).sum() / active_rows.sum().clamp(min=1.0)
    else:
        ratio = torch.exp(new_logp - old_logp)
        adv = advantages[:, None]
        surr = torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip, 1.0 + high) * adv)
        term = surr - kl_coef * kl
        if loss_agg == "token-mean":
            loss = -(term * m).sum() / m.sum().clamp(min=1.0)
        elif loss_agg == "seq-mean-token-mean":
            per_seq = (term * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
            loss = -(per_seq * active_rows).sum() / active_rows.sum().clamp(min=1.0)
        elif loss_agg == "seq-mean-token-sum-norm":
            denom = float(max_len or new_logp.size(-1))
            per_seq = (term * m).sum(dim=-1) / denom
            loss = -(per_seq * active_rows).sum() / active_rows.sum().clamp(min=1.0)
        else:
            raise ValueError(f"Unknown loss_agg: {loss_agg}")
        clipfrac = (((ratio < 1.0 - clip) | (ratio > 1.0 + high)).float() * m).sum() / m.sum().clamp(min=1.0)

    mean_kl = (kl * m).sum() / m.sum().clamp(min=1.0)
    return loss, {"kl": float(mean_kl.item()), "clipfrac": float(clipfrac.item())}
