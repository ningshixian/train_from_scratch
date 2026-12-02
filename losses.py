"""
Industrial Post-Training Losses (Pure PyTorch, fp32 log-prob hygiene):
1. SFT: Prompt-masked next-token Cross-Entropy
2. Preference Alignment: DPO, IPO, SimPO, ORPO, KTO
3. Reward Modeling: Bradley-Terry pairwise loss
4. Classic RLHF: PPO (GAE + clipped policy/value loss)
5. RLVR / Reasoning RL: GRPO, Dr. GRPO, DAPO, GSPO, CISPO + Schulman k3 KL
6. Knowledge Distillation: Teacher-Student KL + Ground-Truth CE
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
    out = model(sequences)
    logits = (out[0] if isinstance(out, tuple) else out)[:, :-1, :].float() / max(temperature, 1e-6)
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


# ---------------------------------------------------------------------------
# Offline Preference Alignment (DPO / IPO / SimPO / ORPO / KTO)
# ---------------------------------------------------------------------------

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


def ipo_loss(
    pi_chosen_logp: torch.Tensor,
    pi_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    chosen_len: torch.Tensor,
    rejected_len: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """IPO: regresses per-token log-ratio margin to fixed target 1/(2*beta) to prevent overfitting."""
    nc, nr = chosen_len.clamp(min=1.0), rejected_len.clamp(min=1.0)
    h = (pi_chosen_logp / nc - pi_rejected_logp / nr) - (ref_chosen_logp / nc - ref_rejected_logp / nr)
    loss = ((h - 1.0 / (2.0 * beta)) ** 2).mean()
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
    """Reference-free SimPO: length-normalized average log-prob + target margin gamma."""
    chosen_rew = beta * pi_chosen_logp / chosen_len.clamp(min=1.0)
    rejected_rew = beta * pi_rejected_logp / rejected_len.clamp(min=1.0)
    loss = -F.logsigmoid(chosen_rew - rejected_rew - gamma).mean()
    return loss, chosen_rew.detach(), rejected_rew.detach()


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(max=-1e-6)
    return torch.where(x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def orpo_loss(
    pi_chosen_logp: torch.Tensor,
    pi_rejected_logp: torch.Tensor,
    chosen_len: torch.Tensor,
    rejected_len: torch.Tensor,
    orpo_lambda: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference-free ORPO: combines SFT NLL(chosen) + odds-ratio preference loss in one stage."""
    c_mean = pi_chosen_logp / chosen_len.clamp(min=1.0)
    r_mean = pi_rejected_logp / rejected_len.clamp(min=1.0)
    log_odds = (c_mean - _log1mexp(c_mean)) - (r_mean - _log1mexp(r_mean))
    loss = -c_mean.mean() + orpo_lambda * (-F.logsigmoid(log_odds).mean())
    return loss, c_mean.detach(), r_mean.detach()


def kto_loss(
    pi_chosen_logp: torch.Tensor,
    pi_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KTO (Kahneman-Tversky Optimization) with detached batch KL baseline."""
    c_ratio = pi_chosen_logp - ref_chosen_logp
    r_ratio = pi_rejected_logp - ref_rejected_logp
    kl = torch.cat([c_ratio, r_ratio]).mean().clamp(min=0.0).detach()
    loss = (1.0 - torch.sigmoid(beta * (c_ratio - kl))).mean() + (1.0 - torch.sigmoid(beta * (kl - r_ratio))).mean()
    return loss, (beta * c_ratio).detach(), (beta * r_ratio).detach()


# ---------------------------------------------------------------------------
# Classic RLHF: PPO (GAE + Clipped Policy & Value Losses)
# ---------------------------------------------------------------------------

def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    values_next: torch.Tensor,
    resp_mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation over response action steps (B, L)."""
    B, L = rewards.shape
    adv = torch.zeros_like(rewards)
    lastgae = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    m = resp_mask.float()
    for t in reversed(range(L)):
        nonterminal = m[:, t + 1] if t + 1 < L else torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
        delta = rewards[:, t] + gamma * values_next[:, t] * nonterminal - values[:, t]
        lastgae = delta + gamma * lam * nonterminal * lastgae
        adv[:, t] = lastgae
    returns = adv + values
    return adv * m, returns * m


def whiten(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.float()
    denom = m.sum().clamp(min=1.0)
    mean = (x * m).sum() / denom
    var = (((x - mean) ** 2) * m).sum() / denom
    return ((x - mean) / (var.sqrt() + 1e-8)) * m


def ppo_losses(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    new_values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    mask: torch.Tensor,
    clip: float = 0.2,
    vf_coef: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    m = mask.float()
    denom = m.sum().clamp(min=1.0)
    ratio = torch.exp(new_logp - old_logp)
    surr = torch.min(ratio * advantages, torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages)
    policy_loss = -(surr * m).sum() / denom

    v_clip = old_values + torch.clamp(new_values - old_values, -clip, clip)
    vf_loss = 0.5 * (torch.max((new_values - returns) ** 2, (v_clip - returns) ** 2) * m).sum() / denom
    clipfrac = ((((ratio - 1.0).abs() > clip).float()) * m).sum() / denom
    return policy_loss + vf_coef * vf_loss, {
        "policy_loss": float(policy_loss.item()),
        "vf_loss": float(vf_loss.item()),
        "clipfrac": float(clipfrac.item()),
    }


# ---------------------------------------------------------------------------
# RLVR / Reasoning RL (GRPO / Dr. GRPO / DAPO / GSPO / CISPO)
# ---------------------------------------------------------------------------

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
    use_cispo: bool = False,
    max_len: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Unified GRPO / Dr. GRPO / DAPO / GSPO / CISPO objective:
    - GRPO:     adv_norm="std",  loss_agg="seq-mean-token-mean", ratio_level="token"
    - Dr. GRPO: adv_norm="none", loss_agg="seq-mean-token-sum-norm"
    - DAPO:     clip_high=0.28,  kl_coef=0.0, loss_agg="token-mean", + dynamic group filtering
    - GSPO:     ratio_level="sequence", clip=3e-4, clip_high=4e-4
    - CISPO:    use_cispo=True (clipped detached IS weight * advantage * new_logp, MiniMind-3 style)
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
        if use_cispo:
            # MiniMind-3 CISPO: clip importance weight from above & detach, multiply by logp
            clamped_w = torch.clamp(ratio, max=1.0 + high).detach()
            surr = clamped_w * adv * new_logp
            clipfrac = ((ratio > 1.0 + high).float() * m).sum() / m.sum().clamp(min=1.0)
        else:
            surr = torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip, 1.0 + high) * adv)
            clipfrac = (((ratio < 1.0 - clip) | (ratio > 1.0 + high)).float() * m).sum() / m.sum().clamp(min=1.0)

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

    mean_kl = (kl * m).sum() / m.sum().clamp(min=1.0)
    return loss, {"kl": float(mean_kl.item()), "clipfrac": float(clipfrac.item())}


# ---------------------------------------------------------------------------
# Knowledge Distillation (Week 2/3: MiniMind-3 style Teacher -> Student)
# ---------------------------------------------------------------------------

def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    tokens: torch.Tensor,
    loss_mask: torch.Tensor,
    alpha: float = 0.3,
    temperature: float = 1.5,
    jsd_beta: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Masked Knowledge Distillation: alpha * CE(student, labels) + (1 - alpha) * T^2 * JSD_beta.
    jsd_beta=0.0 -> Forward KL(teacher||student); jsd_beta=1.0 -> Reverse KL(student||teacher);
    0 < jsd_beta < 1 -> Generalized JSD. Operates strictly on assistant tokens (loss_mask == 1).
    """
    s_shift = student_logits[:, :-1, :].float()
    t_shift = teacher_logits[:, :-1, :].float()
    targets = tokens[:, 1:].long()
    mask = loss_mask[:, 1:].float()
    denom = mask.sum().clamp(min=1.0)

    ce = F.cross_entropy(s_shift.reshape(-1, s_shift.size(-1)), targets.reshape(-1), reduction="none").view_as(targets)
    ce_val = (ce * mask).sum() / denom

    s_logp = F.log_softmax(s_shift / temperature, dim=-1)
    t_logp = F.log_softmax(t_shift.detach() / temperature, dim=-1)
    s_prob = s_logp.exp()
    t_prob = t_logp.exp()
    if jsd_beta <= 0.0:
        kl_tok = (t_prob * (t_logp - s_logp)).sum(dim=-1)
    elif jsd_beta >= 1.0:
        kl_tok = (s_prob * (s_logp - t_logp)).sum(dim=-1)
    else:
        m_logp = (jsd_beta * s_prob + (1.0 - jsd_beta) * t_prob).clamp_min(1e-8).log()
        kl_tok = jsd_beta * (s_prob * (s_logp - m_logp)).sum(dim=-1) + (1.0 - jsd_beta) * (t_prob * (t_logp - m_logp)).sum(dim=-1)
    kl_val = (temperature ** 2) * (kl_tok * mask).sum() / denom

    total = alpha * ce_val + (1.0 - alpha) * kl_val
    return total, {"ce": float(ce_val.item()), "kl": float(kl_val.item())}
