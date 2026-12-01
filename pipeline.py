"""
End-to-End Modern LLM + Post-Training Pipeline (Pretrain -> Dual-Mode SFT -> SimPO/DPO -> GRPO/DAPO/Dr.GRPO/GSPO -> Eval).
Runs natively on Apple Silicon (MPS), CUDA, or CPU with zero external dataset downloads required for the smoke/learning loop.
"""

from __future__ import annotations

import argparse
import copy
import random
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from losses import (
    dpo_loss,
    grpo_loss,
    group_advantages,
    sequence_logprobs,
    sft_loss,
    simpo_loss,
    compute_token_logprobs,
)
from model import ModernLLM, ModernLLMConfig
from tokenizer_chat import ByteChatTokenizer


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Verifiable Arithmetic + Dual-Mode Reasoning Data & Reward Verifier
# ---------------------------------------------------------------------------

@dataclass
class TaskItem:
    prompt: str
    gold: int
    think_trace: str


def build_synthetic_dataset(n: int = 400, seed: int = 42) -> list[TaskItem]:
    rng = random.Random(seed)
    items: list[TaskItem] = []
    for _ in range(n):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        op = rng.choice(["+", "-"])
        if op == "-":
            a, b = max(a, b), min(a, b)
            ans = a - b
            trace = f"{a} - {b} = {ans}"
        else:
            ans = a + b
            trace = f"{a} + {b} = {ans}"
        items.append(TaskItem(prompt=f"Compute: {a} {op} {b}", gold=ans, think_trace=trace))
    return items


_ANSWER_RE = re.compile(r"<answer>\s*(-?\d+)\s*</answer>")


def extract_answer(text: str) -> int | None:
    matches = _ANSWER_RE.findall(text)
    if len(matches) != 1:
        return None
    try:
        return int(matches[0])
    except ValueError:
        return None


def verify_reward(text: str, gold: int) -> float:
    """Correctness-dominant RLVR reward + small bounded format bonus to prevent reward hacking."""
    pred = extract_answer(text)
    r = 1.0 if (pred is not None and pred == gold) else 0.0
    if text.count("<answer>") == 1 and text.count("</answer>") == 1:
        r += 0.2
    if text.count("</think>") == 1:
        r += 0.1
    return min(r, 1.3)


# ---------------------------------------------------------------------------
# Stage 0: Base Pretraining (Next-Token Prediction on Domain Corpus)
# ---------------------------------------------------------------------------

def run_pretrain(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    steps: int = 120,
    batch_size: int = 16,
    lr: float = 1e-3,
) -> None:
    print(f"\n[Stage 0: Base Pretrain] steps={steps}, device={device}")
    corpus = [
        tok.encode(f"Math note: {it.think_trace}. Result is {it.gold}.<|im_end|>\n")
        for it in items
    ]
    max_len = max(len(x) for x in corpus)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    for step in range(1, steps + 1):
        batch = random.choices(corpus, k=batch_size)
        x = torch.full((batch_size, max_len), tok.pad_id, dtype=torch.long, device=device)
        m = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
        for i, seq in enumerate(batch):
            x[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            m[i, : len(seq)] = 1.0

        logits = model(x)
        loss = sft_loss(logits, x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 40 == 0 or step == steps:
            print(f"  step {step:3d}/{steps} | pretrain_loss={loss.item():.4f}")


# ---------------------------------------------------------------------------
# Stage 1: Dual-Mode SFT (Prompt-Masked CE, /think & /no_think)
# ---------------------------------------------------------------------------

def run_sft(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    steps: int = 150,
    batch_size: int = 16,
    lr: float = 5e-4,
) -> None:
    print(f"\n[Stage 1: Dual-Mode SFT] steps={steps} (Prompt-Masked CE)")
    examples: list[tuple[list[int], list[int]]] = []
    for idx, it in enumerate(items):
        if idx % 2 == 0:
            # Thinking mode
            ans_str = f"<think>{it.think_trace}</think><answer>{it.gold}</answer>"
        else:
            # No-think mode (SmolLM3 / Qwen3 / MiniMind-3 style)
            ans_str = f"<think></think><answer>{it.gold}</answer>"
        ids, mask = tok.encode_chat([
            {"role": "user", "content": it.prompt},
            {"role": "assistant", "content": ans_str},
        ])
        examples.append((ids, mask))

    max_len = min(model.cfg.context_length, max(len(ids) for ids, _ in examples))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    for step in range(1, steps + 1):
        batch = random.choices(examples, k=batch_size)
        x = torch.full((batch_size, max_len), tok.pad_id, dtype=torch.long, device=device)
        m = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
        for i, (ids, mask) in enumerate(batch):
            L = min(len(ids), max_len)
            x[i, :L] = torch.tensor(ids[:L], dtype=torch.long, device=device)
            m[i, :L] = torch.tensor(mask[:L], dtype=torch.float32, device=device)

        logits = model(x)
        loss = sft_loss(logits, x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0 or step == steps:
            print(f"  step {step:3d}/{steps} | sft_loss={loss.item():.4f}")


# ---------------------------------------------------------------------------
# Stage 2: Offline Preference Alignment (SimPO / DPO)
# ---------------------------------------------------------------------------

def run_preference_alignment(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    algo: str = "simpo",
    steps: int = 80,
    batch_size: int = 12,
    lr: float = 1e-4,
) -> None:
    print(f"\n[Stage 2: Preference Alignment ({algo.upper()})] steps={steps}")
    ref_model = None
    if algo == "dpo":
        ref_model = copy.deepcopy(model).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    pairs: list[tuple[list[int], list[int], list[int], list[int]]] = []
    for it in items:
        wrong = it.gold + random.choice([-10, -1, 1, 10])
        c_ids, c_mask = tok.encode_chat([
            {"role": "user", "content": it.prompt},
            {"role": "assistant", "content": f"<think>{it.think_trace}</think><answer>{it.gold}</answer>"},
        ])
        r_ids, r_mask = tok.encode_chat([
            {"role": "user", "content": it.prompt},
            {"role": "assistant", "content": f"<think>{it.think_trace}</think><answer>{wrong}</answer>"},
        ])
        pairs.append((c_ids, c_mask, r_ids, r_mask))

    max_len = min(model.cfg.context_length, max(max(len(p[0]), len(p[2])) for p in pairs))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()

    def pack_batch(seqs_masks: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(seqs_masks)
        x = torch.full((B, max_len), tok.pad_id, dtype=torch.long, device=device)
        m = torch.zeros((B, max_len), dtype=torch.bool, device=device)
        for i, (ids, mask) in enumerate(seqs_masks):
            L = min(len(ids), max_len)
            x[i, :L] = torch.tensor(ids[:L], dtype=torch.long, device=device)
            m[i, :L] = torch.tensor(mask[:L], dtype=torch.bool, device=device)
        return x, m

    for step in range(1, steps + 1):
        batch = random.choices(pairs, k=batch_size)
        cx, cm = pack_batch([(p[0], p[1]) for p in batch])
        rx, rm = pack_batch([(p[2], p[3]) for p in batch])

        pi_c_logp, c_len = sequence_logprobs(model, cx, cm)
        pi_r_logp, r_len = sequence_logprobs(model, rx, rm)

        if algo == "dpo":
            assert ref_model is not None
            with torch.no_grad():
                ref_c_logp, _ = sequence_logprobs(ref_model, cx, cm)
                ref_r_logp, _ = sequence_logprobs(ref_model, rx, rm)
            loss, c_rew, r_rew = dpo_loss(pi_c_logp, pi_r_logp, ref_c_logp, ref_r_logp, beta=0.1, label_smoothing=0.05)
        else:
            loss, c_rew, r_rew = simpo_loss(pi_c_logp, pi_r_logp, c_len, r_len, beta=2.0, gamma=0.5)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 20 == 0 or step == steps:
            acc = (c_rew > r_rew).float().mean().item()
            margin = (c_rew - r_rew).mean().item()
            print(f"  step {step:3d}/{steps} | loss={loss.item():.4f} | pref_acc={acc:.2f} | margin={margin:.3f}")


# ---------------------------------------------------------------------------
# Stage 3: RLVR Reasoning RL (GRPO / Dr. GRPO / DAPO / GSPO)
# ---------------------------------------------------------------------------

def run_grpo(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    variant: str = "dapo",
    iterations: int = 40,
    prompts_per_iter: int = 4,
    group_size: int = 6,
    max_new_tokens: int = 48,
    lr: float = 5e-5,
) -> None:
    print(f"\n[Stage 3: RLVR ({variant.upper()})] iters={iterations}, G={group_size}")
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Select industrial variant hyperparameters
    if variant == "grpo":
        adv_norm, loss_agg, ratio_level = "std", "seq-mean-token-mean", "token"
        clip, clip_high, kl_coef, filter_groups = 0.2, None, 0.04, False
    elif variant == "dr_grpo":
        adv_norm, loss_agg, ratio_level = "none", "seq-mean-token-sum-norm", "token"
        clip, clip_high, kl_coef, filter_groups = 0.2, None, 0.02, False
    elif variant == "dapo":
        adv_norm, loss_agg, ratio_level = "std", "token-mean", "token"
        clip, clip_high, kl_coef, filter_groups = 0.2, 0.28, 0.0, True
    elif variant == "gspo":
        adv_norm, loss_agg, ratio_level = "std", "token-mean", "sequence"
        clip, clip_high, kl_coef, filter_groups = 3e-4, 4e-4, 0.02, False
    else:
        raise ValueError(f"Unknown RL variant: {variant}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    for it in range(1, iterations + 1):
        batch_items = random.choices(items, k=prompts_per_iter)
        opt.zero_grad(set_to_none=True)

        total_reward, informative, total_kl = 0.0, 0, 0.0
        used_groups = 0

        for item in batch_items:
            p_ids, _ = tok.encode_chat(
                [{"role": "user", "content": item.prompt}],
                add_generation_prompt=True,
                enable_thinking=True,
            )
            prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device).repeat(group_size, 1)

            # Rollout G completions with KV cache (equal prompt length P -> zero padding overhead)
            seqs, full_mask, _ = model.generate_with_logprobs(
                prompt_t,
                max_new_tokens=max_new_tokens,
                eos_id=tok.eos_id,
                pad_id=tok.pad_id,
                temperature=0.9,
            )
            P = prompt_t.size(1)
            texts = [tok.decode(seqs[g, P:].tolist()) for g in range(group_size)]
            rewards = torch.tensor([verify_reward(t, item.gold) for t in texts], dtype=torch.float32, device=device)

            total_reward += rewards.mean().item()
            has_spread = rewards.std(unbiased=False).item() > 1e-6
            informative += int(has_spread)
            if filter_groups and not has_spread:
                continue  # DAPO dynamic sampling: skip zero-variance groups

            adv = group_advantages(rewards, group_size, scale=adv_norm)  # type: ignore[arg-type]

            with torch.no_grad():
                old_logp, resp_mask = compute_token_logprobs(model, seqs, full_mask)
                ref_logp, _ = compute_token_logprobs(ref_model, seqs, full_mask)

            model.train()
            new_logp, _ = compute_token_logprobs(model, seqs, full_mask)
            loss, stats = grpo_loss(
                new_logp,
                old_logp,
                ref_logp,
                adv,
                resp_mask,
                clip=clip,
                clip_high=clip_high,
                kl_coef=kl_coef,
                loss_agg=loss_agg,  # type: ignore[arg-type]
                ratio_level=ratio_level,  # type: ignore[arg-type]
                max_len=max_new_tokens,
            )
            (loss / prompts_per_iter).backward()
            total_kl += stats["kl"]
            used_groups += 1

        if used_groups > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if it % 10 == 0 or it == iterations:
            mean_r = total_reward / prompts_per_iter
            inf_frac = informative / prompts_per_iter
            mean_kl = total_kl / max(used_groups, 1)
            print(f"  iter {it:3d}/{iterations} | reward={mean_r:.3f} | informative={inf_frac:.2f} | kl={mean_kl:.4f}")


# ---------------------------------------------------------------------------
# Cross-Stage Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: ModernLLM, tok: ByteChatTokenizer, eval_items: list[TaskItem], device: str, label: str) -> float:
    model.eval()
    correct = 0
    formatted = 0
    for it in eval_items:
        p_ids, _ = tok.encode_chat(
            [{"role": "user", "content": it.prompt}],
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        seqs, _, _ = model.generate_with_logprobs(
            prompt_t, max_new_tokens=48, eos_id=tok.eos_id, pad_id=tok.pad_id, greedy=True
        )
        out = tok.decode(seqs[0, len(p_ids) :].tolist())
        if extract_answer(out) == it.gold:
            correct += 1
        if "<answer>" in out and "</answer>" in out:
            formatted += 1
    acc = correct / len(eval_items)
    fmt = formatted / len(eval_items)
    print(f"[Eval: {label:10s}] greedy_acc={acc:.2%} ({correct}/{len(eval_items)}) | format_rate={fmt:.2%}")
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Modern LLM Post-Training End-to-End Lab")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--pref_algo", default="simpo", choices=["simpo", "dpo"])
    parser.add_argument("--rl_variant", default="dapo", choices=["grpo", "dr_grpo", "dapo", "gspo"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    cfg = ModernLLMConfig(vocab_size=tok.vocab_size, context_length=192, n_embed=192, n_head=6, n_kv_head=2, n_layers=4)
    model = ModernLLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Initialized ModernLLM ({n_params:.2f}M params) on device={device}")

    all_items = build_synthetic_dataset(n=450, seed=args.seed)
    train_items, eval_items = all_items[:400], all_items[400:]

    run_pretrain(model, tok, train_items, device=device)
    evaluate(model, tok, eval_items, device, "Base")

    run_sft(model, tok, train_items, device=device)
    evaluate(model, tok, eval_items, device, "SFT")

    run_preference_alignment(model, tok, train_items, device=device, algo=args.pref_algo)
    evaluate(model, tok, eval_items, device, args.pref_algo.upper())

    run_grpo(model, tok, train_items, device=device, variant=args.rl_variant)
    evaluate(model, tok, eval_items, device, args.rl_variant.upper())


if __name__ == "__main__":
    main()
