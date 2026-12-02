"""
End-to-End Modern LLM + Post-Training Pipeline:
  Pretrain (Muon/AdamW + WSD/Cosine) -> Dual-Mode SFT (Packed / LoRA)
  -> Preference Alignment (SimPO / DPO / IPO / ORPO / KTO)
  -> RLVR (GRPO / Dr. GRPO / DAPO / GSPO / CISPO with Curriculum) -> Save Checkpoints & Eval

Runs natively on Apple Silicon (MPS), CUDA, or CPU.
"""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import torch

from data import (
    TaskItem,
    build_curriculum_dataset,
    build_packing_mask,
    build_sft_examples,
    extract_answer,
    load_jsonl_tasks,
    pack_sft_with_positions,
    verify_reward,
)
from losses import (
    compute_token_logprobs,
    dpo_loss,
    grpo_loss,
    group_advantages,
    ipo_loss,
    kto_loss,
    orpo_loss,
    sequence_logprobs,
    sft_loss,
    simpo_loss,
)
from model import ModernLLM, ModernLLMConfig, apply_lora, merge_lora, save_checkpoint
from optim import apply_lr_schedule, build_optimizer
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
# Stage 0: Base Pretraining
# ---------------------------------------------------------------------------

def run_pretrain(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    steps: int = 120,
    batch_size: int = 16,
    lr: float = 1e-3,
    optimizer_kind: str = "muon",
    lr_schedule: str = "wsd",
) -> None:
    print(f"\n[Stage 0: Base Pretrain] steps={steps}, opt={optimizer_kind}, sched={lr_schedule}, device={device}")
    corpus = [tok.encode(f"Math note: {it.think_trace}. Result is {it.gold}.<|im_end|>\n") for it in items]
    max_len = max(len(x) for x in corpus)
    opt = build_optimizer(model, kind=optimizer_kind, lr=lr, weight_decay=0.01)  # type: ignore[arg-type]
    model.train()

    for step in range(1, steps + 1):
        apply_lr_schedule(opt, step, steps, lr, schedule=lr_schedule)  # type: ignore[arg-type]
        batch = random.choices(corpus, k=batch_size)
        x = torch.full((batch_size, max_len), tok.pad_id, dtype=torch.long, device=device)
        m = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
        for i, seq in enumerate(batch):
            x[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            m[i, : len(seq)] = 1.0

        loss = sft_loss(model(x), x, m) + model.moe_aux_loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 40 == 0 or step == steps:
            print(f"  step {step:3d}/{steps} | pretrain_loss={loss.item():.4f}")


# ---------------------------------------------------------------------------
# Stage 1: Dual-Mode SFT (Packed or Padded, Full or LoRA)
# ---------------------------------------------------------------------------

def run_sft(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    steps: int = 150,
    batch_size: int = 12,
    lr: float = 5e-4,
    use_packing: bool = True,
    lora_rank: int = 0,
) -> ModernLLM:
    mode_tag = f"LoRA(r={lora_rank})" if lora_rank > 0 else "Full"
    print(f"\n[Stage 1: Dual-Mode SFT ({mode_tag}, packing={use_packing})] steps={steps}")
    if lora_rank > 0:
        trainable = apply_lora(model, rank=lora_rank, alpha=float(lora_rank * 2))
        total = sum(p.numel() for p in model.parameters())
        print(f"  LoRA trainable params: {trainable:,} / {total:,} ({trainable / total:.1%})")

    examples = build_sft_examples(tok, items, dual_mode=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()

    if use_packing:
        packed_x, packed_m, packed_pos, packed_doc = pack_sft_with_positions(
            examples, context_length=model.cfg.context_length, pad_id=tok.pad_id
        )
        n_rows = packed_x.size(0)
        for step in range(1, steps + 1):
            idx = torch.randint(0, n_rows, (min(batch_size, n_rows),))
            x, m = packed_x[idx].to(device), packed_m[idx].to(device)
            pos = packed_pos[idx].to(device)
            attn_mask = build_packing_mask(packed_doc[idx].to(device))
            loss = sft_loss(model(x, position_ids=pos, attn_mask=attn_mask), x, m) + model.moe_aux_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 50 == 0 or step == steps:
                print(f"  step {step:3d}/{steps} | sft_loss={loss.item():.4f}")
    else:
        max_len = min(model.cfg.context_length, max(len(ids) for ids, _ in examples))
        for step in range(1, steps + 1):
            batch = random.choices(examples, k=batch_size)
            x = torch.full((batch_size, max_len), tok.pad_id, dtype=torch.long, device=device)
            m = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
            for i, (ids, mask) in enumerate(batch):
                L = min(len(ids), max_len)
                x[i, :L] = torch.tensor(ids[:L], dtype=torch.long, device=device)
                m[i, :L] = torch.tensor(mask[:L], dtype=torch.float32, device=device)
            loss = sft_loss(model(x), x, m) + model.moe_aux_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 50 == 0 or step == steps:
                print(f"  step {step:3d}/{steps} | sft_loss={loss.item():.4f}")

    return merge_lora(model) if lora_rank > 0 else model


# ---------------------------------------------------------------------------
# Stage 2: Offline Preference Alignment (SimPO / DPO / IPO / ORPO / KTO)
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
    needs_ref = algo in {"dpo", "ipo", "kto"}
    ref_model = None
    if needs_ref:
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

        pi_c, c_len = sequence_logprobs(model, cx, cm)
        pi_r, r_len = sequence_logprobs(model, rx, rm)

        if needs_ref:
            assert ref_model is not None
            with torch.no_grad():
                ref_c, _ = sequence_logprobs(ref_model, cx, cm)
                ref_r, _ = sequence_logprobs(ref_model, rx, rm)
            if algo == "dpo":
                loss, c_rew, r_rew = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1, label_smoothing=0.05)
            elif algo == "ipo":
                loss, c_rew, r_rew = ipo_loss(pi_c, pi_r, ref_c, ref_r, c_len, r_len, beta=0.1)
            else:
                loss, c_rew, r_rew = kto_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1)
        elif algo == "simpo":
            loss, c_rew, r_rew = simpo_loss(pi_c, pi_r, c_len, r_len, beta=2.0, gamma=0.5)
        elif algo == "orpo":
            loss, c_rew, r_rew = orpo_loss(pi_c, pi_r, c_len, r_len, orpo_lambda=1.0)
        else:
            raise ValueError(f"Unknown pref_algo: {algo}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 20 == 0 or step == steps:
            acc = (c_rew > r_rew).float().mean().item()
            margin = (c_rew - r_rew).mean().item()
            print(f"  step {step:3d}/{steps} | loss={loss.item():.4f} | pref_acc={acc:.2f} | margin={margin:.3f}")


# ---------------------------------------------------------------------------
# Stage 3: RLVR Reasoning RL (GRPO / Dr. GRPO / DAPO / GSPO / CISPO)
# ---------------------------------------------------------------------------

def run_grpo(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    curriculum_pools: dict[int, list[TaskItem]],
    device: str,
    variant: str = "dapo",
    iterations: int = 40,
    prompts_per_iter: int = 4,
    group_size: int = 6,
    max_new_tokens: int = 48,
    mu_iterations: int = 2,
    max_resample: int = 2,
    lr: float = 5e-5,
) -> None:
    print(f"\n[Stage 3: RLVR ({variant.upper()})] iters={iterations}, G={group_size}, mu={mu_iterations}")
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    use_cispo = False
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
    elif variant == "cispo":
        adv_norm, loss_agg, ratio_level = "std", "seq-mean-token-mean", "token"
        clip, clip_high, kl_coef, filter_groups, use_cispo = 0.2, 0.28, 0.02, False, True
    else:
        raise ValueError(f"Unknown RL variant: {variant}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warm_end = max(1, iterations // 3)
    mid_end = max(warm_end + 1, (2 * iterations) // 3)

    for it in range(1, iterations + 1):
        pool = curriculum_pools[1] if it <= warm_end else (curriculum_pools[2] if it <= mid_end else curriculum_pools[3])
        total_reward, informative, total_kl, total_clip = 0.0, 0, 0.0, 0.0
        rollouts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for _ in range(prompts_per_iter):
            tries = 1 + (max_resample if filter_groups else 0)
            for _ in range(tries):
                item = random.choice(pool)
                p_ids, _ = tok.encode_chat([{"role": "user", "content": item.prompt}], add_generation_prompt=True, enable_thinking=True)
                prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device).repeat(group_size, 1)
                seqs, full_mask, _ = model.generate_with_logprobs(
                    prompt_t, max_new_tokens=max_new_tokens, eos_id=tok.eos_id, pad_id=tok.pad_id, temperature=0.9
                )
                P = prompt_t.size(1)
                texts = [tok.decode(seqs[g, P:].tolist()) for g in range(group_size)]
                rewards = torch.tensor([verify_reward(t, item.gold) for t in texts], dtype=torch.float32, device=device)

                total_reward += rewards.mean().item()
                has_spread = rewards.std(unbiased=False).item() > 1e-6
                if filter_groups and not has_spread:
                    continue
                informative += int(has_spread)
                adv = group_advantages(rewards, group_size, scale=adv_norm)  # type: ignore[arg-type]
                with torch.no_grad():
                    old_logp, resp_mask = compute_token_logprobs(model, seqs, full_mask)
                    ref_logp, _ = compute_token_logprobs(ref_model, seqs, full_mask)
                rollouts.append((seqs, full_mask, resp_mask, old_logp, ref_logp, adv))
                break

        if rollouts:
            model.train()
            for _ in range(mu_iterations):
                opt.zero_grad(set_to_none=True)
                for seqs, full_mask, resp_mask, old_logp, ref_logp, adv in rollouts:
                    new_logp, _ = compute_token_logprobs(model, seqs, full_mask)
                    loss, stats = grpo_loss(
                        new_logp, old_logp, ref_logp, adv, resp_mask,
                        clip=clip, clip_high=clip_high, kl_coef=kl_coef,
                        loss_agg=loss_agg, ratio_level=ratio_level, use_cispo=use_cispo, max_len=max_new_tokens,  # type: ignore[arg-type]
                    )
                    (loss / len(rollouts)).backward()
                    total_kl += stats["kl"] / (len(rollouts) * mu_iterations)
                    total_clip += stats["clipfrac"] / (len(rollouts) * mu_iterations)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        if it % 10 == 0 or it == iterations:
            print(
                f"  iter {it:3d}/{iterations} (L{pool[0].level}) | "
                f"reward={total_reward / max(prompts_per_iter, 1):.3f} | "
                f"informative={informative}/{prompts_per_iter} | kl={total_kl:.4f} | clip={total_clip:.3f}"
            )


@torch.no_grad()
def evaluate(model: ModernLLM, tok: ByteChatTokenizer, eval_items: list[TaskItem], device: str, label: str) -> float:
    model.eval()
    correct, formatted = 0, 0
    for it in eval_items:
        p_ids, _ = tok.encode_chat([{"role": "user", "content": it.prompt}], add_generation_prompt=True, enable_thinking=True)
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        seqs, _, _ = model.generate_with_logprobs(
            prompt_t, max_new_tokens=56, eos_id=tok.eos_id, pad_id=tok.pad_id, greedy=True
        )
        out = tok.decode(seqs[0, len(p_ids) :].tolist())
        if extract_answer(out) == it.gold:
            correct += 1
        if "<answer>" in out and "</answer>" in out:
            formatted += 1
    acc = correct / len(eval_items)
    print(f"[Eval: {label:10s}] greedy_acc={acc:.2%} ({correct}/{len(eval_items)}) | format_rate={formatted / len(eval_items):.2%}")
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Modern LLM Post-Training End-to-End Lab")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--optimizer", default="muon", choices=["adamw", "muon"])
    parser.add_argument("--lr_schedule", default="wsd", choices=["cosine", "wsd"])
    parser.add_argument("--lora_rank", type=int, default=0, help=">0 enables LoRA during SFT")
    parser.add_argument("--no_packing", action="store_true")
    parser.add_argument("--n_experts", type=int, default=0, help=">0 enables Sparse MoE")
    parser.add_argument("--pref_algo", default="simpo", choices=["simpo", "dpo", "ipo", "orpo", "kto"])
    parser.add_argument("--rl_variant", default="dapo", choices=["grpo", "dr_grpo", "dapo", "gspo", "cispo"])
    parser.add_argument("--jsonl_path", default="", help="Optional external JSONL dataset path")
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    cfg = ModernLLMConfig(
        vocab_size=tok.vocab_size, context_length=192, n_embed=192, n_head=6, n_kv_head=2, n_layers=4, n_experts=args.n_experts
    )
    model = ModernLLM(cfg).to(device)
    print(f"Initialized ModernLLM ({sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params) on device={device}")

    if args.jsonl_path:
        all_items = load_jsonl_tasks(args.jsonl_path)
        split = int(len(all_items) * 0.85)
        train_items, eval_items = all_items[:split], all_items[split:]
        curriculum = {1: train_items, 2: train_items, 3: train_items}
    else:
        levels = build_curriculum_dataset(n_per_level=160, seed=args.seed)
        train_items = levels[1][:130] + levels[2][:130] + levels[3][:130]
        eval_items = levels[1][130:] + levels[2][130:] + levels[3][130:]
        curriculum = {1: levels[1][:130], 2: levels[2][:130], 3: levels[3][:130]}

    ckpt_dir = Path(args.ckpt_dir)
    run_pretrain(model, tok, train_items, device=device, optimizer_kind=args.optimizer, lr_schedule=args.lr_schedule)
    save_checkpoint(model, ckpt_dir / "base.pt", stage="base")
    evaluate(model, tok, eval_items, device, "Base")

    model = run_sft(
        model, tok, train_items, device=device, use_packing=(not args.no_packing), lora_rank=args.lora_rank
    )
    sft_name = "sft_lora.pt" if args.lora_rank > 0 else "sft.pt"
    save_checkpoint(model, ckpt_dir / sft_name, stage=sft_name.removesuffix(".pt"))
    evaluate(model, tok, eval_items, device, sft_name.removesuffix(".pt").upper())

    run_preference_alignment(model, tok, train_items, device=device, algo=args.pref_algo)
    save_checkpoint(model, ckpt_dir / f"{args.pref_algo}.pt", stage=args.pref_algo)
    evaluate(model, tok, eval_items, device, args.pref_algo.upper())

    run_grpo(model, tok, curriculum, device=device, variant=args.rl_variant)
    save_checkpoint(model, ckpt_dir / f"{args.rl_variant}.pt", stage=args.rl_variant)
    evaluate(model, tok, eval_items, device, args.rl_variant.upper())


if __name__ == "__main__":
    main()
