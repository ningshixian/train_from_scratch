"""
Week 1/2 Stage: Bradley-Terry Reward Model + Classic RLHF PPO (GAE + Clipped Policy/Value Loss).
Supports both --reward_source rm (trained RewardModel) and --reward_source verifier (RLVR).
"""

from __future__ import annotations

import argparse
import copy
import random

import torch

from data import TaskItem, build_curriculum_dataset, verify_reward
from losses import (
    bradley_terry_loss,
    compute_gae,
    compute_token_logprobs,
    k3_kl,
    ppo_losses,
    whiten,
)
from model import ActorCritic, ModernLLM, ModernLLMConfig, RewardModel, load_checkpoint, save_checkpoint
from tokenizer_chat import ByteChatTokenizer


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_reward_model(
    sft_model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    steps: int = 80,
    batch_size: int = 12,
    lr: float = 2e-4,
) -> RewardModel:
    print(f"\n[Reward Model] Bradley-Terry pairwise training | steps={steps}")
    rm = RewardModel(copy.deepcopy(sft_model)).to(device)
    pairs: list[tuple[list[int], list[int]]] = []
    for it in items:
        wrong = it.gold + random.choice([-10, -2, -1, 1, 2, 10])
        c_ids, _ = tok.encode_chat([
            {"role": "user", "content": it.prompt},
            {"role": "assistant", "content": f"<think>{it.think_trace}</think><answer>{it.gold}</answer>"},
        ])
        r_ids, _ = tok.encode_chat([
            {"role": "user", "content": it.prompt},
            {"role": "assistant", "content": f"<think>{it.think_trace}</think><answer>{wrong}</answer>"},
        ])
        pairs.append((c_ids, r_ids))

    max_len = min(sft_model.cfg.context_length, max(max(len(c), len(r)) for c, r in pairs))
    opt = torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=0.01)

    def pack(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.full((len(seqs), max_len), tok.pad_id, dtype=torch.long, device=device)
        lens = torch.zeros(len(seqs), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            L = min(len(s), max_len)
            x[i, :L] = torch.tensor(s[:L], dtype=torch.long, device=device)
            lens[i] = L
        return x, lens

    rm.train()
    for step in range(1, steps + 1):
        batch = random.choices(pairs, k=batch_size)
        cx, clens = pack([b[0] for b in batch])
        rx, rlens = pack([b[1] for b in batch])
        rc = rm(cx, clens)
        rr = rm(rx, rlens)
        loss = bradley_terry_loss(rc, rr)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()

        if step % 20 == 0 or step == steps:
            acc = (rc > rr).float().mean().item()
            print(f"  step {step:3d}/{steps} | bt_loss={loss.item():.4f} | pref_acc={acc:.2f}")
    return rm


def run_ppo(
    sft_model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    reward_source: str = "rm",
    rm: RewardModel | None = None,
    iterations: int = 30,
    batch_prompts: int = 6,
    ppo_epochs: int = 2,
    max_new_tokens: int = 48,
    kl_coef: float = 0.04,
    lr: float = 5e-5,
) -> ModernLLM:
    print(f"\n[PPO] reward_source={reward_source} | iters={iterations}, ppo_epochs={ppo_epochs}")
    ref_model = copy.deepcopy(sft_model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    ac = ActorCritic(copy.deepcopy(sft_model)).to(device)
    opt = torch.optim.AdamW(ac.parameters(), lr=lr, weight_decay=0.0)

    for it in range(1, iterations + 1):
        batch_items = random.choices(items, k=batch_prompts)
        prompt_seqs = [
            tok.encode_chat([{"role": "user", "content": item.prompt}], add_generation_prompt=True)[0]
            for item in batch_items
        ]
        # Length-bucket by running each prompt's rollout cleanly (P varies slightly across digits)
        rollouts = []
        mean_rew = 0.0
        for item, p_ids in zip(batch_items, prompt_seqs):
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            seqs, full_mask, _ = ac.backbone.generate_with_logprobs(
                p_t, max_new_tokens=max_new_tokens, eos_id=tok.eos_id, pad_id=tok.pad_id, temperature=0.9
            )
            P = len(p_ids)
            text = tok.decode(seqs[0, P:].tolist())
            with torch.no_grad():
                old_logp, resp_mask = compute_token_logprobs(ac, seqs, full_mask)
                ref_logp, _ = compute_token_logprobs(ref_model, seqs, full_mask)
                _, vals = ac(seqs)
                v_cur = vals[:, :-1]
                v_nxt = vals[:, 1:]

                if reward_source == "rm" and rm is not None:
                    seq_len = torch.tensor([int(P + full_mask[0, P:].sum().item())], device=device)
                    r_scalar = float(rm(seqs, seq_len).item())
                else:
                    r_scalar = verify_reward(text, item.gold)
                mean_rew += r_scalar

                # Per-action reward = -kl_coef * kl + terminal task reward on last response token
                kl = k3_kl(old_logp, ref_logp)
                rewards = -kl_coef * kl * resp_mask.float()
                last_idx = int(resp_mask[0].nonzero(as_tuple=False)[-1].item()) if resp_mask[0].any() else 0
                rewards[0, last_idx] += r_scalar

                adv, ret = compute_gae(rewards, v_cur, v_nxt, resp_mask)
                adv = whiten(adv, resp_mask)
            rollouts.append((seqs, full_mask, resp_mask, old_logp, v_cur, adv, ret))

        ac.train()
        agg_loss, agg_clip = 0.0, 0.0
        for _ in range(ppo_epochs):
            opt.zero_grad(set_to_none=True)
            for seqs, full_mask, resp_mask, old_logp, old_v, adv, ret in rollouts:
                _, new_vals = ac(seqs)
                new_logp, _ = compute_token_logprobs(ac, seqs, full_mask)
                loss, stats = ppo_losses(
                    new_logp, old_logp, adv, new_vals[:, :-1], old_v, ret, resp_mask
                )
                (loss / len(rollouts)).backward()
                agg_loss += loss.item() / (ppo_epochs * len(rollouts))
                agg_clip += stats["clipfrac"] / (ppo_epochs * len(rollouts))
            torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
            opt.step()

        if it % 10 == 0 or it == iterations:
            print(f"  iter {it:3d}/{iterations} | reward={mean_rew / batch_prompts:.3f} | loss={agg_loss:.4f} | clipfrac={agg_clip:.3f}")

    return ac.backbone


def main() -> None:
    parser = argparse.ArgumentParser(description="Reward Model + PPO Stage")
    parser.add_argument("--sft_ckpt", default="checkpoints/sft.pt")
    parser.add_argument("--out_ckpt", default="checkpoints/ppo.pt")
    parser.add_argument("--reward_source", default="rm", choices=["rm", "verifier"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()

    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    levels = build_curriculum_dataset(n_per_level=150, seed=42)
    items = levels[1] + levels[2]

    try:
        sft_model, _ = load_checkpoint(args.sft_ckpt, device=device)
        print(f"Loaded SFT checkpoint from {args.sft_ckpt}")
    except FileNotFoundError:
        print(f"{args.sft_ckpt} not found; initializing fresh demo model (run pipeline.py first for trained SFT).")
        sft_model = ModernLLM(ModernLLMConfig(vocab_size=tok.vocab_size, context_length=192)).to(device)

    rm = train_reward_model(sft_model, tok, items, device=device) if args.reward_source == "rm" else None
    ppo_model = run_ppo(sft_model, tok, items, device=device, reward_source=args.reward_source, rm=rm, iterations=args.iterations)
    save_checkpoint(ppo_model, args.out_ckpt, stage="ppo")
    print(f"Saved PPO checkpoint -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
