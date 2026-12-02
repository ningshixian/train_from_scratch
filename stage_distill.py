"""
Week 2/3 Stage: Teacher -> Student Knowledge Distillation (MiniMind-3 style).
Trains (or loads) a higher-capacity Teacher model on reasoning SFT traces, then distills
its token probability distribution into a smaller Student model using masked KL + CE.
"""

from __future__ import annotations

import argparse
import random

import torch

from data import build_curriculum_dataset, build_sft_examples, pack_sft_examples
from losses import distillation_loss, sft_loss
from model import ModernLLM, ModernLLMConfig, load_checkpoint, save_checkpoint
from tokenizer_chat import ByteChatTokenizer


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_distillation(
    teacher: ModernLLM,
    student: ModernLLM,
    tokens: torch.Tensor,
    masks: torch.Tensor,
    device: str,
    steps: int = 120,
    batch_size: int = 8,
    alpha: float = 0.3,
    temperature: float = 1.5,
    jsd_beta: float = 0.0,
    lr: float = 5e-4,
) -> ModernLLM:
    print(f"\n[Distillation] alpha={alpha}, T={temperature}, jsd_beta={jsd_beta}, steps={steps}")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    student.train()
    n_rows = tokens.size(0)

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_rows, (batch_size,))
        x = tokens[idx].to(device)
        m = masks[idx].to(device)

        with torch.no_grad():
            t_logits = teacher(x)
        s_logits = student(x)
        loss, stats = distillation_loss(s_logits, t_logits, x, m, alpha=alpha, temperature=temperature, jsd_beta=jsd_beta)
        loss = loss + student.moe_aux_loss()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        if step % 30 == 0 or step == steps:
            print(f"  step {step:3d}/{steps} | total={loss.item():.4f} | ce={stats['ce']:.4f} | kl={stats['kl']:.4f}")
    return student


def main() -> None:
    parser = argparse.ArgumentParser(description="Knowledge Distillation Stage")
    parser.add_argument("--teacher_ckpt", default="")
    parser.add_argument("--student_ckpt", default="checkpoints/sft.pt")
    parser.add_argument("--out_ckpt", default="checkpoints/distill.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--jsd_beta", type=float, default=0.0, help="0=Forward KL, 1=Reverse KL, 0.5=JSD")
    args = parser.parse_args()

    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    levels = build_curriculum_dataset(n_per_level=160, seed=42)
    items = levels[1] + levels[2] + levels[3]
    examples = build_sft_examples(tok, items, dual_mode=True)
    tokens, masks = pack_sft_examples(examples, context_length=192)

    if args.teacher_ckpt:
        teacher, _ = load_checkpoint(args.teacher_ckpt, device=device)
        print(f"Loaded Teacher from {args.teacher_ckpt}")
    else:
        print("Training a larger Teacher model (n_embed=256, n_layers=6) for distillation demo...")
        t_cfg = ModernLLMConfig(vocab_size=tok.vocab_size, context_length=192, n_embed=256, n_head=8, n_kv_head=2, n_layers=6)
        teacher = ModernLLM(t_cfg).to(device)
        opt = torch.optim.AdamW(teacher.parameters(), lr=8e-4, weight_decay=0.01)
        teacher.train()
        for step in range(1, 121):
            idx = torch.randint(0, tokens.size(0), (8,))
            x, m = tokens[idx].to(device), masks[idx].to(device)
            loss = sft_loss(teacher(x), x, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 40 == 0:
                print(f"  teacher pre-sft step {step}/120 | loss={loss.item():.4f}")

    try:
        student, _ = load_checkpoint(args.student_ckpt, device=device)
        print(f"Loaded Student from {args.student_ckpt}")
    except FileNotFoundError:
        s_cfg = ModernLLMConfig(vocab_size=tok.vocab_size, context_length=192, n_embed=192, n_head=6, n_kv_head=2, n_layers=4)
        student = ModernLLM(s_cfg).to(device)

    distilled = run_distillation(teacher, student, tokens, masks, device=device, steps=args.steps, jsd_beta=args.jsd_beta)
    save_checkpoint(distilled, args.out_ckpt, stage="distill")
    print(f"Saved distilled student checkpoint -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
