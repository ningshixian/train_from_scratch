"""
Week 4 Inference CLI:
Load any stage checkpoint (base / sft / simpo / dpo / ppo / grpo / distill) and run
single-prompt generation or interactive REPL with /think vs /no_think mode switching.
"""

from __future__ import annotations

import argparse

import torch

from model import load_checkpoint
from tokenizer_chat import ByteChatTokenizer


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate_reply(
    model,
    tok: ByteChatTokenizer,
    prompt: str,
    device: str,
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    greedy: bool,
) -> str:
    p_ids, _ = tok.encode_chat(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
    seqs, _, _ = model.generate_with_logprobs(
        p_t,
        max_new_tokens=max_new_tokens,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
    )
    return tok.decode(seqs[0, len(p_ids) :].tolist(), skip_special_tokens=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Modern LLM Inference CLI")
    parser.add_argument("--ckpt", default="checkpoints/dapo.pt")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--no_think", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    model, ckpt = load_checkpoint(args.ckpt, device=device)
    print(f"Loaded {args.ckpt} (stage={ckpt.get('stage', 'unknown')}) on {device}")

    if args.prompt:
        print(generate_reply(
            model, tok, args.prompt, device, not args.no_think,
            args.max_new_tokens, args.temperature, args.top_k, args.top_p, args.greedy,
        ))
        return

    print("Interactive mode (prefix '/no_think ' to disable thinking, 'quit' to exit)")
    while True:
        try:
            user_in = input("\nUser> ").strip()
        except EOFError:
            break
        if not user_in or user_in.lower() in {"quit", "exit"}:
            break
        think = not args.no_think
        if user_in.startswith("/no_think "):
            think = False
            user_in = user_in[len("/no_think "):]
        elif user_in.startswith("/think "):
            think = True
            user_in = user_in[len("/think "):]
        reply = generate_reply(
            model, tok, user_in, device, think,
            args.max_new_tokens, args.temperature, args.top_k, args.top_p, args.greedy,
        )
        print(f"Assistant> {reply}")


if __name__ == "__main__":
    main()
