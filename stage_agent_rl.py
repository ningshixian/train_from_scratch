"""
Week 2/3 Stage: Multi-Turn Agentic Tool-Use RL (MiniMind-3 train_agent.py style).
- Parses <tool_call>{"name": "calc", "arguments": {"expr": "..."}}</tool_call>
- Safely evaluates arithmetic expressions via Python AST (no eval injection)
- Injects <tool_response>...</tool_response> with response_mask=0 (environment tokens excluded from RL loss)
- Supports both GRPO and CISPO updates across multi-turn rollouts
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import operator
import random
import re

import torch

from data import TaskItem, build_curriculum_dataset, extract_answer
from losses import compute_token_logprobs, grpo_loss, group_advantages, sft_loss
from model import ModernLLM, ModernLLMConfig, load_checkpoint, save_checkpoint
from tokenizer_chat import ByteChatTokenizer

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
}


def safe_calc(expr: str) -> int | float | str:
    try:
        node = ast.parse(expr.strip(), mode="eval").body

        def _eval(n: ast.AST):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
                return _OPS[type(n.op)](_eval(n.operand))
            if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
                return _OPS[type(n.op)](_eval(n.left), _eval(n.right))
            raise ValueError("Unsupported AST node")

        return _eval(node)
    except Exception as exc:
        return f"error: {exc}"


_TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for raw in _TOOL_RE.findall(text):
        try:
            obj = json.loads(raw.strip())
            if isinstance(obj, dict) and "name" in obj:
                calls.append(obj)
        except json.JSONDecodeError:
            continue
    return calls


def execute_tool(call: dict) -> dict:
    name = call.get("name")
    args = call.get("arguments", {})
    if name == "calc" and isinstance(args, dict) and "expr" in args:
        return {"result": safe_calc(str(args["expr"]))}
    return {"error": f"invalid tool or args: {name}"}


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


SYSTEM_AGENT_PROMPT = 'You have tool calc(expr). Format: <tool_call>{"name":"calc","arguments":{"expr":"..."}}</tool_call>'


def build_agent_sft_warmup(model: ModernLLM, tok: ByteChatTokenizer, items: list[TaskItem], device: str, steps: int = 80) -> None:
    """Warm up tool-calling syntax (<tool_call> -> <tool_response> -> <answer>) via masked SFT."""
    print(f"[Agent Warmup SFT] steps={steps}")
    examples: list[tuple[list[int], list[int]]] = []
    for it in items:
        expr = it.prompt.replace("Compute:", "").strip()
        call_str = f'<think>Use calc.</think><tool_call>{{"name":"calc","arguments":{{"expr":"{expr}"}}}}</tool_call>'
        resp_str = f'\n<tool_response>{{"result": {it.gold}}}</tool_response>\n'
        ans_str = f"<answer>{it.gold}</answer>"

        p_ids, p_mask = tok.encode_chat([
            {"role": "system", "content": SYSTEM_AGENT_PROMPT},
            {"role": "user", "content": it.prompt},
        ], add_generation_prompt=True, enable_thinking=False)
        # Strip trailing <think></think> from cue so assistant generates <think>...<tool_call>...
        p_ids, _ = tok.encode_chat([
            {"role": "system", "content": SYSTEM_AGENT_PROMPT},
            {"role": "user", "content": it.prompt},
        ])
        hdr = tok.encode("<|im_start|>assistant\n")
        c_ids = tok.encode(call_str)
        r_ids = tok.encode(resp_str)
        a_ids = tok.encode(ans_str) + [tok.eos_id]

        ids = p_ids + hdr + c_ids + r_ids + a_ids
        mask = [0] * (len(p_ids) + len(hdr)) + [1] * len(c_ids) + [0] * len(r_ids) + [1] * len(a_ids)
        examples.append((ids, mask))

    max_len = min(model.cfg.context_length, max(len(x[0]) for x in examples))
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)
    model.train()
    for step in range(1, steps + 1):
        batch = random.choices(examples, k=8)
        x = torch.full((8, max_len), tok.pad_id, dtype=torch.long, device=device)
        m = torch.zeros((8, max_len), dtype=torch.float32, device=device)
        for i, (ids, mask) in enumerate(batch):
            L = min(len(ids), max_len)
            x[i, :L] = torch.tensor(ids[:L], dtype=torch.long, device=device)
            m[i, :L] = torch.tensor(mask[:L], dtype=torch.float32, device=device)
        loss = sft_loss(model(x), x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def multi_turn_rollout(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    item: TaskItem,
    device: str,
    max_turns: int = 2,
    turn_tokens: int = 56,
) -> tuple[list[int], list[int], str, bool]:
    """
    Execute multi-turn tool-use rollout for one prompt.
    Returns (full_ids, action_mask_list, assistant_text, used_valid_tool).
    Only model-generated tokens get mask=1; prompt and <tool_response> get mask=0.
    """
    p_ids, _ = tok.encode_chat([
        {"role": "system", "content": SYSTEM_AGENT_PROMPT},
        {"role": "user", "content": item.prompt},
    ])
    p_ids = p_ids + tok.encode("<|im_start|>assistant\n")

    gen_ids: list[int] = []
    gen_mask: list[int] = []
    used_tool = False
    assistant_chunks: list[str] = []

    for _ in range(max_turns):
        cur = p_ids + gen_ids
        rem = model.cfg.context_length - len(cur)
        if rem <= 4:
            break
        cur_t = torch.tensor([cur], dtype=torch.long, device=device)
        seqs, full_mask, _ = model.generate_with_logprobs(
            cur_t, max_new_tokens=min(turn_tokens, rem), eos_id=tok.eos_id, pad_id=tok.pad_id, temperature=0.85
        )
        valid_len = int(full_mask[0, len(cur) :].sum().item())
        new_toks = seqs[0, len(cur) : len(cur) + valid_len].tolist()
        gen_ids.extend(new_toks)
        gen_mask.extend([1] * len(new_toks))

        turn_text = tok.decode(new_toks)
        assistant_chunks.append(turn_text)
        calls = parse_tool_calls(turn_text)
        if not calls:
            break

        used_tool = True
        obs_str = "\n" + "".join(f"<tool_response>{json.dumps(execute_tool(c))}</tool_response>\n" for c in calls)
        obs_ids = tok.encode(obs_str)
        if len(p_ids) + len(gen_ids) + len(obs_ids) >= model.cfg.context_length:
            break
        gen_ids.extend(obs_ids)
        gen_mask.extend([0] * len(obs_ids))  # Mask out tool environment tokens

    full_ids = p_ids + gen_ids
    full_mask_list = [0] * len(p_ids) + gen_mask
    return full_ids, full_mask_list, "".join(assistant_chunks), used_tool


def run_agent_rl(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    use_cispo: bool = True,
    iterations: int = 25,
    prompts_per_iter: int = 4,
    group_size: int = 4,
    lr: float = 4e-5,
) -> ModernLLM:
    algo = "CISPO" if use_cispo else "GRPO"
    print(f"\n[Agentic RL ({algo})] iters={iterations}, G={group_size}")
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    for it in range(1, iterations + 1):
        batch_items = random.choices(items, k=prompts_per_iter)
        opt.zero_grad(set_to_none=True)
        tot_rew, tot_tool = 0.0, 0.0

        for item in batch_items:
            trajs = [multi_turn_rollout(model, tok, item, device=device) for _ in range(group_size)]
            max_len = max(len(t[0]) for t in trajs)
            seqs = torch.full((group_size, max_len), tok.pad_id, dtype=torch.long, device=device)
            full_mask = torch.zeros((group_size, max_len), dtype=torch.bool, device=device)
            rewards_list: list[float] = []

            for g, (ids, mask_l, text, used_tool) in enumerate(trajs):
                seqs[g, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                full_mask[g, : len(mask_l)] = torch.tensor(mask_l, dtype=torch.bool, device=device)
                r = 1.0 if extract_answer(text) == item.gold else 0.0
                if used_tool:
                    r += 0.2
                if text.count("<answer>") == 1 and text.count("</answer>") == 1:
                    r += 0.1
                rewards_list.append(r)
                tot_tool += float(used_tool)

            rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device)
            tot_rew += rewards.mean().item()
            if rewards.std(unbiased=False).item() <= 1e-6:
                continue

            adv = group_advantages(rewards, group_size, scale="std")
            with torch.no_grad():
                old_logp, resp_mask = compute_token_logprobs(model, seqs, full_mask)
                ref_logp, _ = compute_token_logprobs(ref_model, seqs, full_mask)

            model.train()
            new_logp, _ = compute_token_logprobs(model, seqs, full_mask)
            loss, _ = grpo_loss(
                new_logp, old_logp, ref_logp, adv, resp_mask,
                clip=0.2, clip_high=0.28, kl_coef=0.02, use_cispo=use_cispo,
            )
            (loss / prompts_per_iter).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % 5 == 0 or it == iterations:
            n_samp = prompts_per_iter * group_size
            print(f"  iter {it:3d}/{iterations} | reward={tot_rew / prompts_per_iter:.3f} | tool_rate={tot_tool / n_samp:.2%}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Turn Agentic RL Stage")
    parser.add_argument("--sft_ckpt", default="checkpoints/sft.pt")
    parser.add_argument("--out_ckpt", default="checkpoints/agent_rl.pt")
    parser.add_argument("--algo", default="cispo", choices=["cispo", "grpo"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--iterations", type=int, default=25)
    args = parser.parse_args()

    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    levels = build_curriculum_dataset(n_per_level=120, seed=42)
    items = levels[2] + levels[3]

    try:
        model, _ = load_checkpoint(args.sft_ckpt, device=device)
    except FileNotFoundError:
        model = ModernLLM(ModernLLMConfig(vocab_size=tok.vocab_size, context_length=256)).to(device)
    if model.cfg.context_length < 256:
        # Rebuild with >=256 context if loaded from compact 192 demo ckpt
        print("Expanding context_length check: using fresh 256-ctx model for multi-turn tool trajectories.")
        model = ModernLLM(ModernLLMConfig(vocab_size=tok.vocab_size, context_length=256)).to(device)

    build_agent_sft_warmup(model, tok, items, device=device, steps=80)
    run_agent_rl(model, tok, items, device=device, use_cispo=(args.algo == "cispo"), iterations=args.iterations)
    save_checkpoint(model, args.out_ckpt, stage=f"agent_{args.algo}")
    print(f"Saved Agentic RL checkpoint -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
