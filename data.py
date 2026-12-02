"""
Data Utilities for Weeks 1-4:
- Curriculum Arithmetic & Multi-step Reasoning Task Generator (Stage 1 -> Stage 3)
- Sequence Packing (packs multiple SFT conversations separated by <|im_end|> into fixed blocks)
- JSONL Dataset Loader (supports external datasets like GSM8K/Alpaca/MiniMind JSONL)
- Correctness-dominant RLVR Verifier
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from tokenizer_chat import ByteChatTokenizer


@dataclass
class TaskItem:
    prompt: str
    gold: int
    think_trace: str
    level: int = 1


def build_curriculum_dataset(n_per_level: int = 160, seed: int = 42) -> dict[int, list[TaskItem]]:
    """
    3-level reasoning curriculum:
    - Level 1: 1-digit add/sub (warm-up so small models get non-zero group variance)
    - Level 2: 2-digit add/sub
    - Level 3: 2-step arithmetic (a + b - c)
    """
    rng = random.Random(seed)
    levels: dict[int, list[TaskItem]] = {1: [], 2: [], 3: []}

    for _ in range(n_per_level):
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        if rng.random() < 0.5:
            levels[1].append(TaskItem(f"Compute: {a} + {b}", a + b, f"{a} + {b} = {a + b}", level=1))
        else:
            hi, lo = max(a, b), min(a, b)
            levels[1].append(TaskItem(f"Compute: {hi} - {lo}", hi - lo, f"{hi} - {lo} = {hi - lo}", level=1))

        a2, b2 = rng.randint(10, 99), rng.randint(10, 99)
        if rng.random() < 0.5:
            levels[2].append(TaskItem(f"Compute: {a2} + {b2}", a2 + b2, f"{a2} + {b2} = {a2 + b2}", level=2))
        else:
            hi2, lo2 = max(a2, b2), min(a2, b2)
            levels[2].append(TaskItem(f"Compute: {hi2} - {lo2}", hi2 - lo2, f"{hi2} - {lo2} = {hi2 - lo2}", level=2))

        x, y, z = rng.randint(10, 49), rng.randint(10, 49), rng.randint(1, 20)
        mid = x + y
        ans = mid - z
        trace = f"First {x} + {y} = {mid}. Then {mid} - {z} = {ans}"
        levels[3].append(TaskItem(f"Compute: {x} + {y} - {z}", ans, trace, level=3))

    return levels


def load_jsonl_tasks(path: str | Path) -> list[TaskItem]:
    """Load custom JSONL rows with keys {'prompt', 'gold', optional 'think_trace'}."""
    items: list[TaskItem] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            items.append(TaskItem(
                prompt=row["prompt"],
                gold=int(row["gold"]),
                think_trace=row.get("think_trace", str(row["gold"])),
                level=int(row.get("level", 2)),
            ))
    return items


def pack_sft_examples(
    examples: list[tuple[list[int], list[int]]],
    context_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Concatenate variable-length SFT examples and slice into dense (N, context_length) blocks.
    Eliminates padding waste during SFT (industrial standard in SmolLM3 / train-llm-from-scratch).
    """
    flat_ids: list[int] = []
    flat_mask: list[int] = []
    for ids, mask in examples:
        flat_ids.extend(ids)
        flat_mask.extend(mask)

    n_rows = len(flat_ids) // context_length
    if n_rows == 0:
        raise ValueError(f"Total tokens ({len(flat_ids)}) < context_length ({context_length}); cannot pack.")
    used = n_rows * context_length
    tok_tensor = torch.tensor(flat_ids[:used], dtype=torch.long).view(n_rows, context_length)
    mask_tensor = torch.tensor(flat_mask[:used], dtype=torch.float32).view(n_rows, context_length)
    return tok_tensor, mask_tensor


def pack_sft_with_positions(
    examples: list[tuple[list[int], list[int]]],
    context_length: int,
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack SFT conversations into (N, context_length) blocks with per-doc position_ids and doc_ids."""
    rows_x, rows_m, rows_p, rows_d = [], [], [], []
    cur_x: list[int] = []
    cur_m: list[int] = []
    cur_p: list[int] = []
    cur_d: list[int] = []
    doc_idx = 0

    def flush() -> None:
        pad_len = context_length - len(cur_x)
        rows_x.append(cur_x + [pad_id] * pad_len)
        rows_m.append(cur_m + [0] * pad_len)
        rows_p.append(cur_p + [0] * pad_len)
        rows_d.append(cur_d + [0] * pad_len)

    for ids, mask in examples:
        ids, mask = ids[:context_length], mask[:context_length]
        if cur_x and len(cur_x) + len(ids) > context_length:
            flush()
            cur_x, cur_m, cur_p, cur_d = [], [], [], []
            doc_idx = 0
        doc_idx += 1
        cur_x.extend(ids)
        cur_m.extend(mask)
        cur_p.extend(range(len(ids)))
        cur_d.extend([doc_idx] * len(ids))

    if cur_x:
        flush()
    return (
        torch.tensor(rows_x, dtype=torch.long),
        torch.tensor(rows_m, dtype=torch.float32),
        torch.tensor(rows_p, dtype=torch.long),
        torch.tensor(rows_d, dtype=torch.long),
    )


def build_packing_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """4D block-diagonal causal mask (B, 1, L, L); pad rows attend only to self to prevent NaN."""
    L = doc_ids.size(1)
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    valid_q = (doc_ids > 0)[:, :, None]
    valid_k = (doc_ids > 0)[:, None, :]
    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=doc_ids.device))[None, :, :]
    diag = torch.eye(L, dtype=torch.bool, device=doc_ids.device)[None, :, :]
    return ((same_doc & valid_q & valid_k & causal) | ((~valid_q) & diag)).unsqueeze(1)


def build_sft_examples(
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    dual_mode: bool = True,
) -> list[tuple[list[int], list[int]]]:
    examples: list[tuple[list[int], list[int]]] = []
    for idx, it in enumerate(items):
        if not dual_mode or idx % 2 == 0:
            content = f"<think>{it.think_trace}</think><answer>{it.gold}</answer>"
        else:
            content = f"<think></think><answer>{it.gold}</answer>"
        ids, mask = tok.encode_chat([
            {"role": "user", "content": it.prompt},
            {"role": "assistant", "content": content},
        ])
        examples.append((ids, mask))
    return examples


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
    """Correctness-dominant RLVR reward + small bounded format bonus."""
    pred = extract_answer(text)
    r = 1.0 if (pred is not None and pred == gold) else 0.0
    if text.count("<answer>") == 1 and text.count("</answer>") == 1:
        r += 0.2
    if text.count("</think>") == 1:
        r += 0.1
    return min(r, 1.3)
