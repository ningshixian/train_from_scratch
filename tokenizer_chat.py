"""
Zero-dependency Byte-Level Tokenizer + Industrial Chat Template (Qwen3 / SmolLM3 / MiniMind-3 style):
- Supports arbitrary UTF-8 (English + Chinese) via 256 byte tokens + atomic special tokens.
- Supports dual-mode reasoning (/think vs /no_think) and tool-call markers.
- Produces exact per-token loss_mask (1 only on assistant output + <|im_end|>, 0 on prompts).
"""

from __future__ import annotations

import re
from collections.abc import Iterable


SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<answer>",
    "</answer>",
    "<tool_call>",
    "</tool_call>",
]


class ByteChatTokenizer:
    def __init__(self) -> None:
        self.special_to_id = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_special = {i: tok for tok, i in self.special_to_id.items()}
        self.byte_offset = len(SPECIAL_TOKENS)
        self.vocab_size = self.byte_offset + 256

        self.pad_id = self.special_to_id["<|pad|>"]
        self.bos_id = self.special_to_id["<|bos|>"]
        self.im_start_id = self.special_to_id["<|im_start|>"]
        self.eos_id = self.special_to_id["<|im_end|>"]

        escaped = sorted((re.escape(t) for t in SPECIAL_TOKENS), key=len, reverse=True)
        self._split_re = re.compile(f"({'|'.join(escaped)})")

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self._split_re.split(text):
            if not chunk:
                continue
            if chunk in self.special_to_id:
                ids.append(self.special_to_id[chunk])
            else:
                ids.extend(self.byte_offset + b for b in chunk.encode("utf-8"))
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if tid in self.id_to_special:
                flush_bytes()
                if not skip_special_tokens and tid != self.pad_id:
                    out.append(self.id_to_special[tid])
            elif self.byte_offset <= tid < self.vocab_size:
                byte_buf.append(tid - self.byte_offset)
        flush_bytes()
        return "".join(out)

    def encode_chat(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> tuple[list[int], list[int]]:
        """
        Qwen3 / SmolLM3 style ChatML:
            <|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>...</think>...<|im_end|>\n
        Returns (token_ids, loss_mask) where loss_mask=1 ONLY on assistant content + <|im_end|>.
        """
        ids: list[int] = []
        mask: list[int] = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            header = f"<|im_start|>{role}\n"
            header_ids = self.encode(header)
            ids.extend(header_ids)
            mask.extend([0] * len(header_ids))

            body_ids = self.encode(content) + [self.eos_id]
            ids.extend(body_ids)
            mask.extend([1 if role == "assistant" else 0] * len(body_ids))

            nl_ids = self.encode("\n")
            ids.extend(nl_ids)
            mask.extend([0] * len(nl_ids))

        if add_generation_prompt:
            cue = "<|im_start|>assistant\n" + ("<think>" if enable_thinking else "<think></think>")
            cue_ids = self.encode(cue)
            ids.extend(cue_ids)
            mask.extend([0] * len(cue_ids))

        return ids, mask
