"""Unit tests covering Week 1-4 core algorithms, masking, LoRA, Muon, and evaluation math."""

from __future__ import annotations

import torch

from data import (
    build_curriculum_dataset,
    build_packing_mask,
    build_sft_examples,
    extract_answer,
    pack_sft_examples,
    pack_sft_with_positions,
    verify_reward,
)
from eval_suite import pass_at_k
from losses import (
    bradley_terry_loss,
    compute_gae,
    distillation_loss,
    dpo_loss,
    grpo_loss,
    group_advantages,
    ipo_loss,
    kto_loss,
    orpo_loss,
    ppo_losses,
    sft_loss,
    simpo_loss,
)
from model import KVCache, ModernLLM, ModernLLMConfig, apply_lora, merge_lora
from optim import build_optimizer, lr_multiplier
from stage_agent_rl import parse_tool_calls, safe_calc
from tokenizer_chat import ByteChatTokenizer


def test_tokenizer_mask_only_assistant():
    tok = ByteChatTokenizer()
    ids, mask = tok.encode_chat([
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "<think>2</think><answer>2</answer>"},
    ])
    assert len(ids) == len(mask)
    assert sum(mask) > 0
    user_part = tok.encode("<|im_start|>user\n1+1?<|im_end|>\n<|im_start|>assistant\n")
    assert all(m == 0 for m in mask[: len(user_part)])


def test_packing_and_sft_loss():
    tok = ByteChatTokenizer()
    levels = build_curriculum_dataset(n_per_level=20, seed=0)
    examples = build_sft_examples(tok, levels[1])
    x, m = pack_sft_examples(examples, context_length=64)
    assert x.shape == m.shape and x.size(1) == 64

    cfg = ModernLLMConfig(vocab_size=tok.vocab_size, context_length=64, n_embed=32, n_head=4, n_kv_head=2, n_layers=2)
    model = ModernLLM(cfg)
    loss = sft_loss(model(x[:2]), x[:2], m[:2])
    assert torch.isfinite(loss) and loss.item() > 0

    # 4D packing block-diagonal mask & position reset prevent cross-doc leakage and NaN on pad
    px, pm, ppos, pdoc = pack_sft_with_positions(examples[:6], context_length=64, pad_id=tok.pad_id)
    assert ppos[0, 0].item() == 0
    attn_mask = build_packing_mask(pdoc[:1])
    model.eval()
    with torch.no_grad():
        logits_a = model(px[:1], position_ids=ppos[:1], attn_mask=attn_mask)
        doc1_end = int((pdoc[0] == 1).sum().item())
        px_mod = px[:1].clone()
        px_mod[0, doc1_end] = (px_mod[0, doc1_end] + 1) % tok.vocab_size
        logits_b = model(px_mod, position_ids=ppos[:1], attn_mask=attn_mask)
        assert torch.isfinite(logits_a).all()
        assert torch.allclose(logits_a[:, :doc1_end], logits_b[:, :doc1_end], atol=1e-5)

    # Incremental multi-token prefill (cache.length > 0, T > 1) must stay strictly causal
    cache_a, cache_b = KVCache(cfg.n_layers), KVCache(cfg.n_layers)
    with torch.no_grad():
        _ = model(px[:1, :4], cache=cache_a)
        _ = model(px[:1, :4], cache=cache_b)
        chunk_b = px[:1, 4:8].clone()
        chunk_b[0, -1] = (chunk_b[0, -1] + 1) % tok.vocab_size
        out_a = model(px[:1, 4:8], cache=cache_a)
        out_b = model(chunk_b, cache=cache_b)
        assert torch.allclose(out_a[:, :-1], out_b[:, :-1], atol=1e-5)


def test_lora_merge_exact_equivalence():
    cfg = ModernLLMConfig(vocab_size=64, context_length=32, n_embed=32, n_head=4, n_kv_head=2, n_layers=1)
    model = ModernLLM(cfg).eval()
    trainable = apply_lora(model, rank=4, alpha=8.0)
    assert 0 < trainable < sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)
    x = torch.randint(0, 64, (2, 10))
    merged = merge_lora(model).eval()
    with torch.no_grad():
        assert torch.allclose(model(x), merged(x), atol=1e-5)


def test_preference_losses_and_distill():
    pi_c = torch.tensor([-5.0, -4.0], requires_grad=True)
    pi_r = torch.tensor([-8.0, -7.0], requires_grad=True)
    ref_c = torch.tensor([-6.0, -5.0])
    ref_r = torch.tensor([-6.5, -6.0])
    clen = torch.tensor([10.0, 10.0])
    rlen = torch.tensor([12.0, 12.0])

    for fn_out in (
        dpo_loss(pi_c, pi_r, ref_c, ref_r),
        ipo_loss(pi_c, pi_r, ref_c, ref_r, clen, rlen),
        simpo_loss(pi_c, pi_r, clen, rlen),
        orpo_loss(pi_c, pi_r, clen, rlen),
        kto_loss(pi_c, pi_r, ref_c, ref_r),
    ):
        assert torch.isfinite(fn_out[0])

    assert torch.isfinite(bradley_terry_loss(torch.tensor([1.0, 2.0]), torch.tensor([0.2, 0.5])))

    s_log = torch.randn(2, 8, 32, requires_grad=True)
    t_log = torch.randn(2, 8, 32)
    toks = torch.randint(0, 32, (2, 8))
    mask = torch.ones(2, 8)
    d_loss, stats = distillation_loss(s_log, t_log, toks, mask)
    assert torch.isfinite(d_loss) and stats["kl"] >= 0.0
    for jb in (0.5, 1.0):
        j_loss, j_stats = distillation_loss(s_log, t_log, toks, mask, jsd_beta=jb)
        assert torch.isfinite(j_loss) and j_stats["kl"] >= 0.0


def test_ppo_and_grpo_variants():
    B, L = 4, 6
    mask = torch.ones(B, L, dtype=torch.bool)
    rew = torch.zeros(B, L)
    rew[:, -1] = torch.tensor([1.0, 0.0, 1.0, 0.2])
    vals = torch.zeros(B, L)
    adv, ret = compute_gae(rew, vals, vals, mask)
    p_loss, _ = ppo_losses(torch.zeros(B, L), torch.zeros(B, L), adv, vals, vals, ret, mask)
    assert torch.isfinite(p_loss)

    g_adv = group_advantages(torch.tensor([1.0, 0.0, 1.2, 0.2]), group_size=4, scale="std")
    new_lp = torch.zeros(B, L, requires_grad=True)
    old_lp = torch.zeros(B, L)
    ref_lp = torch.zeros(B, L)
    for kwargs in (
        dict(loss_agg="seq-mean-token-mean"),
        dict(loss_agg="seq-mean-token-sum-norm", max_len=L),
        dict(clip_high=0.28, kl_coef=0.0),
        dict(ratio_level="sequence", clip=3e-4, clip_high=4e-4),
        dict(use_cispo=True, clip_high=0.28),
    ):
        l, _ = grpo_loss(new_lp, old_lp, ref_lp, g_adv, mask, **kwargs)
        assert torch.isfinite(l)


def test_muon_wsd_agent_and_eval_helpers():
    cfg = ModernLLMConfig(vocab_size=64, context_length=32, n_embed=32, n_head=4, n_kv_head=2, n_layers=1, n_experts=2)
    m = ModernLLM(cfg)
    opt = build_optimizer(m, kind="muon", lr=1e-3)
    x = torch.randint(0, 64, (2, 8))
    loss = m(x).sum() + m.moe_aux_loss()
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert 0.1 <= lr_multiplier(50, 100, schedule="wsd") <= 1.0

    calls = parse_tool_calls('<tool_call>{"name":"calc","arguments":{"expr":"12 + 30"}}</tool_call>')
    assert len(calls) == 1 and safe_calc(calls[0]["arguments"]["expr"]) == 42
    assert extract_answer("<think>x</think><answer>42</answer>") == 42
    assert verify_reward("<think>x</think><answer>42</answer>", 42) == 1.3
    assert pass_at_k(4, 2, 2) > pass_at_k(4, 1, 1)
