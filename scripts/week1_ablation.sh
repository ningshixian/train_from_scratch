#!/usr/bin/env bash
# Week 1: Minimal Loop + Full Ablations (Muon/WSD, Packing, LoRA, SimPO vs DPO/ORPO, GRPO/Dr.GRPO/DAPO/GSPO)
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [1/4] Baseline Loop (Muon + WSD + Packed SFT + SimPO + DAPO) ==="
uv run python pipeline.py --optimizer muon --lr_schedule wsd --pref_algo simpo --rl_variant dapo

echo "=== [2/4] SFT LoRA + ORPO + Dr. GRPO ==="
uv run python pipeline.py --lora_rank 8 --pref_algo orpo --rl_variant dr_grpo

echo "=== [3/4] DPO + GSPO ==="
uv run python pipeline.py --pref_algo dpo --rl_variant gspo

echo "=== [4/4] Reward Model + Classic PPO ==="
uv run python stage_ppo.py --reward_source rm --sft_ckpt checkpoints/sft.pt --out_ckpt checkpoints/ppo.pt
