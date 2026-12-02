#!/usr/bin/env bash
# Weeks 2-3: Knowledge Distillation + Multi-Turn Agentic RL (Tool Call + CISPO) + Optional Sparse MoE
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [1/3] Teacher -> Student Knowledge Distillation ==="
uv run python stage_distill.py --student_ckpt checkpoints/sft.pt --out_ckpt checkpoints/distill.pt

echo "=== [2/3] Multi-Turn Agentic Tool-Use RL (CISPO) ==="
uv run python stage_agent_rl.py --algo cispo --out_ckpt checkpoints/agent_rl.pt

echo "=== [3/3] Sparse MoE (4 experts, top-2) Post-Training ==="
uv run python pipeline.py --n_experts 4 --pref_algo simpo --rl_variant gspo
