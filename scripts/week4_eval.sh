#!/usr/bin/env bash
# Week 4: Cross-Stage Pass@1 / Pass@k / Dual-Mode Evaluation & Interactive Chat Check
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [1/2] Cross-Stage Benchmark Table ==="
uv run python eval_suite.py --num_samples 4

echo "=== [2/2] Dual-Mode Inference Sanity Check ==="
uv run python chat_cli.py --ckpt checkpoints/dapo.pt --prompt "Compute: 25 + 17" --greedy
uv run python chat_cli.py --ckpt checkpoints/dapo.pt --prompt "Compute: 25 + 17" --no_think --greedy
