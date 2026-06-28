#!/usr/bin/env bash
# Baseline MLX server (mlx-lm) with 8-bit quantized KV cache on port 8730.
set -euo pipefail

MODEL="${MODEL:-mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ}"
PORT="${PORT:-8730}"

cd "$(dirname "$0")/.."
exec uv run python scripts/serve_mlxlm.py \
  --model "$MODEL" \
  --port "$PORT" \
  --host 127.0.0.1 \
  --max-tokens 32768 \
  --log-level INFO
