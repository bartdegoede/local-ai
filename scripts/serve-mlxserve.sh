#!/usr/bin/env bash
# Throughput-A/B MLX server (mlx-serve, Zig) with 8-bit KV cache on port 8731.
# Flags verified against `mlx-serve --help` during setup.
set -euo pipefail

MODEL="${MODEL:-mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ}"
PORT="${PORT:-8731}"

exec mlx-serve \
  --model "$MODEL" \
  --serve \
  --port "$PORT" \
  --kv-quant 8 \
  --ctx-size 262144
