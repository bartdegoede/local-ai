#!/usr/bin/env bash
# Baseline MLX server (mlx-lm) with 8-bit quantized KV cache on port 8730.
set -euo pipefail

MODEL="${MODEL:-mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ}"
PORT="${PORT:-8730}"

# OFFLINE=1 skips Hugging Face's "Fetching files" cache-revalidation on startup
# (instant restarts; only use once the model is fully downloaded).
if [ "${OFFLINE:-0}" = "1" ]; then
  export HF_HUB_OFFLINE=1
fi

cd "$(dirname "$0")/.."
exec uv run python scripts/serve_mlxlm.py \
  --model "$MODEL" \
  --port "$PORT" \
  --host 127.0.0.1 \
  --max-tokens 32768 \
  --log-level INFO
