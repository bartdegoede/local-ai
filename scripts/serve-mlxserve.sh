#!/usr/bin/env bash
# Throughput-A/B MLX server (mlx-serve, Zig) with 8-bit KV cache on port 8731.
# Flags verified against `mlx-serve --help`: --model wants a LOCAL directory,
# not an HF repo id, so we resolve the cached snapshot for the repo.
set -euo pipefail

MODEL_REPO="${MODEL:-mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ}"
PORT="${PORT:-8731}"

# Resolve the local model directory mlx-serve needs.
if [ -n "${MODEL_PATH:-}" ]; then
  MODEL_DIR="$MODEL_PATH"
else
  CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${MODEL_REPO//\//--}/snapshots"
  MODEL_DIR="$(find "$CACHE" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | head -1)"
fi

if [ -z "${MODEL_DIR:-}" ] || [ ! -d "$MODEL_DIR" ]; then
  echo "Model dir not found for '$MODEL_REPO'." >&2
  echo "Download it first (e.g. run ./scripts/serve-mlxlm.sh once), or set MODEL_PATH=/abs/path." >&2
  exit 1
fi

echo "mlx-serve model dir: $MODEL_DIR"
exec mlx-serve \
  --model "$MODEL_DIR" \
  --serve \
  --port "$PORT" \
  --kv-quant 8 \
  --ctx-size 262144
