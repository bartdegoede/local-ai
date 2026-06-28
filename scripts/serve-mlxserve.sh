#!/usr/bin/env bash
# Throughput-A/B MLX server (mlx-serve, Zig) with 8-bit KV cache on port 8731.
#
# mlx-serve --model wants a LOCAL directory of REAL files. The Hugging Face cache
# stores shards as symlinks into ../../blobs, which mlx-serve does not follow
# (it loads 0 weights and trace-traps). So we materialize a sibling directory of
# HARDLINKS to the blobs — real files, no extra disk (same filesystem).
set -euo pipefail

MODEL_REPO="${MODEL:-mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ}"
PORT="${PORT:-8731}"

if [ -n "${MODEL_PATH:-}" ]; then
  MODEL_DIR="$MODEL_PATH"
else
  CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${MODEL_REPO//\//--}/snapshots"
  SNAP="$(find "$CACHE" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | head -1)"
  if [ -z "${SNAP:-}" ]; then
    echo "Model not found for '$MODEL_REPO'." >&2
    echo "Download it first (e.g. run ./scripts/serve-mlxlm.sh once), or set MODEL_PATH=/abs/path." >&2
    exit 1
  fi
  # Materialize real files (hardlinks) where mlx-serve can read them. Idempotent.
  MODEL_DIR="${MLXSERVE_MODELS:-$HOME/.cache/local-ai/models}/$(basename "$MODEL_REPO")"
  mkdir -p "$MODEL_DIR"
  for f in "$SNAP"/*; do
    name="$(basename "$f")"
    [ -e "$MODEL_DIR/$name" ] && continue
    real="$(readlink -f "$f")"
    ln "$real" "$MODEL_DIR/$name" 2>/dev/null || cp "$real" "$MODEL_DIR/$name"
  done
fi

echo "mlx-serve model dir: $MODEL_DIR"
exec mlx-serve \
  --model "$MODEL_DIR" \
  --serve \
  --port "$PORT" \
  --kv-quant 8 \
  --ctx-size 262144
