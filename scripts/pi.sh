#!/usr/bin/env bash
# Launch Pi against the local MLX server with the bash permission-gate enabled.
# Runs in your CURRENT directory (Pi's file tools operate on cwd), so use it
# from whatever project you want the agent to work in:
#
#   /path/to/local-ai/scripts/pi.sh
#
# Switch servers with PI_PROVIDER (local-mlxlm | local-mlxserve), default local-mlxlm.
# Any extra args are passed through to pi (e.g. -p "fix the bug").
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${PI_MODEL:-mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ}"

exec pi \
  --provider "${PI_PROVIDER:-local-mlxlm}" \
  --model "$MODEL" \
  -e "$REPO/pi/extensions/permission-gate.ts" \
  "$@"
