#!/usr/bin/env bash
# Realistic agentic eval: run each task in eval/tasks/* through Pi against the
# local model, then score with the task's own pytest suite (objective oracle).
#
# Usage:
#   ./eval/run-eval.sh                 # against local-mlxlm (Qwen3-Coder, port 8730)
#   PI_PROVIDER=local-mlxserve PORT=8731 ./eval/run-eval.sh
#
# Reports per task: baseline (should be failing), post-agent result (PASS/FAIL =
# did the suite go green), wall-clock, and the saved transcript path.
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PROVIDER="${PI_PROVIDER:-local-mlxlm}"
PORT="${PORT:-8730}"
OUT="${OUT:-$REPO/eval/results}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/pi-eval.XXXXXX")"
mkdir -p "$OUT"

if ! curl -s --max-time 5 "http://localhost:${PORT}/v1/models" >/dev/null; then
  echo "No server on port ${PORT}. Start one (e.g. ./scripts/serve-mlxlm.sh) first." >&2
  exit 1
fi

stamp="$(date +%Y%m%d-%H%M%S)"
summary="$OUT/summary-${stamp}.txt"
echo "Eval run ${stamp} — provider=${PROVIDER} port=${PORT}" | tee "$summary"
echo "================================================================" | tee -a "$summary"

for taskdir in "$REPO"/eval/tasks/*/; do
  task="$(basename "$taskdir")"
  run="$WORK/$task"
  cp -r "$taskdir" "$run"

  # Baseline: confirm the suite starts RED.
  base="$(cd "$run" && uv run pytest -q 2>&1 | tail -1)"

  # Run the agent (non-interactive, auto-approve project trust).
  transcript="$OUT/${task}-${stamp}.log"
  start=$(date +%s)
  (cd "$run" && PI_PROVIDER="$PROVIDER" "$REPO/scripts/pi.sh" -p -a "$(cat PROMPT.txt)") \
    >"$transcript" 2>&1
  end=$(date +%s)
  elapsed=$((end - start))

  # Oracle: did the suite go green?
  if (cd "$run" && uv run pytest -q >/dev/null 2>&1); then
    result="PASS"
  else
    result="FAIL"
  fi

  # Best-effort signal of agent activity.
  tools=$(grep -ciE "bash|str_replace|edit|write|read" "$transcript" 2>/dev/null || echo "?")

  printf "%-14s  %-4s  %4ds  baseline:[%s]  transcript:%s\n" \
    "$task" "$result" "$elapsed" "$base" "$transcript" | tee -a "$summary"
done

echo "================================================================" | tee -a "$summary"
echo "Summary: $summary"
echo "Transcripts + per-task logs in: $OUT"
rm -rf "$WORK"
