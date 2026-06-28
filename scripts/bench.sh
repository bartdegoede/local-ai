#!/usr/bin/env bash
# Measure tokens/sec for an identical prompt against a server. Usage: ./scripts/bench.sh 8730
set -euo pipefail
PORT="${1:-8730}"
PROMPT="Write a Python function that returns the nth Fibonacci number iteratively, with a docstring."

start=$(python3 -c 'import time; print(time.time())')
resp="$(curl -s "http://localhost:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"${PROMPT}\"}],\"max_tokens\":256,\"temperature\":0}")"
end=$(python3 -c 'import time; print(time.time())')

echo "$resp" | python3 -c "
import sys, json
d = json.load(sys.stdin)
usage = d.get('usage', {})
ct = usage.get('completion_tokens')
elapsed = ${end} - ${start}
if ct:
    print(f'port ${PORT}: {ct} completion tokens in {elapsed:.2f}s -> {ct/elapsed:.1f} tok/s')
else:
    print('no usage data; raw:', json.dumps(d)[:300])
"
