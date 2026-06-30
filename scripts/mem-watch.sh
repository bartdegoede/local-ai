#!/usr/bin/env bash
# Watch system memory pressure + top memory consumers. Ctrl-C to stop.
set -euo pipefail
while true; do
  printf '\n=== %s ===\n' "$(date +%T)"
  memory_pressure | grep -E 'System-wide memory free percentage|free percentage' || true
  ps -caxm -orss=,comm= | sort -rn | head -5 \
    | awk '{ printf "%6.1f GB  %s\n", $1/1048576, $2 }'
  sleep 5
done
