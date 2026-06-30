#!/usr/bin/env bash
# Force a tool call and confirm the OpenAI tool schema round-trips.
set -euo pipefail
PORT="${PORT:-8730}"

resp="$(curl -s "http://localhost:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],
    "tools":[{"type":"function","function":{
      "name":"get_weather",
      "description":"Get the current weather for a city",
      "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
    }}],
    "tool_choice":"auto","temperature":0,"max_tokens":128
  }')"

echo "$resp" | python3 -c '
import sys, json
data = json.load(sys.stdin)
msg = data["choices"][0]["message"]
calls = msg.get("tool_calls") or []
assert calls, f"no tool_calls in response: {json.dumps(msg)[:400]}"
fn = calls[0]["function"]
args = json.loads(fn["arguments"])
assert fn["name"] == "get_weather", fn["name"]
assert "paris" in args.get("city","").lower(), args
print("OK tool-call round-trip:", fn["name"], args)
'
