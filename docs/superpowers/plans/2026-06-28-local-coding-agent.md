# Local Coding Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run `Qwen3-Coder-30B-A3B` locally on an M4 Pro via the Pi coding-agent harness over an OpenAI-compatible API, with two interchangeable MLX servers (mlx-lm baseline + mlx-serve), without saturating the machine.

**Architecture:** Pi (TUI harness, 4 tools) talks OpenAI `/v1/chat/completions` to whichever MLX server is running. The mlx-lm server is launched through a thin patched launcher that binds 8-bit KV-cache quantization onto `stream_generate` (the 0.31.3 server has no `--kv-bits` flag — upstream [#1308](https://github.com/ml-explore/mlx-lm/issues/1308)). mlx-serve has native `--kv-quant`. Both serve the same 4-bit model at a 256K window.

**Tech Stack:** Python 3.14 + `uv`, `mlx-lm` 0.31.3, `mlx-serve` (Zig, Homebrew), Pi (`@earendil-works/pi-coding-agent`, npm), bash + curl for verification.

## Global Constraints

- **Toolchain:** use `uv` for all Python — `uv run <cmd>`. Never invoke `.venv/bin/*` console scripts directly (see `AGENTS.md`).
- **Model:** `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ`. Fallback if it fails to load: `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit`. Optional quality upgrade: `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-dwq-v2`.
- **Weights:** 4-bit (~17GB resident).
- **KV cache:** 8-bit, `kv_group_size=64`, `quantized_kv_start=5000` (don't quantize small caches; matches mlx-lm's `generate` default).
- **Context window:** 256K = `262144` tokens everywhere (server `--max-tokens` is the per-response *generation* cap, separate from context; set to `32768` for headroom on large file writes).
- **Ports:** mlx-lm baseline = **8730**; mlx-serve = **8731**. (Above the 8080 dev cluster, below the macOS ephemeral range.)
- **Platform:** macOS, Apple M4 Pro, 48GB unified memory. Keep ≥~20GB free. Do **not** change `iogpu.wired_limit_mb`.
- **Bash safety:** enable Pi's permission-gate so the agent's shell tool requires confirmation.

---

### Task 1: KV-quant patched launcher for mlx-lm

The single piece of real engineering: a launcher that enables 8-bit KV-cache quantization on the mlx-lm server, which otherwise defaults to fp16 KV (~24GB at full 256K → unsafe on 48GB).

**Files:**
- Create: `scripts/__init__.py` (empty — makes `scripts` importable by pytest)
- Create: `scripts/serve_mlxlm.py`
- Test: `tests/test_kv_patch.py`

**Interfaces:**
- Produces: `scripts.serve_mlxlm.patch_kv_quantization(kv_bits=8, kv_group_size=64, quantized_kv_start=5000) -> None` — monkeypatches `mlx_lm.server.stream_generate` into a `functools.partial` with the KV kwargs bound. Idempotent.
- Produces: `scripts.serve_mlxlm.main() -> None` — applies the patch, then calls `mlx_lm.server.main()` (which parses `sys.argv`).

- [ ] **Step 1: Create the empty package marker**

```bash
mkdir -p scripts tests
: > scripts/__init__.py
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_kv_patch.py`:

```python
import functools

import mlx.core as mx
import mlx_lm.server as server
from mlx_lm.generate import maybe_quantize_kv_cache
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from scripts.serve_mlxlm import patch_kv_quantization


def test_patch_binds_kv_kwargs():
    orig = server.stream_generate
    try:
        patch_kv_quantization(kv_bits=8, kv_group_size=64, quantized_kv_start=5000)
        assert isinstance(server.stream_generate, functools.partial)
        kw = server.stream_generate.keywords
        assert kw["kv_bits"] == 8
        assert kw["kv_group_size"] == 64
        assert kw["quantized_kv_start"] == 5000
    finally:
        server.stream_generate = orig


def test_patch_is_idempotent():
    orig = server.stream_generate
    try:
        patch_kv_quantization(kv_bits=8)
        once = server.stream_generate
        patch_kv_quantization(kv_bits=8)
        assert server.stream_generate is once  # not double-wrapped
    finally:
        server.stream_generate = orig


def test_quantization_activates_past_start():
    # A KV cache whose offset exceeds quantized_kv_start must convert to QuantizedKVCache.
    cache = [KVCache()]
    keys = mx.zeros((1, 8, 6000, 128))   # (batch, kv_heads, seq=6000, head_dim)
    values = mx.zeros((1, 8, 6000, 128))
    cache[0].update_and_fetch(keys, values)
    maybe_quantize_kv_cache(cache, quantized_kv_start=5000, kv_group_size=64, kv_bits=8)
    assert isinstance(cache[0], QuantizedKVCache)
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `uv run pytest tests/test_kv_patch.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'scripts.serve_mlxlm'` (the launcher doesn't exist yet).

- [ ] **Step 4: Write the launcher**

Create `scripts/serve_mlxlm.py`:

```python
"""Launch mlx_lm.server with an 8-bit quantized KV cache.

mlx-lm 0.31.3's OpenAI server does not expose --kv-bits (upstream issue #1308),
so it would serve a full 256K context with an fp16 KV cache (~24GB) and crowd
the OS on a 48GB machine. The library already supports KV quantization via
stream_generate(kv_bits=...), so we bind those kwargs onto the server's
stream_generate reference before invoking its main().

All CLI flags are passed straight through to mlx_lm.server (e.g. --model,
--port, --max-tokens). Run via: uv run python scripts/serve_mlxlm.py ...
"""

import functools

import mlx_lm.server as server

KV_BITS = 8
KV_GROUP_SIZE = 64
QUANTIZED_KV_START = 5000


def patch_kv_quantization(
    kv_bits: int = KV_BITS,
    kv_group_size: int = KV_GROUP_SIZE,
    quantized_kv_start: int = QUANTIZED_KV_START,
) -> None:
    """Bind KV-cache quantization kwargs onto mlx_lm.server.stream_generate.

    Idempotent: re-applying does not double-wrap. The server's call site does
    not pass these kwargs, so binding them via functools.partial is safe.
    """
    if isinstance(server.stream_generate, functools.partial):
        return
    server.stream_generate = functools.partial(
        server.stream_generate,
        kv_bits=kv_bits,
        kv_group_size=kv_group_size,
        quantized_kv_start=quantized_kv_start,
    )


def main() -> None:
    patch_kv_quantization()
    server.main()


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests/test_kv_patch.py -v`
Expected: PASS — 3 passed.

- [ ] **Step 6: Commit**

```bash
git add scripts/__init__.py scripts/serve_mlxlm.py tests/test_kv_patch.py
git commit -m "feat: KV-quant patched launcher for mlx-lm server"
```

---

### Task 2: Baseline server script + model download + health verification

Wrap the launcher in a shell script with the agreed flags, pull the model, and prove the server answers.

**Files:**
- Create: `scripts/serve-mlxlm.sh`

**Interfaces:**
- Consumes: `scripts/serve_mlxlm.py` from Task 1.
- Produces: a running OpenAI server on `http://localhost:8730/v1` serving the model id `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ`.

- [ ] **Step 1: Write the launch script**

Create `scripts/serve-mlxlm.sh`:

```bash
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
```

- [ ] **Step 2: Make it executable and start the server (first run downloads ~17GB)**

```bash
chmod +x scripts/serve-mlxlm.sh
./scripts/serve-mlxlm.sh
```

Expected: logs end with a line indicating the server is listening on `127.0.0.1:8730`. Leave it running in this terminal. First run downloads the model from Hugging Face (several minutes). If the model fails to load, set `MODEL=mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit` and retry.

- [ ] **Step 3: Verify server health (new terminal)**

Run:
```bash
curl -s http://localhost:8730/v1/models | python3 -m json.tool
```
Expected: JSON listing the model, with `"id"` containing `Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ`.

- [ ] **Step 4: Verify a raw completion**

Run:
```bash
curl -s http://localhost:8730/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Reply with exactly: pong"}],"max_tokens":16,"temperature":0}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
```
Expected: output contains `pong`.

- [ ] **Step 5: Commit**

```bash
git add scripts/serve-mlxlm.sh
git commit -m "feat: baseline mlx-lm launch script (port 8730)"
```

---

### Task 3: Tool-call smoke test (baseline server)

The failure mode for local models is the OpenAI tool-call schema not round-tripping. Prove it works before wiring Pi.

**Files:**
- Create: `scripts/smoke-test.sh`

**Interfaces:**
- Consumes: a running server (default `http://localhost:8730/v1`; override with `PORT`).

- [ ] **Step 1: Write the smoke-test script**

Create `scripts/smoke-test.sh`:

```bash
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
```

- [ ] **Step 2: Run it**

Run:
```bash
chmod +x scripts/smoke-test.sh
./scripts/smoke-test.sh
```
Expected: `OK tool-call round-trip: get_weather {'city': 'Paris'}` (city value may vary in casing). If it fails with "no tool_calls", the model emitted tool syntax as plain text — record the raw output; this decides whether Pi needs `compat` tweaks in Task 5.

- [ ] **Step 3: Commit**

```bash
git add scripts/smoke-test.sh
git commit -m "test: OpenAI tool-call round-trip smoke test"
```

---

### Task 4: mlx-serve (Server B) install + launch + verify

The throughput A/B server. Native KV-cache quantization via `--kv-quant`, so no patch needed.

**Files:**
- Create: `scripts/serve-mlxserve.sh`

**Interfaces:**
- Produces: an OpenAI server on `http://localhost:8731/v1` serving the same model.

- [ ] **Step 1: Install mlx-serve**

Run:
```bash
brew tap ddalcu/mlx-serve https://github.com/ddalcu/mlx-serve
brew install mlx-serve
mlx-serve --help
```
Expected: `--help` prints usage including `--model`, `--serve`, `--port`, `--kv-quant`, `--ctx-size`. **Confirm these exact flag names** against the installed version; if any differ, use the installed spelling in Step 2 and note it in the script comment.

- [ ] **Step 2: Write the launch script**

Create `scripts/serve-mlxserve.sh`:

```bash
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
```

- [ ] **Step 3: Start it (in its own terminal; stop the mlx-lm server first if memory is tight)**

```bash
chmod +x scripts/serve-mlxserve.sh
./scripts/serve-mlxserve.sh
```
Expected: logs show it listening on port 8731.

- [ ] **Step 4: Verify health and a completion**

Run:
```bash
curl -s http://localhost:8731/v1/models | python3 -m json.tool
PORT=8731 ./scripts/smoke-test.sh
```
Expected: model listed; smoke test prints `OK tool-call round-trip`.

- [ ] **Step 5: Commit**

```bash
git add scripts/serve-mlxserve.sh
git commit -m "feat: mlx-serve launch script (port 8731, native 8-bit KV)"
```

---

### Task 5: Pi install + config + permission-gate + end-to-end edit

Wire the harness to both servers and prove a real file edit.

**Files:**
- Create: `pi/models.json` (repo copy; installed to `~/.pi/agent/models.json`)

**Interfaces:**
- Consumes: running server(s) on 8730 / 8731.
- Produces: a Pi install with two selectable providers: `local-mlxlm` and `local-mlxserve`.

- [ ] **Step 1: Install Pi**

Run:
```bash
npm install -g @earendil-works/pi-coding-agent
pi --version
```
Expected: prints a version. (Confirm the binary is `pi`; if the package installs a different binary name, use that throughout.)

- [ ] **Step 2: Write the provider config**

Create `pi/models.json`:

```json
{
  "providers": {
    "local-mlxlm": {
      "baseUrl": "http://localhost:8730/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false
      },
      "models": [
        {
          "id": "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ",
          "name": "Qwen3-Coder 30B (mlx-lm, 8730)",
          "contextWindow": 262144,
          "maxTokens": 32768,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    },
    "local-mlxserve": {
      "baseUrl": "http://localhost:8731/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false
      },
      "models": [
        {
          "id": "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ",
          "name": "Qwen3-Coder 30B (mlx-serve, 8731)",
          "contextWindow": 262144,
          "maxTokens": 32768,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    }
  }
}
```

- [ ] **Step 3: Install the config**

Run:
```bash
mkdir -p ~/.pi/agent
cp pi/models.json ~/.pi/agent/models.json
```

- [ ] **Step 4: Enable the permission-gate for the shell tool**

Per current Pi docs (`docs/extensions.md`), enable the permission-gate extension so the `bash` tool requires confirmation. Run `pi` once, open `/extensions` (or the documented command for the installed version), enable permission-gate, and confirm shell calls now prompt. Record the exact enable command/setting in the README in Task 6.
Expected: a subsequent `bash` tool call in a Pi session shows a confirmation prompt before executing.

- [ ] **Step 5: End-to-end edit in a scratch repo**

Run:
```bash
mkdir -p /tmp/pi-scratch && cd /tmp/pi-scratch && git init -q
printf 'def add(a, b):\n    return a - b\n' > calc.py
pi --model "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ"
```
In Pi: select the `local-mlxlm` provider via `/model` if not already active, then prompt: *"There's a bug in calc.py — add() subtracts instead of adds. Fix it."* Approve the edit when the permission-gate prompts.
Expected: `calc.py` now reads `return a + b`. Verify:
```bash
grep -q 'return a + b' /tmp/pi-scratch/calc.py && echo "E2E OK"
```

- [ ] **Step 6: Commit**

```bash
cd /Users/bart/projects/local-ai
git add pi/models.json
git commit -m "feat: Pi provider config for both local MLX servers"
```

---

### Task 6: Memory watcher + speed A/B + README

Confirm the memory-safety claim under load, measure throughput to pick a default server, and document the whole thing.

**Files:**
- Create: `scripts/mem-watch.sh`
- Create: `scripts/bench.sh`
- Create: `README.md`

- [ ] **Step 1: Write the memory watcher**

Create `scripts/mem-watch.sh`:

```bash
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
```

- [ ] **Step 2: Verify the watcher under load**

Run `./scripts/mem-watch.sh` in one terminal while a server is running and a Pi session is active. Confirm free memory stays comfortably above ~20% (≥~10GB) during a normal multi-file session.
Expected: the model process shows ~17–22GB RSS; system free memory does not collapse.

- [ ] **Step 3: Write the benchmark script**

Create `scripts/bench.sh`:

```bash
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
print(f'port ${PORT}: {ct} completion tokens in {elapsed:.2f}s -> {ct/elapsed:.1f} tok/s' if ct else 'no usage data; raw:', json.dumps(d)[:300])
"
```

- [ ] **Step 4: Run the A/B (one server at a time)**

Run `./scripts/bench.sh 8730` against mlx-lm, then start mlx-serve and run `./scripts/bench.sh 8731`. Record both tok/s numbers.
Expected: two tok/s figures. The faster one becomes the documented default provider.

- [ ] **Step 5: Write the README**

Create `README.md` documenting: prerequisites (`uv`, `brew`, `npm`); how to start each server (`./scripts/serve-mlxlm.sh`, `./scripts/serve-mlxserve.sh`); how to run Pi and switch providers with `/model`; the verification commands (`smoke-test.sh`, `bench.sh`, `mem-watch.sh`); the recorded A/B tok/s result and which server is the default; the exact permission-gate enable command from Task 5 Step 4; and the memory budget (4-bit weights ~17GB + 8-bit KV ≤~12GB at full 256K). Reference `AGENTS.md` for the `uv` convention and `docs/superpowers/specs/` for the design rationale.

- [ ] **Step 6: Commit**

```bash
chmod +x scripts/mem-watch.sh scripts/bench.sh
git add scripts/mem-watch.sh scripts/bench.sh README.md
git commit -m "feat: memory watcher, throughput A/B, and README"
```

---

## Notes for the implementer

- **Memory math:** 4-bit weights ≈ 17GB (fixed). 8-bit KV at full 256K ≈ 12GB (lazy — only allocated for tokens actually in context, and only quantized past `quantized_kv_start=5000`). Worst-case peak ≈ 29GB, leaving ≥~19GB free on 48GB. Don't run both servers at once with full contexts loaded.
- **Don't run two loaded servers simultaneously** during normal use — they each hold ~17GB of weights. Run one; use `bench.sh` to A/B by stopping one and starting the other.
- **If the tool-call smoke test (Task 3) fails**, the model is emitting tool syntax as text. Try the non-DWQ fallback model, and check Pi's `compat` options (`docs/models.md`) for a tool-parsing toggle before changing anything else.
