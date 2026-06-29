# local-ai — a local coding agent on Apple Silicon

Run an effective coding agent **entirely on your Mac** — no cloud, no API keys —
using the [Pi](https://github.com/earendil-works/pi) harness driving
**Qwen3-Coder-30B-A3B** on an MLX server, without saturating the machine.

- **Model:** `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ` (MoE, 30B total / ~3B active, 4-bit ≈ 17 GB)
- **Server:** `mlx_lm.server`, patched for **8-bit KV-cache quantization** + **tok/s logging**
- **Client:** Pi, with a **bash permission-gate** so the agent confirms dangerous shell commands
- **Context:** 256K tokens; memory stays in budget (~17 GB weights + lazily-allocated 8-bit KV)
- **Measured:** ~**88 tok/s** generation on an M4 Pro (48 GB), peak ~17 GB at short context

> Built for Apple Silicon (M-series). Tested on an M4 Pro / 48 GB. ~24 GB free RAM recommended.

## Prerequisites

- macOS on Apple Silicon
- [`uv`](https://docs.astral.sh/uv/) — Python env & deps (`brew install uv`)
- [Pi](https://github.com/earendil-works/pi) — `npm install -g @earendil-works/pi-coding-agent`
- ~20 GB free disk for the model, ~20 GB free RAM at runtime

## Quick start

```bash
# 1. Install Python deps into the project venv
uv sync

# 2. Start the model server (first run downloads ~17 GB from Hugging Face).
#    Leave this running in its own terminal.
./scripts/serve-mlxlm.sh
#    On later runs, skip the HF cache re-check for instant restarts:
#    OFFLINE=1 ./scripts/serve-mlxlm.sh

# 3. In another terminal, sanity-check the server
curl -s localhost:8730/v1/models | python3 -m json.tool   # model listed?
./scripts/smoke-test.sh                                    # tool-call round-trip

# 4. Point Pi at the local server (one-time)
mkdir -p ~/.pi/agent && cp pi/models.json ~/.pi/agent/models.json

# 5. Launch the agent IN THE PROJECT YOU WANT IT TO WORK ON.
#    scripts/pi.sh runs Pi in the current directory with the local model
#    and the bash permission-gate enabled.
cd ~/some/project
/path/to/local-ai/scripts/pi.sh
```

Inside Pi, switch models with `/model`; the local provider is `local-mlxlm`.

**Prefer Codex or Claude Code?** See [docs/connecting-clients.md](docs/connecting-clients.md)
for pointing those at this server (Codex works via a custom OpenAI provider;
Claude Code needs a proxy or mlx-serve's Anthropic endpoint).

## How it works

```
Pi (TUI, 4 tools: read/write/edit/bash)
  └─ OpenAI /v1/chat/completions ──► mlx_lm.server (port 8730)
                                       └─ Qwen3-Coder-30B-A3B (4-bit weights, 8-bit KV cache)
```

Three things make this work well and safely on a single machine:

1. **8-bit KV-cache quantization.** `mlx_lm.server` (0.31.3) has no `--kv-bits`
   flag ([upstream #1308](https://github.com/ml-explore/mlx-lm/issues/1308)),
   so at a 256K window it would use an fp16 KV cache (~24 GB) and crowd the OS.
   `scripts/serve_mlxlm.py` binds 8-bit KV quantization onto the generation path
   (the library supports it; the server just didn't expose it). KV memory is
   allocated lazily and quantization engages past 5000 tokens, so short sessions
   stay light and long ones stay in budget.
2. **Single-stream generation.** The server's *batched* path uses a
   `BatchGenerator` that has **no** KV-quant support, and it's the default for
   batchable models — so the quantization (and tok/s logging) would silently not
   run. `scripts/serve_mlxlm.py` disables batching so every request takes the
   path that does. Batching only helps with concurrent requests, which a
   single-user agent doesn't have.
3. **Bash permission-gate.** Pi runs with all permissions by default. The
   vendored `pi/extensions/permission-gate.ts` intercepts the `bash` tool and
   prompts before dangerous commands (`rm -rf`, `sudo`, `chmod/chown 777`), and
   hard-blocks them in non-interactive mode.

Per-request stats are logged by the server, e.g.:

```
Generation stats: 256 tokens @ 88.2 tok/s (prompt: 26 tokens @ 143.1 tok/s, peak memory: 17.26 GB)
```

## Is it good enough? (agentic eval)

Throughput isn't the question for a Claude fallback — *can it actually do the
work* is. `eval/` runs real coding tasks through Pi and scores them with each
task's own pytest suite (objective pass/fail), not by eyeballing output.

First measured run (Qwen3-Coder-30B on mlx-lm, M4 Pro):

| Task | Result | Time |
|---|---|---|
| `01-bugfix` — cross-file bug (fails in `report.py`, root cause in `account.py`) | ✅ PASS | 57s |
| `02-feature` — implement `top_categories` from a failing-test spec | ✅ PASS | 29s |

Both suites went green; the feature impl was clean, the bugfix correct (with one
harmless extra edit). **Verdict:** viable as a budget fallback for tasks of this
class. Scale the eval with your own repos before relying on it — see
[`eval/README.md`](../eval/README.md). Note: agentic editing only works because
the launcher patches mlx-lm's Qwen3-Coder tool parser (stock mlx-lm crashes on
multi-line edit arguments).

Observed across the real multi-turn loop (server logs): peak memory plateaued at
**~21 GB** even as context grew to ~8K tokens and the prompt cache filled to
~2.4 GB — well within 48 GB. Decode ran ~79 tok/s at small context, easing to
~45 tok/s near 8K (normal KV-attention slowdown); cached turns prefilled at
800+ tok/s vs ~460 cold, so multi-turn sessions stay snappy.

## Scripts

| Script | What it does |
|---|---|
| `scripts/serve-mlxlm.sh` | Start the mlx-lm server on `127.0.0.1:8730` (8-bit KV, single-stream, tok/s logging). Env: `MODEL`, `PORT`, `OFFLINE=1`. |
| `scripts/pi.sh` | Launch Pi in the current dir against the local server with the permission-gate. Env: `PI_PROVIDER`. |
| `scripts/smoke-test.sh` | Force a tool call and assert the OpenAI tool schema round-trips. Env: `PORT`. |
| `scripts/bench.sh <port>` | Measure end-to-end tok/s for a fixed prompt. |
| `scripts/mem-watch.sh` | Watch system memory pressure + top consumers. |
| `scripts/serve-mlxserve.sh` | Alternative Zig server (see A/B below). Env: `MODEL`, `PORT`, `MODEL_PATH`. |

## Security notes

- `mlx_lm.server` binds **`127.0.0.1`** (localhost only). The "not recommended
  for production" warning it prints is expected — it has minimal auth, which is
  fine for local-only use.
- `mlx-serve` binds **`0.0.0.0`** (all interfaces) — reachable from your LAN. Only
  run it on a trusted network.
- The permission-gate is defense-in-depth, not a sandbox. For stronger
  isolation, run Pi in a container (see Pi's `docs/containerization.md`).

## mlx-serve A/B (alternative server)

[mlx-serve](https://github.com/ddalcu/mlx-serve) (Zig; `brew tap ddalcu/mlx-serve … && brew install mlx-serve`)
is a faster MLX server with native KV-cache quantization. **However, mlx-serve
26.5.6 cannot load Qwen3-Coder-30B-A3B** — that model has no shared expert
(`shared_expert_intermediate_size: 0`) but mlx-serve unconditionally expects
`shared_expert.gate_proj.weight` and trace-traps during MoE precompute. So the
primary setup above uses mlx-lm only.

For models mlx-serve *does* support (e.g. **Gemma 4 26B**,
`mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit`), you can compare throughput:

```bash
# mlx-lm
MODEL=mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit OFFLINE=1 ./scripts/serve-mlxlm.sh
./scripts/bench.sh 8730
# (stop it, then) mlx-serve — materializes a hardlinked model dir it can read
MODEL=mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit ./scripts/serve-mlxserve.sh
./scripts/bench.sh 8731
```

**Gemma 4 26B-A4B throughput (M4 Pro / 48 GB, identical `bench.sh`, 256 tokens, temp 0):**

| Server | tok/s (wall-clock) | Notes |
|---|---|---|
| mlx-lm (8730) | ~50 | server-side generation ~52 tok/s, peak ~21 GB |
| mlx-serve (8731) | ~48 | PLD speculative decoding on; also serves Anthropic + Responses APIs; binds `0.0.0.0` |

Pure decode rates were ~52 tok/s (mlx-lm) vs ~49 tok/s (mlx-serve). On this
free-form prompt mlx-serve **auto-disabled** its PLD speculative decoding
(`spec-gate: ngram-score=0.000 < threshold 0.010`) — i.e. it judged the output
not repetitive enough for speculation to pay off, and ran plain decode. PLD
(prompt-lookahead) targets **copy-heavy** workloads — large code edits whose
output echoes the prompt — where the n-gram gate clears and speculation engages,
so mlx-serve may pull ahead on real agentic edits. For reference, Qwen3-Coder on
mlx-lm runs ~71 tok/s wall-clock (it activates ~3B params/token vs Gemma's ~4B).

Run one server at a time: each holds ~17–21 GB of weights.

## Troubleshooting

- **"Fetching files" on every start** — Hugging Face revalidating the cache. Use
  `OFFLINE=1 ./scripts/serve-mlxlm.sh` once the model is downloaded.
- **`BatchGenerator.__del__ … no Stream(gpu, 0)` on Ctrl-C** — a harmless mlx-lm
  shutdown wart during interpreter teardown; ignore it.
- **No tok/s in the logs** — make sure you're on the patched launcher
  (`scripts/serve-mlxlm.sh`, which runs `scripts/serve_mlxlm.py`), not bare
  `mlx_lm.server`.

## Development

`uv run pytest` runs the test suite (covers the KV-quant patch, tok/s logging,
and single-stream forcing). See `AGENTS.md` for the `uv` toolchain convention,
`docs/superpowers/specs/` for the design, and `docs/superpowers/plans/` for the
implementation plan.
