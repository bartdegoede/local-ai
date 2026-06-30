# local-ai — a local coding agent on Apple Silicon

Run an effective coding agent **entirely on your Mac** — no cloud, no API keys, no
per-token bill — using the [Pi](https://github.com/earendil-works/pi) harness
driving **Qwen3-Coder-30B-A3B** on an MLX server. Good enough to fall back on when
your Claude/Codex budget runs out, without saturating the machine for everything
else.

- **Model:** `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ` (MoE: 30B total / ~3B active, 4-bit ≈ 17 GB)
- **Server:** `mlx_lm.server`, patched for 8-bit KV-cache quantization, single-stream generation, tok/s logging, and a tool-call parser fix
- **Client:** Pi, with a bash permission-gate so the agent confirms dangerous shell commands
- **Verified:** completes real multi-file coding tasks (scored by tests), ~45–88 tok/s, peak ~21 GB under load

> Built for Apple Silicon (M-series). Developed on an M4 Pro / 48 GB. Keep ~24 GB
> RAM free for the rest of your work.

---

## Quick start

Everything you need to be coding locally:

```bash
# 0. Prerequisites: uv (brew install uv) and Pi (npm install -g @earendil-works/pi-coding-agent)

# 1. Python deps
uv sync

# 2. Start the model server (first run downloads ~17 GB; then it's offline).
#    Leave it running in its own terminal.
./scripts/serve-mlxlm.sh
#    Later restarts, skip the HF cache re-check:  OFFLINE=1 ./scripts/serve-mlxlm.sh

# 3. One-time: register the local provider with Pi
mkdir -p ~/.pi/agent && cp pi/models.json ~/.pi/agent/models.json

# 4. Code. Run this FROM the project you want the agent to work on:
cd ~/some/project
/path/to/local-ai/scripts/pi.sh
```

`scripts/pi.sh` launches Pi in the current directory, pointed at the local model,
with the bash permission-gate enabled. Inside Pi, `/model` switches models;
the local provider is `local-mlxlm`.

Prefer Codex or Claude Code? They take more work (see
[Other agents](#other-agents-codex--claude-code)).

---

## Why this setup

**Hardware.** An M4 Pro with 48 GB unified memory comfortably runs a 30B-class
4-bit MoE: ~17 GB of weights leaves plenty for the OS and a big context window.

**Model — Qwen3-Coder-30B-A3B.** A mixture-of-experts model: 30B total parameters
but only ~3B active per token, so it has 30B-class quality at ~3B-class speed. It's
strong at *agentic* coding specifically — multi-step tool use and code edits — which
is what a coding agent actually does. (The `-4bit-DWQ` build is distillation-
calibrated 4-bit, the best quality at this size; plain `-4bit` is the fallback.)

**Harness — Pi.** A minimal, provider-agnostic OpenAI-compatible agent (read /
write / edit / bash tools). It speaks plain OpenAI Chat Completions, so it points
straight at the local server with no translation layer — unlike Codex and Claude
Code, which have each drifted to their own API dialects (see below).

---

## How it works

```
Pi (TUI, tools: read/write/edit/bash)
  └─ OpenAI /v1/chat/completions ──► mlx_lm.server (127.0.0.1:8730)
                                       └─ Qwen3-Coder-30B-A3B (4-bit weights, 8-bit KV cache)
```

Getting this working well and safely meant fixing **four real gaps** in
`mlx_lm.server` (0.31.3). The launcher `scripts/serve_mlxlm.py` applies them all
as in-process patches — no fork — and they're covered by tests (`uv run pytest`).

1. **8-bit KV-cache quantization.** The server has no `--kv-bits` flag
   ([upstream #1308](https://github.com/ml-explore/mlx-lm/issues/1308)). At a 256K
   window an fp16 KV cache is ~24 GB — enough to crowd the OS. The library
   *supports* KV quantization; the server just doesn't expose it, so we bind it
   onto the generation path. KV memory is lazy and quantization kicks in past 5000
   tokens, so short sessions stay light and long ones stay in budget.
2. **Single-stream generation.** The server has a *batched* path
   (`BatchGenerator`) with **no** KV-quant support, and it's the default for
   batchable models — meaning the quantization silently wouldn't run (the KV cache
   was secretly fp16). We disable batching so every request takes the path that
   honors the patch. Batching only helps concurrent requests, which a single-user
   agent doesn't have.
3. **tok/s logging.** The per-request stats (`generation_tps`, `prompt_tps`,
   `peak_memory`) are computed but never surfaced. We log them after each request —
   handy for watching speed and confirming memory headroom live:
   ```
   Generation stats: 256 tokens @ 88.2 tok/s (prompt: 26 tokens @ 143.1 tok/s, peak memory: 17.26 GB)
   ```
4. **Tool-call parser fix (the big one).** Pi's edit tool sends an array argument
   whose strings (the old/new code) contain literal newlines. mlx-lm's Qwen3-Coder
   parser tries `json.loads` then `ast.literal_eval` — both choke on unescaped
   control characters and **crash the request mid-stream**. Without this fix the
   agent crashes on its first multi-line edit. We make the parser tolerant
   (escape control chars inside string literals, then parse). A naive single-line
   tool-call test never catches this — only a real edit does.

**Bash safety.** Pi runs with all permissions by default. The vendored
`pi/extensions/permission-gate.ts` intercepts the `bash` tool and prompts before
dangerous commands (`rm -rf`, `sudo`, `chmod/chown 777`), hard-blocking them in
non-interactive mode. Verified: with the gate, an agent told to `rm -rf` a dir is
blocked; without it, the dir is deleted.

---

## Performance

Measured on an M4 Pro / 48 GB, Qwen3-Coder-30B-A3B (4-bit), across a real
multi-turn agent session:

| Metric | Value |
|---|---|
| Decode, small context | ~88 tok/s |
| Decode, ~8K context | ~45 tok/s (normal KV-attention slowdown) |
| Prefill | ~200–855 tok/s (faster on prompt-cache reuse) |
| Peak memory (up to ~8K context, cache ~2.4 GB) | **~21 GB** — well within 48 GB |

Prompt caching is active: cached turns prefill at 800+ tok/s vs ~460 cold, so
multi-turn loops stay snappy, and memory plateaus rather than ballooning — the
"don't brick the machine" goal, confirmed under real load.

### mlx-lm vs LM Studio

[LM Studio](https://lmstudio.ai/) runs the same MLX model and is the polished
alternative — and notably, it exposes as GUI toggles exactly what we patched into
`mlx_lm.server` by hand: **8-bit KV cache, quantize-after-5000-tokens, group
size**. Matched settings (8-bit KV, 256K context, same `bench.sh`, 256 tokens):

| Server | wall-clock | decode (server-reported) | agentic editing | setup |
|---|---|---|---|---|
| **mlx-lm** (this repo, patched) | ~85 tok/s | ~88 tok/s | works **after** our tool-parser patch | 4 in-process patches |
| **LM Studio** | ~80 tok/s | ~80 tok/s | works **out of the box** | checkboxes |

The takeaway: rolling your own with mlx-lm is a bit faster (~7–10%) and entirely
yours, but LM Studio hands you the same tuning as a GUI **and its MLX runtime
parses Qwen3-Coder's multi-line tool calls correctly with no patching** — the very
bug that crashes stock `mlx_lm.server` on the first real edit. If you want
zero-fuss, LM Studio is a legitimate option; point Pi at it with the
`local-lmstudio` provider (`pi/models.json`, port 1234). LM Studio reports its own
tok/s via its native `/api/v0/chat/completions` endpoint (the OpenAI `/v1` one
leaves `stats` empty).

<details>
<summary>Server A/B footnote (mlx-serve vs mlx-lm, Gemma 4)</summary>

[mlx-serve](https://github.com/ddalcu/mlx-serve) is a faster Zig MLX server, but
**it can't load Qwen3-Coder-30B-A3B** (that model has no shared expert; mlx-serve
assumes one and trace-traps). On a model it *can* run — Gemma 4 26B — a throughput
A/B (identical prompt, 256 tokens) was a wash: mlx-lm ~50 tok/s wall-clock vs
mlx-serve ~48. mlx-serve's PLD speculative decoding auto-disabled on the
non-repetitive prompt (it targets copy-heavy edits). Not worth the extra moving
parts here — this project uses mlx-lm. The `scripts/serve-mlxserve.sh` launcher
remains for experiments.
</details>

---

## Is it good enough?

Throughput isn't the real question for a fallback — *can it do the work* is.
`eval/` runs real coding tasks through Pi and scores them with each task's own
pytest suite (objective pass/fail, not vibes).

First measured run (Qwen3-Coder-30B on mlx-lm):

| Task | Result | Time |
|---|---|---|
| `01-bugfix` — cross-file bug (fails in `report.py`, root cause in `account.py`) | ✅ PASS | 57s |
| `02-feature` — implement `top_categories` from a failing-test spec | ✅ PASS | 29s |

Both suites went green; the feature impl was clean, the bugfix correct (with one
harmless extra edit). **Verdict: a viable budget fallback for tasks of this
class.** Scale the eval with your own repos before relying on it —
see [`eval/README.md`](eval/README.md).

---

## Other agents (Codex / Claude Code)

Pi is the path of least resistance because it speaks plain OpenAI Chat Completions.
The others have each moved to their own dialect, so they need a translation proxy:

- **Codex** (current) requires its **Responses API** (`wire_api = "chat"` was
  removed) — which `mlx_lm.server` doesn't expose. Needs a Responses-capable
  proxy. See [`docs/codex.md`](docs/codex.md).
- **Claude Code** speaks only the **Anthropic Messages API** — needs an
  OpenAI→Anthropic proxy like `claude-code-router`. See
  [`docs/claude-code.md`](docs/claude-code.md).

Both work, but they're more setup and reintroduce caching quirks. For local use,
Pi stays the better experience.

---

## Security

- `mlx_lm.server` binds **`127.0.0.1`** (localhost only). The "not recommended for
  production" warning it prints is expected — minimal auth, fine for local-only use.
- The permission-gate is defense-in-depth, not a sandbox. For stronger isolation,
  run Pi in a container (see Pi's `docs/containerization.md`).

---

## Scripts

| Script | What it does |
|---|---|
| `scripts/serve-mlxlm.sh` | Start the server on `127.0.0.1:8730` (8-bit KV, single-stream, tok/s logging). Env: `MODEL`, `PORT`, `OFFLINE=1`. |
| `scripts/pi.sh` | Launch Pi in the current dir against the local server with the permission-gate. Env: `PI_PROVIDER`. |
| `scripts/smoke-test.sh` | Force a tool call and assert the OpenAI tool schema round-trips. Env: `PORT`. |
| `scripts/bench.sh <port>` | Measure end-to-end tok/s for a fixed prompt. |
| `scripts/mem-watch.sh` | Watch system memory pressure + top consumers. |
| `scripts/serve-mlxserve.sh` | Optional alternative Zig server (see the A/B footnote). |

---

## Troubleshooting

- **"Fetching files" on every start** — Hugging Face revalidating the cache. Use
  `OFFLINE=1 ./scripts/serve-mlxlm.sh` once the model is downloaded.
- **`BatchGenerator.__del__ … no Stream(gpu, 0)` on Ctrl-C** — a harmless mlx-lm
  shutdown wart during interpreter teardown; ignore it.
- **No tok/s in the logs** — use the launcher (`scripts/serve-mlxlm.sh`), not bare
  `mlx_lm.server`.
- **Agent crashes on an edit / "stream ended without finish_reason"** — you're not
  on the patched launcher; the tool-parser fix lives in `scripts/serve_mlxlm.py`.

---

## Development

`uv run pytest` runs the suite (KV-quant patch, tok/s logging, single-stream
forcing, tolerant tool parser). See `AGENTS.md` for the `uv` toolchain convention,
`docs/superpowers/specs/` for the design, and `docs/superpowers/plans/` for the
implementation plan.
