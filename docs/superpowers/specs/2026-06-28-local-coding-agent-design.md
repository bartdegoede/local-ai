# Local Coding Agent on Apple Silicon — Design

**Date:** 2026-06-28
**Author:** bart
**Status:** Approved (design), pending implementation plan

## Goal

Run an effective coding agent entirely locally on this machine, driven by the
[Pi](https://github.com/earendil-works/pi) harness, without saturating the
machine so other work becomes impossible. Pi is chosen over Claude Code
specifically to avoid Claude Code's prefill/prompt-caching quirks; Pi is a
minimal, provider-agnostic OpenAI-compatible harness (4 tools: read/write/edit/bash).

## Hardware

- MacBook Pro, **Apple M4 Pro**, **48GB** unified memory, **20-core GPU**, 14 CPU cores.
- Memory budget: keep ~24GB free for the OS and other apps; target ~20–24GB peak
  for the model + KV cache.

## Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Optimize for | Best coding agent | User priority; effectiveness over GUI convenience. |
| Model | `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ` | Top agentic-coding model that fits comfortably. MoE 30B total / 3B active → 30B-class quality at ~3B speed. DWQ = distillation-calibrated 4-bit, best quality at this size. Fallback: `-4bit` (non-DWQ). |
| Weight quant | 4-bit | ~17GB resident. Leaves large headroom on 48GB. |
| Context window | **256K** | User wants full context for large multi-file work. |
| KV-cache quant | **8-bit** (`--kv-bits 8`) | Independent of weight quant. KV cache defaults to fp16; at full 256K that is ~24GB. 8-bit halves it to ~12GB. KV cache is allocated lazily, so normal sessions stay light. |
| Servers | Both, A/B'd | `mlx_lm.server` (baseline, port 8730) + `mlx-serve` (Zig, port 8731, throughput comparison). Ports chosen above the crowded 8080 dev cluster and below the macOS ephemeral range to avoid conflicts with containers/dev servers. |
| Client | Pi | Provider-agnostic OpenAI-compatible; same config points at either server. |
| Bash safety | permission-gate extension | Require confirmation before the agent runs shell commands on the real filesystem. |

## Architecture

```
Pi (TUI coding agent)
  ~/.pi config: two providers
     local-mlxlm    -> http://localhost:8730/v1
     local-mlxserve -> http://localhost:8731/v1
        |
        | OpenAI /v1/chat/completions (incl. tool-call schema)
        v
  MLX server (one of two, A/B'd)
        |
        v
  Qwen3-Coder-30B-A3B-Instruct (MLX, 4-bit weights, 8-bit KV cache)
  ~17GB weights + up to ~12GB KV cache (lazy) in unified memory
```

Both servers expose the same OpenAI-compatible surface, so Pi switches between
them with `/model` without any other change.

## Components

### 1. Model
- Repo: `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ` (HF), pulled by mlx-lm on first run.
- Fallback: `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit`.
- Resident size ~17GB. Verified via `curl /v1/models` after server start.

### 2. Server A — mlx-lm (baseline, reliable)
- Already installed (`mlx-lm>=0.31.3` in `pyproject.toml`).
- Launch: `mlx_lm.server --model <repo> --port 8730 --max-tokens <n> --kv-bits 8`
  (exact flag names confirmed during implementation against installed version).
- Why baseline: official MLX, robust Qwen3 tool-call parsing, prompt caching.

### 3. Server B — mlx-serve (throughput A/B)
- `ddalcu/mlx-serve`, Homebrew tap. Native Zig, OpenAI + Anthropic endpoints,
  speculative decoding, KV-cache quant. Claimed ~35% faster than LM Studio.
- Launch on port 8731 with the same model + 8-bit KV cache.

### 4. Client — Pi
- Install per current Pi docs (`@mariozechner/pi-coding-agent` / `pi-coding-agent`).
- Two providers configured (`~/.pi/agent/models.json` or an extension —
  whichever the installed Pi version expects), `api: "openai-completions"`,
  `apiKey` a throwaway placeholder, `contextWindow: 262144`.
- `compat`: set `supportsDeveloperRole` / `supportsReasoningEffort` as needed if
  the server rejects those roles/fields.
- Enable permission-gate extension for `bash`.

## Memory-safety plan

- 4-bit weights (~17GB) + 8-bit KV cache (≤~12GB at full 256K, lazy) →
  ~20–29GB peak depending on how full the context is; ≥~19GB free worst case.
- No `iogpu.wired_limit_mb` change required (default ceiling ~36GB already covers this).
- A small helper to watch resident memory / `memory_pressure`, used to confirm
  headroom under real load.

## Verification

1. **Server health** — `curl localhost:8730/v1/models` lists the model.
2. **Raw completion** — `curl .../v1/chat/completions` returns text.
3. **Tool-call smoke test** — a prompt that forces a tool call; confirm the
   OpenAI tool schema round-trips (the common failure mode for local models).
4. **End-to-end** — Pi performs a real edit in a scratch repo.
5. **Speed A/B** — measure tok/s on both servers with an identical prompt;
   record results to pick the default server.

## Out of scope (YAGNI)

- Fine-tuning / LoRA.
- vLLM (poor fit on Apple Silicon).
- LM Studio GUI (rejected in favor of MLX-native CLI servers).
- Multi-model routing beyond the two-server A/B.

## Open items resolved during implementation

- Exact `mlx_lm.server` flag spellings for the installed version.
- Exact Pi config mechanism (`models.json` vs extension) for the installed Pi version.
- mlx-serve install path and flag names.
