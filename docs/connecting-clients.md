# Connecting coding agents to the local server

This setup serves an **OpenAI-compatible** API from `mlx_lm.server` on
`http://localhost:8730/v1` (Qwen3-Coder). Below is how to drive it from three
agents. **Pi is the recommended and best-supported path**; Codex works well;
Claude Code is possible but needs a shim.

| Agent | Talks | Works with our server? |
|---|---|---|
| **Pi** | OpenAI Chat Completions | ✅ Directly (mlx-lm @ 8730) |
| **Codex** | OpenAI (Chat or Responses) | ✅ Custom provider → mlx-lm @ 8730 (version-dependent) |
| **Claude Code** | Anthropic Messages only | ⚠️ Needs a proxy, or use mlx-serve's `/v1/messages` (Gemma only) |

First make sure the server is running and answering:

```bash
OFFLINE=1 ./scripts/serve-mlxlm.sh                 # one terminal
curl -s localhost:8730/v1/models | python3 -m json.tool   # should list the model
```

---

## Pi (recommended)

Pi is a minimal, provider-agnostic OpenAI-compatible harness — no prompt-cache
quirks, and it's what this repo is built around.

```bash
# Install
npm install -g @earendil-works/pi-coding-agent

# One-time: register the local providers
mkdir -p ~/.pi/agent && cp pi/models.json ~/.pi/agent/models.json

# Launch IN THE PROJECT YOU WANT IT TO WORK ON.
# scripts/pi.sh runs Pi in the current dir with the local model + bash permission-gate.
cd ~/some/project
/path/to/local-ai/scripts/pi.sh
```

Switch providers inside Pi with `/model` (`local-mlxlm`). See the repo README for
how the permission-gate and KV-quant pieces work.

---

## Codex (OpenAI CLI)

Codex connects to any OpenAI-compatible endpoint via a **custom model provider**
in `~/.codex/config.toml`. Point it at mlx-lm:

```toml
# ~/.codex/config.toml
model = "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ"
model_provider = "local-mlxlm"

[model_providers.local-mlxlm]
name = "Local mlx-lm"
base_url = "http://localhost:8730/v1"
# mlx-lm needs no real key; Codex still wants the var to exist:
env_key = "LOCAL_API_KEY"
# Our server speaks Chat Completions. Newer Codex defaults to the Responses API,
# which mlx-lm does NOT expose — so pin the wire API to chat:
wire_api = "chat"
```

```bash
export LOCAL_API_KEY=local
codex
```

Caveats:
- **Wire API is version-dependent.** Some Codex builds only support
  `wire_api = "responses"`. mlx-lm serves Chat Completions (`/v1/chat/completions`)
  only — if your Codex insists on Responses, either upgrade/downgrade Codex, or
  use **mlx-serve** instead, which *does* expose `/v1/responses` (but can't run
  Qwen3-Coder — see the repo README; you'd be on Gemma 4 via port 8731).
- Reserved provider ids `openai`, `ollama`, `lmstudio` can't be reused — hence
  `local-mlxlm`.
- Verify after launch that requests hit `localhost:8730` (watch the server log).

---

## Claude Code

Claude Code speaks **only** the Anthropic Messages API (`POST /v1/messages`); it
does **not** speak OpenAI Chat Completions. mlx-lm is OpenAI-only, so you have two
options. (Note: Claude Code's prompt-cache behavior with non-Anthropic backends
is exactly the quirk this project chose Pi to avoid — expect rough edges.)

### Option A — proxy in front of mlx-lm (keeps Qwen3-Coder)

Run an OpenAI→Anthropic translation proxy (e.g. [LiteLLM](https://github.com/BerriAI/litellm)
or [claude-code-router](https://github.com/musistudio/claude-code-router)) that
exposes `/v1/messages` and forwards to `localhost:8730`. Then:

```bash
export ANTHROPIC_BASE_URL=http://localhost:<proxy-port>
export ANTHROPIC_AUTH_TOKEN=dummy
export CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING=1     # local model rejects the adaptive 'thinking' field
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1    # suppress Anthropic-only body fields -> avoids 400s
claude --model mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ
```

### Option B — mlx-serve directly (Anthropic endpoint, Gemma 4 only)

mlx-serve natively exposes `POST /v1/messages`, so Claude Code can point straight
at it — but mlx-serve can't load Qwen3-Coder, so this runs **Gemma 4 26B**:

```bash
MODEL=mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit ./scripts/serve-mlxserve.sh   # port 8731
```
```bash
export ANTHROPIC_BASE_URL=http://localhost:8731
export ANTHROPIC_AUTH_TOKEN=dummy
export CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING=1
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
claude --model gemma-4-26B-A4B-it-qat-OptiQ-4bit
```

Verify routing with `/status` (should show your `ANTHROPIC_BASE_URL`). Sanity
check the endpoint first:

```bash
curl -X POST "$ANTHROPIC_BASE_URL/v1/messages" \
  -H "Authorization: Bearer $ANTHROPIC_AUTH_TOKEN" \
  -H "anthropic-version: 2023-06-01" -H "content-type: application/json" \
  -d '{"model":"gemma-4-26B-A4B-it-qat-OptiQ-4bit","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}'
```

Caveats (Claude Code on a local backend):
- **Prompt caching** generally won't work; cache token counts stay at zero, and
  the cache TTL drops to 5 minutes.
- Subscription-only features (web search, Code Review, Fast mode, Remote Control,
  etc.) are unavailable against a custom base URL.
- A proxy must forward error bodies unmodified — Claude Code's retry logic matches
  on Anthropic error wording.

---

## Which should I use?

- **Just want it to work well:** Pi.
- **Already live in Codex:** Codex → mlx-lm (Qwen3-Coder), if your version allows `wire_api = "chat"`.
- **Want to stay in Claude Code:** doable, but it's the most friction; you'll
  either run a proxy (to keep Qwen) or fall back to Gemma 4 via mlx-serve.
