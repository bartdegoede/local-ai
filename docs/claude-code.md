# Using Claude Code with the local server

> **Short version:** Claude Code speaks **only** the Anthropic Messages API
> (`/v1/messages`); `mlx_lm.server` speaks OpenAI Chat Completions. So you need a
> translating proxy. [`claude-code-router`](https://github.com/musistudio/claude-code-router)
> (`ccr`) is purpose-built for this and is the simplest path. Note it
> reintroduces the prompt-cache quirks Pi was chosen to avoid — fine for a
> "Claude budget ran out, keep working" fallback, less ideal for daily driving.

## Setup with claude-code-router

```bash
npm install -g @anthropic-ai/claude-code @musistudio/claude-code-router
```

Create `~/.claude-code-router/config.json`:

```json
{
  "Providers": [
    {
      "name": "local-mlxlm",
      "api_base_url": "http://localhost:8730/v1/chat/completions",
      "api_key": "local",
      "models": ["mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ"]
    }
  ],
  "Router": {
    "default": "local-mlxlm,mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ"
  }
}
```

Then launch Claude Code through the router (instead of `claude`):

```bash
ccr code
```

`ccr` runs a local router, sets `ANTHROPIC_BASE_URL` to it, and translates
Anthropic Messages ⇄ OpenAI Chat Completions against your mlx-lm server.

## Manual alternative (any OpenAI→Anthropic proxy)

If you run your own proxy that exposes `/v1/messages` and forwards to mlx-lm
(e.g. [LiteLLM](https://github.com/BerriAI/litellm)), point Claude Code at it
directly:

```bash
export ANTHROPIC_BASE_URL=http://localhost:<proxy-port>
export ANTHROPIC_AUTH_TOKEN=dummy
export CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING=1     # local model rejects the adaptive 'thinking' field
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1    # suppress Anthropic-only body fields -> avoids 400s
claude --model mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ
```

Sanity-check the endpoint first:

```bash
curl -X POST "$ANTHROPIC_BASE_URL/v1/messages" \
  -H "Authorization: Bearer $ANTHROPIC_AUTH_TOKEN" \
  -H "anthropic-version: 2023-06-01" -H "content-type: application/json" \
  -d '{"model":"mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}'
```

`/status` inside Claude Code should show your `ANTHROPIC_BASE_URL`.

## Caveats on a local backend

- **Prompt caching generally won't work**; cache token counts stay at zero and
  the cache TTL drops to 5 minutes.
- Subscription-only features (web search, Code Review, Fast mode, Remote
  Control, etc.) are unavailable against a custom base URL.
- A proxy must forward error bodies unmodified — Claude Code's retry logic
  matches on Anthropic error wording.

## Recommendation

This works, but it's the most moving parts of the three clients and gives up the
clean caching behavior. For day-to-day local use, **Pi is the better fit**; keep
this route for when you specifically want to stay in Claude Code.
