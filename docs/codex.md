# Using Codex with the local server

> **Short version:** current Codex can't talk to a vanilla local OpenAI server
> anymore — it requires its **Responses API**, which `mlx_lm.server` doesn't
> expose. You need a translating proxy. If you just want a local agent, use Pi
> (see the main README) — it works directly. This doc is for people already
> committed to Codex.

## Why it's awkward

Codex connects to non-OpenAI backends via a **custom model provider** in
`~/.codex/config.toml`. Older Codex let you set `wire_api = "chat"` to speak
plain OpenAI Chat Completions — which is exactly what `mlx_lm.server` serves at
`/v1/chat/completions`.

As of **Codex 0.128**, that's gone:

```
Error loading config.toml: `wire_api = "chat"` is no longer supported.
How to fix: set `wire_api = "responses"` in your provider config.
```

Codex now only speaks the **OpenAI Responses API** (`/v1/responses`).
`mlx_lm.server` does not implement Responses — so a direct connection fails.

## Options

### A. A Responses-capable proxy in front of mlx-lm

Run a proxy that exposes `/v1/responses` and translates to mlx-lm's
`/v1/chat/completions` — e.g. [LiteLLM](https://github.com/BerriAI/litellm) in
proxy mode. Then point Codex at the proxy:

```toml
# ~/.codex/config.toml
model = "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ"
model_provider = "local-mlxlm"

[model_providers.local-mlxlm]
name = "Local mlx-lm (via proxy)"
base_url = "http://localhost:<proxy-port>/v1"
wire_api = "responses"
env_key = "LOCAL_API_KEY"
```

```bash
export LOCAL_API_KEY=local
codex
```

You must confirm your proxy actually implements `/v1/responses` and forwards to
`http://localhost:8730/v1` — not all do.

### B. An older Codex that still supports `wire_api = "chat"`

If you pin a Codex version from before Chat support was removed, the direct
config works:

```toml
model = "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ"
model_provider = "local-mlxlm"

[model_providers.local-mlxlm]
name = "Local mlx-lm"
base_url = "http://localhost:8730/v1"
wire_api = "chat"
env_key = "LOCAL_API_KEY"
```

Reserved provider ids `openai`, `ollama`, `lmstudio` can't be reused — hence
`local-mlxlm`. Verify requests hit `localhost:8730` by watching the server log.

## Recommendation

For local use, **Pi is far less friction** — it speaks OpenAI Chat Completions
and points straight at `http://localhost:8730/v1`, no proxy. Reach for Codex
here only if you're already standing up a Responses proxy for other reasons.
