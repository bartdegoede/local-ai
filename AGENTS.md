# AGENTS.md

Guidance for AI agents (and humans) working in this repo.

## Toolchain

This project uses **[uv](https://docs.astral.sh/uv/)** for the Python environment and dependencies. Prefer `uv` over invoking tools by hand.

```bash
uv sync                 # create/update the venv from pyproject.toml + uv.lock
uv add <package>        # add a dependency (updates pyproject.toml + lockfile)
uv run <command>        # run a command inside the project venv
```

### Examples

```bash
uv run mlx_lm.server --model <repo> --port 8730   # launch the MLX server
uv run python -m mlx_lm server --help             # inspect server flags
```

## Project

Local coding agent: the [Pi](https://github.com/earendil-works/pi) harness driving
`Qwen3-Coder-30B-A3B` on MLX, served over an OpenAI-compatible API. See
`docs/superpowers/specs/` for the design and `docs/superpowers/plans/` for the
implementation plan.
