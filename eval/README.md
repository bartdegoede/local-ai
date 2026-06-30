# Agentic eval

A small, **objective** check of whether the local model is good enough to lean on
as a coding agent — not a throughput benchmark. Each task is a self-contained
mini-project with a real pytest suite that starts **failing**; the agent (Pi,
driving the local model) must make it **pass**. Success is decided by the tests,
not by eyeballing the output.

## Tasks

- **`01-bugfix`** — a cross-file bug: a test in `test_report.py` fails, but the
  root cause is in `account.py` (`expense_transactions` returns income too). The
  agent has to trace across files and make a minimal fix.
- **`02-feature`** — implement `report.top_categories(account, n)` from a spec
  expressed as failing tests (top-n expense categories by spend).

Each task lives in its own directory with a `PROMPT.txt`, the library, the tests,
and a `pyproject.toml` (so `uv run pytest` works standalone).

## Running

Start the model you want to evaluate (one at a time), then run the harness:

```bash
# Qwen3-Coder on mlx-lm (the primary setup)
OFFLINE=1 ./scripts/serve-mlxlm.sh        # in one terminal
./eval/run-eval.sh                         # in another

# Or point it at a different server/provider
PI_PROVIDER=local-mlxserve PORT=8731 ./eval/run-eval.sh
```

The runner copies each task to a temp dir, confirms the suite starts red, runs
Pi non-interactively (`-p -a`) with the task prompt, then re-runs the suite.

## Output

A summary line per task plus a saved transcript:

```
01-bugfix       PASS    63s  baseline:[2 failed, 2 passed]  transcript:eval/results/01-bugfix-….log
02-feature      PASS    78s  baseline:[2 failed, 4 passed]  transcript:eval/results/02-feature-….log
```

- **PASS/FAIL** — did the suite go green (the only objective quality signal).
- **seconds** — wall-clock for the whole agent loop (reads, edits, test runs).
- **transcript** — read it to judge *how* it worked: tool-call hygiene, wrong
  turns, whether it over-edited. This qualitative read matters as much as PASS.

Results are written to `eval/results/` (git-ignored).

## Interpreting it for "good enough to replace Claude"

- **Both PASS, clean transcripts** → the model handles real multi-file edits and
  tool loops; a viable budget fallback for routine tasks.
- **PASS but messy** (many wasted turns, malformed tool calls, edits to tests) →
  usable with supervision, shaky for autonomous work.
- **FAIL** → not ready as an unattended fallback for this class of task.

This is a starting point — add tasks that mirror your team's real work
(larger repos, more files, longer context) for a read that matches your usage.
