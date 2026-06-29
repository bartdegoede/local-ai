"""Launch mlx_lm.server with an 8-bit quantized KV cache + per-request tok/s logging.

mlx-lm 0.31.3's OpenAI server does not expose --kv-bits (upstream issue #1308),
so it would serve a full 256K context with an fp16 KV cache (~24GB) and crowd
the OS on a 48GB machine. The library already supports KV quantization via
stream_generate(kv_bits=...), so we bind those kwargs onto the server's
stream_generate reference before invoking its main().

The same wrapper also logs the tokens-per-second stats that every
GenerationResponse already carries (generation_tps, prompt_tps, peak_memory)
but which the stock server never surfaces.

All CLI flags are passed straight through to mlx_lm.server (e.g. --model,
--port, --max-tokens). Run via: uv run python scripts/serve_mlxlm.py ...
"""

import functools
import json
import logging

import mlx_lm.server as server
import mlx_lm.tool_parsers.qwen3_coder as qwen3_coder

KV_BITS = 8
KV_GROUP_SIZE = 64
QUANTIZED_KV_START = 5000


def _loads_tolerant(text):
    """json.loads, but tolerant of raw (unescaped) control chars inside strings.

    Qwen3-Coder emits tool-call arguments where multi-line string values — e.g.
    the oldText/newText of a code edit — contain literal newlines. That is invalid
    JSON, so plain json.loads raises. We escape control chars that appear *inside*
    string literals and retry.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        out = []
        in_str = False
        escaped = False
        for ch in text:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                in_str = not in_str
                out.append(ch)
            elif in_str and ch == "\n":
                out.append("\\n")
            elif in_str and ch == "\r":
                out.append("\\r")
            elif in_str and ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        return json.loads("".join(out))


def patch_tool_parser() -> None:
    """Make the Qwen3-Coder tool-call parser tolerant of multi-line arguments.

    mlx-lm's qwen3_coder parser parses array/object params with json.loads then
    ast.literal_eval; both raise on the literal newlines Qwen emits inside code
    edits, which crashes the request handler mid-stream (the client sees "stream
    ended without finish_reason"). We wrap _convert_param_value to recover via a
    tolerant JSON parse, falling back to the raw string. Idempotent.
    """
    orig = qwen3_coder._convert_param_value
    if getattr(orig, "_tolerant", False):
        return

    @functools.wraps(orig)
    def _convert_param_value(param_value, param_name, param_config):
        try:
            return orig(param_value, param_name, param_config)
        except (ValueError, SyntaxError):
            try:
                return _loads_tolerant(param_value)
            except Exception:
                return param_value

    _convert_param_value._tolerant = True
    qwen3_coder._convert_param_value = _convert_param_value


def _wrap_stream_generate(orig, kv_bits, kv_group_size, quantized_kv_start):
    """Bind KV-quant kwargs onto ``orig`` and log tok/s after each generation.

    Returns a generator function with the same streaming contract as
    stream_generate. The KV kwargs are bound via functools.partial; the last
    response yielded carries the cumulative stats, which we log on completion.
    """
    kv_bound = functools.partial(
        orig,
        kv_bits=kv_bits,
        kv_group_size=kv_group_size,
        quantized_kv_start=quantized_kv_start,
    )

    def _log(resp):
        logging.info(
            "Generation stats: %d tokens @ %.1f tok/s "
            "(prompt: %d tokens @ %.1f tok/s, peak memory: %.2f GB)",
            resp.generation_tokens,
            resp.generation_tps,
            resp.prompt_tokens,
            resp.prompt_tps,
            resp.peak_memory,
        )

    @functools.wraps(orig)
    def stream_generate_with_stats(*args, **kwargs):
        logged = False
        last = None
        # mlx_lm.server breaks out of its consumption loop as soon as
        # finish_reason is set (server.py:1013) and runs in a worker thread, so
        # it may never resume or promptly close this generator. A post-loop or
        # `finally` log is therefore unreliable. Instead, log the terminal
        # response BEFORE yielding it — that always executes inside our own
        # generator step, before the consumer can break.
        try:
            for response in kv_bound(*args, **kwargs):
                last = response
                if not logged and getattr(response, "finish_reason", None) is not None:
                    _log(response)
                    logged = True
                yield response
        finally:
            # Fallback for paths that break without a finish_reason (e.g. client
            # disconnect). Best-effort: only runs if the generator is closed.
            if not logged and last is not None:
                _log(last)

    stream_generate_with_stats.kv_bound = kv_bound
    stream_generate_with_stats._kv_patched = True
    return stream_generate_with_stats


def patch_kv_quantization(
    kv_bits: int = KV_BITS,
    kv_group_size: int = KV_GROUP_SIZE,
    quantized_kv_start: int = QUANTIZED_KV_START,
) -> None:
    """Patch mlx_lm.server.stream_generate: 8-bit KV cache + tok/s logging.

    Idempotent: re-applying does not double-wrap. The server's call site does
    not pass the KV kwargs, so binding them is safe.
    """
    if getattr(server.stream_generate, "_kv_patched", False):
        return
    server.stream_generate = _wrap_stream_generate(
        server.stream_generate, kv_bits, kv_group_size, quantized_kv_start
    )


def force_single_stream() -> None:
    """Route every request through _serve_single (the stream_generate path).

    mlx_lm.server has two generation paths: _serve_single (uses the module-level
    stream_generate we patch) and a batched path built on BatchGenerator. The
    batched path is used for any batchable model with a seedless request — i.e.
    the normal case — and BatchGenerator has NO KV-cache quantization support
    (no kv_bits parameter). So without this, our KV quantization and tok/s
    logging never run for the real model. Disabling batching sends everything
    through _serve_single. Batching only helps with concurrent requests, which a
    single-user local coding agent does not have.
    """
    server.ResponseGenerator._is_batchable = lambda self, args: False


def main() -> None:
    patch_kv_quantization()
    force_single_stream()
    patch_tool_parser()
    server.main()


if __name__ == "__main__":
    main()
