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
import logging

import mlx_lm.server as server

KV_BITS = 8
KV_GROUP_SIZE = 64
QUANTIZED_KV_START = 5000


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

    @functools.wraps(orig)
    def stream_generate_with_stats(*args, **kwargs):
        last = None
        # mlx_lm.server breaks out of its consumption loop as soon as
        # finish_reason is set (server.py:1013), which closes this generator
        # with GeneratorExit at the yield. The `finally` ensures stats are
        # still logged in that (normal) case, not only on full exhaustion.
        try:
            for response in kv_bound(*args, **kwargs):
                last = response
                yield response
        finally:
            if last is not None:
                logging.info(
                    "Generation stats: %d tokens @ %.1f tok/s "
                    "(prompt: %d tokens @ %.1f tok/s, peak memory: %.2f GB)",
                    last.generation_tokens,
                    last.generation_tps,
                    last.prompt_tokens,
                    last.prompt_tps,
                    last.peak_memory,
                )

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


def main() -> None:
    patch_kv_quantization()
    server.main()


if __name__ == "__main__":
    main()
