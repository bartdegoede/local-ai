"""Launch mlx_lm.server with an 8-bit quantized KV cache.

mlx-lm 0.31.3's OpenAI server does not expose --kv-bits (upstream issue #1308),
so it would serve a full 256K context with an fp16 KV cache (~24GB) and crowd
the OS on a 48GB machine. The library already supports KV quantization via
stream_generate(kv_bits=...), so we bind those kwargs onto the server's
stream_generate reference before invoking its main().

All CLI flags are passed straight through to mlx_lm.server (e.g. --model,
--port, --max-tokens). Run via: uv run python scripts/serve_mlxlm.py ...
"""

import functools

import mlx_lm.server as server

KV_BITS = 8
KV_GROUP_SIZE = 64
QUANTIZED_KV_START = 5000


def patch_kv_quantization(
    kv_bits: int = KV_BITS,
    kv_group_size: int = KV_GROUP_SIZE,
    quantized_kv_start: int = QUANTIZED_KV_START,
) -> None:
    """Bind KV-cache quantization kwargs onto mlx_lm.server.stream_generate.

    Idempotent: re-applying does not double-wrap. The server's call site does
    not pass these kwargs, so binding them via functools.partial is safe.
    """
    if isinstance(server.stream_generate, functools.partial):
        return
    server.stream_generate = functools.partial(
        server.stream_generate,
        kv_bits=kv_bits,
        kv_group_size=kv_group_size,
        quantized_kv_start=quantized_kv_start,
    )


def main() -> None:
    patch_kv_quantization()
    server.main()


if __name__ == "__main__":
    main()
