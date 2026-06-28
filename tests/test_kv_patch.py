import functools

import mlx.core as mx
import mlx_lm.server as server
from mlx_lm.generate import maybe_quantize_kv_cache
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from scripts.serve_mlxlm import patch_kv_quantization


def test_patch_binds_kv_kwargs():
    orig = server.stream_generate
    try:
        patch_kv_quantization(kv_bits=8, kv_group_size=64, quantized_kv_start=5000)
        assert isinstance(server.stream_generate, functools.partial)
        kw = server.stream_generate.keywords
        assert kw["kv_bits"] == 8
        assert kw["kv_group_size"] == 64
        assert kw["quantized_kv_start"] == 5000
    finally:
        server.stream_generate = orig


def test_patch_is_idempotent():
    orig = server.stream_generate
    try:
        patch_kv_quantization(kv_bits=8)
        once = server.stream_generate
        patch_kv_quantization(kv_bits=8)
        assert server.stream_generate is once  # not double-wrapped
    finally:
        server.stream_generate = orig


def test_quantization_activates_past_start():
    # A KV cache whose offset exceeds quantized_kv_start must convert to QuantizedKVCache.
    cache = [KVCache()]
    keys = mx.zeros((1, 8, 6000, 128))   # (batch, kv_heads, seq=6000, head_dim)
    values = mx.zeros((1, 8, 6000, 128))
    cache[0].update_and_fetch(keys, values)
    maybe_quantize_kv_cache(cache, quantized_kv_start=5000, kv_group_size=64, kv_bits=8)
    assert isinstance(cache[0], QuantizedKVCache)
