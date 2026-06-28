import logging

import mlx.core as mx
import mlx_lm.server as server
from mlx_lm.generate import maybe_quantize_kv_cache
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from scripts.serve_mlxlm import _wrap_stream_generate, patch_kv_quantization


class FakeResp:
    """Stand-in for mlx_lm.generate.GenerationResponse with the stats fields."""

    def __init__(self, generation_tokens, generation_tps, prompt_tokens, prompt_tps, peak_memory):
        self.generation_tokens = generation_tokens
        self.generation_tps = generation_tps
        self.prompt_tokens = prompt_tokens
        self.prompt_tps = prompt_tps
        self.peak_memory = peak_memory


def test_patch_binds_kv_kwargs():
    orig = server.stream_generate
    try:
        patch_kv_quantization(kv_bits=8, kv_group_size=64, quantized_kv_start=5000)
        kw = server.stream_generate.kv_bound.keywords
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


def test_logs_tok_s_after_full_generation(caplog):
    # The wrapper must thread KV kwargs through and log the LAST response's stats.
    def fake_stream_generate(*args, **kwargs):
        assert kwargs["kv_bits"] == 8  # kwargs are threaded through to the real function
        assert kwargs["kv_group_size"] == 64
        assert kwargs["quantized_kv_start"] == 5000
        yield FakeResp(1, 10.0, 100, 500.0, 18.0)
        yield FakeResp(2, 42.5, 100, 500.0, 18.5)

    wrapped = _wrap_stream_generate(
        fake_stream_generate, kv_bits=8, kv_group_size=64, quantized_kv_start=5000
    )
    with caplog.at_level(logging.INFO):
        out = list(wrapped("prompt"))

    assert len(out) == 2  # every response is passed through unchanged
    messages = [r.getMessage() for r in caplog.records]
    assert any("42.5 tok/s" in m for m in messages), messages  # last response's gen tps
    assert any("18.50 GB" in m for m in messages), messages    # last response's peak memory


def test_logs_when_consumer_breaks_early(caplog):
    # mlx_lm.server breaks out of its `for gen in stream_generate(...)` loop as soon
    # as finish_reason is set (server.py:1013-1014), closing our generator with
    # GeneratorExit. Stats must STILL be logged for the last consumed response.
    def fake_stream_generate(*args, **kwargs):
        yield FakeResp(1, 10.0, 100, 500.0, 18.0)
        yield FakeResp(2, 42.5, 100, 500.0, 18.5)
        yield FakeResp(3, 99.9, 100, 500.0, 19.0)  # would-be next, never consumed

    wrapped = _wrap_stream_generate(
        fake_stream_generate, kv_bits=8, kv_group_size=64, quantized_kv_start=5000
    )
    gen = wrapped("prompt")
    with caplog.at_level(logging.INFO):
        next(gen)        # first response
        next(gen)        # second response (this is the "last" one the server saw)
        gen.close()      # server breaks the loop -> GeneratorExit raised at the yield

    messages = [r.getMessage() for r in caplog.records]
    assert any("42.5 tok/s" in m for m in messages), messages
