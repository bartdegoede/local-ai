import logging

import mlx.core as mx
import mlx_lm.server as server
from mlx_lm.generate import maybe_quantize_kv_cache
from mlx_lm.models.cache import KVCache, QuantizedKVCache

import mlx_lm.tool_parsers.qwen3_coder as qwen3_coder

from scripts.serve_mlxlm import (
    _loads_tolerant,
    _wrap_stream_generate,
    force_single_stream,
    patch_kv_quantization,
    patch_tool_parser,
)


class FakeResp:
    """Stand-in for mlx_lm.generate.GenerationResponse with the stats fields."""

    def __init__(
        self,
        generation_tokens,
        generation_tps,
        prompt_tokens,
        prompt_tps,
        peak_memory,
        finish_reason=None,
    ):
        self.generation_tokens = generation_tokens
        self.generation_tps = generation_tps
        self.prompt_tokens = prompt_tokens
        self.prompt_tps = prompt_tps
        self.peak_memory = peak_memory
        self.finish_reason = finish_reason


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


def test_threads_kv_kwargs_through():
    captured = {}

    def fake_stream_generate(*args, **kwargs):
        captured.update(kwargs)
        yield FakeResp(1, 10.0, 100, 500.0, 18.0, finish_reason="stop")

    wrapped = _wrap_stream_generate(
        fake_stream_generate, kv_bits=8, kv_group_size=64, quantized_kv_start=5000
    )
    list(wrapped("prompt"))
    assert captured["kv_bits"] == 8
    assert captured["kv_group_size"] == 64
    assert captured["quantized_kv_start"] == 5000


def test_logs_terminal_stats_even_if_generator_never_closed(caplog):
    # Reproduces the real server behavior: mlx_lm.server consumes tokens in a
    # worker thread and breaks the loop on finish_reason; it may never resume or
    # close our generator. Logging must NOT depend on a finally that only runs
    # on close. Here we deliberately KEEP the generator referenced (never close,
    # never exhaust) and assert the terminal stats were already logged.
    def fake_stream_generate(*args, **kwargs):
        yield FakeResp(1, 10.0, 100, 500.0, 18.0, finish_reason=None)
        yield FakeResp(2, 42.5, 100, 500.0, 18.5, finish_reason="stop")  # terminal
        yield FakeResp(3, 99.9, 100, 500.0, 19.0, finish_reason=None)    # never requested

    wrapped = _wrap_stream_generate(
        fake_stream_generate, kv_bits=8, kv_group_size=64, quantized_kv_start=5000
    )
    gen = wrapped("prompt")
    with caplog.at_level(logging.INFO):
        next(gen)  # first token
        next(gen)  # terminal token -> stats logged BEFORE this returns
        # gen stays referenced and open; no close(), no GC finalization

    messages = [r.getMessage() for r in caplog.records]
    assert any("42.5 tok/s" in m for m in messages), messages
    assert any("18.50 GB" in m for m in messages), messages
    assert gen is not None  # keep the generator alive (finally must not be relied on)


def test_does_not_double_log(caplog):
    # After logging the terminal response, exhausting the generator must not log again.
    def fake_stream_generate(*args, **kwargs):
        yield FakeResp(1, 10.0, 100, 500.0, 18.0, finish_reason=None)
        yield FakeResp(2, 42.5, 100, 500.0, 18.5, finish_reason="stop")

    wrapped = _wrap_stream_generate(
        fake_stream_generate, kv_bits=8, kv_group_size=64, quantized_kv_start=5000
    )
    with caplog.at_level(logging.INFO):
        list(wrapped("prompt"))  # full exhaustion (terminal logged, then finally fallback skipped)

    stat_logs = [m for m in (r.getMessage() for r in caplog.records) if "Generation stats" in m]
    assert len(stat_logs) == 1, stat_logs


def test_loads_tolerant_handles_unescaped_newlines():
    # Valid JSON still parses.
    assert _loads_tolerant('{"a": 1}') == {"a": 1}
    # Raw newlines inside a string value (what Qwen emits for code edits).
    payload = '[{"oldText": "def f():\n    pass", "newText": "def f():\n    return 1"}]'
    result = _loads_tolerant(payload)
    assert result[0]["oldText"] == "def f():\n    pass"
    assert result[0]["newText"] == "def f():\n    return 1"


def test_patch_tool_parser_recovers_multiline_edit():
    # The real crash: an array param whose strings contain literal newlines.
    # Unpatched, mlx-lm raises (json.loads -> ast.literal_eval both fail).
    orig = qwen3_coder._convert_param_value
    payload = '[{"oldText": "a\nb", "newText": "c\nd"}]'
    cfg = {"edits": {"type": "array"}}
    try:
        # Sanity: the original raises on this input.
        import pytest

        with pytest.raises((ValueError, SyntaxError)):
            orig(payload, "edits", cfg)
        # Patched: it recovers the structured value.
        patch_tool_parser()
        result = qwen3_coder._convert_param_value(payload, "edits", cfg)
        assert result == [{"oldText": "a\nb", "newText": "c\nd"}]
    finally:
        qwen3_coder._convert_param_value = orig


def test_patch_tool_parser_is_idempotent():
    orig = qwen3_coder._convert_param_value
    try:
        patch_tool_parser()
        once = qwen3_coder._convert_param_value
        patch_tool_parser()
        assert qwen3_coder._convert_param_value is once
    finally:
        qwen3_coder._convert_param_value = orig


def test_force_single_stream_disables_batching():
    # Batching must be disabled so requests reach _serve_single (the only path
    # that uses our patched stream_generate). Otherwise KV quant + logging never
    # run for a batchable model.
    orig = server.ResponseGenerator._is_batchable
    try:
        force_single_stream()
        assert server.ResponseGenerator._is_batchable(None, None) is False
    finally:
        server.ResponseGenerator._is_batchable = orig


def test_fallback_logs_when_no_finish_reason(caplog):
    # If a stream ends/closes without any finish_reason (e.g. client disconnect),
    # the finally fallback still logs the last seen response on close.
    def fake_stream_generate(*args, **kwargs):
        yield FakeResp(1, 10.0, 100, 500.0, 18.0, finish_reason=None)
        yield FakeResp(2, 33.3, 100, 500.0, 18.5, finish_reason=None)

    wrapped = _wrap_stream_generate(
        fake_stream_generate, kv_bits=8, kv_group_size=64, quantized_kv_start=5000
    )
    gen = wrapped("prompt")
    with caplog.at_level(logging.INFO):
        next(gen)
        next(gen)
        gen.close()  # disconnect -> GeneratorExit -> finally fallback

    messages = [r.getMessage() for r in caplog.records]
    assert any("33.3 tok/s" in m for m in messages), messages
