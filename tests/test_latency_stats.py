"""Tests for LatencyStats and latency tracking in the RouteLLM strategy."""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nemo_switchyard.config.nemo_switchyard_routellm_strategy_config import (
    ModelBackendConfig,
    ModelConfig,
    NemoSwitchyardRouteLLMStrategyConfig,
    ReasoningEffortPolicy,
)

os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake-key")

_RESOLVE_PATCH = (
    "nemo_switchyard.strategy.nemo_switchyard_routellm_strategy"
    ".NemoSwitchyardRouteLLMStrategy._resolve_model_info"
)


# ---------------------------------------------------------------------------
# Unit tests for LatencyStats dataclass
# ---------------------------------------------------------------------------


class TestLatencyStats:
    def _make(self, max_samples=10_000):
        from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
            LatencyStats,
        )
        return LatencyStats(max_samples=max_samples)

    def test_empty_stats(self):
        stats = self._make()
        d = stats.to_dict()
        assert d["count"] == 0
        assert d["min_ms"] == 0.0
        assert d["max_ms"] == 0.0
        assert d["avg_ms"] == 0.0
        assert d["p50_ms"] == 0.0
        assert d["p99_ms"] == 0.0

    def test_single_sample(self):
        stats = self._make()
        stats.record(42.5)
        d = stats.to_dict()
        assert d["count"] == 1
        assert d["min_ms"] == 42.5
        assert d["max_ms"] == 42.5
        assert d["avg_ms"] == 42.5
        assert d["p50_ms"] == 42.5
        assert d["p99_ms"] == 42.5

    def test_multiple_samples(self):
        stats = self._make()
        for v in [10.0, 20.0, 30.0, 40.0, 50.0]:
            stats.record(v)
        d = stats.to_dict()
        assert d["count"] == 5
        assert d["min_ms"] == 10.0
        assert d["max_ms"] == 50.0
        assert d["avg_ms"] == 30.0
        assert d["p50_ms"] == 30.0  # index 2 of sorted [10,20,30,40,50]

    def test_percentiles(self):
        stats = self._make()
        for i in range(100):
            stats.record(float(i))
        d = stats.to_dict()
        assert d["count"] == 100
        assert d["min_ms"] == 0.0
        assert d["max_ms"] == 99.0
        assert d["p50_ms"] == 50.0
        assert d["p99_ms"] == 99.0

    def test_ring_buffer_eviction(self):
        stats = self._make(max_samples=5)
        for i in range(10):
            stats.record(float(i))
        d = stats.to_dict()
        assert d["count"] == 10  # true total
        # Buffer holds 5 samples; exact values depend on ring buffer indexing
        assert len(stats._samples) == 5

    def test_count_reflects_total(self):
        stats = self._make(max_samples=3)
        for i in range(100):
            stats.record(float(i))
        assert stats.count == 100
        d = stats.to_dict()
        assert d["count"] == 100


# ---------------------------------------------------------------------------
# Integration tests for latency tracking in the strategy
# ---------------------------------------------------------------------------


def _make_strategy(**overrides):
    from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
        NemoSwitchyardRouteLLMStrategy,
    )

    defaults = dict(
        router_type="random",
        strong_model="strong-model",
        weak_model="weak-model",
        threshold=0.5,
        enable_stats=True,
    )
    defaults.update(overrides)
    config = NemoSwitchyardRouteLLMStrategyConfig(**defaults)
    with patch(_RESOLVE_PATCH, return_value=("test", None)):
        return NemoSwitchyardRouteLLMStrategy(config)


def _mock_response(model="test-model", response_ms=None):
    usage = MagicMock()
    usage.prompt_tokens = 10
    usage.completion_tokens = 20
    usage.total_tokens = 30
    usage.completion_tokens_details = None
    usage.prompt_tokens_details = None
    message = MagicMock()
    message.role = "assistant"
    message.content = "Hello"
    message.tool_calls = None
    message.model_extra = {}
    choice = MagicMock()
    choice.index = 0
    choice.message = message
    choice.finish_reason = "stop"
    resp = MagicMock()
    resp.id = "chatcmpl-test"
    resp.model = model
    resp.choices = [choice]
    resp.usage = usage
    # Explicitly control LiteLLM timing fields to avoid MagicMock auto-creation
    resp._response_ms = response_ms
    resp._hidden_params = None
    return resp


class TestStrategyLatencyTracking:
    def test_process_records_latency(self):
        strategy = _make_strategy(threshold=0.0)  # 100% strong
        mock_resp = _mock_response()
        ctx = MagicMock()
        ctx.metadata = {}
        data = {"messages": [{"role": "user", "content": "hi"}], "model": "test"}

        with patch.object(strategy, "_call_backend_sync", return_value=mock_resp):
            strategy.process(ctx, data)

        stats = strategy.get_routing_stats()
        strong_mcl = stats["strong"]["model_call_latency"]
        strong_tl = stats["strong"]["total_latency"]
        assert strong_mcl["count"] == 1
        assert strong_mcl["avg_ms"] > 0
        assert strong_tl["count"] == 1
        assert strong_tl["avg_ms"] >= strong_mcl["avg_ms"]
        # Weak should be empty
        assert stats["weak"]["model_call_latency"]["count"] == 0

    async def test_aprocess_records_latency(self):
        strategy = _make_strategy(threshold=1.0)  # 100% weak
        mock_resp = _mock_response()
        ctx = MagicMock()
        ctx.metadata = {}
        data = {"messages": [{"role": "user", "content": "hi"}], "model": "test"}

        with patch.object(
            strategy, "_call_backend_async", new_callable=AsyncMock, return_value=mock_resp
        ):
            await strategy.aprocess(ctx, data)

        stats = strategy.get_routing_stats()
        weak_mcl = stats["weak"]["model_call_latency"]
        weak_tl = stats["weak"]["total_latency"]
        assert weak_mcl["count"] == 1
        assert weak_mcl["avg_ms"] > 0
        assert weak_tl["count"] == 1
        # Strong should be empty
        assert stats["strong"]["model_call_latency"]["count"] == 0

    def test_latency_in_stats_response_shape(self):
        strategy = _make_strategy(threshold=0.0)
        mock_resp = _mock_response()
        ctx = MagicMock()
        ctx.metadata = {}
        data = {"messages": [{"role": "user", "content": "hi"}], "model": "test"}

        with patch.object(strategy, "_call_backend_sync", return_value=mock_resp):
            strategy.process(ctx, data)

        stats = strategy.get_routing_stats()
        # Verify shape of latency dicts
        for tier in ("strong", "weak"):
            for key in ("model_call_latency", "total_latency"):
                lat = stats[tier][key]
                assert "count" in lat
                assert "min_ms" in lat
                assert "max_ms" in lat
                assert "avg_ms" in lat
                assert "p50_ms" in lat
                assert "p99_ms" in lat

    def test_reset_clears_latency(self):
        strategy = _make_strategy(threshold=0.0)
        mock_resp = _mock_response()
        ctx = MagicMock()
        ctx.metadata = {}
        data = {"messages": [{"role": "user", "content": "hi"}], "model": "test"}

        with patch.object(strategy, "_call_backend_sync", return_value=mock_resp):
            strategy.process(ctx, data)

        assert strategy.get_routing_stats()["strong"]["model_call_latency"]["count"] == 1
        strategy.reset_routing_stats()
        stats = strategy.get_routing_stats()
        assert stats["strong"]["model_call_latency"]["count"] == 0
        assert stats["weak"]["model_call_latency"]["count"] == 0

    def test_stats_disabled_no_latency(self):
        strategy = _make_strategy(enable_stats=False)
        stats = strategy.get_routing_stats()
        # When stats disabled, no latency keys in the response
        assert "model_call_latency" not in stats.get("strong", {})


# ---------------------------------------------------------------------------
# Tests for LiteLLM _response_ms extraction
# ---------------------------------------------------------------------------


class TestLiteLLMResponseMsExtraction:
    def _extract(self, response):
        from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
            NemoSwitchyardRouteLLMStrategy,
        )
        return NemoSwitchyardRouteLLMStrategy._extract_litellm_response_ms(response)

    def test_direct_attribute(self):
        resp = MagicMock()
        resp._response_ms = 1234.5
        assert self._extract(resp) == 1234.5

    def test_hidden_params_dict(self):
        resp = MagicMock(spec=[])  # no _response_ms attribute
        resp._hidden_params = {"_response_ms": 999.0}
        assert self._extract(resp) == 999.0

    def test_hidden_params_object(self):
        hidden = MagicMock()
        hidden._response_ms = 555.5
        resp = MagicMock(spec=[])
        resp._hidden_params = hidden
        assert self._extract(resp) == 555.5

    def test_no_timing_returns_none(self):
        resp = MagicMock(spec=[])  # no _response_ms, no _hidden_params
        assert self._extract(resp) is None

    def test_none_response_ms_returns_none(self):
        resp = MagicMock()
        resp._response_ms = None
        resp._hidden_params = None
        assert self._extract(resp) is None

    def test_prefers_litellm_ms_over_fallback(self):
        """When LiteLLM provides _response_ms, it should be used instead of perf_counter fallback."""
        strategy = _make_strategy(threshold=0.0)
        mock_resp = _mock_response(response_ms=42.0)
        ctx = MagicMock()
        ctx.metadata = {}
        data = {"messages": [{"role": "user", "content": "hi"}], "model": "test"}

        with patch.object(strategy, "_call_backend_sync", return_value=mock_resp):
            strategy.process(ctx, data)

        stats = strategy.get_routing_stats()
        # The recorded model_call_latency should be 42.0ms (from LiteLLM), not the perf_counter value
        assert stats["strong"]["model_call_latency"]["avg_ms"] == 42.0

    def test_fallback_when_no_litellm_ms(self):
        """When response has no _response_ms, perf_counter fallback is used."""
        strategy = _make_strategy(threshold=0.0)
        mock_resp = _mock_response()
        # Ensure no LiteLLM timing
        mock_resp._response_ms = None
        mock_resp._hidden_params = None
        ctx = MagicMock()
        ctx.metadata = {}
        data = {"messages": [{"role": "user", "content": "hi"}], "model": "test"}

        with patch.object(strategy, "_call_backend_sync", return_value=mock_resp):
            strategy.process(ctx, data)

        stats = strategy.get_routing_stats()
        # Should still have a recorded value (from perf_counter fallback)
        assert stats["strong"]["model_call_latency"]["count"] == 1
        assert stats["strong"]["model_call_latency"]["avg_ms"] > 0
