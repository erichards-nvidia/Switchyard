"""Unit tests for NemoSwitchyardLatencyRoutingStrategy."""

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nemo_switchyard.config.nemo_switchyard_latency_routing_strategy_config import (
    NemoSwitchyardLatencyRoutingStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.strategy.nemo_switchyard_latency_routing_strategy import (
    EndpointHealth,
    LatencyMeasuringStream,
    NemoSwitchyardLatencyRoutingStrategy,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ep(base_url: str, api_key: str = "test-key") -> NemoSwitchyardOpenAIClientStrategyConfig:
    return NemoSwitchyardOpenAIClientStrategyConfig(api_key=api_key, base_url=base_url)


def _config(
    *base_urls: str,
    model: str = "test-model",
    **kwargs,
) -> NemoSwitchyardLatencyRoutingStrategyConfig:
    return NemoSwitchyardLatencyRoutingStrategyConfig(
        endpoints=[_ep(url) for url in base_urls],
        model=model,
        **kwargs,
    )


def _make_strategy(
    config: NemoSwitchyardLatencyRoutingStrategyConfig,
) -> NemoSwitchyardLatencyRoutingStrategy:
    """Create a strategy with mocked OpenAILLMClient instances."""
    with patch(
        "nemo_switchyard.strategy.nemo_switchyard_latency_routing_strategy.OpenAILLMClient"
    ) as mock_cls:
        mock_cls.side_effect = lambda **kw: MagicMock(name=f"client-{kw.get('base_url')}")
        return NemoSwitchyardLatencyRoutingStrategy(config)


def _seed_state(
    strategy: NemoSwitchyardLatencyRoutingStrategy,
    endpoint_id: str,
    *,
    latency: float = 1.0,
    health: EndpointHealth = EndpointHealth.HEALTHY,
    request_count: int = 5,
    measured_ago: float = 0.0,
    degraded_ago: float | None = None,
) -> None:
    """Seed internal endpoint state for testing."""
    now = time.monotonic()
    s = strategy._state[endpoint_id]
    s.last_latency_s = latency
    s.last_measured_at = now - measured_ago
    s.health = health
    s.request_count = request_count
    if degraded_ago is not None:
        s.degraded_at = now - degraded_ago


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


class TestConfigValidation:
    def test_no_endpoints_raises(self):
        config = _config()
        with pytest.raises(ValueError, match="At least one endpoint"):
            _make_strategy(config)

    def test_duplicate_base_url_raises(self):
        config = NemoSwitchyardLatencyRoutingStrategyConfig(
            endpoints=[_ep("http://a/v1"), _ep("http://a/v1")],
            model="test-model",
        )
        with pytest.raises(ValueError, match="Duplicate endpoint"):
            _make_strategy(config)


# ---------------------------------------------------------------------------
# Single endpoint
# ---------------------------------------------------------------------------


class TestSingleEndpoint:
    async def test_single_endpoint_routes_all_traffic(self):
        config = _config("http://a/v1")
        strategy = _make_strategy(config)
        strategy._clients["http://a/v1"].acompletion = AsyncMock(return_value="response-a")

        ctx = ProxyContext()
        result = await strategy.aprocess(ctx, {"model": "test-model", "messages": []})
        assert result == "response-a"

    async def test_single_endpoint_sync(self):
        config = _config("http://a/v1")
        strategy = _make_strategy(config)
        strategy._clients["http://a/v1"].completion = MagicMock(return_value="response-a")

        ctx = ProxyContext()
        result = strategy.process(ctx, {"model": "test-model", "messages": []})
        assert result == "response-a"


# ---------------------------------------------------------------------------
# Random selection among healthy
# ---------------------------------------------------------------------------


class TestRandomSelectionAmongHealthy:
    def test_healthy_endpoints_selected_randomly(self):
        config = _config("http://a/v1", "http://b/v1", "http://c/v1")
        strategy = _make_strategy(config)

        for eid in strategy._state:
            _seed_state(strategy, eid, latency=1.0, health=EndpointHealth.HEALTHY)

        selections = {strategy._select_endpoint() for _ in range(100)}
        assert len(selections) > 1, "Should distribute across multiple endpoints"


# ---------------------------------------------------------------------------
# Degradation detection
# ---------------------------------------------------------------------------


class TestDegradation:
    def test_absolute_threshold_triggers_degradation(self):
        config = _config("http://a/v1", degradation_threshold_s=5.0)
        strategy = _make_strategy(config)
        _seed_state(strategy, "http://a/v1", latency=1.0)

        strategy._record("http://a/v1", 6.0)
        assert strategy._state["http://a/v1"].health == EndpointHealth.DEGRADED

    def test_relative_threshold_triggers_degradation(self):
        config = _config("http://a/v1", "http://b/v1", relative_factor=2.0)
        strategy = _make_strategy(config)
        _seed_state(strategy, "http://a/v1", latency=1.0)
        _seed_state(strategy, "http://b/v1", latency=1.0)

        strategy._record("http://b/v1", 2.5)
        assert strategy._state["http://b/v1"].health == EndpointHealth.DEGRADED

    def test_within_threshold_stays_healthy(self):
        config = _config("http://a/v1", degradation_threshold_s=10.0)
        strategy = _make_strategy(config)
        _seed_state(strategy, "http://a/v1", latency=1.0)

        strategy._record("http://a/v1", 3.0)
        assert strategy._state["http://a/v1"].health == EndpointHealth.HEALTHY

    def test_error_degrades_immediately(self):
        config = _config("http://a/v1")
        strategy = _make_strategy(config)
        _seed_state(strategy, "http://a/v1", latency=1.0)

        strategy._record_error("http://a/v1")
        assert strategy._state["http://a/v1"].health == EndpointHealth.DEGRADED


# ---------------------------------------------------------------------------
# Degraded endpoint skipped
# ---------------------------------------------------------------------------


class TestDegradedEndpointSkipped:
    def test_degraded_endpoint_not_selected_when_healthy_exist(self):
        config = _config("http://a/v1", "http://b/v1")
        strategy = _make_strategy(config)
        _seed_state(strategy, "http://a/v1", health=EndpointHealth.HEALTHY, latency=1.0)
        _seed_state(strategy, "http://b/v1", health=EndpointHealth.DEGRADED, degraded_ago=0.0)

        for _ in range(50):
            assert strategy._select_endpoint() == "http://a/v1"


# ---------------------------------------------------------------------------
# All degraded fallback
# ---------------------------------------------------------------------------


class TestAllDegradedFallback:
    def test_picks_least_bad_when_all_degraded(self):
        config = _config("http://a/v1", "http://b/v1", probe_interval_s=9999.0)
        strategy = _make_strategy(config)
        _seed_state(
            strategy, "http://a/v1",
            health=EndpointHealth.DEGRADED, latency=5.0, degraded_ago=0.0,
        )
        _seed_state(
            strategy, "http://b/v1",
            health=EndpointHealth.DEGRADED, latency=8.0, degraded_ago=0.0,
        )

        assert strategy._select_endpoint() == "http://a/v1"


# ---------------------------------------------------------------------------
# Probe after interval
# ---------------------------------------------------------------------------


class TestProbeAfterInterval:
    def test_degraded_endpoint_probed_after_interval(self):
        config = _config("http://a/v1", "http://b/v1", probe_interval_s=60.0)
        strategy = _make_strategy(config)
        _seed_state(strategy, "http://a/v1", health=EndpointHealth.DEGRADED, degraded_ago=61.0)
        _seed_state(strategy, "http://b/v1", health=EndpointHealth.DEGRADED, degraded_ago=10.0)

        assert strategy._select_endpoint() == "http://a/v1"

    def test_degraded_endpoint_not_probed_before_interval(self):
        config = _config("http://a/v1", "http://b/v1", probe_interval_s=60.0)
        strategy = _make_strategy(config)
        _seed_state(
            strategy, "http://a/v1",
            health=EndpointHealth.DEGRADED, latency=5.0, degraded_ago=10.0,
        )
        _seed_state(
            strategy, "http://b/v1",
            health=EndpointHealth.DEGRADED, latency=8.0, degraded_ago=10.0,
        )

        # Neither is due for probe, so picks least-bad
        assert strategy._select_endpoint() == "http://a/v1"


# ---------------------------------------------------------------------------
# Recovery on good probe
# ---------------------------------------------------------------------------


class TestRecoveryOnGoodProbe:
    def test_good_measurement_clears_degraded(self):
        config = _config("http://a/v1", degradation_threshold_s=10.0, relative_factor=100.0)
        strategy = _make_strategy(config)
        _seed_state(strategy, "http://a/v1", health=EndpointHealth.DEGRADED)

        strategy._record("http://a/v1", 2.0)
        assert strategy._state["http://a/v1"].health == EndpointHealth.HEALTHY


# ---------------------------------------------------------------------------
# Retry on error
# ---------------------------------------------------------------------------


class TestRetryOnError:
    async def test_retry_succeeds_on_second_endpoint(self):
        config = _config("http://a/v1", "http://b/v1", max_retries=1)
        strategy = _make_strategy(config)

        for eid in strategy._state:
            _seed_state(strategy, eid, health=EndpointHealth.HEALTHY)

        strategy._clients["http://a/v1"].acompletion = AsyncMock(
            side_effect=TimeoutError("timeout")
        )
        strategy._clients["http://b/v1"].acompletion = AsyncMock(return_value="response-b")

        # Force deterministic selection: a first, then b after a is degraded
        call_count = 0

        def _deterministic_select():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return "http://a/v1"
            return "http://b/v1"

        strategy._select_endpoint = _deterministic_select

        ctx = ProxyContext()
        result = await strategy.aprocess(ctx, {"model": "test-model", "messages": []})
        assert result == "response-b"
        assert strategy._state["http://a/v1"].health == EndpointHealth.DEGRADED

    async def test_retry_exhausted_raises(self):
        config = _config("http://a/v1", "http://b/v1", max_retries=1)
        strategy = _make_strategy(config)

        for eid in strategy._state:
            _seed_state(strategy, eid, health=EndpointHealth.HEALTHY)

        strategy._clients["http://a/v1"].acompletion = AsyncMock(
            side_effect=TimeoutError("timeout-a")
        )
        strategy._clients["http://b/v1"].acompletion = AsyncMock(
            side_effect=ConnectionError("conn-b")
        )

        call_count = 0

        def _round_robin():
            nonlocal call_count
            call_count += 1
            return "http://a/v1" if call_count == 1 else "http://b/v1"

        strategy._select_endpoint = _round_robin

        ctx = ProxyContext()
        with pytest.raises(ConnectionError, match="conn-b"):
            await strategy.aprocess(ctx, {"model": "test-model", "messages": []})

    async def test_retry_skips_failed_endpoint(self):
        config = _config("http://a/v1", "http://b/v1", max_retries=1)
        strategy = _make_strategy(config)

        for eid in strategy._state:
            _seed_state(strategy, eid, health=EndpointHealth.HEALTHY)

        strategy._clients["http://a/v1"].acompletion = AsyncMock(
            side_effect=TimeoutError("timeout")
        )
        strategy._clients["http://b/v1"].acompletion = AsyncMock(return_value="response-b")

        # After first call to a fails, a is degraded → _select_endpoint should pick b
        selected = []
        original_select = strategy._select_endpoint

        def _tracking_select():
            pick = original_select()
            selected.append(pick)
            return pick

        strategy._select_endpoint = _tracking_select

        # Seed a with much lower latency but it will fail
        _seed_state(strategy, "http://a/v1", latency=0.1, health=EndpointHealth.HEALTHY)
        _seed_state(strategy, "http://b/v1", latency=0.1, health=EndpointHealth.HEALTHY)

        ctx = ProxyContext()
        result = await strategy.aprocess(ctx, {"model": "test-model", "messages": []})
        assert result == "response-b"
        # Second selection should not be the same as first if first was a
        if selected[0] == "http://a/v1":
            assert selected[1] == "http://b/v1"


# ---------------------------------------------------------------------------
# Warmup round-robin
# ---------------------------------------------------------------------------


class TestWarmupRoundRobin:
    def test_round_robins_during_warmup(self):
        config = _config("http://a/v1", "http://b/v1", "http://c/v1", warmup_requests=3)
        strategy = _make_strategy(config)

        # All start as UNKNOWN with 0 requests
        selections = [strategy._select_endpoint() for _ in range(6)]
        unique = set(selections)
        assert len(unique) == 3, f"Should visit all 3 endpoints, got {unique}"


# ---------------------------------------------------------------------------
# Staleness
# ---------------------------------------------------------------------------


class TestStaleness:
    def test_healthy_reverts_to_unknown_after_staleness(self):
        config = _config("http://a/v1", staleness_threshold_s=60.0)
        strategy = _make_strategy(config)
        _seed_state(
            strategy, "http://a/v1",
            health=EndpointHealth.HEALTHY, measured_ago=61.0,
        )

        now = time.monotonic()
        assert strategy._effective_health("http://a/v1", now) == EndpointHealth.UNKNOWN

    def test_recent_measurement_stays_healthy(self):
        config = _config("http://a/v1", staleness_threshold_s=60.0)
        strategy = _make_strategy(config)
        _seed_state(
            strategy, "http://a/v1",
            health=EndpointHealth.HEALTHY, measured_ago=10.0,
        )

        now = time.monotonic()
        assert strategy._effective_health("http://a/v1", now) == EndpointHealth.HEALTHY


# ---------------------------------------------------------------------------
# UNKNOWN probed before DEGRADED
# ---------------------------------------------------------------------------


class TestUnknownProbedBeforeDegraded:
    def test_unknown_preferred_over_degraded(self):
        config = _config("http://a/v1", "http://b/v1", probe_interval_s=9999.0)
        strategy = _make_strategy(config)
        _seed_state(
            strategy, "http://a/v1",
            health=EndpointHealth.DEGRADED, latency=2.0, degraded_ago=0.0,
        )
        # b has enough requests but is stale → UNKNOWN
        _seed_state(
            strategy, "http://b/v1",
            health=EndpointHealth.HEALTHY, latency=1.0, measured_ago=9999.0,
        )

        # b should be selected (UNKNOWN via staleness, preferred over DEGRADED)
        config_obj = strategy._config
        config_obj.staleness_threshold_s = 60.0
        assert strategy._select_endpoint() == "http://b/v1"


# ---------------------------------------------------------------------------
# Streaming TTFB
# ---------------------------------------------------------------------------


class TestStreamingTTFB:
    async def test_ttfb_recorded_on_first_chunk(self):
        recorded_latencies = []

        async def _fake_iter():
            yield "chunk-1"
            yield "chunk-2"
            yield "chunk-3"

        stream = LatencyMeasuringStream(
            _fake_iter(),
            lambda lat: recorded_latencies.append(lat),
            time.perf_counter(),
        )

        chunks = []
        async for chunk in stream:
            chunks.append(chunk)

        assert chunks == ["chunk-1", "chunk-2", "chunk-3"]
        assert len(recorded_latencies) == 1
        assert recorded_latencies[0] > 0

    async def test_streaming_request_returns_measuring_stream(self):
        config = _config("http://a/v1")
        strategy = _make_strategy(config)
        _seed_state(strategy, "http://a/v1", health=EndpointHealth.HEALTHY)

        async def _fake_stream():
            yield "chunk"

        strategy._clients["http://a/v1"].acompletion = AsyncMock(
            return_value=_fake_stream()
        )

        ctx = ProxyContext()
        result = await strategy.aprocess(
            ctx, {"model": "test-model", "messages": [], "stream": True}
        )
        assert isinstance(result, LatencyMeasuringStream)


# ---------------------------------------------------------------------------
# Request preparation
# ---------------------------------------------------------------------------


class TestRequestPreparation:
    def test_model_override_from_config(self):
        config = _config("http://a/v1", model="override-model")
        strategy = _make_strategy(config)

        prepared = strategy._prepare_request(
            {"model": "original", "messages": [], "stream": False}
        )
        assert prepared["model"] == "override-model"

    def test_proxy_keys_stripped(self):
        config = _config("http://a/v1")
        strategy = _make_strategy(config)

        prepared = strategy._prepare_request(
            {"model": "test-model", "messages": [], "_proxy_session_id": "abc"}
        )
        assert "_proxy_session_id" not in prepared

    def test_no_model_raises(self):
        config = NemoSwitchyardLatencyRoutingStrategyConfig(
            endpoints=[_ep("http://a/v1")],
        )
        strategy = _make_strategy(config)

        with pytest.raises(ValueError, match="No model specified"):
            strategy._prepare_request({"messages": []})


# ---------------------------------------------------------------------------
# Effective health
# ---------------------------------------------------------------------------


class TestEffectiveHealth:
    def test_low_request_count_is_unknown(self):
        config = _config("http://a/v1", warmup_requests=3)
        strategy = _make_strategy(config)
        strategy._state["http://a/v1"].request_count = 2
        strategy._state["http://a/v1"].health = EndpointHealth.HEALTHY

        assert strategy._effective_health("http://a/v1", time.monotonic()) == EndpointHealth.UNKNOWN

    def test_degraded_stays_degraded(self):
        config = _config("http://a/v1")
        strategy = _make_strategy(config)
        _seed_state(strategy, "http://a/v1", health=EndpointHealth.DEGRADED)

        assert (
            strategy._effective_health("http://a/v1", time.monotonic())
            == EndpointHealth.DEGRADED
        )
