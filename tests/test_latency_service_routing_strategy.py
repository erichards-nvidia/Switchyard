"""Unit tests for NemoSwitchyardLatencyServiceRoutingStrategy."""

import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from nemo_switchyard.config.nemo_switchyard_latency_service_routing_strategy_config import (
    NemoSwitchyardLatencyServiceRoutingStrategyConfig,
)
from nemo_switchyard.config.openai_client import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.strategy.nemo_switchyard_latency_service_routing_strategy import (
    EndpointHealthStatus,
    NemoSwitchyardLatencyServiceRoutingStrategy,
    _HealthPoller,
)

LATENCY_SERVICE_URL = "http://latency-service.test:8080"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ep(model: str, base_url: str = "http://llm.test") -> NemoSwitchyardOpenAIClientStrategyConfig:
    return NemoSwitchyardOpenAIClientStrategyConfig(
        model=model, base_url=base_url, api_key="test-key",
    )


def _config(
    *models: str,
    **kwargs,
) -> NemoSwitchyardLatencyServiceRoutingStrategyConfig:
    return NemoSwitchyardLatencyServiceRoutingStrategyConfig(
        latency_service_url=LATENCY_SERVICE_URL,
        endpoints=[_ep(m, base_url=f"http://llm-{m}.test") for m in models],
        **kwargs,
    )


def _make_strategy(
    config: NemoSwitchyardLatencyServiceRoutingStrategyConfig,
) -> NemoSwitchyardLatencyServiceRoutingStrategy:
    """Create a strategy with mocked OpenAILLMClient and stopped poller."""
    with patch(
        "nemo_switchyard.strategy.nemo_switchyard_latency_service_routing_strategy.OpenAILLMClient"
    ) as mock_cls:
        mock_cls.side_effect = lambda **kw: MagicMock(
            name=f"client-{kw.get('base_url')}"
        )
        with patch.object(_HealthPoller, "start"):
            strategy = NemoSwitchyardLatencyServiceRoutingStrategy(config)
    return strategy


def _set_health(
    strategy: NemoSwitchyardLatencyServiceRoutingStrategy,
    health_map: dict[str, EndpointHealthStatus],
) -> None:
    """Directly set the health cache for testing."""
    with strategy._cache_lock:
        for model_id, status in health_map.items():
            strategy._health_cache[model_id] = status


# ---------------------------------------------------------------------------
# Health poller helpers
# ---------------------------------------------------------------------------


def _make_poller(
    model_ids: list[str],
    health_cache: dict[str, EndpointHealthStatus],
    poll_interval_s: float = 100.0,
) -> _HealthPoller:
    """Create a poller with a mocked httpx client."""
    cache_lock = threading.Lock()
    poller = _HealthPoller(
        latency_service_url=LATENCY_SERVICE_URL,
        model_ids=model_ids,
        health_cache=health_cache,
        cache_lock=cache_lock,
        poll_interval_s=poll_interval_s,
        poll_timeout_s=5.0,
    )
    return poller


def _health_response(status_code: int, **kwargs) -> httpx.Response:
    """Build an httpx.Response with a dummy request (needed for raise_for_status)."""
    return httpx.Response(
        status_code,
        request=httpx.Request("GET", LATENCY_SERVICE_URL + "/v1/endpoints/health"),
        **kwargs,
    )


def _mock_health_response(
    poller: _HealthPoller,
    response: httpx.Response,
) -> None:
    """Replace the poller's httpx client with a mock returning *response*."""
    mock_client = MagicMock()
    mock_client.get.return_value = response
    poller._http_client = mock_client


def _run_one_poll(poller: _HealthPoller) -> None:
    """Execute exactly one poll iteration."""
    original_wait = poller._stop_event.wait
    call_count = 0

    def _wait_then_stop(timeout=None):
        nonlocal call_count
        call_count += 1
        if call_count >= 1:
            poller._stop_event.set()
        return original_wait(timeout=0)

    poller._stop_event.wait = _wait_then_stop
    poller.run()


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


class TestConfigValidation:
    def test_no_endpoints_raises(self):
        config = _config()
        with pytest.raises(ValueError, match="At least one endpoint"):
            _make_strategy(config)

    def test_single_endpoint_ok(self):
        config = _config("model-A")
        strategy = _make_strategy(config)
        assert "model-A" in strategy._clients

    def test_missing_model_raises(self):
        config = NemoSwitchyardLatencyServiceRoutingStrategyConfig(
            latency_service_url=LATENCY_SERVICE_URL,
            endpoints=[NemoSwitchyardOpenAIClientStrategyConfig(base_url="http://test")],
        )
        with pytest.raises(ValueError, match="must have a 'model' field"):
            _make_strategy(config)

    def test_duplicate_model_raises(self):
        config = NemoSwitchyardLatencyServiceRoutingStrategyConfig(
            latency_service_url=LATENCY_SERVICE_URL,
            endpoints=[_ep("model-A"), _ep("model-A", base_url="http://other")],
        )
        with pytest.raises(ValueError, match="Duplicate model ID"):
            _make_strategy(config)


# ---------------------------------------------------------------------------
# Tiered endpoint selection
# ---------------------------------------------------------------------------


class TestEndpointSelection:
    def test_healthy_preferred_over_unknown(self):
        config = _config("model-A", "model-B")
        strategy = _make_strategy(config)
        _set_health(strategy, {
            "model-A": EndpointHealthStatus.HEALTHY,
            "model-B": EndpointHealthStatus.UNKNOWN,
        })
        picks = {strategy._select_endpoint() for _ in range(50)}
        assert picks == {"model-A"}

    def test_unknown_preferred_over_degraded(self):
        config = _config("model-A", "model-B")
        strategy = _make_strategy(config)
        _set_health(strategy, {
            "model-A": EndpointHealthStatus.UNKNOWN,
            "model-B": EndpointHealthStatus.DEGRADED,
        })
        picks = {strategy._select_endpoint() for _ in range(50)}
        assert picks == {"model-A"}

    def test_all_healthy_random_distribution(self):
        config = _config("model-A", "model-B", "model-C")
        strategy = _make_strategy(config)
        _set_health(strategy, {
            "model-A": EndpointHealthStatus.HEALTHY,
            "model-B": EndpointHealthStatus.HEALTHY,
            "model-C": EndpointHealthStatus.HEALTHY,
        })
        picks = {strategy._select_endpoint() for _ in range(200)}
        assert len(picks) > 1

    def test_all_degraded_still_picks(self):
        config = _config("model-A", "model-B")
        strategy = _make_strategy(config)
        _set_health(strategy, {
            "model-A": EndpointHealthStatus.DEGRADED,
            "model-B": EndpointHealthStatus.DEGRADED,
        })
        pick = strategy._select_endpoint()
        assert pick in {"model-A", "model-B"}

    def test_initial_state_is_unknown(self):
        config = _config("model-A", "model-B")
        strategy = _make_strategy(config)
        assert strategy._health_cache["model-A"] == EndpointHealthStatus.UNKNOWN
        assert strategy._health_cache["model-B"] == EndpointHealthStatus.UNKNOWN


# ---------------------------------------------------------------------------
# Retry with dedup
# ---------------------------------------------------------------------------


class TestRetryDedup:
    async def test_retry_avoids_same_endpoint(self):
        config = _config("model-A", "model-B", max_retries=1)
        strategy = _make_strategy(config)
        _set_health(strategy, {
            "model-A": EndpointHealthStatus.HEALTHY,
            "model-B": EndpointHealthStatus.HEALTHY,
        })

        fail_mock = AsyncMock(side_effect=RuntimeError("down"))
        success_mock = AsyncMock(return_value={"choices": []})

        strategy._clients["model-A"].acompletion = fail_mock
        strategy._clients["model-B"].acompletion = success_mock

        ctx = ProxyContext()
        result = await strategy.aprocess(ctx, {"messages": []})

        assert result == {"choices": []}
        assert success_mock.called

    async def test_all_retries_exhausted_raises(self):
        config = _config("model-A", "model-B", max_retries=1)
        strategy = _make_strategy(config)

        for mid in strategy._clients:
            strategy._clients[mid].acompletion = AsyncMock(
                side_effect=RuntimeError("down")
            )

        ctx = ProxyContext()
        with pytest.raises(RuntimeError, match="down"):
            await strategy.aprocess(ctx, {"messages": []})

    async def test_sync_retry_avoids_same_endpoint(self):
        config = _config("model-A", "model-B", max_retries=1)
        strategy = _make_strategy(config)
        _set_health(strategy, {
            "model-A": EndpointHealthStatus.HEALTHY,
            "model-B": EndpointHealthStatus.HEALTHY,
        })

        fail_mock = MagicMock(side_effect=RuntimeError("down"))
        success_mock = MagicMock(return_value={"choices": []})

        strategy._clients["model-A"].completion = fail_mock
        strategy._clients["model-B"].completion = success_mock

        ctx = ProxyContext()
        result = strategy.process(ctx, {"messages": []})

        assert result == {"choices": []}
        assert success_mock.called


# ---------------------------------------------------------------------------
# Request processing
# ---------------------------------------------------------------------------


class TestRequestProcessing:
    async def test_aprocess_returns_response(self):
        config = _config("model-A")
        strategy = _make_strategy(config)
        expected = {"id": "resp-1", "choices": []}
        strategy._clients["model-A"].acompletion = AsyncMock(return_value=expected)

        ctx = ProxyContext()
        result = await strategy.aprocess(ctx, {"messages": []})

        assert result == expected
        assert ctx.metadata["_latency_service_model"] == "model-A"

    async def test_process_returns_response(self):
        config = _config("model-A")
        strategy = _make_strategy(config)
        expected = {"id": "resp-1", "choices": []}
        strategy._clients["model-A"].completion = MagicMock(return_value=expected)

        ctx = ProxyContext()
        result = strategy.process(ctx, {"messages": []})

        assert result == expected
        assert ctx.metadata["_latency_service_model"] == "model-A"

    async def test_model_id_set_on_request(self):
        """The selected model ID should be set on the outgoing request."""
        config = _config("model-A")
        strategy = _make_strategy(config)
        strategy._clients["model-A"].acompletion = AsyncMock(return_value={})

        ctx = ProxyContext()
        await strategy.aprocess(ctx, {"model": "original-model", "messages": []})

        call_kwargs = strategy._clients["model-A"].acompletion.call_args[1]
        assert call_kwargs["model"] == "model-A"

    async def test_proxy_keys_stripped(self):
        config = _config("model-A")
        strategy = _make_strategy(config)
        strategy._clients["model-A"].acompletion = AsyncMock(return_value={})

        ctx = ProxyContext()
        await strategy.aprocess(
            ctx,
            {"messages": [], "_proxy_internal": "x"},
        )

        call_kwargs = strategy._clients["model-A"].acompletion.call_args[1]
        assert "_proxy_internal" not in call_kwargs


# ---------------------------------------------------------------------------
# Readiness
# ---------------------------------------------------------------------------


class TestReadiness:
    def test_not_ready_before_first_poll(self):
        config = _config("model-A")
        strategy = _make_strategy(config)
        assert strategy.is_ready() is False

    def test_ready_after_first_poll(self):
        config = _config("model-A")
        strategy = _make_strategy(config)
        strategy._poller._poll_count = 1
        assert strategy.is_ready() is True


# ---------------------------------------------------------------------------
# Health poller
# ---------------------------------------------------------------------------


class TestHealthPoller:
    def test_poll_updates_cache(self):
        health_cache: dict[str, EndpointHealthStatus] = {
            "model-A": EndpointHealthStatus.UNKNOWN,
            "model-B": EndpointHealthStatus.UNKNOWN,
        }
        poller = _make_poller(["model-A", "model-B"], health_cache)

        response_data = {
            "endpoint_health": {
                "model-A": {"status": "healthy", "last_latency_ms": 100.0},
                "model-B": {"status": "degraded", "last_latency_ms": 1500.0},
            }
        }
        _mock_health_response(
            poller,
            _health_response(200, json=response_data),
        )
        _run_one_poll(poller)

        assert health_cache["model-A"] == EndpointHealthStatus.HEALTHY
        assert health_cache["model-B"] == EndpointHealthStatus.DEGRADED
        assert poller.has_polled

    def test_poll_failure_resets_to_unknown(self):
        """When the Latency Service is unreachable, all endpoints reset to
        UNKNOWN so the strategy falls back to random routing."""
        health_cache: dict[str, EndpointHealthStatus] = {
            "model-A": EndpointHealthStatus.HEALTHY,
            "model-B": EndpointHealthStatus.DEGRADED,
        }
        poller = _make_poller(["model-A", "model-B"], health_cache)
        _mock_health_response(poller, _health_response(500))
        _run_one_poll(poller)

        assert health_cache["model-A"] == EndpointHealthStatus.UNKNOWN
        assert health_cache["model-B"] == EndpointHealthStatus.UNKNOWN
        assert not poller.has_polled

    def test_poll_ignores_unknown_model_ids(self):
        health_cache: dict[str, EndpointHealthStatus] = {
            "model-A": EndpointHealthStatus.UNKNOWN,
        }
        poller = _make_poller(["model-A"], health_cache)

        response_data = {
            "endpoint_health": {
                "model-A": {"status": "healthy", "last_latency_ms": 100.0},
                "model-UNKNOWN": {"status": "degraded", "last_latency_ms": 999.0},
            }
        }
        _mock_health_response(
            poller,
            _health_response(200, json=response_data),
        )
        _run_one_poll(poller)

        assert health_cache["model-A"] == EndpointHealthStatus.HEALTHY
        assert "model-UNKNOWN" not in health_cache

    def test_stop_event_terminates_poller(self):
        health_cache: dict[str, EndpointHealthStatus] = {
            "model-A": EndpointHealthStatus.UNKNOWN,
        }
        poller = _make_poller(["model-A"], health_cache, poll_interval_s=0.05)
        _mock_health_response(
            poller,
            _health_response(200, json={"endpoint_health": {
                "model-A": {"status": "healthy", "last_latency_ms": 50.0},
            }}),
        )

        poller.start()
        time.sleep(0.15)
        poller.stop()
        poller.join(timeout=2.0)

        assert not poller.is_alive()
        assert poller.has_polled
