"""Integration tests for NemoSwitchyardLatencyRoutingStrategy.

These tests make real LLM calls through the latency routing strategy to
validate end-to-end routing across endpoints on the NVIDIA Inference Hub.

Prerequisites:
    - NVIDIA_API_KEY environment variable (or secrets/secrets.json)

Run with:
    pytest tests/offline_production_tests/test_latency_routing_strategy.py -v

    # A single class:
    pytest tests/offline_production_tests/test_latency_routing_strategy.py -v -k TestLatencyRoutingNonStreaming
"""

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
    NemoSwitchyardLatencyRoutingStrategy,
)
from tests.offline_production_tests.conftest import get_nvidia_config

pytestmark = pytest.mark.integration

_nvidia = get_nvidia_config()
_skip_reason = "NVIDIA_API_KEY not set (required for latency routing integration tests)"

MODEL_OPENAI = "openai/openai/gpt-5.2"
MODEL_AZURE = "azure/openai/gpt-5.2"

SIMPLE_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello! Can you help me?"},
]


def _endpoint(model: str | None = None) -> NemoSwitchyardOpenAIClientStrategyConfig:
    """Build an endpoint config pointing at the NVIDIA backend."""
    return NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=_nvidia["api_key"],
        base_url=_nvidia["base_url"],
        model=model,
    )


def _make_strategy(
    model: str | None = None,
    endpoints: list[NemoSwitchyardOpenAIClientStrategyConfig] | None = None,
    **kwargs,
) -> NemoSwitchyardLatencyRoutingStrategy:
    """Create a latency routing strategy with NVIDIA backend endpoints."""
    if endpoints is None:
        endpoints = [_endpoint()]
    return NemoSwitchyardLatencyRoutingStrategy(
        NemoSwitchyardLatencyRoutingStrategyConfig(
            endpoints=endpoints,
            model=model,
            **kwargs,
        )
    )


def _chat_request(model: str, stream: bool = False) -> dict:
    """Build a chat completions request dict for the given model."""
    return {
        "model": model,
        "messages": SIMPLE_MESSAGES,
        "max_tokens": 1024,
        "stream": stream,
    }


# ================================================================== #
# Non-streaming tests
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLatencyRoutingNonStreaming:
    """Non-streaming requests through the latency routing strategy."""

    async def test_openai_model(self):
        """openai/openai/gpt-5.2 returns a valid response."""
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request(MODEL_OPENAI))

        assert response.choices[0].message.content
        assert response.choices[0].message.role == "assistant"

    async def test_azure_model(self):
        """azure/openai/gpt-5.2 returns a valid response."""
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            "model": MODEL_AZURE,
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Give me a 1-line summary of RTX."},
            ],
            "stream": False,
        })

        assert response.choices[0].message.content
        assert response.choices[0].message.role == "assistant"

    async def test_response_has_usage(self):
        """Response should include token usage statistics."""
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request(MODEL_OPENAI))

        assert response.usage is not None
        assert response.usage.prompt_tokens > 0
        assert response.usage.completion_tokens > 0

    async def test_model_override_from_config(self):
        """Strategy-level model override should be applied to the request."""
        strategy = _make_strategy(model=MODEL_OPENAI)
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            "messages": SIMPLE_MESSAGES,
            "max_tokens": 1024,
        })

        assert response.choices[0].message.content

    def test_sync_process(self):
        """Synchronous process() path works with real LLM."""
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = strategy.process(ctx, _chat_request(MODEL_AZURE))

        assert response.choices[0].message.content
        assert response.choices[0].message.role == "assistant"


# ================================================================== #
# Streaming tests
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLatencyRoutingStreaming:
    """Streaming requests through the latency routing strategy."""

    async def test_openai_model_streaming(self):
        """Streaming openai/openai/gpt-5.2 yields content chunks."""
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request(MODEL_OPENAI, stream=True))

        chunks = [chunk async for chunk in response]
        assert len(chunks) >= 2, "Expected at least one content chunk + stop chunk"

        text_parts = [
            c.choices[0].delta.content
            for c in chunks
            if c.choices and c.choices[0].delta and c.choices[0].delta.content
        ]
        full_text = "".join(text_parts)
        assert len(full_text) > 0

    async def test_azure_model_streaming(self):
        """Streaming azure/openai/gpt-5.2 yields content chunks."""
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request(MODEL_AZURE, stream=True))

        chunks = [chunk async for chunk in response]
        assert len(chunks) >= 2

        text_parts = [
            c.choices[0].delta.content
            for c in chunks
            if c.choices and c.choices[0].delta and c.choices[0].delta.content
        ]
        full_text = "".join(text_parts)
        assert len(full_text) > 0

    async def test_streaming_stop_reason(self):
        """Last chunk should have finish_reason='stop'."""
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request(MODEL_OPENAI, stream=True))

        chunks = [chunk async for chunk in response]
        last = chunks[-1]
        assert last.choices[0].finish_reason == "stop"


# ================================================================== #
# Endpoint health tracking
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLatencyRoutingHealth:
    """Verify endpoint health state transitions after real requests."""

    async def test_endpoint_becomes_healthy_after_request(self):
        """After a successful request the endpoint should be HEALTHY."""
        strategy = _make_strategy(warmup_requests=1)
        ctx = ProxyContext()
        await strategy.aprocess(ctx, _chat_request(MODEL_OPENAI))

        states = list(strategy._state.values())
        assert len(states) == 1
        state = states[0]
        assert state.request_count >= 1
        assert state.health == EndpointHealth.HEALTHY

    async def test_latency_is_recorded(self):
        """After a successful request, last_latency_s should be positive."""
        strategy = _make_strategy(warmup_requests=1)
        ctx = ProxyContext()
        await strategy.aprocess(ctx, _chat_request(MODEL_AZURE))

        state = list(strategy._state.values())[0]
        assert state.last_latency_s > 0
        assert state.last_measured_at > 0


# ================================================================== #
# Multi-endpoint routing
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLatencyRoutingMultiEndpoint:
    """Routing across multiple endpoints pointed at the same backend.

    Both endpoints target the NVIDIA Inference Hub; the strategy should
    distribute requests and track health independently.
    """

    async def test_two_endpoints_both_receive_traffic(self):
        """With warmup, both endpoints should get at least one request.

        ``warmup_requests=3`` keeps both endpoints in UNKNOWN state long
        enough for the round-robin warmup logic to probe each one.
        """
        ep1 = NemoSwitchyardOpenAIClientStrategyConfig(
            api_key=_nvidia["api_key"],
            base_url=_nvidia["base_url"],
        )
        ep2 = NemoSwitchyardOpenAIClientStrategyConfig(
            api_key=_nvidia["api_key"],
            base_url=_nvidia["base_url"] + "/",
        )
        strategy = _make_strategy(
            model=MODEL_OPENAI,
            endpoints=[ep1, ep2],
            warmup_requests=3,
        )
        ctx = ProxyContext()

        for _ in range(4):
            await strategy.aprocess(ctx, {
                "messages": SIMPLE_MESSAGES,
                "max_tokens": 256,
            })

        counts = [s.request_count for s in strategy._state.values()]
        assert all(c >= 1 for c in counts), (
            f"Expected both endpoints to receive traffic, got counts: {counts}"
        )
