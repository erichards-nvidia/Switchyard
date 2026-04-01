"""Unit tests for the router plugin architecture.

Tests cover:
1. The NemoSwitchyardRouterPlugin base class contract
2. NemoSwitchyardPluginRouterStrategy (wrapping any plugin)
3. VLLMSemanticRouterPlugin (the example plugin)
4. RoutingStatsEndpoint compatibility with both strategy types
"""

from typing import Any, Optional
from unittest.mock import MagicMock

import pytest

from nemo_switchyard.config.nemo_switchyard_plugin_router_strategy_config import (
    PluginRouterStrategyConfig,
)
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.core.router_plugin import NemoSwitchyardRouterPlugin, RoutingDecision
from nemo_switchyard.strategy.nemo_switchyard_plugin_router_strategy import (
    NemoSwitchyardPluginRouterStrategy,
    PluginRoutingStats,
)

# ---------------------------------------------------------------------------
# Test fixtures: a simple router plugin for testing
# ---------------------------------------------------------------------------


class SimpleTestRouter(NemoSwitchyardRouterPlugin):
    """A deterministic test router: math → strong, everything else → weak."""

    def __init__(self, strong: str = "strong-model", weak: str = "weak-model"):
        self.strong = strong
        self.weak = weak
        self.initialized = False
        self.route_calls: list[str] = []

    @property
    def name(self) -> str:
        return "test-router"

    def initialize(self) -> None:
        self.initialized = True

    def route(
        self,
        prompt: Optional[str],
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> RoutingDecision:
        self.route_calls.append(prompt or "")
        if prompt and "math" in prompt.lower():
            return RoutingDecision(model=self.strong, metadata={"reason": "math_detected"})
        return RoutingDecision(model=self.weak, metadata={"reason": "default"})


# ---------------------------------------------------------------------------
# RoutingDecision
# ---------------------------------------------------------------------------


class TestRoutingDecision:
    def test_basic(self):
        d = RoutingDecision(model="gpt-4o")
        assert d.model == "gpt-4o"
        assert d.metadata == {}

    def test_with_metadata(self):
        d = RoutingDecision(model="gpt-4o", metadata={"score": 0.95})
        assert d.metadata["score"] == 0.95


# ---------------------------------------------------------------------------
# NemoSwitchyardRouterPlugin base class
# ---------------------------------------------------------------------------


class TestRouterPluginContract:
    def test_default_name_is_class_name(self):
        router = SimpleTestRouter()
        assert router.name == "test-router"

    def test_initialize_is_called(self):
        router = SimpleTestRouter()
        assert not router.initialized
        PluginRouterStrategyConfig()
        NemoSwitchyardPluginRouterStrategy(
            config=PluginRouterStrategyConfig(),
            router=router,
        )
        assert router.initialized

    def test_route_returns_routing_decision(self):
        router = SimpleTestRouter()
        decision = router.route("hello", [])
        assert isinstance(decision, RoutingDecision)
        assert decision.model == "weak-model"

    def test_route_with_math_prompt(self):
        router = SimpleTestRouter()
        decision = router.route("solve this math equation", [])
        assert decision.model == "strong-model"
        assert decision.metadata["reason"] == "math_detected"

    def test_default_get_stats_returns_none(self):
        router = SimpleTestRouter()
        assert router.get_stats() is None


# ---------------------------------------------------------------------------
# PluginRoutingStats
# ---------------------------------------------------------------------------


class TestPluginRoutingStats:
    def test_empty_stats(self):
        stats = PluginRoutingStats()
        result = stats.to_dict()
        assert result["total_requests"] == 0
        assert result["models"] == {}

    def test_record_updates_counts(self):
        stats = PluginRoutingStats()
        mock_response = MagicMock()
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 20
        mock_response.usage.total_tokens = 30

        stats.record("model-a", mock_response)
        stats.record("model-a", mock_response)
        stats.record("model-b", mock_response)

        result = stats.to_dict()
        assert result["total_requests"] == 3
        assert result["models"]["model-a"]["request_count"] == 2
        assert result["models"]["model-a"]["request_pct"] == pytest.approx(66.67, abs=0.01)
        assert result["models"]["model-b"]["request_count"] == 1
        assert result["models"]["model-a"]["total_tokens"] == 60


# ---------------------------------------------------------------------------
# NemoSwitchyardPluginRouterStrategy
# ---------------------------------------------------------------------------


class TestPluginRouterStrategy:
    def _make_strategy(self, **config_overrides):
        router = SimpleTestRouter()
        config = PluginRouterStrategyConfig(
            default_model="fallback-model",
            enable_stats=True,
            **config_overrides,
        )
        strategy = NemoSwitchyardPluginRouterStrategy(config=config, router=router)
        return strategy, router

    def test_extract_user_prompt(self):
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello world"},
        ]
        prompt = NemoSwitchyardPluginRouterStrategy.extract_user_prompt(messages)
        assert prompt == "Hello world"

    def test_extract_user_prompt_multi_turn(self):
        messages = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "Answer"},
            {"role": "user", "content": "Follow up about math"},
        ]
        prompt = NemoSwitchyardPluginRouterStrategy.extract_user_prompt(messages)
        assert prompt == "Follow up about math"

    def test_extract_user_prompt_no_user(self):
        messages = [{"role": "system", "content": "System only"}]
        prompt = NemoSwitchyardPluginRouterStrategy.extract_user_prompt(messages)
        assert prompt is None

    def test_extract_user_prompt_content_blocks(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image"},
                    {"type": "image_url", "image_url": {"url": "http://example.com/img.png"}},
                ],
            }
        ]
        prompt = NemoSwitchyardPluginRouterStrategy.extract_user_prompt(messages)
        assert prompt == "Describe this image"

    def test_process_routes_math_to_strong(self):
        strategy, router = self._make_strategy()
        mock_response = MagicMock(usage=MagicMock(
            prompt_tokens=10, completion_tokens=20, total_tokens=30,
        ))
        strategy._backend.completion = MagicMock(return_value=mock_response)

        ctx = ProxyContext()
        data = {"messages": [{"role": "user", "content": "solve math equation"}]}

        strategy.process(ctx, data)

        call_kwargs = strategy._backend.completion.call_args[1]
        assert call_kwargs["model"] == "strong-model"
        assert ctx.metadata["routing_decision"]["model"] == "strong-model"
        assert ctx.metadata["routing_decision"]["router"] == "test-router"

    def test_process_routes_general_to_weak(self):
        strategy, router = self._make_strategy()
        mock_response = MagicMock(usage=MagicMock(
            prompt_tokens=5, completion_tokens=10, total_tokens=15,
        ))
        strategy._backend.completion = MagicMock(return_value=mock_response)

        ctx = ProxyContext()
        data = {"messages": [{"role": "user", "content": "hello there"}]}

        strategy.process(ctx, data)

        call_kwargs = strategy._backend.completion.call_args[1]
        assert call_kwargs["model"] == "weak-model"

    def test_process_no_user_message_uses_default(self):
        strategy, _ = self._make_strategy()
        mock_response = MagicMock(usage=MagicMock(
            prompt_tokens=5, completion_tokens=10, total_tokens=15,
        ))
        strategy._backend.completion = MagicMock(return_value=mock_response)

        ctx = ProxyContext()
        data = {"messages": [{"role": "system", "content": "system prompt"}]}

        strategy.process(ctx, data)

        call_kwargs = strategy._backend.completion.call_args[1]
        assert call_kwargs["model"] == "fallback-model"

    def test_stats_tracking(self):
        strategy, _ = self._make_strategy()
        mock_response = MagicMock(usage=MagicMock(
            prompt_tokens=10, completion_tokens=20, total_tokens=30,
        ))
        strategy._backend.completion = MagicMock(return_value=mock_response)

        ctx = ProxyContext()

        strategy.process(ctx, {"messages": [{"role": "user", "content": "math problem"}]})
        strategy.process(ctx, {"messages": [{"role": "user", "content": "hello"}]})

        stats = strategy.get_routing_stats()
        assert stats["total_requests"] == 2
        assert stats["router_name"] == "test-router"
        assert "strong-model" in stats["models"]
        assert "weak-model" in stats["models"]

    def test_stats_reset(self):
        strategy, _ = self._make_strategy()
        mock_response = MagicMock(usage=MagicMock(
            prompt_tokens=5, completion_tokens=10, total_tokens=15,
        ))
        strategy._backend.completion = MagicMock(return_value=mock_response)

        ctx = ProxyContext()
        strategy.process(ctx, {"messages": [{"role": "user", "content": "hi"}]})

        strategy.reset_routing_stats()
        stats = strategy.get_routing_stats()
        assert stats["total_requests"] == 0

    def test_proxy_keys_stripped(self):
        strategy, _ = self._make_strategy()
        strategy._backend.completion = MagicMock(return_value=MagicMock(usage=None))

        ctx = ProxyContext()
        data = {
            "messages": [{"role": "user", "content": "hi"}],
            "_proxy_session_id": "abc123",
        }

        strategy.process(ctx, data)

        call_kwargs = strategy._backend.completion.call_args[1]
        assert "_proxy_session_id" not in call_kwargs

    def test_api_base_and_key_forwarded(self):
        strategy, _ = self._make_strategy(
            api_base="https://example.com/v1",
            api_key="test-key",
        )
        extra = strategy._backend._build_extra()
        assert extra["api_base"] == "https://example.com/v1"
        assert extra["api_key"] == "test-key"


# ---------------------------------------------------------------------------
# VLLMSemanticRouterPlugin
# ---------------------------------------------------------------------------


class TestVLLMSemanticRouterPlugin:
    def test_parse_classification_response(self):
        from nemo_switchyard.plugins.vllm_semantic_router import (
            VLLMSemanticRouterConfig,
            VLLMSemanticRouterPlugin,
        )

        plugin = VLLMSemanticRouterPlugin(VLLMSemanticRouterConfig(
            default_model="default-model",
        ))

        decision = plugin._parse_classification_response({
            "classification": {"category": "math_route", "confidence": 1.0, "processing_time_ms": 500},
            "recommended_model": "nvidia/openai/gpt-oss-120b",
            "routing_decision": "math_route",
            "matched_signals": {"keywords": ["math_keywords"], "domains": ["math"]},
            "decision_result": {"decision_name": "math_route", "confidence": 1.0, "matched_rules": ["keyword:math_keywords"]},
        })

        assert decision.model == "nvidia/openai/gpt-oss-120b"
        assert decision.metadata["decision"] == "math_route"
        assert decision.metadata["category"] == "math_route"
        assert decision.metadata["confidence"] == 1.0
        assert decision.metadata["signals"] == {"keywords": ["math_keywords"], "domains": ["math"]}
        assert decision.metadata["matched_rules"] == ["keyword:math_keywords"]

    def test_model_mapping(self):
        from nemo_switchyard.plugins.vllm_semantic_router import (
            VLLMSemanticRouterConfig,
            VLLMSemanticRouterPlugin,
        )

        plugin = VLLMSemanticRouterPlugin(VLLMSemanticRouterConfig(
            default_model="default-model",
            model_mapping={"nvidia/openai/gpt-oss-120b": "openai/nvidia/openai/gpt-oss-120b"},
        ))

        decision = plugin._parse_classification_response({
            "recommended_model": "nvidia/openai/gpt-oss-120b",
            "classification": {"category": "math_route", "confidence": 1.0},
        })

        assert decision.model == "openai/nvidia/openai/gpt-oss-120b"

    def test_fallback_on_no_model_in_response(self):
        from nemo_switchyard.plugins.vllm_semantic_router import (
            VLLMSemanticRouterConfig,
            VLLMSemanticRouterPlugin,
        )

        plugin = VLLMSemanticRouterPlugin(VLLMSemanticRouterConfig(
            default_model="my-default",
        ))

        decision = plugin._parse_classification_response({
            "classification": {"category": "general", "confidence": 0.5},
            "routing_decision": "general_route",
        })

        assert decision.model == "my-default"

    def test_route_with_none_prompt(self):
        from nemo_switchyard.plugins.vllm_semantic_router import (
            VLLMSemanticRouterConfig,
            VLLMSemanticRouterPlugin,
        )

        plugin = VLLMSemanticRouterPlugin(VLLMSemanticRouterConfig(
            default_model="fallback",
        ))

        decision = plugin.route(None, [])
        assert decision.model == "fallback"
        assert decision.metadata["reason"] == "no_prompt"

    def test_stats_tracking(self):
        from nemo_switchyard.plugins.vllm_semantic_router import (
            VLLMSemanticRouterConfig,
            VLLMSemanticRouterPlugin,
        )

        plugin = VLLMSemanticRouterPlugin(VLLMSemanticRouterConfig())
        plugin._classify_count = 10
        plugin._classify_errors = 2
        plugin._total_latency_ms = 500.0

        stats = plugin.get_stats()
        assert stats["classify_count"] == 10
        assert stats["classify_errors"] == 2
        assert stats["avg_latency_ms"] == 50.0

    def test_stats_reset(self):
        from nemo_switchyard.plugins.vllm_semantic_router import (
            VLLMSemanticRouterConfig,
            VLLMSemanticRouterPlugin,
        )

        plugin = VLLMSemanticRouterPlugin(VLLMSemanticRouterConfig())
        plugin._classify_count = 10
        plugin.reset_stats()

        assert plugin._classify_count == 0
