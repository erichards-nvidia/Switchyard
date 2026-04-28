"""Unit and integration tests for RandomRoutingFactory stats wiring."""

from __future__ import annotations

import pytest

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request import OpenAIChatRequest
from nemo_switchyard.foundation.infra.backends.backend_tier import BackendFormat, BackendTier
from nemo_switchyard.foundation.infra.backends.random_routing_llm_backend import (
    RandomRoutingLLMBackend,
)
from nemo_switchyard.foundation.infra.backends.stats_llm_backend import StatsLLMBackend
from nemo_switchyard.foundation.infra.endpoints.stats_endpoint import StatsEndpoint
from nemo_switchyard.foundation.infra.factories.random_routing import (
    RandomRoutingConfig,
    RandomRoutingFactory,
)
from nemo_switchyard.foundation.infra.middleware_bundle import MiddlewareBundle
from nemo_switchyard.foundation.infra.processors.stats_request_processor import (
    STATS_STARTED_AT_KEY,
    StatsRequestProcessor,
)
from nemo_switchyard.foundation.infra.processors.stats_response_processor import (
    StatsResponseProcessor,
)


def _make_config(*, enable_stats: bool = False) -> RandomRoutingConfig:
    return RandomRoutingConfig(
        strong=BackendTier(
            model="strong-m",
            backend_format=BackendFormat.OPENAI,
            api_key="sk-test",
            base_url="https://example.invalid/v1",
        ),
        weak=BackendTier(
            model="weak-m",
            backend_format=BackendFormat.OPENAI,
            api_key="sk-test",
            base_url="https://example.invalid/v1",
        ),
        strong_probability=0.5,
        enable_stats=enable_stats,
    )


class TestRandomRoutingFactoryStats:
    """Factory-level tests for stats processor wiring."""

    def test_enable_stats_false_empty_request_pipeline(self):
        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=False)
        req_pipeline = factory.build_request_pipeline(cfg)
        assert list(req_pipeline.processors) == []

    def test_enable_stats_false_empty_response_pipeline(self):
        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=False)
        resp_pipeline = factory.build_response_pipeline(cfg)
        assert list(resp_pipeline.processors) == []

    def test_enable_stats_false_bare_backend(self):
        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=False)
        backend = factory.build_backend(cfg)
        assert isinstance(backend, RandomRoutingLLMBackend)
        assert not isinstance(backend, StatsLLMBackend)

    def test_enable_stats_true_request_pipeline_has_stats_processor(self):
        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=True)
        req_pipeline = factory.build_request_pipeline(cfg)
        req_types = [type(p) for p in req_pipeline.processors]
        assert req_types == [StatsRequestProcessor]

    def test_enable_stats_true_response_pipeline_has_stats_response_processor(self):
        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=True)
        resp_pipeline = factory.build_response_pipeline(cfg)
        resp_types = [type(p) for p in resp_pipeline.processors]
        assert resp_types == [StatsResponseProcessor]

    def test_enable_stats_true_backend_wrapped_in_stats_llm_backend(self):
        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=True)
        backend = factory.build_backend(cfg)
        assert isinstance(backend, StatsLLMBackend)
        assert isinstance(backend._inner, RandomRoutingLLMBackend)

    def test_enable_stats_true_accumulator_shared_across_parts(self):
        """Response processor and StatsLLMBackend share one accumulator."""
        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=True)
        bundle = MiddlewareBundle.from_factory(factory, cfg)
        resp_proc = bundle.response_pipeline.processors[0]
        backend = bundle.backend
        assert isinstance(resp_proc, StatsResponseProcessor)
        assert isinstance(backend, StatsLLMBackend)
        # Same accumulator instance
        assert resp_proc._accumulator is backend._accumulator

    def test_stats_response_processor_contributes_stats_endpoint(self):
        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=True)
        resp_pipeline = factory.build_response_pipeline(cfg)
        resp_proc = resp_pipeline.processors[0]
        assert isinstance(resp_proc, StatsResponseProcessor)
        assert isinstance(resp_proc.get_endpoint(), StatsEndpoint)

    def test_stats_llm_backend_forwards_inner_endpoint(self):
        """StatsLLMBackend.get_endpoint() delegates to inner backend."""
        from nemo_switchyard.server.endpoints.routing_stats_endpoint import (
            RoutingStatsEndpoint,
        )

        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=True)
        backend = factory.build_backend(cfg)
        assert isinstance(backend, StatsLLMBackend)
        # The inner RandomRoutingLLMBackend's endpoint is forwarded
        endpoint = backend.get_endpoint()
        assert isinstance(endpoint, RoutingStatsEndpoint)


class TestRandomRoutingFactoryStatsIntegration:
    """Integration tests for stats wiring."""

    async def test_stats_request_processor_stamps_timing(self):
        """Stats processor stamps start time in context."""
        factory = RandomRoutingFactory()
        cfg = _make_config(enable_stats=True)
        req_pipeline = factory.build_request_pipeline(cfg)
        ctx = ProxyContext()
        req = OpenAIChatRequest(
            body={"model": "strong-m", "messages": [{"role": "user", "content": "hi"}]}
        )
        await req_pipeline.process(ctx, req)
        assert STATS_STARTED_AT_KEY in ctx.metadata
        assert isinstance(ctx.metadata[STATS_STARTED_AT_KEY], float)

    async def test_deprecation_warning_on_rng_bypass(self):
        """random_routing_recipe emits DeprecationWarning for rng= bypass."""
        import random

        from nemo_switchyard.foundation.infra.recipes import SwitchyardV2Recipes

        cfg = _make_config(enable_stats=False)
        with pytest.warns(
            DeprecationWarning, match="deprecated.*rng_seed.*bypass"
        ):
            SwitchyardV2Recipes.random_routing_recipe(
                cfg, rng=random.Random(42)
            )
