"""Unit tests for the IGW random-routing factory and its processors.

Covers four boxes:

1. Config validation + Pydantic semantics.
2. Coin-flip + ctx stamping in :class:`RandomRoutingIGWRequestProcessor`.
3. Format-translate processors round-trip request and response between
   inbound and target wire formats.
4. :class:`RandomRoutingIGWFactory` builds the expected bundle shape
   (processor-only — no backend, no translator).
"""

from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from nemo_switchyard.core.proxy_context import (
    CTX_ORIGINAL_FORMAT,
    CTX_PROXY_ACTUAL_MODEL,
    CTX_TARGET_FORMAT,
    ProxyContext,
)
from nemo_switchyard.foundation.chat_request import (
    AnthropicChatRequest,
    ChatRequestType,
    OpenAIChatRequest,
    ResponsesChatRequest,
)
from nemo_switchyard.foundation.infra.backends.backend_tier import (
    BackendFormat,
    BackendTier,
)
from nemo_switchyard.foundation.infra.factories.random_routing_igw import (
    RandomRoutingIGWConfig,
    RandomRoutingIGWFactory,
)
from nemo_switchyard.foundation.infra.factories.translate import TranslateConfig
from nemo_switchyard.foundation.infra.middleware_bundle import MiddlewareBundle
from nemo_switchyard.foundation.infra.processors.format_translate import (
    FormatTranslateRequestProcessor,
    ModelFormatLookupProcessor,
    StampOriginalFormatProcessor,
)
from nemo_switchyard.foundation.infra.processors.random_routing_request_processor import (
    RandomRoutingIGWRequestProcessor,
)
from nemo_switchyard.foundation.infra.processors.stats_request_processor import (
    STATS_STARTED_AT_KEY,
    StatsRequestProcessor,
)
from nemo_switchyard.foundation.infra.processors.stats_response_processor import (
    StatsResponseProcessor,
)
from nemo_switchyard.foundation.infra.registry import lookup
from nemo_switchyard.foundation.infra.request_pipeline import RequestPipeline
from nemo_switchyard.foundation.infra.response_pipeline import ResponsePipeline


def _config(
    *,
    strong_model: str = "strong-x",
    weak_model: str = "weak-x",
    strong_backend_format: BackendFormat = BackendFormat.OPENAI,
    weak_backend_format: BackendFormat = BackendFormat.OPENAI,
    strong_probability: float = 0.5,
    rng_seed: int | None = None,
    enable_stats: bool = False,
) -> RandomRoutingIGWConfig:
    return RandomRoutingIGWConfig(
        strong=BackendTier(model=strong_model, backend_format=strong_backend_format),
        weak=BackendTier(model=weak_model, backend_format=weak_backend_format),
        strong_probability=strong_probability,
        rng_seed=rng_seed,
        enable_stats=enable_stats,
    )


# ---------------------------------------------------------------------------
# RandomRoutingIGWConfig
# ---------------------------------------------------------------------------


class TestIGWConfig:
    def test_minimal_construction(self):
        cfg = _config()
        assert cfg.strong.model == "strong-x"
        assert cfg.weak.model == "weak-x"
        assert cfg.strong.backend_format is BackendFormat.OPENAI
        assert cfg.weak.backend_format is BackendFormat.OPENAI
        assert cfg.strong_probability == 0.5

    def test_empty_strong_model_rejected(self):
        with pytest.raises(ValidationError):
            RandomRoutingIGWConfig(
                strong=BackendTier(model=""),
                weak=BackendTier(model="w"),
            )

    def test_empty_weak_model_rejected(self):
        with pytest.raises(ValidationError):
            RandomRoutingIGWConfig(
                strong=BackendTier(model="s"),
                weak=BackendTier(model=""),
            )

    @pytest.mark.parametrize("p", [-0.1, 1.1, 2.0])
    def test_out_of_range_probability_rejected(self, p: float):
        with pytest.raises(ValidationError):
            RandomRoutingIGWConfig(
                strong=BackendTier(model="s"),
                weak=BackendTier(model="w"),
                strong_probability=p,
            )

    def test_frozen(self):
        cfg = _config()
        with pytest.raises(ValidationError):
            cfg.strong.model = "other"  # type: ignore[misc]

    def test_heterogeneous_formats(self):
        """Each tier can declare its own backend format."""
        cfg = _config(
            strong_backend_format=BackendFormat.ANTHROPIC,
            weak_backend_format=BackendFormat.OPENAI,
        )
        assert cfg.strong.backend_format is BackendFormat.ANTHROPIC
        assert cfg.weak.backend_format is BackendFormat.OPENAI


# ---------------------------------------------------------------------------
# RandomRoutingIGWRequestProcessor — coin flip + ctx stamping
# ---------------------------------------------------------------------------


def _openai_request(model: str = "in-x") -> OpenAIChatRequest:
    return OpenAIChatRequest(
        body={"model": model, "messages": [{"role": "user", "content": "hi"}]},
    )


def _responses_request(model: str = "in-x") -> ResponsesChatRequest:
    return ResponsesChatRequest(
        body={"model": model, "input": "hi"},
    )


class TestRandomRoutingIGWRequestProcessor:
    async def test_strong_pick_writes_strong_model(self):
        cfg = _config(strong_probability=1.0)
        proc = RandomRoutingIGWRequestProcessor(cfg)
        req = _openai_request()
        ctx = ProxyContext()

        await proc.process(ctx, req)

        assert req.body["model"] == "strong-x"
        assert ctx.metadata["_random_routing_tier"] == "strong"
        assert ctx.metadata[CTX_PROXY_ACTUAL_MODEL] == "strong-x"

    async def test_weak_pick_writes_weak_model(self):
        cfg = _config(strong_probability=0.0)
        proc = RandomRoutingIGWRequestProcessor(cfg)
        req = _openai_request()
        ctx = ProxyContext()

        await proc.process(ctx, req)

        assert req.body["model"] == "weak-x"
        assert ctx.metadata["_random_routing_tier"] == "weak"

    async def test_backend_format_in_config(self):
        """BackendTier can declare a backend_format for translation middleware."""
        cfg = _config(
            strong_backend_format=BackendFormat.ANTHROPIC,
            strong_probability=1.0,
        )
        # The tier config has the format, but routing processor doesn't use it.
        # TranslateFactory's lookup processor will use it instead.
        assert cfg.strong.backend_format is BackendFormat.ANTHROPIC

    async def test_explicit_rng_overrides_seed(self):
        """Pre-built ``Random`` instance wins over ``config.rng_seed``."""
        cfg = _config(rng_seed=42, strong_probability=0.5)
        rng = random.Random(0)  # noqa: S311 — non-crypto, deterministic test
        proc = RandomRoutingIGWRequestProcessor(cfg, rng=rng)
        # Random(0) first ``random()`` is ~0.844 — over 0.5, picks weak.
        ctx = ProxyContext()
        await proc.process(ctx, _openai_request())
        assert ctx.metadata["_random_routing_tier"] == "weak"

    async def test_seed_makes_picks_deterministic(self):
        cfg_a = _config(rng_seed=7, strong_probability=0.5)
        cfg_b = _config(rng_seed=7, strong_probability=0.5)
        proc_a = RandomRoutingIGWRequestProcessor(cfg_a)
        proc_b = RandomRoutingIGWRequestProcessor(cfg_b)
        ctxs_a = [ProxyContext() for _ in range(10)]
        ctxs_b = [ProxyContext() for _ in range(10)]
        for ctx in ctxs_a:
            await proc_a.process(ctx, _openai_request())
        for ctx in ctxs_b:
            await proc_b.process(ctx, _openai_request())
        picks_a = [c.metadata["_random_routing_tier"] for c in ctxs_a]
        picks_b = [c.metadata["_random_routing_tier"] for c in ctxs_b]
        assert picks_a == picks_b


# ---------------------------------------------------------------------------
# Format translate processors
# ---------------------------------------------------------------------------


class TestStampOriginalFormat:
    async def test_stamps_openai_chat(self):
        proc = StampOriginalFormatProcessor()
        ctx = ProxyContext()
        await proc.process(ctx, _openai_request())
        assert ctx.metadata[CTX_ORIGINAL_FORMAT] is ChatRequestType.OPENAI_CHAT

    async def test_stamps_anthropic(self):
        proc = StampOriginalFormatProcessor()
        ctx = ProxyContext()
        req = AnthropicChatRequest(
            body={
                "model": "claude",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        await proc.process(ctx, req)
        assert ctx.metadata[CTX_ORIGINAL_FORMAT] is ChatRequestType.ANTHROPIC


class TestModelFormatLookup:
    async def test_looks_up_model_format(self):
        """ModelFormatLookupProcessor reads selected model and stamps target format."""
        config = TranslateConfig(
            models=[
                {"model": "strong-x", "backend_format": "anthropic"},
                {"model": "weak-x", "backend_format": "openai"},
            ]
        )
        proc = ModelFormatLookupProcessor(config)
        ctx = ProxyContext()
        # Routing processor stamped the selected model
        ctx.metadata[CTX_PROXY_ACTUAL_MODEL] = "strong-x"

        await proc.process(ctx, _openai_request())

        assert ctx.metadata[CTX_TARGET_FORMAT] is ChatRequestType.ANTHROPIC

    async def test_looks_up_weak_model(self):
        """ModelFormatLookupProcessor works for weak tier too."""
        config = TranslateConfig(
            models=[
                {"model": "strong-x", "backend_format": "anthropic"},
                {"model": "weak-x", "backend_format": "openai"},
            ]
        )
        proc = ModelFormatLookupProcessor(config)
        ctx = ProxyContext()
        ctx.metadata[CTX_PROXY_ACTUAL_MODEL] = "weak-x"

        await proc.process(ctx, _openai_request())

        assert ctx.metadata[CTX_TARGET_FORMAT] is ChatRequestType.OPENAI_CHAT

    async def test_no_model_is_passthrough(self):
        """ModelFormatLookupProcessor is a no-op when no model is selected."""
        config = TranslateConfig(
            models=[
                {"model": "strong-x", "backend_format": "anthropic"},
                {"model": "weak-x", "backend_format": "openai"},
            ]
        )
        proc = ModelFormatLookupProcessor(config)
        ctx = ProxyContext()
        # No CTX_PROXY_ACTUAL_MODEL stamped

        req = _openai_request()
        out = await proc.process(ctx, req)

        assert out is req
        assert CTX_TARGET_FORMAT not in ctx.metadata

    async def test_auto_format_keeps_anthropic_inbound_native(self):
        """AUTO preserves Anthropic-native requests on the IGW translate path."""
        config = TranslateConfig(
            models=[{"model": "strong-x", "backend_format": "auto"}],
        )
        proc = ModelFormatLookupProcessor(config)
        ctx = ProxyContext()
        ctx.metadata[CTX_PROXY_ACTUAL_MODEL] = "strong-x"
        req = AnthropicChatRequest(
            body={
                "model": "in-x",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

        await proc.process(ctx, req)

        assert ctx.metadata[CTX_TARGET_FORMAT] is ChatRequestType.ANTHROPIC

    async def test_auto_format_keeps_openai_chat_inbound_as_openai_chat(self):
        """AUTO keeps OpenAI Chat requests in the OpenAI backend format."""
        config = TranslateConfig(
            models=[{"model": "weak-x", "backend_format": "auto"}],
        )
        proc = ModelFormatLookupProcessor(config)
        ctx = ProxyContext()
        ctx.metadata[CTX_PROXY_ACTUAL_MODEL] = "weak-x"

        await proc.process(ctx, _openai_request())

        assert ctx.metadata[CTX_TARGET_FORMAT] is ChatRequestType.OPENAI_CHAT

    async def test_auto_format_normalizes_responses_inbound_to_openai_chat(self):
        """AUTO uses OpenAI Chat for Responses because no Responses backend exists."""
        config = TranslateConfig(
            models=[{"model": "weak-x", "backend_format": "auto"}],
        )
        proc = ModelFormatLookupProcessor(config)
        ctx = ProxyContext()
        ctx.metadata[CTX_PROXY_ACTUAL_MODEL] = "weak-x"

        await proc.process(ctx, _responses_request())

        assert ctx.metadata[CTX_TARGET_FORMAT] is ChatRequestType.OPENAI_CHAT


class TestFormatTranslateRequest:
    async def test_no_target_is_passthrough(self):
        proc = FormatTranslateRequestProcessor()
        req = _openai_request()
        ctx = ProxyContext()
        out = await proc.process(ctx, req)
        assert out is req

    async def test_target_matches_inbound_is_passthrough(self):
        proc = FormatTranslateRequestProcessor()
        req = _openai_request()
        ctx = ProxyContext()
        ctx.metadata[CTX_TARGET_FORMAT] = ChatRequestType.OPENAI_CHAT
        out = await proc.process(ctx, req)
        assert out is req

    async def test_target_differs_translates(self):
        proc = FormatTranslateRequestProcessor()
        req = _openai_request()
        ctx = ProxyContext()
        ctx.metadata[CTX_TARGET_FORMAT] = ChatRequestType.ANTHROPIC
        out = await proc.process(ctx, req)
        assert isinstance(out, AnthropicChatRequest)

    async def test_non_chatrequesttype_target_raises(self):
        proc = FormatTranslateRequestProcessor()
        ctx = ProxyContext()
        ctx.metadata[CTX_TARGET_FORMAT] = "openai"  # bare string
        with pytest.raises(TypeError, match="ChatRequestType"):
            await proc.process(ctx, _openai_request())


# ---------------------------------------------------------------------------
# RandomRoutingIGWFactory
# ---------------------------------------------------------------------------


class TestRandomRoutingIGWFactory:
    def test_registered_under_name(self):
        assert lookup("random_routing_igw") is not None

    def test_validate_dict(self):
        factory = RandomRoutingIGWFactory()
        cfg = factory.validate({
            "strong": {"model": "s"},
            "weak": {"model": "w"},
        })
        assert isinstance(cfg, RandomRoutingIGWConfig)
        assert cfg.strong.model == "s"
        assert cfg.weak.model == "w"

    def test_validate_passthrough(self):
        factory = RandomRoutingIGWFactory()
        cfg = _config()
        assert factory.validate(cfg) is cfg

    def test_validate_rejects_garbage(self):
        with pytest.raises(TypeError, match="dict or RandomRoutingConfig"):
            RandomRoutingIGWFactory().validate(42)

    def test_build_pipelines_only_routing(self):
        """RandomRoutingIGWFactory returns only the routing processor.
        Format translation is a separate middleware (TranslateFactory).
        """
        factory = RandomRoutingIGWFactory()
        cfg = _config(enable_stats=False)
        req_pipeline = factory.build_request_pipeline(cfg)
        resp_pipeline = factory.build_response_pipeline(cfg)

        assert isinstance(req_pipeline, RequestPipeline)
        assert isinstance(resp_pipeline, ResponsePipeline)

        # Only the routing processor, no format translation
        req_types = [type(p) for p in req_pipeline.processors]
        resp_types = [type(p) for p in resp_pipeline.processors]
        assert req_types == [RandomRoutingIGWRequestProcessor]
        assert resp_types == []

    def test_no_backend_no_translator(self):
        """IGW host owns both — factory returns None for both slots."""
        factory = RandomRoutingIGWFactory()
        cfg = _config()
        assert factory.build_backend(cfg) is None
        assert factory.build_translator(cfg) is None

    def test_bundle_via_from_factory(self):
        bundle = MiddlewareBundle.from_factory(
            RandomRoutingIGWFactory(), _config(),
        )
        assert isinstance(bundle, MiddlewareBundle)
        assert bundle.backend is None
        assert bundle.translator is None
        assert isinstance(bundle.request_pipeline, RequestPipeline)
        assert isinstance(bundle.response_pipeline, ResponsePipeline)

    def test_bundle_to_switchyard_v2_raises(self):
        """IGW bundle is intentionally not a complete chain."""
        bundle = MiddlewareBundle.from_factory(
            RandomRoutingIGWFactory(), _config(),
        )
        with pytest.raises(ValueError, match="backend"):
            bundle.to_switchyard_v2()


# ---------------------------------------------------------------------------
# End-to-end: pipeline mutates the request as the IGW host would see it
# ---------------------------------------------------------------------------


class TestRandomRoutingIGWFactoryStats:
    """Stats processor wiring for RandomRoutingIGWFactory."""

    def test_enable_stats_false_no_stats_processors(self):
        factory = RandomRoutingIGWFactory()
        cfg = _config(enable_stats=False)
        req_pipeline = factory.build_request_pipeline(cfg)
        resp_pipeline = factory.build_response_pipeline(cfg)
        req_types = [type(p) for p in req_pipeline.processors]
        resp_types = [type(p) for p in resp_pipeline.processors]
        assert req_types == [RandomRoutingIGWRequestProcessor]
        assert resp_types == []

    def test_enable_stats_true_request_pipeline_has_stats_first(self):
        factory = RandomRoutingIGWFactory()
        cfg = _config(enable_stats=True)
        req_pipeline = factory.build_request_pipeline(cfg)
        req_types = [type(p) for p in req_pipeline.processors]
        assert req_types == [StatsRequestProcessor, RandomRoutingIGWRequestProcessor]

    def test_enable_stats_true_response_pipeline_has_stats_response_processor(self):
        factory = RandomRoutingIGWFactory()
        cfg = _config(enable_stats=True)
        resp_pipeline = factory.build_response_pipeline(cfg)
        resp_types = [type(p) for p in resp_pipeline.processors]
        assert resp_types == [StatsResponseProcessor]

    def test_stats_accumulator_shared_between_builds(self):
        """Request and response pipelines share a single accumulator."""
        factory = RandomRoutingIGWFactory()
        cfg = _config(enable_stats=True)
        factory.build_request_pipeline(cfg)
        resp_pipeline = factory.build_response_pipeline(cfg)
        resp_proc = resp_pipeline.processors[0]
        assert isinstance(resp_proc, StatsResponseProcessor)
        # Accumulator shared: the response processor provides the endpoint
        endpoint = resp_proc.get_endpoint()
        assert endpoint is not None

    def test_stats_response_processor_get_endpoint_returns_stats_endpoint(self):
        from nemo_switchyard.foundation.infra.endpoints.stats_endpoint import (
            StatsEndpoint,
        )

        factory = RandomRoutingIGWFactory()
        cfg = _config(enable_stats=True)
        resp_pipeline = factory.build_response_pipeline(cfg)
        resp_proc = resp_pipeline.processors[0]
        assert isinstance(resp_proc, StatsResponseProcessor)
        assert isinstance(resp_proc.get_endpoint(), StatsEndpoint)

    def test_no_backend_no_translator_with_stats(self):
        """IGW host owns both — stats don't change that."""
        factory = RandomRoutingIGWFactory()
        cfg = _config(enable_stats=True)
        assert factory.build_backend(cfg) is None
        assert factory.build_translator(cfg) is None

    async def test_stats_request_processor_stamps_started_at(self):
        factory = RandomRoutingIGWFactory()
        cfg = _config(enable_stats=True, strong_probability=1.0)
        req_pipeline = factory.build_request_pipeline(cfg)
        ctx = ProxyContext()
        req = _openai_request()
        await req_pipeline.process(ctx, req)
        assert STATS_STARTED_AT_KEY in ctx.metadata
        assert isinstance(ctx.metadata[STATS_STARTED_AT_KEY], float)


class TestIGWPipelineEndToEnd:
    async def test_pipeline_picks_tier_and_rewrites_model(self):
        """RandomRoutingIGWFactory returns only the routing processor.
        Format translation is now a separate middleware (TranslateFactory).
        This test verifies that the routing processor:
        1. Picks a tier (strong/weak)
        2. Rewrites request.body["model"] to the picked tier's model
        3. Stamps the tier label and model into ctx.metadata
        """
        cfg = _config(
            strong_backend_format=BackendFormat.ANTHROPIC,
            strong_probability=1.0,
        )
        bundle = MiddlewareBundle.from_factory(RandomRoutingIGWFactory(), cfg)

        req = _openai_request(model="in-x")
        ctx = ProxyContext()

        # RandomRoutingIGWFactory returns only the routing processor
        assert len(bundle.request_pipeline.processors) == 1

        out: object = req
        for proc in bundle.request_pipeline.processors:
            out = await proc.process(ctx, out)  # type: ignore[arg-type]

        # Request stays in original OpenAI format (no translation)
        assert isinstance(out, OpenAIChatRequest)
        # Model is rewritten to the picked tier's model
        assert out.body["model"] == "strong-x"
        # Tier label and model are stamped for logging/stats
        assert ctx.metadata["_random_routing_tier"] == "strong"
        assert ctx.metadata[CTX_PROXY_ACTUAL_MODEL] == "strong-x"
        # CTX_TARGET_FORMAT is NOT stamped by routing processor — that's
        # the TranslateFactory's job (via ModelFormatLookupProcessor)
