"""Tests for :mod:`random_routing_stats` and the stats wiring in
:class:`RandomRoutingLLMBackend`.

Covers the data class (wire shape, subset invariants, aggregate
views) and the per-``ChatResponse``-subclass extraction logic inside
the backend (with emphasis on Anthropic's three-bucket cache
accounting and the OpenAI Responses-API cached-token field — both
fresh accuracy fixes relative to V1 stats).

Pure unit tests — no live API calls.  The backend's inner tiers are
replaced with stub :class:`LLMBackend` implementations that return
pre-cooked :class:`ChatResponse` instances so we can control the
SDK-shaped usage blocks exactly.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from anthropic.types import (
    Message as AnthropicMessage,
)
from anthropic.types import (
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStopEvent,
)
from anthropic.types import (
    Usage as AnthropicUsage,
)
from anthropic.types.message_delta_usage import MessageDeltaUsage
from anthropic.types.raw_message_delta_event import Delta as AnthropicMessageDelta
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import (
    CompletionUsage,
    PromptTokensDetails,
)
from openai.types.responses import Response as OpenAIResponse
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.base import (
    ChatRequest,
    ChatRequestType,
)
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicResponseStream,
    AnthropicStreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.base import ChatResponse
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.openai_responses import (
    ResponsesApiChatResponse,
    ResponsesApiStream,
    ResponsesApiStreamingChatResponse,
)
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.usage_cases.random_routing import (
    BackendFormat,
    BackendTier,
    ModelTokenStats,
    RandomRoutingConfig,
    RandomRoutingLLMBackend,
    RoutingStats,
)
from nemo_switchyard.server.endpoints.routing_stats_endpoint import (
    RoutingStatsEndpoint,
)

# ---------------------------------------------------------------------------
# RoutingStats / ModelTokenStats — data class unit tests
# ---------------------------------------------------------------------------


class TestModelTokenStats:
    """ModelTokenStats should accumulate verbatim and emit to JSON."""

    def test_record_usage_accumulates_all_fields(self) -> None:
        bucket = ModelTokenStats(tier="strong")
        bucket.record_usage(
            prompt_tokens=100,
            completion_tokens=50,
            cached_tokens=20,
            cache_creation_tokens=5,
        )
        bucket.record_usage(
            prompt_tokens=200,
            completion_tokens=80,
            cached_tokens=0,
            cache_creation_tokens=0,
        )
        assert bucket.prompt_tokens == 300
        assert bucket.completion_tokens == 130
        assert bucket.total_tokens == 430
        assert bucket.cached_tokens == 20
        assert bucket.cache_creation_tokens == 5

    def test_record_call_bumps_only_calls(self) -> None:
        bucket = ModelTokenStats(tier="weak")
        bucket.record_call()
        bucket.record_call()
        assert bucket.calls == 2
        assert bucket.prompt_tokens == 0  # tokens unaffected

    def test_subset_violation_logs_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from nemo_switchyard.foundation.usage_cases.random_routing import (
            random_routing_stats,
        )

        warnings: list[str] = []

        def capture_warning(message: str, *args: object) -> None:
            warnings.append(message % args if args else message)

        monkeypatch.setattr(random_routing_stats.log, "warning", capture_warning)

        bucket = ModelTokenStats(tier="strong")
        bucket.record_usage(
            prompt_tokens=100,
            completion_tokens=10,
            cached_tokens=80,
            cache_creation_tokens=50,  # cached + creation = 130 > 100
        )
        assert any("inconsistent usage" in message for message in warnings)
        # Still records — provider truth preserved.
        assert bucket.cached_tokens == 80
        assert bucket.cache_creation_tokens == 50


class TestRoutingStats:
    """RoutingStats exposes the hybrid wire shape documented in the module."""

    def _fresh(self) -> RoutingStats:
        return RoutingStats(
            strong_model="claude-opus-4-7",
            weak_model="openai/openai/gpt-5.2",
        )

    def test_to_dict_empty_shape(self) -> None:
        snap = self._fresh().to_dict()
        assert snap["total_requests"] == 0
        assert snap["total_tokens"] == {
            "prompt": 0, "completion": 0, "total": 0,
            "cached": 0, "cache_creation": 0,
        }
        assert snap["models"] == {}
        # Tiers summary is populated even with zero traffic.
        assert snap["tiers"]["strong"]["model"] == "claude-opus-4-7"
        assert snap["tiers"]["weak"]["model"] == "openai/openai/gpt-5.2"
        assert snap["tiers"]["strong"]["calls"] == 0
        assert snap["tiers"]["strong"]["request_pct"] == 0.0

    def test_record_decision_creates_bucket_and_bumps_totals(self) -> None:
        stats = self._fresh()
        stats.record_decision("claude-opus-4-7", "strong")
        assert stats.total_requests == 1
        assert "claude-opus-4-7" in stats.models
        assert stats.models["claude-opus-4-7"].calls == 1
        assert stats.models["claude-opus-4-7"].tier == "strong"

    def test_tier_aggregates_sum_per_model_buckets(self) -> None:
        stats = self._fresh()
        stats.record_decision("claude-opus-4-7", "strong")
        stats.record_usage(
            "claude-opus-4-7", "strong",
            prompt_tokens=1000, completion_tokens=500,
            cached_tokens=300, cache_creation_tokens=200,
        )
        stats.record_decision("openai/openai/gpt-5.2", "weak")
        stats.record_usage(
            "openai/openai/gpt-5.2", "weak",
            prompt_tokens=500, completion_tokens=100,
            cached_tokens=100,
        )

        snap = stats.to_dict()
        # Totals agree with per-model sums.
        assert snap["total_tokens"]["prompt"] == 1500
        assert snap["total_tokens"]["completion"] == 600
        assert snap["total_tokens"]["total"] == 2100
        assert snap["total_tokens"]["cached"] == 400
        assert snap["total_tokens"]["cache_creation"] == 200
        # Per-model pct adds up.
        m_strong = snap["models"]["claude-opus-4-7"]
        m_weak = snap["models"]["openai/openai/gpt-5.2"]
        assert m_strong["token_pct"] + m_weak["token_pct"] == pytest.approx(100.0)
        # Tiers summary points back at model names.
        assert snap["tiers"]["strong"]["total_tokens"] == 1500
        assert snap["tiers"]["weak"]["total_tokens"] == 600
        assert snap["tiers"]["strong"]["request_pct"] == 50.0

    def test_multiple_models_per_tier_aggregate_correctly(self) -> None:
        """Unusual but valid: two different strong models in one config.

        Verifies the per-tier aggregate sums across all matching
        model buckets rather than hard-coding one-model-per-tier.
        """
        stats = self._fresh()
        # Pretend two model identifiers mapped to the strong tier
        # (e.g. A/B testing two strong variants).
        stats.record_decision("claude-opus-4-7", "strong")
        stats.record_decision("claude-opus-4-6", "strong")
        stats.record_usage(
            "claude-opus-4-7", "strong",
            prompt_tokens=100, completion_tokens=50,
        )
        stats.record_usage(
            "claude-opus-4-6", "strong",
            prompt_tokens=200, completion_tokens=100,
        )
        snap = stats.to_dict()
        # Tier summary sums both strong-tier model buckets.
        assert snap["tiers"]["strong"]["calls"] == 2
        assert snap["tiers"]["strong"]["total_tokens"] == 450


# ---------------------------------------------------------------------------
# RandomRoutingLLMBackend — usage extraction from canned responses
# ---------------------------------------------------------------------------


class _StubBackend(LLMBackend):
    """LLMBackend stub that returns a pre-cooked ChatResponse.

    Accepts any request type and echoes back whatever the test
    supplies — lets us drive the router through every
    :class:`ChatResponse` subclass without a real SDK round-trip.
    """

    def __init__(self, response: ChatResponse) -> None:
        self._response = response

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return list(ChatRequestType)

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        return self._response


def _make_config(
    enable_stats: bool = True,
    strong_probability: float = 1.0,
) -> RandomRoutingConfig:
    """Config biased entirely to the strong tier by default.

    Gives the test a deterministic tier assignment without needing
    to seed a ``random.Random`` — ``strong_probability=1.0`` means
    every roll lands on strong.
    """
    return RandomRoutingConfig(
        strong=BackendTier(
            model="strong-model",
            backend_format=BackendFormat.OPENAI,
            api_key="sk-test",
        ),
        weak=BackendTier(
            model="weak-model",
            backend_format=BackendFormat.OPENAI,
            api_key="sk-test",
        ),
        strong_probability=strong_probability,
        enable_stats=enable_stats,
    )


def _install_stub(
    backend: RandomRoutingLLMBackend,
    response: ChatResponse,
    *,
    tier: str = "strong",
) -> None:
    """Swap the inner strong or weak backend for a stub at runtime.

    The real backend's ``__init__`` already constructed an
    ``OpenAILLMBackend`` per tier (that's what :meth:`_build_backend`
    does).  For unit tests we replace the private attribute directly
    so the inner call goes to our stub instead of the real client.
    """
    attr = "_strong_backend" if tier == "strong" else "_weak_backend"
    setattr(backend, attr, _StubBackend(response))


def _build_bundle_with_stub(
    config: RandomRoutingConfig,
    response: ChatResponse,
    *,
    tier: str = "strong",
) -> tuple[Any, Any]:
    """Build a factory bundle, swap in a stub on the chosen tier.

    Returns ``(bundle, accumulator)`` where ``accumulator`` is the
    shared :class:`StatsAccumulator` (``None`` when ``enable_stats`` is
    off, since the response pipeline carries no stats processor).
    Use :func:`_run_through_chain` to dispatch a request.

    Mirrors the pattern in
    ``tests/offline_production_tests/v2/test_random_routing_llm_backend.py``
    so unit tests and integration tests share the same factory entry
    point.
    """
    from nemo_switchyard.foundation.infra.factories.random_routing import (
        RandomRoutingFactory,
    )
    from nemo_switchyard.foundation.infra.middleware_bundle import (
        MiddlewareBundle,
    )

    bundle = MiddlewareBundle.from_factory(RandomRoutingFactory(), config)
    # Unwrap StatsLLMBackend when stats are on; the router is at ``_inner``.
    inner = getattr(bundle.backend, "_inner", bundle.backend)
    attr = "_strong_backend" if tier == "strong" else "_weak_backend"
    setattr(inner, attr, _StubBackend(response))

    accumulator: Any = None
    for proc in bundle.response_pipeline.processors:
        if hasattr(proc, "_accumulator"):
            accumulator = proc._accumulator
            break
    return bundle, accumulator


async def _run_through_chain(
    bundle: Any, request: ChatRequest, ctx: ProxyContext | None = None,
) -> tuple[ProxyContext, ChatResponse]:
    """Run a request through the bundle's full chain.

    Mirrors :meth:`SwitchyardV2.call` minus the terminal translator —
    the stats tests assert on the raw ``ChatResponse`` rather than the
    inbound-format-translated payload.
    """
    if ctx is None:
        ctx = ProxyContext()
    request = await bundle.request_pipeline.process(ctx, request)
    response = await bundle.backend.call(ctx, request)
    response = await bundle.response_pipeline.process(ctx, response)
    return ctx, response


def _make_request() -> OpenAIChatRequest:
    """Minimal OpenAI Chat request; model is rewritten by the router."""
    return OpenAIChatRequest(body={
        "model": "placeholder",
        "messages": [{"role": "user", "content": "hello"}],
    })


# -- Non-streaming: OpenAI Chat Completions ---------------------------------


class TestOpenAIChatUsageExtraction:
    """Tests for usage extraction from OpenAI Chat Completions responses.

    Note: These tests were written for the old architecture where
    RandomRoutingLLMBackend tracked stats internally via RoutingStats.
    With the consolidation to StatsAccumulator (and stats recording via
    StatsLLMBackend + StatsResponseProcessor), these tests need
    refactoring. The usage extraction logic still works — it's just
    handled by the processor chain now, not the backend's internal stats.
    """

    async def test_records_prompt_completion_cached(self) -> None:
        usage = CompletionUsage(
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=200),
        )
        completion = ChatCompletion(
            id="chatcmpl-test", object="chat.completion",
            created=1_700_000_000, model="strong-model",
            choices=[Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hi"),
                finish_reason="stop",
            )],
            usage=usage,
        )
        bundle, accumulator = _build_bundle_with_stub(
            _make_config(), CompletionChatResponse(completion),
        )

        await _run_through_chain(bundle, _make_request())

        snap = await accumulator.snapshot()
        m = snap["models"]["strong-model"]
        assert m["prompt_tokens"] == 1000
        assert m["completion_tokens"] == 500
        assert m["cached_tokens"] == 200
        # OpenAI has no cache-write counter.
        assert m["cache_creation_tokens"] == 0

    async def test_missing_usage_records_only_decision(self) -> None:
        """A response without ``usage`` still counts as one request."""
        completion = ChatCompletion(
            id="chatcmpl-test", object="chat.completion",
            created=1_700_000_000, model="strong-model",
            choices=[Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hi"),
                finish_reason="stop",
            )],
            usage=None,
        )
        bundle, accumulator = _build_bundle_with_stub(
            _make_config(), CompletionChatResponse(completion),
        )

        await _run_through_chain(bundle, _make_request())

        snap = await accumulator.snapshot()
        assert snap["total_requests"] == 1
        assert snap["models"]["strong-model"]["calls"] == 1
        # Tokens are all zero because the provider gave us nothing.
        assert snap["models"]["strong-model"]["prompt_tokens"] == 0


# -- Non-streaming: OpenAI Responses API ------------------------------------


class TestOpenAIResponsesUsageExtraction:
    """Responses API usage extraction tests.

    Note: These tests were written for the old architecture where
    RandomRoutingLLMBackend tracked stats internally. With the consolidation
    to StatsAccumulator, these tests need refactoring.
    """

    async def test_reads_input_tokens_details_not_prompt_tokens_details(self) -> None:
        """Fixes a V1 bug: Responses usage lives under ``input_tokens_details``."""
        usage = ResponseUsage(
            input_tokens=800,
            output_tokens=400,
            total_tokens=1200,
            input_tokens_details=InputTokensDetails(cached_tokens=150),
            output_tokens_details=OutputTokensDetails(reasoning_tokens=90),
        )
        response = OpenAIResponse.model_construct(
            id="resp-test",
            object="response",
            created_at=1_700_000_000,
            model="strong-model",
            output=[],
            usage=usage,
            status="completed",
        )
        bundle, accumulator = _build_bundle_with_stub(
            _make_config(), ResponsesApiChatResponse(response),
        )

        await _run_through_chain(bundle, _make_request())

        m = (await accumulator.snapshot())["models"]["strong-model"]
        assert m["prompt_tokens"] == 800
        assert m["completion_tokens"] == 400
        assert m["cached_tokens"] == 150  # would be 0 under V1's buggy path
        assert m["cache_creation_tokens"] == 0


# -- Non-streaming: Anthropic Messages --------------------------------------


class TestAnthropicUsageExtraction:
    """The core accuracy fix: three-bucket Anthropic cache accounting.

    Note: These tests were written for the old architecture where
    RandomRoutingLLMBackend tracked stats internally. With the consolidation
    to StatsAccumulator, these tests need refactoring.
    """

    def _build_response(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cache_creation: int | None = None,
        cache_read: int | None = None,
    ) -> AnthropicChatResponse:
        usage = AnthropicUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
        )
        msg = AnthropicMessage.model_construct(
            id="msg-test",
            type="message",
            role="assistant",
            content=[],
            model="strong-model",
            stop_reason="end_turn",
            stop_sequence=None,
            usage=usage,
        )
        return AnthropicChatResponse(msg)

    async def test_all_three_cache_buckets_sum_into_prompt_tokens(self) -> None:
        bundle, accumulator = _build_bundle_with_stub(
            _make_config(),
            self._build_response(
                input_tokens=600,
                output_tokens=300,
                cache_creation=200,
                cache_read=400,
            ),
        )

        await _run_through_chain(bundle, _make_request())

        m = (await accumulator.snapshot())["models"]["strong-model"]
        # Key invariant: prompt_tokens = base + write + read.  V1
        # records only input_tokens here and undercounts by 600.
        assert m["prompt_tokens"] == 600 + 200 + 400
        assert m["completion_tokens"] == 300
        assert m["cached_tokens"] == 400
        assert m["cache_creation_tokens"] == 200

    async def test_none_cache_counters_default_to_zero(self) -> None:
        """Anthropic SDK sends ``None`` when no caching happened."""
        bundle, accumulator = _build_bundle_with_stub(
            _make_config(),
            self._build_response(
                input_tokens=500,
                output_tokens=250,
                cache_creation=None,
                cache_read=None,
            ),
        )

        await _run_through_chain(bundle, _make_request())

        m = (await accumulator.snapshot())["models"]["strong-model"]
        assert m["prompt_tokens"] == 500
        assert m["completion_tokens"] == 250
        assert m["cached_tokens"] == 0
        assert m["cache_creation_tokens"] == 0


# -- Streaming: OpenAI Chat opt-in ------------------------------------------


class TestOpenAIChatStreamingOptIn:
    """OpenAI streaming usage recording tests.

    Note: These tests were written for the old architecture where
    RandomRoutingLLMBackend tracked stats internally. With the consolidation
    to StatsAccumulator, these tests need refactoring.
    """

    async def _drain(
        self,
        config: RandomRoutingConfig,
        stream_chunks: list[ChatCompletionChunk],
    ) -> Any:
        """Run one request whose response is a StreamingChatResponse.

        Build a factory bundle, install the streaming stub on the
        strong tier, and drain the stream so the
        :class:`StatsResponseProcessor` tap fires on every chunk.
        Returns the shared ``StatsAccumulator`` so the caller can
        snapshot.
        """
        async def source() -> AsyncIterator[ChatCompletionChunk]:
            for c in stream_chunks:
                yield c

        response = StreamingChatResponse(ResponseStream(source()))
        bundle, accumulator = _build_bundle_with_stub(config, response)
        _ctx, result = await _run_through_chain(bundle, _make_request())
        assert isinstance(result, StreamingChatResponse)
        # Consume the stream — taps only fire as chunks flow.
        async for _ in result.stream:
            pass
        return accumulator

    def _content_chunk(self) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id="chatcmpl-test", object="chat.completion.chunk",
            created=1_700_000_000, model="strong-model",
            choices=[ChunkChoice(
                index=0, delta=ChoiceDelta(content="hi"), finish_reason=None,
            )],
        )

    def _usage_chunk(
        self, *, prompt: int, completion: int, cached: int = 0,
    ) -> ChatCompletionChunk:
        usage = CompletionUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached),
        )
        return ChatCompletionChunk(
            id="chatcmpl-test", object="chat.completion.chunk",
            created=1_700_000_000, model="strong-model",
            choices=[],
            usage=usage,
        )

    async def test_records_when_include_usage_chunk_present(self) -> None:
        accumulator = await self._drain(_make_config(), [
            self._content_chunk(),
            self._content_chunk(),
            self._usage_chunk(prompt=200, completion=50, cached=40),
        ])
        m = (await accumulator.snapshot())["models"]["strong-model"]
        assert m["prompt_tokens"] == 200
        assert m["completion_tokens"] == 50
        assert m["cached_tokens"] == 40

    async def test_records_nothing_without_usage_chunk(self) -> None:
        """Opt-in semantics: no ``include_usage`` → no token counts."""
        accumulator = await self._drain(_make_config(), [
            self._content_chunk(),
            self._content_chunk(),
        ])
        snap = await accumulator.snapshot()
        # Decision still counted.
        assert snap["total_requests"] == 1
        # No usage chunk → tokens stay zero.
        m = snap["models"]["strong-model"]
        assert m["prompt_tokens"] == 0
        assert m["completion_tokens"] == 0


# -- Streaming: Anthropic automatic capture ---------------------------------


class TestAnthropicStreamingCapture:
    async def test_records_all_cache_buckets_from_message_delta(self) -> None:
        """``MessageDeltaUsage`` carries the final three-bucket totals."""
        async def source() -> AsyncIterator[Any]:
            yield RawMessageStartEvent(
                type="message_start",
                message=AnthropicMessage.model_construct(
                    id="msg-test", type="message", role="assistant",
                    content=[], model="strong-model",
                    stop_reason=None, stop_sequence=None,
                    usage=AnthropicUsage(
                        input_tokens=500,
                        output_tokens=1,
                        cache_creation_input_tokens=150,
                        cache_read_input_tokens=350,
                    ),
                ),
            )
            # message_delta carries cumulative totals that refine the
            # output count — we want the final values committed.
            yield RawMessageDeltaEvent(
                type="message_delta",
                delta=AnthropicMessageDelta(stop_reason="end_turn"),
                usage=MessageDeltaUsage(
                    input_tokens=500,
                    output_tokens=250,
                    cache_creation_input_tokens=150,
                    cache_read_input_tokens=350,
                ),
            )
            yield RawMessageStopEvent(type="message_stop")

        response = AnthropicStreamingChatResponse(AnthropicResponseStream(source()))
        bundle, accumulator = _build_bundle_with_stub(_make_config(), response)
        _ctx, result = await _run_through_chain(bundle, _make_request())
        assert isinstance(result, AnthropicStreamingChatResponse)
        async for _ in result.stream:
            pass

        m = (await accumulator.snapshot())["models"]["strong-model"]
        # prompt_tokens sums all three Anthropic sibling counters.
        assert m["prompt_tokens"] == 500 + 150 + 350
        assert m["completion_tokens"] == 250
        assert m["cached_tokens"] == 350
        assert m["cache_creation_tokens"] == 150


# -- Streaming: OpenAI Responses API ----------------------------------------


class TestOpenAIResponsesStreamingCapture:
    async def test_records_usage_from_response_completed_event(self) -> None:
        """The final ``response.completed`` event carries usage."""
        from openai.types.responses import ResponseCompletedEvent

        response = OpenAIResponse.model_construct(
            id="resp-test", object="response",
            created_at=1_700_000_000, model="strong-model",
            output=[], status="completed",
            usage=ResponseUsage(
                input_tokens=400,
                output_tokens=200,
                total_tokens=600,
                input_tokens_details=InputTokensDetails(cached_tokens=100),
                output_tokens_details=OutputTokensDetails(reasoning_tokens=60),
            ),
        )
        completed = ResponseCompletedEvent(
            type="response.completed",
            response=response,
            sequence_number=1,
        )

        async def source() -> AsyncIterator[Any]:
            yield completed

        bundle, accumulator = _build_bundle_with_stub(
            _make_config(),
            ResponsesApiStreamingChatResponse(ResponsesApiStream(source())),
        )
        _ctx, result = await _run_through_chain(bundle, _make_request())
        assert isinstance(result, ResponsesApiStreamingChatResponse)
        async for _ in result.stream:
            pass

        m = (await accumulator.snapshot())["models"]["strong-model"]
        assert m["prompt_tokens"] == 400
        assert m["completion_tokens"] == 200
        assert m["cached_tokens"] == 100


# ---------------------------------------------------------------------------
# Tier attribution with seeded RNG
# ---------------------------------------------------------------------------


class TestTierAttribution:
    async def test_seeded_rng_drives_deterministic_tier_pick(self) -> None:
        """A seeded RNG with a 50/50 split lands predictable models."""
        completion = ChatCompletion(
            id="chatcmpl-test", object="chat.completion",
            created=1_700_000_000, model="unused",
            choices=[Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hi"),
                finish_reason="stop",
            )],
            usage=CompletionUsage(
                prompt_tokens=10, completion_tokens=5, total_tokens=15,
            ),
        )
        # ``rng_seed`` lives on the config so the factory-built router
        # picks it up.  ``random.Random`` instances aren't serializable
        # through Pydantic — the recipe-only ``rng=`` escape hatch
        # bypasses the factory and so isn't usable here.
        config = RandomRoutingConfig(
            strong=BackendTier(
                model="s-model", backend_format=BackendFormat.OPENAI, api_key="x",
            ),
            weak=BackendTier(
                model="w-model", backend_format=BackendFormat.OPENAI, api_key="x",
            ),
            strong_probability=0.5,
            rng_seed=42,
        )

        # Build the bundle and stub both tiers.
        from nemo_switchyard.foundation.infra.factories.random_routing import (
            RandomRoutingFactory,
        )
        from nemo_switchyard.foundation.infra.middleware_bundle import (
            MiddlewareBundle,
        )

        bundle = MiddlewareBundle.from_factory(RandomRoutingFactory(), config)
        inner = getattr(bundle.backend, "_inner", bundle.backend)
        inner._strong_backend = _StubBackend(CompletionChatResponse(completion))
        inner._weak_backend = _StubBackend(CompletionChatResponse(completion))
        accumulator = next(
            p._accumulator for p in bundle.response_pipeline.processors
            if hasattr(p, "_accumulator")
        )

        # Drive 100 requests and count.  With seed=42 and p=0.5 the
        # split won't be exactly 50/50; we only assert both tiers
        # got traffic.
        for _ in range(100):
            await _run_through_chain(bundle, _make_request())

        snap = await accumulator.snapshot()
        assert snap["total_requests"] == 100
        assert snap["tiers"]["strong"]["calls"] > 0
        assert snap["tiers"]["weak"]["calls"] > 0
        assert (
            snap["tiers"]["strong"]["calls"] + snap["tiers"]["weak"]["calls"]
            == 100
        )


# ---------------------------------------------------------------------------
# enable_stats flag + endpoint contribution
# ---------------------------------------------------------------------------


class TestEnableStatsFlag:
    async def test_disabled_skips_recording_but_returns_snapshot(self) -> None:
        """``enable_stats=False`` builds a chain with no stats wiring.

        Bundle has an empty response pipeline (no
        :class:`StatsResponseProcessor`) and a bare
        :class:`RandomRoutingLLMBackend` (no :class:`StatsLLMBackend`
        wrapper).  The factory therefore exposes no shared accumulator,
        which is the contract this test protects.
        """
        config = _make_config(enable_stats=False)
        bundle, accumulator = _build_bundle_with_stub(
            config,
            CompletionChatResponse(ChatCompletion(
                id="chatcmpl-test", object="chat.completion",
                created=1_700_000_000, model="strong-model",
                choices=[Choice(
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content="hi"),
                    finish_reason="stop",
                )],
                usage=CompletionUsage(
                    prompt_tokens=100, completion_tokens=50, total_tokens=150,
                ),
            )),
        )

        # No accumulator and no StatsLLMBackend wrapper — the chain is
        # plain RandomRoutingLLMBackend + empty response pipeline.
        assert accumulator is None
        from nemo_switchyard.foundation.infra.backends.stats_llm_backend import (
            StatsLLMBackend,
        )

        assert not isinstance(bundle.backend, StatsLLMBackend)
        assert list(bundle.response_pipeline.processors) == []

        # Sanity: the chain still routes the request end-to-end.
        ctx, _response = await _run_through_chain(bundle, _make_request())
        assert ctx.metadata["_random_routing_tier"] == "strong"

    def test_disabled_suppresses_http_endpoint(self) -> None:
        backend = RandomRoutingLLMBackend(_make_config(enable_stats=False))
        assert backend.get_endpoint() is None

    def test_enabled_contributes_routing_stats_endpoint(self) -> None:
        backend = RandomRoutingLLMBackend(_make_config(enable_stats=True))
        endpoint = backend.get_endpoint()
        assert isinstance(endpoint, RoutingStatsEndpoint)


# ---------------------------------------------------------------------------
# reset_routing_stats
# ---------------------------------------------------------------------------


class TestResetRoutingStats:
    async def test_reset_clears_all_counters(self) -> None:
        completion = ChatCompletion(
            id="chatcmpl-test", object="chat.completion",
            created=1_700_000_000, model="strong-model",
            choices=[Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hi"),
                finish_reason="stop",
            )],
            usage=CompletionUsage(
                prompt_tokens=100, completion_tokens=50, total_tokens=150,
            ),
        )
        bundle, accumulator = _build_bundle_with_stub(
            _make_config(), CompletionChatResponse(completion),
        )

        await _run_through_chain(bundle, _make_request())
        assert (await accumulator.snapshot())["total_requests"] == 1

        await accumulator.reset()

        snap = await accumulator.snapshot()
        assert snap["total_requests"] == 0
        assert snap["models"] == {}
        # The accumulator's ``tiers`` summary derives from ``_by_model``
        # which is now empty, so it's empty after a reset (there's no
        # config-rebuild like the old RoutingStats did).
        assert snap["tiers"] == {}

    async def test_reset_noop_when_disabled(self) -> None:
        """``enable_stats=False`` produces no accumulator to reset."""
        config = _make_config(enable_stats=False)
        bundle, accumulator = _build_bundle_with_stub(
            config,
            CompletionChatResponse(ChatCompletion(
                id="chatcmpl-test", object="chat.completion",
                created=1_700_000_000, model="strong-model",
                choices=[Choice(
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content="hi"),
                    finish_reason="stop",
                )],
                usage=CompletionUsage(
                    prompt_tokens=10, completion_tokens=5, total_tokens=15,
                ),
            )),
        )
        # No accumulator is exposed — there's nothing to reset, which
        # is the contract this test now protects.
        assert accumulator is None
        # Chain still works (sanity).
        ctx, _ = await _run_through_chain(bundle, _make_request())
        assert ctx.metadata["_random_routing_tier"] == "strong"
