"""Tests for unified stats collection via StatsResponseProcessor.

Covers:
* LiveStatsCollector per-model tracking and to_dict() wire shape
* StatsResponseProcessor — per-ChatResponse-subclass token extraction
  (emphasis on Anthropic three-bucket cache accounting and OpenAI
  Responses API cached-token field)
* RandomRoutingLLMBackend tier attribution via ctx.metadata
* Cost estimation for known and unknown model names

All tests are pure unit tests — no live API calls.  Stub LLMBackends
return pre-cooked ChatResponse instances so token extraction paths can
be driven exactly.
"""

from __future__ import annotations

import random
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
    CompletionTokensDetails,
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
from nemo_switchyard.foundation.infra.live_stats_collector import (
    LiveStatsCollector,
)
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.infra.stats_response_processor import (
    StatsResponseProcessor,
)
from nemo_switchyard.foundation.usage_cases.random_routing import (
    BackendFormat,
    ModelTokenStats,
    RandomRoutingConfig,
    RandomRoutingLLMBackend,
    RandomRoutingTier,
    RoutingStats,
)
from nemo_switchyard.server.endpoints.routing_stats_endpoint import (
    RoutingStatsEndpoint,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ctx(**meta: Any) -> ProxyContext:
    ctx = ProxyContext()
    ctx.metadata.update(meta)
    return ctx


def _model_ctx(model: str, tier: str = "") -> ProxyContext:
    return _make_ctx(_proxy_actual_model=model, _random_routing_tier=tier)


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

    def test_subset_violation_logs_warning(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        bucket = ModelTokenStats(tier="strong")
        with caplog.at_level("WARNING"):
            bucket.record_usage(
                prompt_tokens=100,
                completion_tokens=10,
                cached_tokens=80,
                cache_creation_tokens=50,  # cached + creation = 130 > 100
            )
        assert any("inconsistent usage" in r.message for r in caplog.records)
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


def _make_request() -> OpenAIChatRequest:
    return OpenAIChatRequest(body={
        "model": "placeholder",
        "messages": [{"role": "user", "content": "hello"}],
    })


class _StubBackend(LLMBackend):
    """Returns a pre-cooked ChatResponse for any request."""

    def __init__(self, response: ChatResponse) -> None:
        self._response = response

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return list(ChatRequestType)

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        return self._response


# ---------------------------------------------------------------------------
# LiveStatsCollector — unit tests
# ---------------------------------------------------------------------------


class TestLiveStatsCollector:
    def test_empty_to_dict(self) -> None:
        c = LiveStatsCollector()
        d = c.to_dict()
        assert d["total_requests"] == 0
        assert d["total_tokens"] == {
            "prompt": 0, "completion": 0, "total": 0,
            "reasoning": 0, "cache_read": 0, "cache_creation": 0,
        }
        assert d["models"] == {}

    def test_record_creates_model_bucket(self) -> None:
        c = LiveStatsCollector()
        c.record("gpt-4o", "strong", prompt_tokens=100, completion_tokens=50)
        d = c.to_dict()
        assert d["total_requests"] == 1
        m = d["models"]["gpt-4o"]
        assert m["calls"] == 1
        assert m["prompt_tokens"] == 100
        assert m["completion_tokens"] == 50
        assert m["total_tokens"] == 150
        assert m["tier"] == "strong"

    def test_record_accumulates_across_calls(self) -> None:
        c = LiveStatsCollector()
        c.record("m", prompt_tokens=10, completion_tokens=5)
        c.record("m", prompt_tokens=20, completion_tokens=10)
        m = c.to_dict()["models"]["m"]
        assert m["calls"] == 2
        assert m["prompt_tokens"] == 30
        assert m["completion_tokens"] == 15
        assert m["total_tokens"] == 45

    def test_multiple_models_tracked_independently(self) -> None:
        c = LiveStatsCollector()
        c.record("strong-model", "strong", prompt_tokens=1000, completion_tokens=500)
        c.record("weak-model", "weak", prompt_tokens=200, completion_tokens=100)
        d = c.to_dict()
        assert d["total_requests"] == 2
        assert d["total_tokens"]["prompt"] == 1200
        assert d["models"]["strong-model"]["tier"] == "strong"
        assert d["models"]["weak-model"]["tier"] == "weak"

    def test_token_pct_sums_to_100(self) -> None:
        c = LiveStatsCollector()
        c.record("a", prompt_tokens=100, completion_tokens=100)
        c.record("b", prompt_tokens=100, completion_tokens=100)
        models = c.to_dict()["models"]
        total_pct = models["a"]["token_pct"] + models["b"]["token_pct"]
        assert total_pct == pytest.approx(100.0)

    def test_reset_clears_all_counters(self) -> None:
        c = LiveStatsCollector()
        c.record("m", prompt_tokens=100, completion_tokens=50)
        c.reset()
        assert c.to_dict()["total_requests"] == 0
        assert c.to_dict()["models"] == {}

    def test_snapshot_returns_aggregate(self) -> None:
        c = LiveStatsCollector()
        c.record("a", prompt_tokens=100, completion_tokens=50, cache_read_tokens=30)
        c.record("b", prompt_tokens=200, completion_tokens=80)
        s = c.snapshot()
        assert s.request_count == 2
        assert s.prompt_tokens == 300
        assert s.completion_tokens == 130
        assert s.cache_read_tokens == 30


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------


class TestCostEstimation:
    def test_known_model_gets_estimate(self) -> None:
        c = LiveStatsCollector()
        c.record("gpt-4o", prompt_tokens=1_000_000, completion_tokens=1_000_000)
        m = c.to_dict()["models"]["gpt-4o"]
        # gpt-4o: $2.50 / 1M input + $10.00 / 1M output = $12.50
        assert m["estimated_cost_usd"] == pytest.approx(12.50)

    def test_unknown_model_returns_none(self) -> None:
        c = LiveStatsCollector()
        c.record("some-unknown-model-xyz", prompt_tokens=100, completion_tokens=50)
        m = c.to_dict()["models"]["some-unknown-model-xyz"]
        assert m["estimated_cost_usd"] is None


# ---------------------------------------------------------------------------
# StatsResponseProcessor — non-streaming: OpenAI Chat Completions
# ---------------------------------------------------------------------------


class TestOpenAIChatUsageExtraction:
    async def test_records_prompt_completion_cached(self) -> None:
        usage = CompletionUsage(
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=200),
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=120),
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
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        await proc.process(_model_ctx("strong-model", "strong"), CompletionChatResponse(completion))

        m = collector.to_dict()["models"]["strong-model"]
        assert m["prompt_tokens"] == 1000
        assert m["completion_tokens"] == 500
        assert m["reasoning_tokens"] == 120
        assert m["cache_read_tokens"] == 200
        # OpenAI has no cache-write counter.
        assert m["cache_creation_tokens"] == 0

    async def test_missing_usage_does_not_record(self) -> None:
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
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        await proc.process(_model_ctx("strong-model"), CompletionChatResponse(completion))
        assert collector.to_dict()["total_requests"] == 0


# ---------------------------------------------------------------------------
# StatsResponseProcessor — non-streaming: OpenAI Responses API
# ---------------------------------------------------------------------------


class TestOpenAIResponsesUsageExtraction:
    async def test_reads_input_tokens_details_not_prompt_tokens_details(self) -> None:
        """Responses API usage lives under ``input_tokens_details``."""
        usage = ResponseUsage(
            input_tokens=800,
            output_tokens=400,
            total_tokens=1200,
            input_tokens_details=InputTokensDetails(cached_tokens=150),
            output_tokens_details=OutputTokensDetails(reasoning_tokens=90),
        )
        response = OpenAIResponse.model_construct(
            id="resp-test", object="response",
            created_at=1_700_000_000, model="strong-model",
            output=[], usage=usage, status="completed",
        )
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        await proc.process(_model_ctx("strong-model"), ResponsesApiChatResponse(response))

        m = collector.to_dict()["models"]["strong-model"]
        assert m["prompt_tokens"] == 800
        assert m["completion_tokens"] == 400
        assert m["reasoning_tokens"] == 90
        assert m["cache_read_tokens"] == 150
        assert m["cache_creation_tokens"] == 0


# ---------------------------------------------------------------------------
# StatsResponseProcessor — non-streaming: Anthropic Messages
# ---------------------------------------------------------------------------


class TestAnthropicUsageExtraction:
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
            id="msg-test", type="message", role="assistant",
            content=[], model="strong-model",
            stop_reason="end_turn", stop_sequence=None, usage=usage,
        )
        return AnthropicChatResponse(msg)

    async def test_all_three_cache_buckets_sum_into_prompt_tokens(self) -> None:
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        await proc.process(
            _model_ctx("strong-model", "strong"),
            self._build_response(
                input_tokens=600, output_tokens=300,
                cache_creation=200, cache_read=400,
            ),
        )
        m = collector.to_dict()["models"]["strong-model"]
        # prompt_tokens = base + write + read (Anthropic three-bucket)
        assert m["prompt_tokens"] == 600 + 200 + 400
        assert m["completion_tokens"] == 300
        assert m["cache_read_tokens"] == 400
        assert m["cache_creation_tokens"] == 200
        assert m["reasoning_tokens"] == 0

    async def test_none_cache_counters_default_to_zero(self) -> None:
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        await proc.process(
            _model_ctx("strong-model"),
            self._build_response(input_tokens=500, output_tokens=250),
        )
        m = collector.to_dict()["models"]["strong-model"]
        assert m["prompt_tokens"] == 500
        assert m["completion_tokens"] == 250
        assert m["cache_read_tokens"] == 0
        assert m["cache_creation_tokens"] == 0


# ---------------------------------------------------------------------------
# StatsResponseProcessor — streaming: OpenAI Chat
# ---------------------------------------------------------------------------


class TestOpenAIChatStreamingOptIn:
    async def _drain(
        self,
        proc: StatsResponseProcessor,
        ctx: ProxyContext,
        chunks: list[ChatCompletionChunk],
    ) -> None:
        async def source() -> AsyncIterator[ChatCompletionChunk]:
            for c in chunks:
                yield c

        response = StreamingChatResponse(ResponseStream(source()))
        await proc.process(ctx, response)
        async for _ in response.stream:
            pass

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
            choices=[], usage=usage,
        )

    async def test_records_when_include_usage_chunk_present(self) -> None:
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        await self._drain(proc, _model_ctx("strong-model", "strong"), [
            self._content_chunk(),
            self._content_chunk(),
            self._usage_chunk(prompt=200, completion=50, cached=40),
        ])
        m = collector.to_dict()["models"]["strong-model"]
        assert m["prompt_tokens"] == 200
        assert m["completion_tokens"] == 50
        assert m["cache_read_tokens"] == 40

    async def test_no_recording_without_usage_chunk(self) -> None:
        """Opt-in semantics: no ``include_usage`` → no token counts."""
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        await self._drain(proc, _model_ctx("strong-model"), [
            self._content_chunk(),
            self._content_chunk(),
        ])
        assert collector.to_dict()["total_requests"] == 0


# ---------------------------------------------------------------------------
# StatsResponseProcessor — streaming: Anthropic
# ---------------------------------------------------------------------------


class TestAnthropicStreamingCapture:
    async def test_records_all_cache_buckets_from_message_stop(self) -> None:
        async def source() -> AsyncIterator[Any]:
            yield RawMessageStartEvent(
                type="message_start",
                message=AnthropicMessage.model_construct(
                    id="msg-test", type="message", role="assistant",
                    content=[], model="strong-model",
                    stop_reason=None, stop_sequence=None,
                    usage=AnthropicUsage(
                        input_tokens=500, output_tokens=1,
                        cache_creation_input_tokens=150,
                        cache_read_input_tokens=350,
                    ),
                ),
            )
            yield RawMessageDeltaEvent(
                type="message_delta",
                delta=AnthropicMessageDelta(stop_reason="end_turn"),
                usage=MessageDeltaUsage(
                    input_tokens=500, output_tokens=250,
                    cache_creation_input_tokens=150,
                    cache_read_input_tokens=350,
                ),
            )
            yield RawMessageStopEvent(type="message_stop")

        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        response = AnthropicStreamingChatResponse(AnthropicResponseStream(source()))
        await proc.process(_model_ctx("strong-model", "strong"), response)
        async for _ in response.stream:
            pass

        m = collector.to_dict()["models"]["strong-model"]
        assert m["prompt_tokens"] == 500 + 150 + 350
        assert m["completion_tokens"] == 250
        assert m["cache_read_tokens"] == 350
        assert m["cache_creation_tokens"] == 150


# ---------------------------------------------------------------------------
# StatsResponseProcessor — streaming: OpenAI Responses API
# ---------------------------------------------------------------------------


class TestOpenAIResponsesStreamingCapture:
    async def test_records_usage_from_response_completed_event(self) -> None:
        from openai.types.responses import ResponseCompletedEvent

        response_obj = OpenAIResponse.model_construct(
            id="resp-test", object="response",
            created_at=1_700_000_000, model="strong-model",
            output=[], status="completed",
            usage=ResponseUsage(
                input_tokens=400, output_tokens=200, total_tokens=600,
                input_tokens_details=InputTokensDetails(cached_tokens=100),
                output_tokens_details=OutputTokensDetails(reasoning_tokens=60),
            ),
        )
        completed = ResponseCompletedEvent(
            type="response.completed", response=response_obj, sequence_number=1,
        )

        async def source() -> AsyncIterator[Any]:
            yield completed

        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        response = ResponsesApiStreamingChatResponse(ResponsesApiStream(source()))
        await proc.process(_model_ctx("strong-model"), response)
        async for _ in response.stream:
            pass

        m = collector.to_dict()["models"]["strong-model"]
        assert m["prompt_tokens"] == 400
        assert m["completion_tokens"] == 200
        assert m["cache_read_tokens"] == 100
        assert m["reasoning_tokens"] == 60


# ---------------------------------------------------------------------------
# RandomRoutingLLMBackend — tier attribution via ctx.metadata
# ---------------------------------------------------------------------------


def _make_routing_config(strong_probability: float = 1.0) -> RandomRoutingConfig:
    return RandomRoutingConfig(
        strong=RandomRoutingTier(
            model="strong-model",
            backend_format=BackendFormat.OPENAI,
            api_key="sk-test",
        ),
        weak=RandomRoutingTier(
            model="weak-model",
            backend_format=BackendFormat.OPENAI,
            api_key="sk-test",
        ),
        strong_probability=strong_probability,
    )


def _simple_completion(model: str) -> CompletionChatResponse:
    return CompletionChatResponse(ChatCompletion(
        id="chatcmpl-test", object="chat.completion",
        created=1_700_000_000, model=model,
        choices=[Choice(
            index=0,
            message=ChatCompletionMessage(role="assistant", content="hi"),
            finish_reason="stop",
        )],
        usage=CompletionUsage(
            prompt_tokens=100, completion_tokens=50, total_tokens=150,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=0),
        ),
    ))


class TestTierAttribution:
    async def test_strong_tier_labeled_correctly(self) -> None:
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)

        backend = RandomRoutingLLMBackend(_make_routing_config(strong_probability=1.0))
        backend._strong_backend = _StubBackend(_simple_completion("strong-model"))

        ctx = ProxyContext()
        response = await backend.call(ctx, _make_request())
        await proc.process(ctx, response)

        m = collector.to_dict()["models"]["strong-model"]
        assert m["tier"] == "strong"
        assert m["calls"] == 1

    async def test_weak_tier_labeled_correctly(self) -> None:
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)

        backend = RandomRoutingLLMBackend(_make_routing_config(strong_probability=0.0))
        backend._weak_backend = _StubBackend(_simple_completion("weak-model"))

        ctx = ProxyContext()
        response = await backend.call(ctx, _make_request())
        await proc.process(ctx, response)

        m = collector.to_dict()["models"]["weak-model"]
        assert m["tier"] == "weak"
        assert m["calls"] == 1

    async def test_seeded_rng_drives_deterministic_split(self) -> None:
        seeded = random.Random(42)
        config = RandomRoutingConfig(
            strong=RandomRoutingTier(
                model="s-model", backend_format=BackendFormat.OPENAI, api_key="x",
            ),
            weak=RandomRoutingTier(
                model="w-model", backend_format=BackendFormat.OPENAI, api_key="x",
            ),
            strong_probability=0.5,
        )
        backend = RandomRoutingLLMBackend(config, rng=seeded)
        backend._strong_backend = _StubBackend(_simple_completion("s-model"))
        backend._weak_backend = _StubBackend(_simple_completion("w-model"))

        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)

        for _ in range(100):
            ctx = ProxyContext()
            response = await backend.call(ctx, _make_request())
            await proc.process(ctx, response)

        d = collector.to_dict()
        assert d["total_requests"] == 100
        strong_calls = d["models"].get("s-model", {}).get("calls", 0)
        weak_calls = d["models"].get("w-model", {}).get("calls", 0)
        assert strong_calls + weak_calls == 100
        assert strong_calls > 0
        assert weak_calls > 0


# ---------------------------------------------------------------------------
# StatsResponseProcessor — HTTP endpoint integration
# ---------------------------------------------------------------------------


class TestStatsEndpoint:
    def test_get_endpoint_returns_routing_stats_endpoint(self) -> None:
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)
        endpoint = proc.get_endpoint()
        assert isinstance(endpoint, RoutingStatsEndpoint)

    async def test_reset_routing_stats_clears_collector(self) -> None:
        collector = LiveStatsCollector()
        proc = StatsResponseProcessor(collector)

        completion = ChatCompletion(
            id="chatcmpl-test", object="chat.completion",
            created=1_700_000_000, model="m",
            choices=[Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hi"),
                finish_reason="stop",
            )],
            usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        await proc.process(_model_ctx("m"), CompletionChatResponse(completion))
        assert proc.get_routing_stats()["total_requests"] == 1

        proc.reset_routing_stats()
        assert proc.get_routing_stats()["total_requests"] == 0
        assert proc.get_routing_stats()["models"] == {}
