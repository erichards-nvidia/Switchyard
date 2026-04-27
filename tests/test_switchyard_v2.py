"""Tests for SwitchyardV2 executor and OpenAILLMBackend."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import BadRequestError
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request import (
    AnthropicChatRequest,
    ChatRequestType,
    OpenAIChatRequest,
)
from nemo_switchyard.foundation.chat_response import (
    CompletionChatResponse,
    StreamingChatResponse,
)
from nemo_switchyard.foundation.infra import (
    OpenAILLMBackend,
    RequestPipeline,
    RequestProcessor,
    ResponsePipeline,
    ResponseProcessor,
    ResponseTranslator,
    SwitchyardV2,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_completion(*, model: str = "gpt-4o", content: str = "hello") -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=1700000000,
        model=model,
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def make_request(*, model: str = "gpt-4o") -> OpenAIChatRequest:
    return OpenAIChatRequest({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
    })


def make_bad_request_error(message: str, body: object | None = None) -> BadRequestError:
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://example.test/v1/chat/completions"),
    )
    return BadRequestError(message, response=response, body=body)


# ---------------------------------------------------------------------------
# Test helpers — concrete processors for testing
# ---------------------------------------------------------------------------


class ModelOverrideProcessor(RequestProcessor):
    """Mutates the model field on the request body."""

    def __init__(self, new_model: str) -> None:
        self._new_model = new_model

    async def process(self, ctx, request):
        request.body["model"] = self._new_model
        return request


class MetadataTagProcessor(RequestProcessor):
    """Writes a tag into ctx.metadata to prove it ran."""

    def __init__(self, tag: str) -> None:
        self._tag = tag

    async def process(self, ctx, request):
        ctx.metadata[self._tag] = True
        return request


class ContentUpperProcessor(ResponseProcessor):
    """Uppercases the first choice's content (non-streaming only)."""

    async def process(self, ctx, response):
        if isinstance(response, CompletionChatResponse):
            response.body.choices[0].message.content = (
                response.body.choices[0].message.content or ""
            ).upper()
        return response


class PassthroughTranslator(ResponseTranslator):
    """Returns the response body as-is (completion object or stream)."""

    async def translate(self, ctx, request, response):
        return response.body


# ---------------------------------------------------------------------------
# OpenAILLMBackend
# ---------------------------------------------------------------------------


class TestOpenAILLMBackend:
    def test_supported_request_types(self):
        backend = OpenAILLMBackend(MagicMock())
        assert backend.supported_request_types == [ChatRequestType.OPENAI_CHAT]

    async def test_non_streaming(self):
        completion = make_completion(content="world")
        mock_client = MagicMock()
        mock_client.acompletion = AsyncMock(return_value=completion)

        backend = OpenAILLMBackend(mock_client)
        req = make_request()
        resp = await backend.call(ProxyContext(), req)

        assert isinstance(resp, CompletionChatResponse)
        assert resp.body.choices[0].message.content == "world"
        mock_client.acompletion.assert_called_once_with(**req.body)

    async def test_streaming(self):
        class FakeAsyncStream:
            """Mimics openai.AsyncStream for isinstance check."""
            pass

        # Make isinstance(result, AsyncStream) work
        import openai
        original = openai.AsyncStream
        try:
            openai.AsyncStream = FakeAsyncStream
            # Re-check: the backend uses openai.AsyncStream at module level
        finally:
            openai.AsyncStream = original

        # Simpler approach: mock acompletion to return an actual AsyncStream-like
        async def fake_chunks() -> AsyncIterator[ChatCompletionChunk]:
            yield ChatCompletionChunk(
                id="chatcmpl-test", object="chat.completion.chunk",
                created=1700000000, model="gpt-4o",
                choices=[ChunkChoice(index=0, delta=ChoiceDelta(content="hi"), finish_reason=None)],
            )

        mock_client = MagicMock()
        # Return something that is an instance of openai.AsyncStream
        stream_mock = MagicMock(spec=openai.AsyncStream)
        mock_client.acompletion = AsyncMock(return_value=stream_mock)

        backend = OpenAILLMBackend(mock_client)
        resp = await backend.call(ProxyContext(), make_request())
        assert isinstance(resp, StreamingChatResponse)

    async def test_auto_translates_non_openai_request(self):
        mock_client = MagicMock()
        mock_client.acompletion = AsyncMock(return_value=make_completion())
        backend = OpenAILLMBackend(mock_client)
        anthropic_req = AnthropicChatRequest({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        })
        resp = await backend.call(ProxyContext(), anthropic_req)
        assert isinstance(resp, CompletionChatResponse)
        # Verify the client was called with OpenAI-format kwargs
        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert "messages" in call_kwargs
        assert call_kwargs["model"] == "claude-sonnet-4-20250514"

    async def test_stores_actual_model_in_context(self):
        mock_client = MagicMock()
        mock_client.acompletion = AsyncMock(return_value=make_completion())

        backend = OpenAILLMBackend(mock_client)
        ctx = ProxyContext()
        await backend.call(ctx, make_request(model="gpt-4o-mini"))
        assert ctx.metadata["_proxy_actual_model"] == "gpt-4o-mini"

    async def test_unknown_body_fields_are_routed_to_extra_body(self):
        """Harbor's ``--ak session_id=...`` lands as an extra field on
        the request body.  ``AsyncCompletions.create`` rejects unknown
        kwargs with ``TypeError``, so the backend must shuttle
        non-SDK fields through ``extra_body`` (which the SDK forwards
        to the server verbatim).  Regression test for the p=0.5 TB2.0
        sweep where every weak-tier call 500'd on ``session_id``.
        """
        from openai import AsyncOpenAI

        from nemo_switchyard.core.llm_client import OpenAILLMClient

        # Build a real OpenAILLMClient so the backend introspects the
        # real ``AsyncOpenAI.chat.completions.create`` signature.  Then
        # stub ``acompletion`` so nothing hits the network.
        real_client = OpenAILLMClient(api_key="sk-test", base_url="http://127.0.0.1")
        assert isinstance(real_client.async_client, AsyncOpenAI)
        real_client.acompletion = AsyncMock(return_value=make_completion())  # type: ignore[method-assign]

        backend = OpenAILLMBackend(real_client)
        # Harbor-style body: known SDK fields + an unknown ``session_id``.
        req = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "session_id": "tb-sweep-p0.5",  # the smoking gun
        })

        await backend.call(ProxyContext(), req)

        call_kwargs = real_client.acompletion.call_args.kwargs
        # The SDK's named kwargs flow through directly.
        assert call_kwargs["model"] == "gpt-4o"
        assert call_kwargs["messages"] == [{"role": "user", "content": "hi"}]
        # ``session_id`` must NOT appear as a direct kwarg (would TypeError).
        assert "session_id" not in call_kwargs
        # It landed in extra_body instead, so the upstream still sees it.
        assert call_kwargs["extra_body"] == {"session_id": "tb-sweep-p0.5"}

    async def test_streaming_injects_include_usage(self):
        """Streaming requests must opt in to ``stream_options.include_usage``.

        Without this the downstream Responses API translator sees
        usage=0 and codex displays "tokens used: 0".
        """
        import openai

        mock_client = MagicMock()
        stream_mock = MagicMock(spec=openai.AsyncStream)
        mock_client.acompletion = AsyncMock(return_value=stream_mock)

        backend = OpenAILLMBackend(mock_client)
        req = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        })
        await backend.call(ProxyContext(), req)

        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert call_kwargs["stream_options"] == {"include_usage": True}

    async def test_non_streaming_does_not_inject_stream_options(self):
        """No ``stream_options`` for non-streaming requests — usage
        comes back on the response body directly."""
        mock_client = MagicMock()
        mock_client.acompletion = AsyncMock(return_value=make_completion())

        backend = OpenAILLMBackend(mock_client)
        await backend.call(ProxyContext(), make_request())

        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert "stream_options" not in call_kwargs

    async def test_streaming_respects_caller_opt_out(self):
        """Caller-supplied ``include_usage=False`` wins over the default."""
        import openai

        mock_client = MagicMock()
        stream_mock = MagicMock(spec=openai.AsyncStream)
        mock_client.acompletion = AsyncMock(return_value=stream_mock)

        backend = OpenAILLMBackend(mock_client)
        req = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": False},
        })
        await backend.call(ProxyContext(), req)

        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert call_kwargs["stream_options"] == {"include_usage": False}

    async def test_streaming_preserves_other_stream_options(self):
        """Other caller keys in ``stream_options`` round-trip unchanged."""
        import openai

        mock_client = MagicMock()
        stream_mock = MagicMock(spec=openai.AsyncStream)
        mock_client.acompletion = AsyncMock(return_value=stream_mock)

        backend = OpenAILLMBackend(mock_client)
        req = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"continuous_usage_stats": True},
        })
        await backend.call(ProxyContext(), req)

        call_kwargs = mock_client.acompletion.call_args.kwargs
        # Both the caller's key and our default include_usage survive.
        assert call_kwargs["stream_options"] == {
            "continuous_usage_stats": True,
            "include_usage": True,
        }


# ---------------------------------------------------------------------------
# OpenAILLMBackend tuning (LLMBackendTuning application)
# ---------------------------------------------------------------------------


class TestOpenAILLMBackendTuning:
    """Exercises ``_apply_tuning`` on the OpenAI-compat backend path.

    Each test mocks ``OpenAILLMClient.acompletion`` and inspects the
    kwargs the backend forwarded after applying the tuning.
    """

    def _make_mock_client(self):
        from unittest.mock import AsyncMock, MagicMock

        mock_client = MagicMock()
        mock_client.acompletion = AsyncMock(return_value=make_completion())
        return mock_client

    async def test_default_tuning_is_passthrough(self):
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        client = self._make_mock_client()
        backend = OpenAILLMBackend(client, tuning=LLMBackendTuning())
        req = make_request()
        original_body_snapshot = dict(req.body)

        await backend.call(ProxyContext(), req)

        call_kwargs = client.acompletion.call_args.kwargs
        # No max_tokens injected; no reasoning_effort touched.
        assert "max_tokens" not in call_kwargs
        assert "reasoning_effort" not in call_kwargs
        # Caller's original body must not be mutated.
        assert dict(req.body) == original_body_snapshot

    async def test_max_output_tokens_injected_when_client_omits_caps(self):
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        client = self._make_mock_client()
        backend = OpenAILLMBackend(
            client,
            tuning=LLMBackendTuning(max_output_tokens=5000),
        )
        await backend.call(ProxyContext(), make_request())

        call_kwargs = client.acompletion.call_args.kwargs
        assert call_kwargs["max_tokens"] == 5000

    async def test_client_max_tokens_wins(self):
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        client = self._make_mock_client()
        backend = OpenAILLMBackend(
            client,
            tuning=LLMBackendTuning(max_output_tokens=5000),
        )
        req = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
        })
        await backend.call(ProxyContext(), req)

        call_kwargs = client.acompletion.call_args.kwargs
        assert call_kwargs["max_tokens"] == 100  # client value wins

    async def test_client_max_completion_tokens_wins(self):
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        client = self._make_mock_client()
        backend = OpenAILLMBackend(
            client,
            tuning=LLMBackendTuning(max_output_tokens=5000),
        )
        req = OpenAIChatRequest({
            "model": "gpt-5.2",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 100,
        })  # type: ignore[typeddict-unknown-key]
        await backend.call(ProxyContext(), req)

        call_kwargs = client.acompletion.call_args.kwargs
        assert "max_tokens" not in call_kwargs
        assert call_kwargs["max_completion_tokens"] == 100

    async def test_reasoning_effort_disabled_strips_field(self):
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = self._make_mock_client()
        backend = OpenAILLMBackend(
            client,
            tuning=LLMBackendTuning(
                reasoning_effort=ReasoningEffort.DISABLED,
            ),
        )
        req = OpenAIChatRequest({
            "model": "gpt-5.2",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",
        })  # type: ignore[typeddict-unknown-key]
        await backend.call(ProxyContext(), req)

        call_kwargs = client.acompletion.call_args.kwargs
        assert "reasoning_effort" not in call_kwargs

    @pytest.mark.parametrize(
        "effort,expected",
        [
            ("LOW", "low"),
            ("MEDIUM", "medium"),
            ("HIGH", "high"),
        ],
    )
    async def test_reasoning_effort_force_level(
        self, effort: str, expected: str,
    ):
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = self._make_mock_client()
        backend = OpenAILLMBackend(
            client,
            tuning=LLMBackendTuning(
                reasoning_effort=ReasoningEffort[effort],
            ),
        )
        await backend.call(ProxyContext(), make_request())

        call_kwargs = client.acompletion.call_args.kwargs
        assert call_kwargs["reasoning_effort"] == expected

    async def test_reasoning_effort_rejection_recommends_reconfiguration(self):
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = self._make_mock_client()
        client.acompletion.side_effect = make_bad_request_error(
            "Bad request",
            body={"error": {"message": "reasoning_effort is not supported"}},
        )
        backend = OpenAILLMBackend(
            client,
            tuning=LLMBackendTuning(reasoning_effort=ReasoningEffort.HIGH),
        )

        with pytest.raises(ValueError) as exc_info:
            await backend.call(ProxyContext(), make_request(model="some/model"))

        assert client.acompletion.call_count == 1
        first_kwargs = client.acompletion.call_args_list[0].kwargs
        assert first_kwargs["reasoning_effort"] == "high"
        assert first_kwargs["model"] == "some/model"
        message = str(exc_info.value)
        assert "reconfigure this llm" in message.lower()
        assert "--claude-reasoning-effort none" in message
        assert "--strong-reasoning-effort none" in message

    async def test_reasoning_effort_bad_request_without_reasoning_marker_is_preserved(self):
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = self._make_mock_client()
        error = make_bad_request_error(
            "Bad request",
            body={"error": {"message": "model does not exist"}},
        )
        client.acompletion.side_effect = error
        backend = OpenAILLMBackend(
            client,
            tuning=LLMBackendTuning(reasoning_effort=ReasoningEffort.HIGH),
        )

        with pytest.raises(BadRequestError):
            await backend.call(ProxyContext(), make_request(model="missing/model"))

        assert client.acompletion.call_count == 1

    async def test_reasoning_effort_none_is_passthrough(self):
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        client = self._make_mock_client()
        backend = OpenAILLMBackend(
            client,
            tuning=LLMBackendTuning(reasoning_effort=None),
        )
        req = OpenAIChatRequest({
            "model": "gpt-5.2",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium",
        })  # type: ignore[typeddict-unknown-key]
        await backend.call(ProxyContext(), req)

        call_kwargs = client.acompletion.call_args.kwargs
        # Client's value flows through unchanged.
        assert call_kwargs["reasoning_effort"] == "medium"

    async def test_body_not_mutated_across_calls(self):
        """Two back-to-back calls with the same request must be idempotent
        at the request level (backend copies the body internally)."""
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = self._make_mock_client()
        backend = OpenAILLMBackend(
            client,
            tuning=LLMBackendTuning(
                max_output_tokens=2000,
                reasoning_effort=ReasoningEffort.HIGH,
            ),
        )
        req = make_request()
        snapshot = dict(req.body)

        await backend.call(ProxyContext(), req)
        await backend.call(ProxyContext(), req)

        # Body unchanged between calls — both outgoing payloads picked
        # up the tuning independently.
        assert dict(req.body) == snapshot

    @pytest.mark.parametrize("bad_level", ["XHIGH", "MAX"])
    def test_xhigh_and_max_rejected_at_construction(self, bad_level: str):
        """XHIGH / MAX are Anthropic-only; OpenAI backend must fail
        fast rather than sending an invalid value at request time."""
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        with pytest.raises(ValueError, match="Anthropic-only"):
            OpenAILLMBackend(
                self._make_mock_client(),
                tuning=LLMBackendTuning(
                    reasoning_effort=ReasoningEffort[bad_level],
                ),
            )

    @pytest.mark.parametrize(
        "valid_level",
        ["DISABLED", "LOW", "MEDIUM", "HIGH"],
    )
    def test_supported_levels_accepted_at_construction(
        self, valid_level: str,
    ):
        """All non-Anthropic-only levels must construct cleanly."""
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        backend = OpenAILLMBackend(
            self._make_mock_client(),
            tuning=LLMBackendTuning(
                reasoning_effort=ReasoningEffort[valid_level],
            ),
        )
        assert (
            backend._tuning.reasoning_effort
            is ReasoningEffort[valid_level]
        )

    def test_none_reasoning_effort_accepted(self):
        """Passthrough tuning must construct cleanly."""
        from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        backend = OpenAILLMBackend(
            self._make_mock_client(),
            tuning=LLMBackendTuning(reasoning_effort=None),
        )
        assert backend._tuning.reasoning_effort is None


# ---------------------------------------------------------------------------
# SwitchyardV2 executor
# ---------------------------------------------------------------------------


class TestSwitchyardV2:
    def _make_chain(self, **overrides):
        mock_client = MagicMock()
        mock_client.acompletion = AsyncMock(return_value=make_completion(content="base"))
        defaults = {
            "backend": OpenAILLMBackend(mock_client),
            "translator": PassthroughTranslator(),
        }
        defaults.update(overrides)
        return SwitchyardV2(**defaults)

    async def test_minimal_chain(self):
        """Backend + translator only, no processors."""
        chain = self._make_chain()
        result = await chain.call(make_request())
        assert result.choices[0].message.content == "base"

    async def test_request_processor_runs(self):
        chain = self._make_chain(
            request_processors=[ModelOverrideProcessor("gpt-4o-mini")],
        )
        mock_client = chain._backend._client
        await chain.call(make_request(model="gpt-4o"))
        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert call_kwargs["model"] == "gpt-4o-mini"

    async def test_multiple_request_processors_chain(self):
        chain = self._make_chain(
            request_processors=[
                MetadataTagProcessor("first"),
                MetadataTagProcessor("second"),
            ],
        )
        await chain.call(make_request())

    async def test_response_processor_runs(self):
        chain = self._make_chain(
            response_processors=[ContentUpperProcessor()],
        )
        result = await chain.call(make_request())
        assert result.choices[0].message.content == "BASE"

    async def test_full_chain(self):
        """Request processors → backend → response processors → translator."""
        chain = self._make_chain(
            request_processors=[
                MetadataTagProcessor("tagged"),
                ModelOverrideProcessor("gpt-4o-mini"),
            ],
            response_processors=[ContentUpperProcessor()],
        )
        result = await chain.call(make_request())
        assert result.choices[0].message.content == "BASE"

    async def test_accepts_pipeline_objects_via_processor_slots(self):
        """Pipelines are role objects, so SwitchyardV2 needs no special args."""
        request_pipeline = RequestPipeline().then(
            ModelOverrideProcessor("gpt-4o-mini"),
        )
        response_pipeline = ResponsePipeline().then(ContentUpperProcessor())
        chain = self._make_chain(
            request_processors=request_pipeline,
            response_processors=response_pipeline,
        )

        result = await chain.call(make_request(model="gpt-4o"))

        assert result.choices[0].message.content == "BASE"
        call_kwargs = chain._backend._client.acompletion.call_args.kwargs
        assert call_kwargs["model"] == "gpt-4o-mini"

    def test_iter_components_flattens_pipeline_objects(self):
        request_processor = ModelOverrideProcessor("gpt-4o-mini")
        response_processor = ContentUpperProcessor()
        chain = self._make_chain(
            request_processors=[RequestPipeline([request_processor])],
            response_processors=[ResponsePipeline([response_processor])],
        )

        components = chain.iter_components()

        assert components[0] is request_processor
        assert components[1] is chain._backend
        assert components[2] is response_processor
        assert components[3] is chain._translator

    async def test_empty_processors_ok(self):
        chain = self._make_chain(
            request_processors=[],
            response_processors=[],
        )
        result = await chain.call(make_request())
        assert result.choices[0].message.content == "base"
