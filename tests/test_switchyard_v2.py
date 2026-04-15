"""Tests for SwitchyardV2 executor, OpenAILLMBackend, and DefaultResponseTranslator."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from nemo_switchyard.chat_request import AnthropicChatRequest, OpenAIChatRequest
from nemo_switchyard.chat_response import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.infra import (
    DefaultResponseTranslator,
    OpenAILLMBackend,
    RequestProcessor,
    ResponseProcessor,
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


# ---------------------------------------------------------------------------
# OpenAILLMBackend
# ---------------------------------------------------------------------------


class TestOpenAILLMBackend:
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


# ---------------------------------------------------------------------------
# DefaultResponseTranslator
# ---------------------------------------------------------------------------


class TestDefaultResponseTranslator:
    async def test_openai_completion_passthrough(self):
        completion = make_completion(content="hi")
        resp = CompletionChatResponse(completion)
        translator = DefaultResponseTranslator()
        result = await translator.translate(ProxyContext(), make_request(), resp)
        assert result is completion

    async def test_openai_streaming_passthrough(self):
        async def empty() -> AsyncIterator[ChatCompletionChunk]:
            return
            yield  # make it an async generator

        stream = ResponseStream(empty())
        resp = StreamingChatResponse(stream)
        translator = DefaultResponseTranslator()
        result = await translator.translate(ProxyContext(), make_request(), resp)
        assert result is stream

    async def test_anthropic_format_translation(self):
        resp = CompletionChatResponse(make_completion(content="Hi there"))
        translator = DefaultResponseTranslator()
        anthropic_req = AnthropicChatRequest({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        })
        result = await translator.translate(ProxyContext(), anthropic_req, resp)
        assert isinstance(result, dict)
        assert result["type"] == "message"
        assert result["role"] == "assistant"


# ---------------------------------------------------------------------------
# SwitchyardV2 executor
# ---------------------------------------------------------------------------


class TestSwitchyardV2:
    def _make_chain(self, **overrides):
        mock_client = MagicMock()
        mock_client.acompletion = AsyncMock(return_value=make_completion(content="base"))
        defaults = {
            "backend": OpenAILLMBackend(mock_client),
            "translator": DefaultResponseTranslator(),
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

    async def test_empty_processors_ok(self):
        chain = self._make_chain(
            request_processors=[],
            response_processors=[],
        )
        result = await chain.call(make_request())
        assert result.choices[0].message.content == "base"
