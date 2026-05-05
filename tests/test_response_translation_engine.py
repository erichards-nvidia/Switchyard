# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ChatResponseTranslationEngine and stream_openai_to_anthropic."""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage
from openai.types.responses import Response as OpenAIResponse

from switchyard.lib.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicStreamingChatResponse,
)
from switchyard.lib.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from switchyard.lib.chat_response.openai_responses import (
    ResponsesApiChatResponse,
    ResponsesApiStreamingChatResponse,
)
from switchyard.lib.translation.anthropic_openai import stream_openai_to_anthropic
from switchyard.lib.translation.response_engine import ChatResponseTranslationEngine

E = ChatResponseTranslationEngine


def _make_completion(content: str = "Hello!", model: str = "gpt-4o") -> ChatCompletion:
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


def _make_anthropic_message(content: str = "Hi there", model: str = "claude-sonnet-4-20250514"):
    from anthropic.types import Message, TextBlock, Usage

    return Message(
        id="msg_test123",
        type="message",
        role="assistant",
        content=[TextBlock(type="text", text=content)],
        model=model,
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=5),
    )


def _make_responses_api_response(
    *, content: str = "Hello from Responses", model: str = "gpt-4o",
) -> OpenAIResponse:
    return OpenAIResponse(
        id="resp_test",
        created_at=1700000000,
        model=model,
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_test",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": content, "annotations": []}],
            }
        ],
        tool_choice="auto",
        tools=[],
        status="completed",
        parallel_tool_calls=True,
        text={"format": {"type": "text"}},
    )


# =========================================================================
# to_openai_chat
# =========================================================================


class TestToOpenAIChat:
    def test_completion_passthrough(self):
        """CompletionChatResponse passes through unchanged (same object)."""
        resp = CompletionChatResponse(_make_completion())
        result = E.to_openai_chat(resp)
        assert result is resp

    def test_streaming_passthrough(self):
        """StreamingChatResponse passes through unchanged (same object)."""
        stream = MagicMock(spec=ResponseStream)
        resp = StreamingChatResponse(stream)
        result = E.to_openai_chat(resp)
        assert result is resp

    def test_anthropic_to_openai(self):
        """AnthropicChatResponse is converted to CompletionChatResponse."""
        resp = AnthropicChatResponse(_make_anthropic_message(content="Hello world"))
        result = E.to_openai_chat(resp)

        assert isinstance(result, CompletionChatResponse)
        assert isinstance(result.body, ChatCompletion)
        assert result.body.choices[0].message.content == "Hello world"
        assert result.body.choices[0].finish_reason == "stop"

    def test_responses_api_to_openai(self):
        """ResponsesApiChatResponse is converted to CompletionChatResponse."""
        resp = ResponsesApiChatResponse(
            _make_responses_api_response(content="Hello from Responses"),
        )
        result = E.to_openai_chat(resp)

        assert isinstance(result, CompletionChatResponse)
        assert isinstance(result.body, ChatCompletion)
        assert result.body.model == "gpt-4o"
        assert result.body.choices[0].message.content == "Hello from Responses"
        assert result.body.choices[0].finish_reason == "stop"


# =========================================================================
# to_anthropic
# =========================================================================


class TestToAnthropic:
    def test_anthropic_passthrough(self):
        """AnthropicChatResponse passes through unchanged."""
        resp = AnthropicChatResponse(_make_anthropic_message())
        result = E.to_anthropic(resp)
        assert result is resp

    def test_anthropic_streaming_passthrough(self):
        """AnthropicStreamingChatResponse passes through unchanged."""
        from switchyard.lib.chat_response.anthropic import AnthropicResponseStream

        stream = MagicMock(spec=AnthropicResponseStream)
        resp = AnthropicStreamingChatResponse(stream)
        result = E.to_anthropic(resp)
        assert result is resp

    def test_openai_to_anthropic(self):
        """CompletionChatResponse is converted to AnthropicChatResponse."""
        resp = CompletionChatResponse(_make_completion(content="Hello world"))
        result = E.to_anthropic(resp)

        assert isinstance(result, AnthropicChatResponse)
        body = result.body
        assert body.role == "assistant"
        assert body.stop_reason == "end_turn"
        assert len(body.content) == 1
        assert body.content[0].text == "Hello world"

    def test_responses_api_not_implemented(self):
        """ResponsesApiChatResponse → Anthropic is not implemented."""
        resp = MagicMock(spec=ResponsesApiChatResponse)
        type(resp).response_type = property(lambda self: None)
        with pytest.raises(NotImplementedError):
            E.to_anthropic(resp)


# =========================================================================
# to_responses
# =========================================================================


class TestToResponses:
    def test_responses_passthrough(self):
        """ResponsesApiChatResponse passes through unchanged."""
        resp = MagicMock(spec=ResponsesApiChatResponse)
        type(resp).response_type = property(lambda self: None)
        result = E.to_responses(resp, original_body={"model": "gpt-4o"})
        assert result is resp

    def test_responses_streaming_passthrough(self):
        """ResponsesApiStreamingChatResponse passes through unchanged."""
        resp = MagicMock(spec=ResponsesApiStreamingChatResponse)
        type(resp).response_type = property(lambda self: None)
        result = E.to_responses(resp, original_body={"model": "gpt-4o"})
        assert result is resp

    def test_openai_to_responses(self):
        """CompletionChatResponse is converted to ResponsesApiChatResponse."""
        resp = CompletionChatResponse(_make_completion(content="Hello!"))
        result = E.to_responses(resp, original_body={"model": "gpt-4o", "input": "Hi"})

        assert isinstance(result, ResponsesApiChatResponse)
        body = result.body
        assert isinstance(body, OpenAIResponse)
        assert body.object == "response"
        assert body.status == "completed"
        assert len(body.output) == 1
        assert body.output[0].type == "message"

    def test_anthropic_not_implemented(self):
        """AnthropicChatResponse → Responses is not implemented."""
        resp = AnthropicChatResponse(_make_anthropic_message())
        with pytest.raises(NotImplementedError):
            E.to_responses(resp, original_body={"model": "gpt-4o"})


# =========================================================================
# stream_openai_to_anthropic — usage propagation
# =========================================================================


def _chunk(
    content: str | None = None,
    finish_reason: str | None = None,
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    """Build a minimal OpenAI-shaped streaming chunk."""
    delta = SimpleNamespace(content=content, reasoning=None, tool_calls=None)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    chunk = SimpleNamespace(choices=[choice])
    if usage is not None:
        chunk.usage = usage
    return chunk


async def _async_iter(items: list) -> AsyncIterator:
    for item in items:
        yield item


async def _collect_events(chunks: list) -> list[dict]:
    events: list[dict] = []
    async for ev in stream_openai_to_anthropic(_async_iter(chunks), model="test-model"):
        events.append(ev)
    return events


def _find_event(events: list[dict], event_type: str) -> dict:
    return next(ev for ev in events if ev["type"] == event_type)


class TestStreamOpenAIToAnthropicUsage:
    @pytest.mark.asyncio
    async def test_backend_usage_preferred_over_heuristic(self):
        """Real usage from the backend replaces the per-delta +1 counter."""
        usage = SimpleNamespace(
            prompt_tokens=500,
            completion_tokens=42,
            total_tokens=542,
            prompt_tokens_details=None,
        )
        chunks = [
            _chunk(content="Hello"),
            _chunk(content=" world", usage=usage),
            _chunk(finish_reason="stop"),
        ]
        events = await _collect_events(chunks)
        msg_delta = _find_event(events, "message_delta")

        assert msg_delta["usage"]["input_tokens"] == 500
        assert msg_delta["usage"]["output_tokens"] == 42

    @pytest.mark.asyncio
    async def test_cached_tokens_propagated(self):
        """cache_read_input_tokens is set when prompt_tokens_details.cached_tokens is present."""
        usage = SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=10,
            total_tokens=1010,
            prompt_tokens_details=SimpleNamespace(cached_tokens=800),
        )
        chunks = [_chunk(content="Hi", usage=usage)]
        events = await _collect_events(chunks)
        msg_delta = _find_event(events, "message_delta")

        assert msg_delta["usage"]["cache_read_input_tokens"] == 800
        assert msg_delta["usage"]["input_tokens"] == 1000

    @pytest.mark.asyncio
    async def test_heuristic_fallback_when_no_backend_usage(self):
        """Without backend usage, output_tokens falls back to delta counting."""
        chunks = [
            _chunk(content="a"),
            _chunk(content="b"),
            _chunk(content="c"),
            _chunk(finish_reason="stop"),
        ]
        events = await _collect_events(chunks)
        msg_delta = _find_event(events, "message_delta")

        assert msg_delta["usage"]["output_tokens"] == 3
        assert "input_tokens" not in msg_delta["usage"]
        assert "cache_read_input_tokens" not in msg_delta["usage"]

