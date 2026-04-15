"""Tests for ChatResponseTranslationEngine."""

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import pytest

from nemo_switchyard.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.chat_request.openai_responses import ResponsesChatRequest
from nemo_switchyard.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from nemo_switchyard.translation.response_engine import ChatResponseTranslationEngine


@pytest.fixture
def engine():
    return ChatResponseTranslationEngine()


def _make_completion(content: str = "Hello!", model: str = "gpt-4o") -> MagicMock:
    """Build a mock ChatCompletion object."""
    completion = MagicMock()
    completion.choices = [
        MagicMock(
            message=MagicMock(content=content, tool_calls=None, refusal=None),
            finish_reason="stop",
        )
    ]
    completion.usage = MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    completion.model = model
    completion.id = "chatcmpl-test123"
    completion.model_dump = lambda: {
        "id": "chatcmpl-test123",
        "model": model,
        "choices": [
            {
                "message": {"role": "assistant", "content": content, "tool_calls": None},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    return completion


def _make_tool_completion(model: str = "gpt-4o") -> MagicMock:
    """Build a mock ChatCompletion with a tool call."""
    completion = MagicMock()
    completion.choices = [
        MagicMock(
            message=MagicMock(
                content=None,
                tool_calls=[
                    MagicMock(
                        id="call_abc123",
                        function=MagicMock(
                            name="get_weather",
                            arguments='{"location":"SF"}',
                        ),
                    )
                ],
                refusal=None,
            ),
            finish_reason="tool_calls",
        )
    ]
    completion.usage = MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    completion.model = model
    completion.id = "chatcmpl-tool123"
    completion.model_dump = lambda: {
        "id": "chatcmpl-tool123",
        "model": model,
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc123",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location":"SF"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    return completion


# =========================================================================
# translate (non-streaming)
# =========================================================================


class TestTranslate:
    def test_openai_passthrough(self, engine):
        """OpenAI request → passthrough (returns ChatCompletion body)."""
        completion = _make_completion()
        resp = CompletionChatResponse(completion)
        req = OpenAIChatRequest({"model": "gpt-4o", "messages": []})

        result = engine.translate(req, resp)
        assert result is completion

    def test_anthropic_translation(self, engine):
        """Anthropic request → translates to Anthropic Messages format."""
        completion = _make_completion(content="Hi there", model="claude-sonnet-4-20250514")
        resp = CompletionChatResponse(completion)
        req = AnthropicChatRequest({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        })

        result = engine.translate(req, resp)
        assert isinstance(result, dict)
        assert result["type"] == "message"
        assert result["role"] == "assistant"
        assert result["content"][0]["type"] == "text"
        assert result["content"][0]["text"] == "Hi there"

    def test_anthropic_tool_call_translation(self, engine):
        """Anthropic request with tool calls → Anthropic tool_use blocks."""
        completion = _make_tool_completion(model="claude-sonnet-4-20250514")
        resp = CompletionChatResponse(completion)
        req = AnthropicChatRequest({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Weather?"}],
            "max_tokens": 1024,
        })

        result = engine.translate(req, resp)
        assert isinstance(result, dict)
        assert result["stop_reason"] == "tool_use"
        tool_use_blocks = [
            b for b in result["content"] if b["type"] == "tool_use"
        ]
        assert len(tool_use_blocks) == 1
        assert tool_use_blocks[0]["name"] == "get_weather"

    def test_responses_translation(self, engine):
        """Responses request → translates to Responses API format."""
        completion = _make_completion(content="Hello!", model="gpt-4o")
        resp = CompletionChatResponse(completion)
        req = ResponsesChatRequest({
            "model": "gpt-4o",
            "input": "Hi",
        })

        result = engine.translate(req, resp)
        assert isinstance(result, dict)
        assert result["object"] == "response"
        assert result["status"] == "completed"
        assert len(result["output"]) == 1
        assert result["output"][0]["type"] == "message"


# =========================================================================
# translate_stream (streaming)
# =========================================================================


@dataclass
class MockDelta:
    content: str | None = None
    tool_calls: Any = None


@dataclass
class MockChoice:
    delta: MockDelta | None = None
    finish_reason: str | None = None


@dataclass
class MockChunk:
    choices: list[MockChoice] | None = None
    usage: Any = None


async def _async_chunks(*chunks):
    """Create an async iterator from a list of chunks."""
    for c in chunks:
        yield c


class TestTranslateStream:
    def test_openai_stream_passthrough(self, engine):
        """OpenAI request → returns the ResponseStream directly."""
        mock_stream = MagicMock(spec=ResponseStream)
        resp = StreamingChatResponse(mock_stream)
        req = OpenAIChatRequest({"model": "gpt-4o", "messages": []})

        result = engine.translate_stream(req, resp)
        assert result is mock_stream

    async def test_anthropic_stream_translation(self, engine):
        """Anthropic request → returns async iterator of Anthropic SSE dicts."""
        chunks = [
            MockChunk(choices=[MockChoice(delta=MockDelta(content="Hi"))]),
            MockChunk(choices=[MockChoice(delta=MockDelta(), finish_reason="stop")]),
        ]
        stream = ResponseStream(_async_chunks(*chunks))
        resp = StreamingChatResponse(stream)
        req = AnthropicChatRequest({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        })

        result = engine.translate_stream(req, resp)
        events = [e async for e in result]

        event_types = [e["type"] for e in events]
        assert "message_start" in event_types
        assert "message_stop" in event_types

    async def test_responses_stream_translation(self, engine):
        """Responses request → returns async iterator of SSE strings."""
        chunks = [
            MockChunk(choices=[MockChoice(delta=MockDelta(content="Hello"))]),
            MockChunk(choices=[MockChoice(delta=MockDelta(), finish_reason="stop")]),
        ]
        stream = ResponseStream(_async_chunks(*chunks))
        resp = StreamingChatResponse(stream)
        req = ResponsesChatRequest({
            "model": "gpt-4o",
            "input": "Hi",
        })

        result = engine.translate_stream(req, resp)
        events = [e async for e in result]

        # SSE strings should contain lifecycle events
        all_text = "".join(events)
        assert "response.created" in all_text
        assert "response.completed" in all_text
        assert "Hello" in all_text
