"""Tests for the OpenAI Responses API endpoint SSE streaming conversion."""

import json
from dataclasses import dataclass
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from nemo_switchyard.server.endpoints.openai_responses_endpoint import (
    _stream_responses_sse,
    responses as responses_handler,
    OpenAIResponsesEndpoint,
)
from nemo_switchyard.translation.responses_openai import (
    convert_chat_response_to_responses,
)


# ---------------------------------------------------------------------------
# Test helpers: mock Chat Completions streaming chunks
# ---------------------------------------------------------------------------


@dataclass
class MockFunction:
    name: Optional[str] = None
    arguments: Optional[str] = None


@dataclass
class MockToolCallDelta:
    index: int = 0
    id: Optional[str] = None
    function: Optional[MockFunction] = None


@dataclass
class MockDelta:
    content: Optional[str] = None
    tool_calls: Optional[list[MockToolCallDelta]] = None


@dataclass
class MockChoice:
    delta: Optional[MockDelta] = None
    finish_reason: Optional[str] = None


@dataclass
class MockUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class MockChunk:
    choices: Optional[list[MockChoice]] = None
    usage: Optional[MockUsage] = None


async def _collect_events(
    chat_chunks: list[MockChunk],
    body: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Run _stream_responses_sse and collect all parsed events."""
    if body is None:
        body = {"model": "test-model"}

    async def _aiter():
        for c in chat_chunks:
            yield c

    events = []
    async for raw in _stream_responses_sse(_aiter(), body):
        # Parse "event: <type>\ndata: <json>\n\n"
        lines = raw.strip().split("\n")
        event_type = lines[0].split("event: ", 1)[1]
        data = json.loads(lines[1].split("data: ", 1)[1])
        events.append({"event": event_type, "data": data})
    return events


# ---------------------------------------------------------------------------
# Streaming tests
# ---------------------------------------------------------------------------


class TestStreamingTextLifecycle:
    """Text output produces the full Responses API SSE lifecycle."""

    @pytest.mark.asyncio
    async def test_text_lifecycle_events(self):
        chunks = [
            MockChunk(choices=[MockChoice(delta=MockDelta(content="Hello"))]),
            MockChunk(choices=[MockChoice(delta=MockDelta(content=" world"))]),
            MockChunk(choices=[MockChoice(finish_reason="stop")]),
        ]
        events = await _collect_events(chunks)
        event_types = [e["event"] for e in events]

        assert event_types[0] == "response.created"
        assert "response.output_item.added" in event_types
        assert "response.content_part.added" in event_types
        assert event_types.count("response.output_text.delta") == 2
        assert "response.content_part.done" in event_types
        assert "response.output_item.done" in event_types
        assert event_types[-1] == "response.completed"

    @pytest.mark.asyncio
    async def test_text_deltas_contain_content(self):
        chunks = [
            MockChunk(choices=[MockChoice(delta=MockDelta(content="Hello"))]),
            MockChunk(choices=[MockChoice(delta=MockDelta(content=" world"))]),
            MockChunk(choices=[MockChoice(finish_reason="stop")]),
        ]
        events = await _collect_events(chunks)
        deltas = [e for e in events if e["event"] == "response.output_text.delta"]

        assert deltas[0]["data"]["delta"] == "Hello"
        assert deltas[1]["data"]["delta"] == " world"

    @pytest.mark.asyncio
    async def test_completed_event_has_full_text(self):
        chunks = [
            MockChunk(choices=[MockChoice(delta=MockDelta(content="ab"))]),
            MockChunk(choices=[MockChoice(delta=MockDelta(content="cd"))]),
            MockChunk(choices=[MockChoice(finish_reason="stop")]),
        ]
        events = await _collect_events(chunks)
        completed = [e for e in events if e["event"] == "response.completed"][0]

        output = completed["data"]["response"]["output"]
        assert len(output) == 1
        assert output[0]["type"] == "message"
        assert output[0]["content"][0]["text"] == "abcd"


class TestStreamingParallelToolCalls:
    """Parallel tool calls each get their own lifecycle events."""

    @pytest.mark.asyncio
    async def test_three_parallel_tool_calls(self):
        chunks = [
            # First chunk: all 3 tool calls start (name + first args)
            MockChunk(choices=[MockChoice(delta=MockDelta(tool_calls=[
                MockToolCallDelta(
                    index=0, id="call_1",
                    function=MockFunction(name="func_a", arguments='{"x":'),
                ),
                MockToolCallDelta(
                    index=1, id="call_2",
                    function=MockFunction(name="func_b", arguments='{"y":'),
                ),
                MockToolCallDelta(
                    index=2, id="call_3",
                    function=MockFunction(name="func_c", arguments='{"z":'),
                ),
            ]))]),
            # Second chunk: argument continuations
            MockChunk(choices=[MockChoice(delta=MockDelta(tool_calls=[
                MockToolCallDelta(index=0, function=MockFunction(arguments=' 1}')),
                MockToolCallDelta(index=1, function=MockFunction(arguments=' 2}')),
                MockToolCallDelta(index=2, function=MockFunction(arguments=' 3}')),
            ]))]),
            # Finish
            MockChunk(choices=[MockChoice(finish_reason="tool_calls")]),
        ]
        events = await _collect_events(chunks)
        event_types = [e["event"] for e in events]

        # Should have 3 output_item.added events (one per tool call)
        added_events = [e for e in events if e["event"] == "response.output_item.added"]
        assert len(added_events) == 3
        assert added_events[0]["data"]["item"]["name"] == "func_a"
        assert added_events[1]["data"]["item"]["name"] == "func_b"
        assert added_events[2]["data"]["item"]["name"] == "func_c"

        # Should have argument deltas for each
        arg_deltas = [e for e in events if e["event"] == "response.function_call_arguments.delta"]
        assert len(arg_deltas) >= 3  # at least one per tool call

        # 3 output_item.done events
        done_events = [e for e in events if e["event"] == "response.output_item.done"]
        assert len(done_events) == 3

        # completed event has all 3 function calls
        completed = [e for e in events if e["event"] == "response.completed"][0]
        output = completed["data"]["response"]["output"]
        assert len(output) == 3
        assert all(o["type"] == "function_call" for o in output)

    @pytest.mark.asyncio
    async def test_tool_call_arguments_accumulated(self):
        chunks = [
            MockChunk(choices=[MockChoice(delta=MockDelta(tool_calls=[
                MockToolCallDelta(
                    index=0, id="call_x",
                    function=MockFunction(name="search", arguments='{"q": "he'),
                ),
            ]))]),
            MockChunk(choices=[MockChoice(delta=MockDelta(tool_calls=[
                MockToolCallDelta(
                    index=0, function=MockFunction(arguments='llo"}'),
                ),
            ]))]),
            MockChunk(choices=[MockChoice(finish_reason="tool_calls")]),
        ]
        events = await _collect_events(chunks)
        completed = [e for e in events if e["event"] == "response.completed"][0]
        fc = completed["data"]["response"]["output"][0]
        assert fc["arguments"] == '{"q": "hello"}'


class TestStreamingMixedTextAndToolCalls:
    """Text + tool calls in the same response."""

    @pytest.mark.asyncio
    async def test_text_then_tool_call(self):
        chunks = [
            MockChunk(choices=[MockChoice(delta=MockDelta(content="Let me check."))]),
            MockChunk(choices=[MockChoice(delta=MockDelta(tool_calls=[
                MockToolCallDelta(
                    index=0, id="call_mix",
                    function=MockFunction(name="lookup", arguments='{"q":"test"}'),
                ),
            ]))]),
            MockChunk(choices=[MockChoice(finish_reason="tool_calls")]),
        ]
        events = await _collect_events(chunks)
        event_types = [e["event"] for e in events]

        # Text lifecycle
        assert "response.output_text.delta" in event_types
        assert "response.content_part.done" in event_types

        # Tool call lifecycle
        added = [e for e in events if e["event"] == "response.output_item.added"]
        assert len(added) == 2  # message + function_call
        assert added[0]["data"]["item"]["type"] == "message"
        assert added[1]["data"]["item"]["type"] == "function_call"

        # Completed has both
        completed = [e for e in events if e["event"] == "response.completed"][0]
        output = completed["data"]["response"]["output"]
        assert len(output) == 2
        assert output[0]["type"] == "message"
        assert output[1]["type"] == "function_call"


class TestStreamingUsage:
    """Usage is captured from the final chunk."""

    @pytest.mark.asyncio
    async def test_usage_in_completed_event(self):
        chunks = [
            MockChunk(choices=[MockChoice(delta=MockDelta(content="Hi"))]),
            MockChunk(
                choices=[MockChoice(finish_reason="stop")],
                usage=MockUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
        ]
        events = await _collect_events(chunks)
        completed = [e for e in events if e["event"] == "response.completed"][0]
        usage = completed["data"]["response"]["usage"]
        assert usage["input_tokens"] == 10
        assert usage["output_tokens"] == 5
        assert usage["total_tokens"] == 15


class TestNonStreamingResponse:
    """Non-streaming response produces correct Responses API JSON."""

    def test_format(self):
        response = {
            "id": "chatcmpl-test",
            "model": "gpt-4",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        result = convert_chat_response_to_responses(response, {"model": "gpt-4"})

        assert result["object"] == "response"
        assert result["status"] == "completed"
        assert result["output"][0]["type"] == "message"
        assert result["output"][0]["content"][0]["type"] == "output_text"
        assert result["usage"]["input_tokens"] == 10
        assert result["usage"]["output_tokens"] == 5


class TestForceToolChoice:
    """Tests for the force_tool_choice override."""

    def _make_mock_proxy(self):
        mock_proxy = AsyncMock()
        mock_proxy.acompletion.return_value = {
            "id": "chatcmpl-1",
            "model": "gpt-4",
            "choices": [{"message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
        return mock_proxy

    def _make_mock_request(self, body, force_tool_choice=None):
        mock_request = AsyncMock()
        mock_request.json.return_value = body
        mock_request.app.state.proxy = self._make_mock_proxy()
        if force_tool_choice is not None:
            mock_request.app.state.force_tool_choice = force_tool_choice
        else:
            del mock_request.app.state.force_tool_choice
        return mock_request

    @pytest.mark.asyncio
    async def test_force_tool_choice_applied_when_tools_present(self):
        """force_tool_choice overrides tool_choice when tools are in the request."""
        req = self._make_mock_request({
            "model": "gpt-4",
            "input": "List files",
            "stream": False,
            "tool_choice": "auto",
            "tools": [{"id": "exec_command", "description": "Run cmd",
                        "inputSchema": {"jsonSchema": {"type": "object"}}}],
        }, force_tool_choice="required")

        await responses_handler(req)

        passed = req.app.state.proxy.acompletion.call_args[1]
        assert passed["tool_choice"] == "required"

    @pytest.mark.asyncio
    async def test_force_tool_choice_applied_even_with_tool_results(self):
        """force_tool_choice overrides on all turns, including follow-ups."""
        req = self._make_mock_request({
            "model": "gpt-4",
            "input": [
                {"type": "message", "role": "user", "content": "List files"},
                {"type": "function_call", "name": "exec_command",
                 "call_id": "call_1", "arguments": '{"cmd": "ls"}'},
                {"type": "function_call_output", "call_id": "call_1",
                 "output": "hello.py\nmath.py"},
            ],
            "stream": False,
            "tool_choice": "auto",
            "tools": [{"id": "exec_command", "description": "Run cmd",
                        "inputSchema": {"jsonSchema": {"type": "object"}}}],
        }, force_tool_choice="required")

        await responses_handler(req)

        passed = req.app.state.proxy.acompletion.call_args[1]
        assert passed["tool_choice"] == "required"

    @pytest.mark.asyncio
    async def test_force_tool_choice_not_applied_without_tools(self):
        """force_tool_choice should NOT override when no tools in request."""
        req = self._make_mock_request({
            "model": "gpt-4",
            "input": "Hello",
            "stream": False,
        }, force_tool_choice="required")

        await responses_handler(req)

        passed = req.app.state.proxy.acompletion.call_args[1]
        assert "tool_choice" not in passed

    @pytest.mark.asyncio
    async def test_no_override_when_force_tool_choice_not_set(self):
        """Without force_tool_choice, tool_choice passes through unchanged."""
        req = self._make_mock_request({
            "model": "gpt-4",
            "input": "List files",
            "stream": False,
            "tool_choice": "auto",
            "tools": [{"type": "function", "name": "ls", "description": "List",
                        "parameters": {}}],
        })

        await responses_handler(req)

        passed = req.app.state.proxy.acompletion.call_args[1]
        assert passed["tool_choice"] == "auto"


class TestOpenAIResponsesEndpointRegistration:
    """Tests for the endpoint class constructor and registration."""

    def test_register_sets_force_tool_choice_on_app_state(self):
        endpoint = OpenAIResponsesEndpoint(force_tool_choice="required")
        mock_app = MagicMock()
        endpoint.register(mock_app)
        assert mock_app.state.force_tool_choice == "required"

    def test_register_without_force_tool_choice(self):
        endpoint = OpenAIResponsesEndpoint()
        mock_app = MagicMock()
        endpoint.register(mock_app)
        # force_tool_choice should not be set on state
        # (MagicMock auto-creates attributes, so just verify include_router was called)
        mock_app.include_router.assert_called_once()
