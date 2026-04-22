"""Integration tests for :class:`LangGraphOrchestratorLLMBackend` (V2).

These tests make real LLM calls through the V2 LangGraph orchestrator
backend.  They exercise features that unit tests with mocks cannot
prove — most notably the ``interrupt()`` / ``Command(resume=...)``
external-tool round trip that is LangGraph's headline capability.

Tests are organised by feature area.  Each class carries a short
docstring describing what it validates.

Prerequisites:
    - ``NVIDIA_API_KEY`` (or ``secrets/secrets.json``)
    - ``langgraph`` optional extra installed

Run with::

    # All LangGraph backend integration tests
    pytest tests/offline_production_tests/test_langgraph_orchestrator_strategy.py -v

    # A single class (to stay under the NVIDIA rate limit)
    pytest tests/offline_production_tests/test_langgraph_orchestrator_strategy.py \\
        -v -k TestLangGraphExternalTools

Known quirk:
    ``_thread_id_from_request`` hashes ``messages[:3]``.  Resume tests
    therefore use a 3-message conversation anchor ([system, assistant,
    user]) so the first three messages stay stable across the
    interrupt/resume round trip.  A single-user-message initial
    request is NOT currently resume-safe in the LangGraph backend.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    StreamingChatResponse,
)
from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
    LangGraphNodeConfig,
    LangGraphOrchestratorBackendConfig,
    MCPServerSpec,
)
from tests.offline_production_tests.conftest import get_nvidia_config
from tests.offline_production_tests.langgraph_helpers import (
    make_langgraph_backend,
    run_external_tool_loop,
    skip_if_no_langgraph,
)

pytestmark = [pytest.mark.integration, skip_if_no_langgraph]

_nvidia = get_nvidia_config()
_skip_reason = "NVIDIA_API_KEY not set (required for orchestrator integration tests)"


# ---------------------------------------------------------------------------
# Small helpers used across the file
# ---------------------------------------------------------------------------


def _chat_request(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str | None = None,
    stream: bool = False,
) -> dict:
    """Build a minimal Chat Completions request dict."""
    request: dict[str, Any] = {
        "model": model or _nvidia["model"],
        "messages": messages,
    }
    if tools is not None:
        request["tools"] = tools
    if stream:
        request["stream"] = True
    return request


async def _call_completion(backend, ctx: ProxyContext, req: dict):
    """Call the backend for a non-streaming request; return the ``ChatCompletion``.

    Asserts the response is a ``CompletionChatResponse`` and returns its
    unwrapped ``body`` (the V1 ``ChatCompletion`` shape that most test
    assertions expect).
    """
    response = await backend.call(ctx, OpenAIChatRequest(req))
    assert isinstance(response, CompletionChatResponse), (
        f"Expected CompletionChatResponse, got {type(response).__name__}"
    )
    return response.body


async def _call_stream(backend, ctx: ProxyContext, req: dict) -> list:
    """Call the backend for a streaming request; return the list of chunks.

    Asserts the response is a ``StreamingChatResponse`` and iterates the
    wrapped ``ResponseStream`` exactly once.
    """
    response = await backend.call(ctx, OpenAIChatRequest(req))
    assert isinstance(response, StreamingChatResponse), (
        f"Expected StreamingChatResponse, got {type(response).__name__}"
    )
    return [chunk async for chunk in response.stream]


def _shell_tool() -> dict:
    """Return a single OpenAI-format tool definition used by several tests."""
    return {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Run a shell command and return its output.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    }


def _weather_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }


def _resume_anchor_messages(user_prompt: str) -> list[dict]:
    """Build a 3-message conversation anchor so thread_id is stable."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "assistant", "content": "Hi, how can I help?"},
        {"role": "user", "content": user_prompt},
    ]


# ============================================================================
# TestLangGraphDirectResponse
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphDirectResponse:
    """Real LLM calls through the LangGraph orchestrator — no tools."""

    async def test_simple_greeting(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "Say hello in one word."},
        ]))
        assert completion.choices[0].message.content
        assert completion.choices[0].message.role == "assistant"

    async def test_math_correctness(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "What is 15 * 3? Reply with just the number."},
        ]))
        assert "45" in completion.choices[0].message.content


# ============================================================================
# TestLangGraphResponseFormat
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphResponseFormat:
    """Validate the Chat Completions response structure from real calls."""

    async def test_response_has_required_fields(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "Say OK."},
        ]))

        assert completion.id, "Response should have an id"
        assert completion.id.startswith("chatcmpl-lg-"), (
            f"LangGraph ids must start with chatcmpl-lg-, got {completion.id}"
        )
        assert completion.object == "chat.completion"
        assert completion.model
        assert completion.created > 0
        assert len(completion.choices) == 1
        assert completion.choices[0].finish_reason == "stop"

    async def test_response_has_usage(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "What is 2+2?"},
        ]))

        assert completion.usage is not None
        assert completion.usage.prompt_tokens > 0
        assert completion.usage.completion_tokens > 0
        assert completion.usage.total_tokens == (
            completion.usage.prompt_tokens + completion.usage.completion_tokens
        )

    async def test_model_stored_in_context(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "Hi."},
        ]))
        assert ctx.metadata["_proxy_actual_model"] == _nvidia["model"]


# ============================================================================
# TestLangGraphSystemMessage
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphSystemMessage:
    """Verify system messages influence LangGraph orchestrator behavior."""

    async def test_system_message_changes_response_language(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "system", "content": "Always respond in French, no matter what."},
            {"role": "user", "content": "What color is the sky?"},
        ]))
        content = completion.choices[0].message.content.lower()
        french_indicators = ["bleu", "ciel", "le ", "la ", "est ", "du "]
        assert any(w in content for w in french_indicators), (
            f"Expected French response, got: {content[:200]}"
        )

    async def test_system_message_constrains_format(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "system", "content": "Reply with exactly one word. Nothing else."},
            {"role": "user", "content": "What is the capital of Japan?"},
        ]))
        content = completion.choices[0].message.content.strip()
        words = content.split()
        assert len(words) <= 3, f"Expected ~1 word, got {len(words)}: {content}"
        assert "tokyo" in content.lower()


# ============================================================================
# TestLangGraphMultiTurn
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphMultiTurn:
    """Verify full conversation history is passed to the LangGraph executor."""

    async def test_two_turn_name_recall(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "My name is Alice."},
            {"role": "assistant", "content": "Nice to meet you, Alice!"},
            {"role": "user", "content": "What is my name? Reply with just the name."},
        ]))
        assert "Alice" in completion.choices[0].message.content

    async def test_three_turn_context_accumulation(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "Remember: the secret word is 'banana'."},
            {"role": "assistant", "content": "Got it, I'll remember 'banana'."},
            {"role": "user", "content": "Also remember: the number is 42."},
            {"role": "assistant", "content": "Noted — banana and 42."},
            {"role": "user", "content": "What is the secret word and the number?"},
        ]))
        content = completion.choices[0].message.content.lower()
        assert "banana" in content
        assert "42" in content


# ============================================================================
# TestLangGraphExternalTools — LangGraph's headline feature (first turn only)
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphExternalTools:
    """Client-provided tools → graph interrupts → ``finish_reason='tool_calls'``.

    These tests validate that the LangGraph backend returns the model's
    tool call to the client (via ``interrupt()``) instead of trying to
    execute it inside Switchyard.  Only the first turn is exercised —
    see ``TestLangGraphResume`` for the round trip back.
    """

    async def test_single_external_tool_returns_tool_calls(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request(
            messages=[{
                "role": "user",
                "content": (
                    "What is the weather in Tokyo right now? "
                    "You MUST call the get_weather tool to answer."
                ),
            }],
            tools=[_weather_tool()],
        ))
        assert completion.choices[0].finish_reason == "tool_calls", (
            f"Expected tool_calls finish_reason, got: "
            f"{completion.choices[0].finish_reason}"
        )
        tool_calls = completion.choices[0].message.tool_calls or []
        assert len(tool_calls) >= 1
        assert tool_calls[0].function.name == "get_weather"

    async def test_tool_call_has_valid_args(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request(
            messages=[{
                "role": "user",
                "content": (
                    "Use the get_weather tool to check the weather in Paris."
                ),
            }],
            tools=[_weather_tool()],
        ))
        assert completion.choices[0].finish_reason == "tool_calls"
        tc = completion.choices[0].message.tool_calls[0]
        args = json.loads(tc.function.arguments)
        assert "city" in args
        assert isinstance(args["city"], str)
        assert args["city"].strip(), "city argument must not be empty"

    async def test_finish_reason_is_tool_calls_not_stop(self) -> None:
        """Explicit regression: tool-call path does NOT emit finish_reason='stop'."""
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request(
            messages=[{
                "role": "user",
                "content": "Call get_weather with city='Berlin'.",
            }],
            tools=[_weather_tool()],
        ))
        assert completion.choices[0].finish_reason == "tool_calls"
        # content should be empty (or None) when the turn is a tool-call hand-off.
        assert not completion.choices[0].message.content


# ============================================================================
# TestLangGraphResume — interrupt → resume round trip (LangGraph headline)
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphResume:
    """Verify the ``Command(resume=...)`` path closes the loop.

    Each test seeds the conversation with a 3-message anchor so the
    derived ``thread_id`` is stable across the interrupt/resume round
    trip (see module docstring for the ``messages[:3]`` quirk).
    """

    async def test_resume_after_tool_result_completes(self) -> None:
        backend = make_langgraph_backend()
        result = await run_external_tool_loop(
            backend,
            initial_request=_chat_request(
                messages=_resume_anchor_messages(
                    "What's the weather in Tokyo? "
                    "You must call get_weather to answer."
                ),
                tools=[_weather_tool()],
            ),
            tool_handlers={
                "get_weather": lambda args: json.dumps({
                    "city": args.get("city"),
                    "temp_c": 22,
                    "conditions": "partly cloudy",
                }),
            },
            max_turns=4,
        )
        assert len(result["turns"]) >= 2, (
            f"Expected >=2 turns (tool call + final), got {result['turns']}"
        )
        final = result["turns"][-1]
        assert final["finish_reason"] == "stop"
        content = result["content"].lower()
        assert "22" in content or "tokyo" in content or "cloud" in content, (
            f"Expected final content to reflect the tool result, got: {content}"
        )

    async def test_resume_preserves_thread_id(self) -> None:
        """Thread id derived from first three messages stays stable across resume."""
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend as LG,
        )

        anchor = _resume_anchor_messages(
            "Use get_weather to check Paris, then summarise.",
        )
        tid_before = LG._thread_id_from_request({"messages": anchor})
        resumed = anchor + [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Paris"}),
                    },
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "22C cloudy"},
        ]
        tid_after = LG._thread_id_from_request({"messages": resumed})
        assert tid_before == tid_after, (
            "Thread id must be stable when the first three anchor messages "
            "are unchanged — otherwise resume cannot find the saved state."
        )

    async def test_full_agentic_loop_two_tool_calls(self) -> None:
        """Two sequential tool calls (e.g. two cities) round-trip cleanly."""
        backend = make_langgraph_backend()
        call_log: list[dict] = []

        def weather_handler(args: dict) -> str:
            call_log.append(args)
            return json.dumps({
                "city": args.get("city"),
                "temp_c": 10 + len(args.get("city", "")),
                "conditions": "clear",
            })

        result = await run_external_tool_loop(
            backend,
            initial_request=_chat_request(
                messages=_resume_anchor_messages(
                    "Use get_weather to check BOTH Paris and Tokyo, "
                    "then compare them in one sentence."
                ),
                tools=[_weather_tool()],
            ),
            tool_handlers={"get_weather": weather_handler},
            max_turns=6,
        )
        # At least one turn was a tool call; final turn stops.
        assert any(t["finish_reason"] == "tool_calls" for t in result["turns"])
        assert result["turns"][-1]["finish_reason"] == "stop"
        assert result["content"], "Final content must be non-empty"


# ============================================================================
# TestLangGraphStreaming — non-tool stream path
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphStreaming:
    """Streaming path for plain (no-tool) responses."""

    async def test_streaming_direct_response(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        chunks = await _call_stream(backend, ctx, _chat_request(
            [{"role": "user", "content": "Say hello in one word."}], stream=True,
        ))
        assert len(chunks) >= 2

        last = chunks[-1]
        assert last.choices[0].finish_reason == "stop"

        text = "".join(
            c.choices[0].delta.content or ""
            for c in chunks
            if c.choices[0].delta.content
        )
        assert text, "Concatenated stream text should be non-empty"

    async def test_streaming_chunks_are_valid_chatcompletionchunk(self) -> None:
        from openai.types.chat import ChatCompletionChunk

        backend = make_langgraph_backend()
        ctx = ProxyContext()
        chunks = await _call_stream(backend, ctx, _chat_request(
            [{"role": "user", "content": "What is 2+2?"}], stream=True,
        ))
        for chunk in chunks:
            assert isinstance(chunk, ChatCompletionChunk)
            assert chunk.object == "chat.completion.chunk"
            assert chunk.model

    async def test_streaming_consistent_ids(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        chunks = await _call_stream(backend, ctx, _chat_request(
            [{"role": "user", "content": "Say OK."}], stream=True,
        ))
        ids = {c.id for c in chunks}
        assert len(ids) == 1, f"Expected one consistent id, got {ids}"
        chunk_id = next(iter(ids))
        assert chunk_id.startswith("chatcmpl-lg-")

    async def test_streaming_sets_model_in_context(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        _ = await _call_stream(backend, ctx, _chat_request(
            [{"role": "user", "content": "Hi."}], stream=True,
        ))
        assert ctx.metadata["_proxy_actual_model"] == _nvidia["model"]


# ============================================================================
# TestLangGraphStreamingWithTools — streaming interrupt (LangGraph headline)
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphStreamingWithTools:
    """Streaming when the graph interrupts for an external tool call."""

    async def test_streaming_emits_tool_calls_chunk_on_interrupt(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        chunks = await _call_stream(backend, ctx, _chat_request(
            messages=[{
                "role": "user",
                "content": "Call get_weather with city='Tokyo'.",
            }],
            tools=[_weather_tool()],
            stream=True,
        ))
        # Collect chunks whose delta has tool_calls set
        tc_chunks = [
            c for c in chunks
            if c.choices[0].delta.tool_calls
        ]
        assert tc_chunks, (
            f"Expected at least one chunk with delta.tool_calls, got chunks: {chunks}"
        )
        # The tool_calls delta should name get_weather with a city arg
        deltas = tc_chunks[0].choices[0].delta.tool_calls
        assert deltas[0].function.name == "get_weather"
        args = json.loads(deltas[0].function.arguments)
        assert "city" in args

    async def test_streaming_finish_reason_tool_calls(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        chunks = await _call_stream(backend, ctx, _chat_request(
            messages=[{
                "role": "user",
                "content": "Call get_weather with city='Paris'.",
            }],
            tools=[_weather_tool()],
            stream=True,
        ))
        finish_reasons = [
            c.choices[0].finish_reason
            for c in chunks
            if c.choices[0].finish_reason
        ]
        assert "tool_calls" in finish_reasons, (
            f"Expected a chunk with finish_reason='tool_calls', got {finish_reasons}"
        )


# ============================================================================
# TestLangGraphGraphTopologies
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphGraphTopologies:
    """Each graph topology builder produces a graph that answers."""

    async def test_executor_topology_answers(self) -> None:
        backend = make_langgraph_backend(graph_type="executor")
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "Say OK."},
        ]))
        assert completion.choices[0].message.content

    async def test_evaluator_topology_answers(self) -> None:
        backend = make_langgraph_backend(
            graph_type="evaluator",
            extra_nodes=[
                LangGraphNodeConfig(
                    name="reviewer",
                    model_id=_nvidia["model"],
                    instructions=(
                        "You are a reviewer. Echo the previous response unchanged."
                    ),
                ),
            ],
        )
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "Say OK."},
        ]))
        assert completion.choices[0].message.content

    async def test_plan_execute_topology_answers(self) -> None:
        backend = make_langgraph_backend(
            graph_type="plan_execute",
            extra_nodes=[
                LangGraphNodeConfig(
                    name="planner",
                    model_id=_nvidia["model"],
                    instructions=(
                        "Output a numbered plan. One step per line."
                    ),
                ),
            ],
        )
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "What is 2+2? Reply with just the number."},
        ]))
        assert completion.choices[0].message.content


# ============================================================================
# TestLangGraphRecipes
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphRecipes:
    """Each LangGraphRecipeFactory preset boots and answers a trivial prompt."""

    @pytest.mark.parametrize("preset", [
        "single_agent", "coder", "evaluator_optimizer", "plan_execution",
    ])
    async def test_preset_answers(self, preset: str) -> None:
        backend = make_langgraph_backend(preset=preset)
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "Say OK."},
        ]))
        assert completion.choices[0].message.content, (
            f"Preset {preset!r} returned empty content"
        )


# ============================================================================
# TestLangGraphAsyncOnly — V2 async-only contract
# ============================================================================


class TestLangGraphAsyncOnly:
    """V2 ``LLMBackend`` is async-only — no sync ``process`` method."""

    def test_backend_has_no_sync_process_method(self) -> None:
        backend = make_langgraph_backend()
        assert not hasattr(backend, "process"), (
            "V2 LLMBackend must not expose a sync `process` method"
        )


# ============================================================================
# TestLangGraphStats
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphStats:
    """Per-model stats accumulate across real calls and can be reset."""

    async def test_stats_accumulate_across_requests(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        for _ in range(2):
            await _call_completion(backend, ctx, _chat_request([
                {"role": "user", "content": "Say OK."},
            ]))
        stats = backend.get_routing_stats()
        assert stats["total_requests"] == 2
        assert stats["total_tokens"]["total"] > 0
        assert stats["models"], (
            f"Expected at least one model bucket, got: {stats}"
        )

    async def test_stats_reset_clears_counters(self) -> None:
        backend = make_langgraph_backend()
        ctx = ProxyContext()
        await _call_completion(backend, ctx, _chat_request([
            {"role": "user", "content": "Hi."},
        ]))
        backend.reset_routing_stats()
        stats = backend.get_routing_stats()
        assert stats["total_requests"] == 0
        assert stats["models"] == {}


# ============================================================================
# TestLangGraphMCPInternalTools — MCP tool executed inside Switchyard
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphMCPInternalTools:
    """Internal MCP tools are executed inline by the graph.

    The client never sees the tool call: ``finish_reason`` is always
    ``"stop"`` and the tool result is reflected in the final text.

    Uses the streamable-HTTP MCP test server (see
    ``mcp_http_server.py``) which exposes ``calculate``,
    ``get_weather``, and ``echo`` tools.
    """

    def _mcp_backend(self, mcp_http_server: dict, tool_filter: list[str] | None = None):
        """Build a backend wired to the MCP test server."""
        return make_langgraph_backend(
            mcp_servers=[MCPServerSpec(
                name="test-tools",
                transport="streamable_http",
                url=mcp_http_server["url"],
                tool_filter=tool_filter,
            )],
        )

    async def test_calculate_tool_used_inline(self, mcp_http_server: dict) -> None:
        backend = self._mcp_backend(mcp_http_server, tool_filter=["calculate"])
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {
                "role": "user",
                "content": (
                    "Compute 17 * 23 using the calculate tool. "
                    "Then tell me just the number."
                ),
            },
        ]))
        assert completion.choices[0].finish_reason == "stop", (
            f"Internal MCP calls should NOT surface as tool_calls to the client, "
            f"got finish_reason={completion.choices[0].finish_reason}"
        )
        content = completion.choices[0].message.content
        assert "391" in content, f"Expected 391 (17*23) in response, got: {content}"

    async def test_tool_result_reflected_in_final_response(
        self, mcp_http_server: dict,
    ) -> None:
        backend = self._mcp_backend(mcp_http_server, tool_filter=["echo"])
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {
                "role": "user",
                "content": (
                    "Call the echo tool with text='PINEAPPLE-SENTINEL-42'. "
                    "Then repeat the echoed text verbatim."
                ),
            },
        ]))
        assert completion.choices[0].finish_reason == "stop"
        assert "PINEAPPLE-SENTINEL-42" in completion.choices[0].message.content, (
            "Echoed MCP tool result should appear in the final assistant text"
        )

    async def test_internal_tool_not_exposed_as_tool_calls(
        self, mcp_http_server: dict,
    ) -> None:
        """Regression: a request WITHOUT client ``tools`` but WITH MCP tools
        must never return tool_calls, even if the model wants to use calculate.
        """
        backend = self._mcp_backend(mcp_http_server, tool_filter=["calculate"])
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request([
            {
                "role": "user",
                "content": "Compute 12 + 30 using whatever tool is available.",
            },
        ]))
        assert completion.choices[0].finish_reason == "stop", (
            "Internal tools must execute inline — finish_reason should be 'stop'"
        )
        assert not (completion.choices[0].message.tool_calls or []), (
            f"Internal MCP tools must not leak as tool_calls, got: "
            f"{completion.choices[0].message.tool_calls}"
        )


# ============================================================================
# TestLangGraphMixedTools — internal (MCP) + external (client) in same turn
# ============================================================================


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLangGraphMixedTools:
    """Mixed tool turns: internal tools executed inline, external returned.

    This is unique to LangGraph: one turn can classify each tool call,
    run the internal ones in Switchyard, and interrupt for the external
    ones.  The graph only resumes once the client ships back the
    external tool results.
    """

    def _mixed_backend(self, mcp_http_server: dict):
        return make_langgraph_backend(
            mcp_servers=[MCPServerSpec(
                name="test-tools",
                transport="streamable_http",
                url=mcp_http_server["url"],
                tool_filter=["calculate"],
            )],
        )

    async def test_internal_tool_alone_completes_normally(
        self, mcp_http_server: dict,
    ) -> None:
        """Baseline: with both internal + external tools registered but only
        the internal one actually called, the turn finishes with ``stop``.
        """
        backend = self._mixed_backend(mcp_http_server)
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request(
            messages=[{
                "role": "user",
                "content": (
                    "Compute 2 + 2 using the calculate tool. "
                    "Do NOT use any other tool. Then reply with just the number."
                ),
            }],
            tools=[_shell_tool()],
        ))
        assert completion.choices[0].finish_reason == "stop"
        assert "4" in completion.choices[0].message.content

    async def test_external_tool_still_interrupts_with_mcp_available(
        self, mcp_http_server: dict,
    ) -> None:
        """With both internal + external tools available, forcing an
        external call still results in ``finish_reason='tool_calls'``.
        """
        backend = self._mixed_backend(mcp_http_server)
        ctx = ProxyContext()
        completion = await _call_completion(backend, ctx, _chat_request(
            messages=[{
                "role": "user",
                "content": (
                    "Run the shell tool with cmd='ls /tmp'. "
                    "Do NOT call calculate."
                ),
            }],
            tools=[_shell_tool()],
        ))
        assert completion.choices[0].finish_reason == "tool_calls"
        tcs = completion.choices[0].message.tool_calls or []
        assert tcs
        assert tcs[0].function.name == "shell", (
            f"Expected external shell call, got {tcs[0].function.name!r}"
        )


# ============================================================================
# Smoke-test: backend construction does not require a backend
# ============================================================================


@skip_if_no_langgraph
def test_backend_can_be_constructed_without_network() -> None:
    """Sanity check: the backend constructor never touches the network.

    This test runs without NVIDIA credentials so the test file at
    least imports cleanly in CI environments without API keys.
    """
    from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
        LangGraphOrchestratorLLMBackend,
    )

    backend = LangGraphOrchestratorLLMBackend(
        LangGraphOrchestratorBackendConfig(
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="gpt-4o"),
            ],
            api_key="test-key",
            base_url="http://localhost:9999/v1",
        ),
    )
    assert backend._config.nodes[0].name == "executor"
