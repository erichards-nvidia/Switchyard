"""Unit tests for :class:`LangGraphOrchestratorLLMBackend` (V2 foundation).

Tests mirror the Agents SDK orchestrator test file.  LangGraph imports
are guarded so tests skip cleanly when the optional ``langgraph`` extra
is not installed.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    StreamingChatResponse,
)
from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
    LangGraphCheckpointerConfig,
    LangGraphNodeConfig,
    LangGraphOrchestratorBackendConfig,
    MCPServerSpec,
)

try:
    import langgraph  # noqa: F401
    _HAS_LANGGRAPH = True
except ImportError:
    _HAS_LANGGRAPH = False

pytestmark = pytest.mark.skipif(
    not _HAS_LANGGRAPH,
    reason="langgraph extras not installed",
)


def _make_config(
    **overrides: Any,
) -> LangGraphOrchestratorBackendConfig:
    defaults: dict[str, Any] = {
        "nodes": [LangGraphNodeConfig(name="executor", model_id="gpt-4o")],
        "api_key": "test-key",
        "base_url": "http://localhost:9999/v1",
    }
    defaults.update(overrides)
    return LangGraphOrchestratorBackendConfig(**defaults)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestLangGraphConfig:
    def test_config_minimal(self):
        config = LangGraphOrchestratorBackendConfig()
        assert config.graph_type == "executor"
        assert config.nodes == []
        assert config.mcp_servers == []
        assert config.max_iterations == 25

    def test_config_graph_type(self):
        config = LangGraphOrchestratorBackendConfig(graph_type="evaluator")
        assert config.graph_type == "evaluator"

    def test_config_with_nodes(self):
        nodes = [
            LangGraphNodeConfig(name="executor", model_id="gpt-4o"),
            LangGraphNodeConfig(name="planner", model_id="gpt-5.2"),
        ]
        config = LangGraphOrchestratorBackendConfig(nodes=nodes)
        assert len(config.nodes) == 2
        assert config.nodes[0].name == "executor"
        assert config.nodes[1].model_id == "gpt-5.2"

    def test_config_with_mcp_servers(self):
        servers = [
            MCPServerSpec(name="web-search", command="uvx", args=["duckduckgo-mcp-server"]),
        ]
        config = LangGraphOrchestratorBackendConfig(mcp_servers=servers)
        assert len(config.mcp_servers) == 1
        assert config.mcp_servers[0].name == "web-search"

    def test_checkpointer_defaults(self):
        config = LangGraphCheckpointerConfig()
        assert config.backend == "memory"
        assert config.connection_string is None
        assert config.ttl_seconds == 3600

    def test_node_config_fields(self):
        node = LangGraphNodeConfig(
            name="executor",
            model_id="gpt-4o",
            instructions="Be concise.",
            max_output_tokens=4096,
            reasoning_effort="medium",
        )
        assert node.name == "executor"
        assert node.instructions == "Be concise."
        assert node.max_output_tokens == 4096
        assert node.reasoning_effort == "medium"

    def test_mcp_server_spec_stdio(self):
        spec = MCPServerSpec(
            name="test",
            transport="stdio",
            command="uvx",
            args=["test-server"],
            env={"FOO": "bar"},
        )
        assert spec.transport == "stdio"
        assert spec.command == "uvx"
        assert spec.env == {"FOO": "bar"}

    def test_mcp_server_spec_http(self):
        spec = MCPServerSpec(
            name="remote",
            transport="streamable_http",
            url="http://example.com/mcp",
            headers={"Authorization": "Bearer xxx"},
        )
        assert spec.transport == "streamable_http"
        assert spec.url == "http://example.com/mcp"


# ---------------------------------------------------------------------------
# Message conversion tests
# ---------------------------------------------------------------------------


class TestMessageConversion:
    def test_simple_user_message(self):
        from langchain_core.messages import HumanMessage, convert_to_messages

        msgs = convert_to_messages([
            {"role": "user", "content": "Hello"},
        ])
        assert len(msgs) == 1
        assert isinstance(msgs[0], HumanMessage)
        assert msgs[0].content == "Hello"

    def test_system_message_preserved(self):
        from langchain_core.messages import HumanMessage, SystemMessage, convert_to_messages

        msgs = convert_to_messages([
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ])
        assert len(msgs) == 2
        assert isinstance(msgs[0], SystemMessage)
        assert msgs[0].content == "Be concise."
        assert isinstance(msgs[1], HumanMessage)

    def test_developer_message_treated_as_system(self):
        from langchain_core.messages import SystemMessage, convert_to_messages

        msgs = convert_to_messages([
            {"role": "developer", "content": "Respond in JSON."},
            {"role": "user", "content": "List colors"},
        ])
        assert len(msgs) == 2
        assert isinstance(msgs[0], SystemMessage)

    def test_multiple_system_messages_kept_separate(self):
        from langchain_core.messages import SystemMessage, convert_to_messages

        msgs = convert_to_messages([
            {"role": "system", "content": "Be concise."},
            {"role": "system", "content": "Respond in JSON."},
            {"role": "user", "content": "Hello"},
        ])
        assert isinstance(msgs[0], SystemMessage)
        assert isinstance(msgs[1], SystemMessage)
        assert msgs[0].content == "Be concise."
        assert msgs[1].content == "Respond in JSON."

    def test_assistant_message(self):
        from langchain_core.messages import AIMessage, convert_to_messages

        msgs = convert_to_messages([
            {"role": "assistant", "content": "Hi there!"},
        ])
        assert len(msgs) == 1
        assert isinstance(msgs[0], AIMessage)
        assert msgs[0].content == "Hi there!"

    def test_assistant_with_tool_calls(self):
        from langchain_core.messages import AIMessage, convert_to_messages

        msgs = convert_to_messages([
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "SF"}',
                    },
                }],
            },
        ])
        assert len(msgs) == 1
        assert isinstance(msgs[0], AIMessage)
        assert len(msgs[0].tool_calls) == 1
        assert msgs[0].tool_calls[0]["name"] == "get_weather"
        assert msgs[0].tool_calls[0]["args"] == {"city": "SF"}

    def test_tool_result_message(self):
        from langchain_core.messages import ToolMessage, convert_to_messages

        msgs = convert_to_messages([
            {"role": "tool", "tool_call_id": "call_abc", "content": "Sunny 72F"},
        ])
        assert len(msgs) == 1
        assert isinstance(msgs[0], ToolMessage)
        assert msgs[0].content == "Sunny 72F"
        assert msgs[0].tool_call_id == "call_abc"

    def test_full_conversation_round_trip(self):
        from langchain_core.messages import convert_to_messages

        msgs = convert_to_messages([
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
            {"role": "assistant", "content": "It's sunny!"},
        ])
        assert len(msgs) == 4


class TestClientToolPassthrough:
    """Client tools are OpenAI-format dicts passed directly to bind_tools."""

    def test_openai_tool_dicts_used_as_is(self):
        """bind_tools accepts dict[str, Any] — no conversion needed."""
        tools = [{
            "type": "function",
            "function": {
                "name": "shell_exec",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                },
            },
        }]
        assert tools[0]["function"]["name"] == "shell_exec"
        assert isinstance(tools[0], dict)


# ---------------------------------------------------------------------------
# Strategy construction
# ---------------------------------------------------------------------------


class TestStrategyConstruction:
    def test_constructs_with_minimal_config(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        assert strategy._config is not None
        assert strategy._stats is not None

    def test_constructs_without_nodes_raises_on_graph_build(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        config = LangGraphOrchestratorBackendConfig(
            api_key="test-key",
            base_url="http://localhost:9999/v1",
        )
        strategy = LangGraphOrchestratorLLMBackend(config)
        with pytest.raises(ValueError, match="(?i)at least one node"):
            strategy._ensure_graph()

    def test_unknown_graph_type_raises(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        config = LangGraphOrchestratorBackendConfig(
            graph_type="nonexistent",
            nodes=[LangGraphNodeConfig(name="executor", model_id="gpt-4o")],
            api_key="test-key",
            base_url="http://localhost:9999/v1",
        )
        strategy = LangGraphOrchestratorLLMBackend(config)
        with pytest.raises(ValueError, match="Unknown graph_type"):
            strategy._ensure_graph()

    @pytest.mark.skipif(
        True,
        reason="Requires ChatOpenAI import which triggers numpy segfault in CI",
    )
    def test_graph_built_lazily(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        assert not strategy._graph_built
        strategy._ensure_graph()
        assert strategy._graph_built

    @pytest.mark.skipif(
        True,
        reason="Requires ChatOpenAI import which triggers numpy segfault in CI",
    )
    def test_graph_cached_after_first_build(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        g1 = strategy._ensure_graph()
        g2 = strategy._ensure_graph()
        assert g1 is g2


# ---------------------------------------------------------------------------
# Thread ID and resume detection
# ---------------------------------------------------------------------------


class TestThreadIdAndResume:
    def test_thread_id_deterministic(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        data = {"messages": [{"role": "user", "content": "Hello"}]}
        id1 = LangGraphOrchestratorLLMBackend._thread_id_from_request(data)
        id2 = LangGraphOrchestratorLLMBackend._thread_id_from_request(data)
        assert id1 == id2
        assert len(id1) == 16

    def test_thread_id_different_for_different_messages(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        id1 = LangGraphOrchestratorLLMBackend._thread_id_from_request(
            {"messages": [{"role": "user", "content": "Hello"}]},
        )
        id2 = LangGraphOrchestratorLLMBackend._thread_id_from_request(
            {"messages": [{"role": "user", "content": "World"}]},
        )
        assert id1 != id2

    def test_is_resume_true(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        data = {"messages": [
            {"role": "user", "content": "Hello"},
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ]}
        assert LangGraphOrchestratorLLMBackend._is_resume(data) is True

    def test_is_resume_false(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        data = {"messages": [{"role": "user", "content": "Hello"}]}
        assert LangGraphOrchestratorLLMBackend._is_resume(data) is False

    def test_is_resume_empty_messages(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        assert LangGraphOrchestratorLLMBackend._is_resume({"messages": []}) is False


# ---------------------------------------------------------------------------
# Response building
# ---------------------------------------------------------------------------


class TestResponseBuilding:
    def test_build_completion(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        response = strategy._build_completion(
            content="Hello!",
            model="gpt-4o",
        )
        assert response.object == "chat.completion"
        assert response.model == "gpt-4o"
        assert response.choices[0].message.content == "Hello!"
        assert response.choices[0].message.role == "assistant"
        assert response.choices[0].finish_reason == "stop"
        assert response.id.startswith("chatcmpl-lg-")

    def test_build_completion_with_usage(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        usage = CompletionUsage(
            prompt_tokens=10, completion_tokens=20, total_tokens=30,
        )
        response = strategy._build_completion(
            content="Test", model="gpt-4o", usage=usage,
        )
        assert response.usage is not None
        assert response.usage.prompt_tokens == 10

    def test_build_tool_calls_response(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        interrupt_data = {
            "tool_calls": [
                {"id": "call_1", "name": "shell", "args": {"cmd": "ls"}},
            ],
        }
        response = strategy._build_tool_calls_response(
            interrupt_data, {"model": "gpt-4o"},
        )
        assert response.choices[0].finish_reason == "tool_calls"
        assert len(response.choices[0].message.tool_calls) == 1
        tc = response.choices[0].message.tool_calls[0]
        assert tc.function.name == "shell"
        assert json.loads(tc.function.arguments) == {"cmd": "ls"}

    def test_build_tool_calls_response_multiple(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        interrupt_data = {
            "tool_calls": [
                {"id": "call_1", "name": "shell", "args": {"cmd": "ls"}},
                {"id": "call_2", "name": "read_file", "args": {"path": "/tmp/x"}},
            ],
        }
        response = strategy._build_tool_calls_response(
            interrupt_data, {"model": "gpt-4o"},
        )
        assert len(response.choices[0].message.tool_calls) == 2


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

from openai.types import CompletionUsage  # noqa: E402


class TestLangGraphStats:
    def test_stats_initialized(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        stats = strategy.get_routing_stats()
        assert stats["total_requests"] == 0
        assert stats["models"] == {}

    def test_stats_record_usage(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.stats import (
            LangGraphOrchestratorStats,
        )

        stats = LangGraphOrchestratorStats()
        stats.record_request()
        stats.record_usage("gpt-4o", 100, 50)

        result = stats.to_dict()
        assert result["total_requests"] == 1
        assert "gpt-4o" in result["models"]
        assert result["models"]["gpt-4o"]["prompt_tokens"] == 100
        assert result["models"]["gpt-4o"]["completion_tokens"] == 50
        assert result["models"]["gpt-4o"]["total_tokens"] == 150

    def test_stats_multiple_models(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.stats import (
            LangGraphOrchestratorStats,
        )

        stats = LangGraphOrchestratorStats()
        stats.record_usage("orchestrator", 100, 50)
        stats.record_usage("specialist", 30, 20)

        result = stats.to_dict()
        assert result["total_tokens"]["total"] == 200
        assert "orchestrator" in result["models"]
        assert "specialist" in result["models"]

    def test_stats_reset(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.stats import (
            LangGraphOrchestratorStats,
        )

        stats = LangGraphOrchestratorStats()
        stats.record_request()
        stats.record_usage("model-a", 100, 50)
        stats.reset()
        assert stats.total_requests == 0
        assert stats.models == {}

    def test_strategy_reset_routing_stats(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        strategy._stats.record_request()
        strategy._stats.record_usage("gpt-4o", 100, 50)
        assert strategy.get_routing_stats()["total_requests"] == 1
        strategy.reset_routing_stats()
        assert strategy.get_routing_stats()["total_requests"] == 0

    def test_get_endpoint_returns_routing_stats_endpoint(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        endpoint = strategy.get_endpoint()
        assert endpoint is not None
        assert hasattr(endpoint, "register")

    def test_token_pct(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.stats import (
            LangGraphOrchestratorStats,
        )

        stats = LangGraphOrchestratorStats()
        stats.record_usage("model-a", 75, 25)
        stats.record_usage("model-b", 0, 0)

        result = stats.to_dict()
        assert result["models"]["model-a"]["token_pct"] == 100.0
        assert result["models"]["model-b"]["token_pct"] == 0.0


# ---------------------------------------------------------------------------
# V2 async-only contract
# ---------------------------------------------------------------------------


class TestAsyncOnly:
    def test_backend_has_no_sync_process_method(self):
        """V2 ``LLMBackend`` is intentionally async-only — no sync ``process``.

        The V1 strategy exposed both ``process`` (raising
        ``NotImplementedError``) and ``aprocess``.  The V2 ``LLMBackend``
        ABC defines only ``async def call`` — there should be no sync
        ``process`` at all.
        """
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        backend = LangGraphOrchestratorLLMBackend(_make_config())
        assert not hasattr(backend, "process"), (
            "V2 LLMBackend must not expose a sync `process` method"
        )

    def test_call_is_coroutine_function(self):
        import inspect

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        backend = LangGraphOrchestratorLLMBackend(_make_config())
        assert inspect.iscoroutinefunction(backend.call)


# ---------------------------------------------------------------------------
# Graph state builder
# ---------------------------------------------------------------------------


class TestStateBuilder:
    def test_build_initial_state(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        state = strategy._build_initial_state({
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "shell",
                    "description": "Run a command",
                    "parameters": {"type": "object", "properties": {}},
                },
            }],
        })
        assert "messages" in state
        assert len(state["messages"]) == 2
        assert state["iteration"] == 0
        assert len(state["client_tools"]) == 1

    def test_extract_tool_results(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        strategy = LangGraphOrchestratorLLMBackend(_make_config())
        data = {
            "messages": [
                {"role": "user", "content": "Run ls"},
                {"role": "assistant", "content": None, "tool_calls": []},
                {"role": "tool", "tool_call_id": "call_1", "content": "file1 file2"},
                {"role": "tool", "tool_call_id": "call_2", "content": "dir1"},
            ],
        }
        results = strategy._extract_tool_results(data)
        assert len(results) == 2
        assert results[0].content == "file1 file2"
        assert results[1].content == "dir1"


# ---------------------------------------------------------------------------
# End-to-end async with mocked graph
# ---------------------------------------------------------------------------


class TestAsyncCall:
    async def test_non_streaming_returns_completion_chat_response(self):
        from langchain_core.messages import AIMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        backend = LangGraphOrchestratorLLMBackend(_make_config())

        mock_result = {
            "messages": [AIMessage(content="Hello! How can I help?")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 1,
        }
        mock_snapshot = MagicMock()
        mock_snapshot.next = []

        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value=mock_result)
        mock_graph.aget_state = AsyncMock(return_value=mock_snapshot)

        backend._graph = mock_graph
        backend._graph_built = True

        ctx = ProxyContext()
        response = await backend.call(ctx, OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
        }))

        assert isinstance(response, CompletionChatResponse)
        completion = response.body
        assert completion.object == "chat.completion"
        assert completion.choices[0].message.content == "Hello! How can I help?"
        assert completion.choices[0].finish_reason == "stop"
        assert ctx.metadata["_proxy_actual_model"] == "gpt-4o"

    async def test_interrupt_returns_tool_calls_completion(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        backend = LangGraphOrchestratorLLMBackend(_make_config())

        mock_result = {"messages": [], "iteration": 1}

        mock_interrupt = MagicMock()
        mock_interrupt.value = {
            "tool_calls": [
                {"id": "call_1", "name": "shell_exec", "args": {"cmd": "ls"}},
            ],
            "pending_internal_results": [],
        }
        mock_task = MagicMock()
        mock_task.interrupts = [mock_interrupt]
        mock_snapshot = MagicMock()
        mock_snapshot.next = ["tool_handler"]
        mock_snapshot.tasks = [mock_task]

        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value=mock_result)
        mock_graph.aget_state = AsyncMock(return_value=mock_snapshot)

        backend._graph = mock_graph
        backend._graph_built = True

        ctx = ProxyContext()
        response = await backend.call(ctx, OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Run ls"}],
            "tools": [{
                "type": "function",
                "function": {"name": "shell_exec", "parameters": {}},
            }],
        }))

        assert isinstance(response, CompletionChatResponse)
        completion = response.body
        assert completion.choices[0].finish_reason == "tool_calls"
        assert len(completion.choices[0].message.tool_calls) == 1
        tc = completion.choices[0].message.tool_calls[0]
        assert tc.function.name == "shell_exec"
        assert json.loads(tc.function.arguments) == {"cmd": "ls"}

    async def test_graph_config_sets_recursion_limit(self):
        """Graph invocation must pass a ``recursion_limit`` large enough that
        the manual ``iteration`` counter — not the framework super-step cap —
        is what fires in healthy runs."""
        from langchain_core.messages import AIMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        config = _make_config()
        config.max_iterations = 40
        backend = LangGraphOrchestratorLLMBackend(config)

        mock_result = {
            "messages": [AIMessage(content="ok")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 1,
        }
        mock_snapshot = MagicMock()
        mock_snapshot.next = []

        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value=mock_result)
        mock_graph.aget_state = AsyncMock(return_value=mock_snapshot)

        backend._graph = mock_graph
        backend._graph_built = True

        ctx = ProxyContext()
        await backend.call(ctx, OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        }))

        graph_config = mock_graph.ainvoke.call_args.kwargs["config"]
        assert "recursion_limit" in graph_config
        recursion_limit = graph_config["recursion_limit"]
        assert recursion_limit >= config.max_iterations * 3, (
            "recursion_limit should leave headroom for the worst-case "
            "super-step cost per LLM call (~3 in reflexion topology); "
            f"got {recursion_limit} for max_iterations={config.max_iterations}"
        )
        assert graph_config["configurable"]["thread_id"], (
            "thread_id must still be passed for checkpointer state lookup"
        )

    async def test_recursion_limit_floor_for_small_max_iterations(self):
        """With tiny ``max_iterations`` (e.g. 1) the recursion_limit should
        still be large enough for a reasonable graph to run — the helper
        applies a minimum floor, not just a blind multiplier."""
        from langchain_core.messages import AIMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        config = _make_config()
        config.max_iterations = 1
        backend = LangGraphOrchestratorLLMBackend(config)

        mock_snapshot = MagicMock()
        mock_snapshot.next = []

        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "messages": [AIMessage(content="ok")], "iteration": 1,
        })
        mock_graph.aget_state = AsyncMock(return_value=mock_snapshot)
        backend._graph = mock_graph
        backend._graph_built = True

        ctx = ProxyContext()
        await backend.call(ctx, OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        }))

        graph_config = mock_graph.ainvoke.call_args.kwargs["config"]
        assert graph_config["recursion_limit"] >= 25, (
            "recursion_limit floor should at least match LangGraph's default"
        )

    async def test_resume_invokes_with_command(self):
        from langchain_core.messages import AIMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        backend = LangGraphOrchestratorLLMBackend(_make_config())

        mock_result = {
            "messages": [AIMessage(content="Done")],
            "iteration": 2,
        }
        mock_snapshot = MagicMock()
        mock_snapshot.next = []

        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value=mock_result)
        mock_graph.aget_state = AsyncMock(return_value=mock_snapshot)

        backend._graph = mock_graph
        backend._graph_built = True

        ctx = ProxyContext()
        response = await backend.call(ctx, OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "Run ls"},
                {"role": "tool", "tool_call_id": "call_1", "content": "file1 file2"},
            ],
        }))

        completion = response.body
        assert completion.choices[0].message.content == "Done"
        assert completion.choices[0].finish_reason == "stop"
        call_args = mock_graph.ainvoke.call_args
        from langgraph.types import Command
        assert isinstance(call_args[0][0], Command)

    async def test_streaming_returns_streaming_chat_response(self):
        """Streaming requests wrap the async generator in a ResponseStream.

        Ensures the V2 ``StreamingChatResponse`` / ``ResponseStream`` wiring
        is honoured and that chunks come out of the stream with the V1
        ``ChatCompletionChunk`` shape.
        """
        from langchain_core.messages import AIMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
            LangGraphOrchestratorLLMBackend,
        )

        backend = LangGraphOrchestratorLLMBackend(_make_config())

        async def fake_events():
            chunk_msg = AIMessage(content="Hi")
            yield {"event": "on_chat_model_stream", "data": {"chunk": chunk_msg}}

        mock_snapshot = MagicMock()
        mock_snapshot.next = []

        mock_graph = MagicMock()
        mock_graph.astream_events = lambda *a, **kw: fake_events()
        mock_graph.aget_state = AsyncMock(return_value=mock_snapshot)

        backend._graph = mock_graph
        backend._graph_built = True

        ctx = ProxyContext()
        response = await backend.call(ctx, OpenAIChatRequest({
            "model": "gpt-4o",
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        }))

        assert isinstance(response, StreamingChatResponse)
        chunks = []
        async for c in response.stream:
            chunks.append(c)
        assert len(chunks) >= 2  # at least the content chunk + the final stop chunk
        contents = [
            c.choices[0].delta.content for c in chunks if c.choices[0].delta.content
        ]
        assert contents == ["Hi"]
        assert chunks[-1].choices[0].finish_reason == "stop"


# ---------------------------------------------------------------------------
# Recipe factory (LangGraph)
# ---------------------------------------------------------------------------


class TestGraphBuilder:
    """Test the GraphBuilder dispatcher directly."""

    def test_graph_types_list(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        assert "executor" in GraphBuilder.GRAPH_TYPES
        assert "evaluator" in GraphBuilder.GRAPH_TYPES
        assert "plan_execute" in GraphBuilder.GRAPH_TYPES
        assert "reflexion" in GraphBuilder.GRAPH_TYPES

    def test_unknown_graph_type_raises(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        config = _make_config(graph_type="nonexistent")
        with pytest.raises(ValueError, match="Unknown graph_type"):
            GraphBuilder.build(config)

    def test_empty_nodes_raises(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        config = LangGraphOrchestratorBackendConfig(
            graph_type="executor",
            api_key="test-key",
        )
        with pytest.raises(ValueError, match="(?i)at least one node"):
            GraphBuilder.build(config)


# ---------------------------------------------------------------------------
# Instructions propagation (node_cfg.instructions, orchestrator_instructions)
# ---------------------------------------------------------------------------


class TestPrependSystemHelper:
    """Unit tests for the ``_prepend_system`` helper."""

    def test_prepends_system_message_when_instructions_set(self):
        from langchain_core.messages import HumanMessage, SystemMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _prepend_system,
        )

        msgs = [HumanMessage(content="hello")]
        result = _prepend_system(msgs, "Be concise.")

        assert len(result) == 2
        assert isinstance(result[0], SystemMessage)
        assert result[0].content == "Be concise."
        assert result[1] is msgs[0]

    def test_returns_input_unchanged_when_no_instructions(self):
        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _prepend_system,
        )

        msgs = [HumanMessage(content="hi")]
        assert _prepend_system(msgs, None) is msgs
        assert _prepend_system(msgs, "") is msgs

    def test_does_not_mutate_input_list(self):
        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _prepend_system,
        )

        msgs = [HumanMessage(content="hi")]
        _prepend_system(msgs, "Sys prompt")
        assert len(msgs) == 1  # original untouched


class TestResolveInstructions:
    """Unit tests for the instructions precedence rule."""

    def test_node_specific_wins_over_orchestrator(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _resolve_instructions,
        )

        node = LangGraphNodeConfig(name="x", model_id="m", instructions="Node says.")
        cfg = LangGraphOrchestratorBackendConfig(
            orchestrator_instructions="Orchestrator says.",
        )
        assert _resolve_instructions(node, cfg) == "Node says."

    def test_falls_back_to_orchestrator_when_node_unset(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _resolve_instructions,
        )

        node = LangGraphNodeConfig(name="x", model_id="m")
        cfg = LangGraphOrchestratorBackendConfig(
            orchestrator_instructions="Orchestrator says.",
        )
        assert _resolve_instructions(node, cfg) == "Orchestrator says."

    def test_returns_none_when_neither_set(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _resolve_instructions,
        )

        node = LangGraphNodeConfig(name="x", model_id="m")
        cfg = LangGraphOrchestratorBackendConfig()
        assert _resolve_instructions(node, cfg) is None


class TestInstructionsFlowToLLM:
    """Integration: verify instructions reach the LLM invocation as a SystemMessage."""

    @staticmethod
    def _make_recording_llm(content: str, capture: list):
        """Build a mock LLM whose ``invoke`` records its input and returns an AIMessage."""
        from unittest.mock import MagicMock

        from langchain_core.messages import AIMessage

        mock = MagicMock()
        mock.bind_tools = MagicMock(return_value=mock)

        def _invoke(msgs):
            capture.append(list(msgs))
            return AIMessage(content=content)

        mock.invoke = _invoke
        return mock

    def test_executor_topology_applies_orchestrator_instructions(self):
        """When the node has no instructions, orchestrator_instructions flows to the LLM."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage, SystemMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        captured: list = []
        executor_llm = self._make_recording_llm("final answer", captured)

        config = LangGraphOrchestratorBackendConfig(
            graph_type="executor",
            nodes=[LangGraphNodeConfig(name="executor", model_id="exec")],
            orchestrator_instructions="You are an expert.",
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            return_value=executor_llm,
        ):
            graph = GraphBuilder.build(config)

        graph.invoke({
            "messages": [HumanMessage(content="solve this")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert len(captured) == 1
        first_call = captured[0]
        assert isinstance(first_call[0], SystemMessage)
        assert first_call[0].content == "You are an expert."

    def test_evaluator_topology_reviewer_gets_its_own_instructions(self):
        """Reviewer uses node-specific instructions; executor falls back to orchestrator."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage, SystemMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        executor_capture: list = []
        reviewer_capture: list = []
        executor_llm = self._make_recording_llm("draft", executor_capture)
        reviewer_llm = self._make_recording_llm("reviewed", reviewer_capture)

        config = LangGraphOrchestratorBackendConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(
                    name="reviewer", model_id="rev",
                    instructions="You are a reviewer.",
                ),
            ],
            orchestrator_instructions="You are an expert assistant.",
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[executor_llm, reviewer_llm],
        ):
            graph = GraphBuilder.build(config)

        graph.invoke({
            "messages": [HumanMessage(content="solve this")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert len(executor_capture) == 1
        assert isinstance(executor_capture[0][0], SystemMessage)
        assert executor_capture[0][0].content == "You are an expert assistant."

        assert len(reviewer_capture) == 1
        assert isinstance(reviewer_capture[0][0], SystemMessage)
        assert reviewer_capture[0][0].content == "You are a reviewer."

    def test_plan_execute_topology_planner_and_executor_get_distinct_prompts(self):
        """Planner uses its own instructions; executor falls back to orchestrator."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage, SystemMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_capture: list = []
        executor_capture: list = []
        planner_llm = self._make_recording_llm(
            '{"steps": ["step one", "step two"]}', planner_capture,
        )
        executor_llm = self._make_recording_llm(
            '{"status": "complete", "answer": "final"}', executor_capture,
        )

        config = LangGraphOrchestratorBackendConfig(
            graph_type="plan_execute",
            nodes=[
                LangGraphNodeConfig(
                    name="planner", model_id="plan",
                    instructions="You plan, not execute.",
                ),
                LangGraphNodeConfig(name="executor", model_id="exec"),
            ],
            orchestrator_instructions="Follow the plan precisely.",
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(config)

        graph.invoke({
            "messages": [HumanMessage(content="build a cron job")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
            "plan": [],
            "current_step_index": 0,
        })

        assert planner_capture, "planner LLM should have been invoked"
        # The planner's SystemMessage is composed by _build_planner_system —
        # it starts with the node-specific instructions.
        assert isinstance(planner_capture[0][0], SystemMessage)
        assert "You plan, not execute." in planner_capture[0][0].content

        assert executor_capture, "executor LLM should have been invoked"
        assert isinstance(executor_capture[0][0], SystemMessage)
        assert executor_capture[0][0].content == "Follow the plan precisely."

    def test_no_system_message_prepended_when_neither_set(self):
        """Graph still works if the recipe provides no instructions at all."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage, SystemMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        captured: list = []
        executor_llm = self._make_recording_llm("ok", captured)

        config = LangGraphOrchestratorBackendConfig(
            graph_type="executor",
            nodes=[LangGraphNodeConfig(name="executor", model_id="exec")],
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            return_value=executor_llm,
        ):
            graph = GraphBuilder.build(config)

        graph.invoke({
            "messages": [HumanMessage(content="hi")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert len(captured) == 1
        assert not any(isinstance(m, SystemMessage) for m in captured[0])


class TestIterationCounterSemantics:
    """``iteration`` counts LLM invocations only — tool execution is free."""

    @staticmethod
    def _tool_calling_llm(capture: list):
        """Mock LLM: first call emits tool_calls, second call emits plain content."""
        from unittest.mock import MagicMock

        from langchain_core.messages import AIMessage

        mock = MagicMock()
        mock.bind_tools = MagicMock(return_value=mock)

        def _invoke(msgs):
            capture.append(list(msgs))
            if len(capture) == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "dummy_tool",
                        "args": {"x": 1},
                        "id": "call_1",
                        "type": "tool_call",
                    }],
                )
            return AIMessage(content="Final answer.")

        mock.invoke = _invoke
        return mock

    @staticmethod
    def _dummy_tool():
        from unittest.mock import MagicMock

        tool = MagicMock()
        tool.name = "dummy_tool"
        tool.invoke = MagicMock(return_value="tool-result")
        return tool

    def test_tool_handler_does_not_increment_iteration(self):
        """Two LLM calls with a tool round-trip in between should give iteration=2.

        If tool_handler accidentally bumped iteration we'd see iteration=3, and
        the semantic ``max_iterations`` budget would silently shrink by one for
        every internal tool round-trip.
        """
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        captured: list = []
        llm = self._tool_calling_llm(captured)
        tool = self._dummy_tool()

        config = LangGraphOrchestratorBackendConfig(
            graph_type="executor",
            nodes=[LangGraphNodeConfig(name="executor", model_id="exec")],
            max_iterations=10,
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            return_value=llm,
        ):
            graph = GraphBuilder.build(config, internal_tools=[tool])

        final_state = graph.invoke({
            "messages": [HumanMessage(content="use the tool")],
            "client_tools": [],
            "internal_tool_names": {"dummy_tool"},
            "iteration": 0,
        })

        assert len(captured) == 2, "LLM should have been called twice"
        assert tool.invoke.call_count == 1, "Internal tool should have run once"
        assert final_state["iteration"] == 2, (
            "iteration must count LLM calls only; tool_handler execution "
            "should not contribute to the semantic budget"
        )

    def test_max_iterations_is_the_binding_budget_in_tool_loops(self):
        """``max_iterations=1`` must cap at exactly one LLM call, even in a tool loop.

        The manual counter is semantic; if tool_handler contributed, the same
        budget would allow more LLM calls than the user asked for — or fewer,
        depending on the bug direction.  We pin "exactly one" here.
        """
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        captured: list = []
        llm = self._tool_calling_llm(captured)
        tool = self._dummy_tool()

        config = LangGraphOrchestratorBackendConfig(
            graph_type="executor",
            nodes=[LangGraphNodeConfig(name="executor", model_id="exec")],
            max_iterations=1,
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            return_value=llm,
        ):
            graph = GraphBuilder.build(config, internal_tools=[tool])

        final_state = graph.invoke({
            "messages": [HumanMessage(content="use the tool")],
            "client_tools": [],
            "internal_tool_names": {"dummy_tool"},
            "iteration": 0,
        })

        assert len(captured) == 1, "Only the first LLM call should have run"
        assert final_state["iteration"] == 1


class TestStructuredVerdictParser:
    """Unit tests for ``_parse_structured_verdict``."""

    def test_parses_clean_pass_verdict(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict(
            '{"status": "pass", "issues": [], "patch": null}',
        )
        assert verdict["status"] == "pass"
        assert verdict["issues"] == []
        assert verdict["patch"] is None

    def test_parses_clean_fail_verdict_with_patch(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict(
            '{"status": "fail", "issues": ["off-by-one"], "patch": "fixed answer"}',
        )
        assert verdict["status"] == "fail"
        assert verdict["issues"] == ["off-by-one"]
        assert verdict["patch"] == "fixed answer"

    def test_extracts_json_from_surrounding_prose(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_verdict,
        )

        text = (
            'Here is my review:\n'
            '{"status": "fail", "issues": ["missing null check"], "patch": "p"}\n'
            'Hope that helps!'
        )
        verdict = _parse_structured_verdict(text)
        assert verdict["status"] == "fail"
        assert verdict["patch"] == "p"

    def test_falls_back_to_pass_on_garbage(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict("this is definitely not json")
        assert verdict["status"] == "pass"
        assert verdict["patch"] is None

    def test_falls_back_to_pass_on_empty_input(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_verdict,
        )

        assert _parse_structured_verdict("")["status"] == "pass"
        assert _parse_structured_verdict(None)["status"] == "pass"  # type: ignore[arg-type]

    def test_falls_back_when_status_is_unknown(self):
        """Unknown status values default to pass (fail-safe)."""
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict('{"status": "maybe"}')
        assert verdict["status"] == "pass"

    def test_non_list_issues_coerced_to_empty(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict(
            '{"status": "fail", "issues": "not-a-list", "patch": "p"}',
        )
        assert verdict["issues"] == []

    def test_non_string_patch_becomes_none(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict(
            '{"status": "fail", "issues": [], "patch": 42}',
        )
        assert verdict["patch"] is None


class TestEvaluatorTopologyFixes:
    """Tests for the evaluator topology bug fix and structured-verdict reviewer."""

    @staticmethod
    def _make_recording_llm(content: str, capture: list):
        from unittest.mock import MagicMock

        from langchain_core.messages import AIMessage

        mock = MagicMock()
        mock.bind_tools = MagicMock(return_value=mock)

        def _invoke(msgs):
            capture.append(list(msgs))
            return AIMessage(content=content)

        mock.invoke = _invoke
        return mock

    def test_max_iterations_routes_to_end_not_reviewer(self):
        """Runaway guard: executor exhausting iterations must NOT route through reviewer.

        The reviewer has nothing useful to say about a mid-loop state, and
        asking it to "finalise" is how we get bogus invented answers.
        """
        from unittest.mock import patch

        from langchain_core.messages import AIMessage, HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        executor_capture: list = []
        reviewer_capture: list = []

        executor_llm = self._make_recording_llm("mid-loop", executor_capture)
        reviewer_llm = self._make_recording_llm(
            '{"status": "pass", "issues": [], "patch": null}', reviewer_capture,
        )

        config = LangGraphOrchestratorBackendConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="reviewer", model_id="rev"),
            ],
            max_iterations=1,
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[executor_llm, reviewer_llm],
        ):
            graph = GraphBuilder.build(config)

        final_state = graph.invoke({
            "messages": [HumanMessage(content="go")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 5,
        })

        assert reviewer_capture == [], (
            "Reviewer must not run when max_iterations was already exceeded"
        )
        assert isinstance(final_state["messages"][-1], AIMessage)

    def test_structured_pass_keeps_executor_answer(self):
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        executor_llm = self._make_recording_llm(
            "The answer is 42.", [],
        )
        reviewer_llm = self._make_recording_llm(
            '{"status": "pass", "issues": [], "patch": null}', [],
        )

        config = LangGraphOrchestratorBackendConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="reviewer", model_id="rev"),
            ],
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[executor_llm, reviewer_llm],
        ):
            graph = GraphBuilder.build(config)

        final_state = graph.invoke({
            "messages": [HumanMessage(content="what's the answer?")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert final_state["messages"][-1].content == "The answer is 42."

    def test_structured_fail_applies_patch(self):
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        executor_llm = self._make_recording_llm("The answer is 41.", [])
        reviewer_llm = self._make_recording_llm(
            '{"status": "fail", "issues": ["off by one"], "patch": "The answer is 42."}',
            [],
        )

        config = LangGraphOrchestratorBackendConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="reviewer", model_id="rev"),
            ],
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[executor_llm, reviewer_llm],
        ):
            graph = GraphBuilder.build(config)

        final_state = graph.invoke({
            "messages": [HumanMessage(content="what's the answer?")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert final_state["messages"][-1].content == "The answer is 42."

    def test_structured_unparseable_review_keeps_executor_answer(self):
        """A malformed review must never regress a correct executor answer."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        executor_llm = self._make_recording_llm("The answer is 42.", [])
        reviewer_llm = self._make_recording_llm("looks fine to me!", [])

        config = LangGraphOrchestratorBackendConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="reviewer", model_id="rev"),
            ],
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[executor_llm, reviewer_llm],
        ):
            graph = GraphBuilder.build(config)

        final_state = graph.invoke({
            "messages": [HumanMessage(content="what's the answer?")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert final_state["messages"][-1].content == "The answer is 42."


class TestPlanStep:
    """Unit tests for the frozen PlanStep dataclass."""

    def test_defaults(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import PlanStep

        step = PlanStep(description="do the thing")
        assert step.description == "do the thing"
        assert step.completed is False
        assert step.result == ""

    def test_is_frozen(self):
        from dataclasses import FrozenInstanceError

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import PlanStep

        step = PlanStep(description="x")
        with pytest.raises(FrozenInstanceError):
            step.completed = True  # type: ignore[misc]

    def test_replace_produces_new_instance(self):
        from dataclasses import replace

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import PlanStep

        step = PlanStep(description="x")
        updated = replace(step, completed=True, result="done")
        assert step.completed is False, "original must be unchanged"
        assert updated.completed is True
        assert updated.result == "done"


class TestPlanExecuteTopology:
    """Classical plan-execute: planner runs once, executor works each step in sequence."""

    @staticmethod
    def _scripted_llm(responses: list, capture: list):
        """Mock LLM that yields the scripted AIMessages in order.

        Each element of ``responses`` can be either a string (plain
        content) or an AIMessage (e.g. for tool_calls).
        """
        from unittest.mock import MagicMock

        from langchain_core.messages import AIMessage

        mock = MagicMock()
        mock.bind_tools = MagicMock(return_value=mock)

        it = iter(responses)

        def _invoke(msgs):
            capture.append(list(msgs))
            try:
                r = next(it)
            except StopIteration:
                return AIMessage(content="")
            if isinstance(r, str):
                return AIMessage(content=r)
            return r

        mock.invoke = _invoke
        return mock

    @staticmethod
    def _dummy_tool():
        from unittest.mock import MagicMock

        tool = MagicMock()
        tool.name = "dummy_tool"
        tool.invoke = MagicMock(return_value="tool-ok")
        return tool

    @staticmethod
    def _make_config():
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )

        return LangGraphOrchestratorBackendConfig(
            graph_type="plan_execute",
            nodes=[
                LangGraphNodeConfig(name="planner", model_id="plan"),
                LangGraphNodeConfig(name="executor", model_id="exec"),
            ],
            max_iterations=50,
        )

    @staticmethod
    def _plan_json(steps: list[str]) -> str:
        import json
        return json.dumps({"steps": steps})

    @staticmethod
    def _complete(answer: str) -> str:
        import json
        return json.dumps({"status": "complete", "answer": answer})

    def test_planner_runs_exactly_once(self):
        """The classical pattern plans once, not per step."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_capture: list = []
        executor_capture: list = []
        planner_llm = self._scripted_llm(
            [self._plan_json(["first", "second", "third"])], planner_capture,
        )
        executor_llm = self._scripted_llm(
            [
                self._complete("answer for step 1"),
                self._complete("answer for step 2"),
                self._complete("answer for step 3"),
            ],
            executor_capture,
        )

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="do 3 things")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert len(planner_capture) == 1, (
            "planner must run exactly once — not re-invoked per step"
        )
        assert len(executor_capture) == 3, "executor runs once per step"
        assert final_state["current_step_index"] == 3
        assert len(final_state["plan"]) == 3
        assert all(step.completed for step in final_state["plan"])

    def test_step_results_are_recorded_in_plan(self):
        """Each step's structured ``answer`` is stored in ``PlanStep.result``."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([self._plan_json(["step A", "step B"])], [])
        executor_llm = self._scripted_llm(
            [self._complete("did A"), self._complete("did B")], [],
        )

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="two things")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert [s.description for s in final_state["plan"]] == ["step A", "step B"]
        assert [s.result for s in final_state["plan"]] == ["did A", "did B"]
        assert [s.completed for s in final_state["plan"]] == [True, True]

    def test_plain_text_executor_output_falls_back_to_complete(self):
        """A non-JSON executor response is treated as ``status="complete"``.

        This is the graceful-degradation contract: weaker models that
        don't emit JSON reliably still get their step's work captured.
        """
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([self._plan_json(["only step"])], [])
        executor_llm = self._scripted_llm(["just a plain text answer"], [])

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="just one thing")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert final_state["plan"][0].completed is True
        assert final_state["plan"][0].result == "just a plain text answer"

    def test_step_setup_injects_step_prompt_before_executor(self):
        """The step_setup node must add a HumanMessage naming the current step."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([self._plan_json(["alpha", "beta"])], [])
        exec_capture: list = []
        executor_llm = self._scripted_llm(
            [self._complete("A-done"), self._complete("B-done")], exec_capture,
        )

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        graph.invoke({
            "messages": [HumanMessage(content="go")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        first_msgs = exec_capture[0]
        human_msgs = [m for m in first_msgs if isinstance(m, HumanMessage)]
        assert any("Step 1/2" in (m.content or "") for m in human_msgs)
        assert any("alpha" in (m.content or "") for m in human_msgs)
        second_msgs = exec_capture[1]
        human_msgs_2 = [m for m in second_msgs if isinstance(m, HumanMessage)]
        assert any("Step 2/2" in (m.content or "") for m in human_msgs_2)
        assert any("beta" in (m.content or "") for m in human_msgs_2)

    def test_tool_calls_do_not_advance_to_next_step(self):
        """Tool rounds inside a step must loop back to the same step's executor."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([self._plan_json(["step 1", "step 2"])], [])
        executor_llm = self._scripted_llm(
            [
                self._make_tool_call_msg("call_1"),
                self._complete("step 1 done"),
                self._complete("step 2 done"),
            ],
            [],
        )
        tool = self._dummy_tool()

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config(), internal_tools=[tool])

        final_state = graph.invoke({
            "messages": [HumanMessage(content="two steps with tools")],
            "client_tools": [],
            "internal_tool_names": {"dummy_tool"},
            "iteration": 0,
        })

        assert tool.invoke.call_count == 1, "tool should have been called once"
        assert [s.result for s in final_state["plan"]] == ["step 1 done", "step 2 done"]
        assert final_state["current_step_index"] == 2

    @staticmethod
    def _make_tool_call_msg(call_id: str):
        from langchain_core.messages import AIMessage

        return AIMessage(
            content="",
            tool_calls=[{
                "name": "dummy_tool",
                "args": {"round": call_id},
                "id": call_id,
                "type": "tool_call",
            }],
        )

    def test_many_tool_rounds_in_a_single_step(self):
        """A step can use tools multiple times before producing final content."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([self._plan_json(["only step"])], [])
        executor_llm = self._scripted_llm([
            self._make_tool_call_msg("c1"),
            self._make_tool_call_msg("c2"),
            self._make_tool_call_msg("c3"),
            self._complete("finally done"),
        ], [])
        tool = self._dummy_tool()

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config(), internal_tools=[tool])

        final_state = graph.invoke({
            "messages": [HumanMessage(content="tool-heavy step")],
            "client_tools": [],
            "internal_tool_names": {"dummy_tool"},
            "iteration": 0,
        })

        assert tool.invoke.call_count == 3
        assert final_state["plan"][0].result == "finally done"
        assert final_state["plan"][0].completed is True
        assert final_state["current_step_index"] == 1

    def test_empty_plan_short_circuits_to_end(self):
        """If the planner emits nothing, its own message is the final answer."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([""], [])
        exec_capture: list = []
        executor_llm = self._scripted_llm(["should not run"], exec_capture)

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="nothing to do")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert exec_capture == [], (
            "executor must not run when the plan is empty — planner's "
            "message is the final response"
        )
        assert final_state["plan"] == []

    def test_step_done_counts_as_non_llm_node(self):
        """step_setup and step_done must not increment the LLM call counter."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([self._plan_json(["a", "b", "c"])], [])
        executor_llm = self._scripted_llm(
            [self._complete("x"), self._complete("y"), self._complete("z")], [],
        )

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="3 steps")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        # 1 planner + 3 executor = 4 LLM calls; step_setup/step_done don't count
        assert final_state["iteration"] == 4

    def test_max_iterations_caps_mid_plan(self):
        """Hitting max_iterations during the plan ends the graph gracefully."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm(
            [self._plan_json(["a", "b", "c", "d", "e"])], [],
        )
        exec_capture: list = []
        executor_llm = self._scripted_llm(
            [self._complete(r) for r in ("r1", "r2", "r3", "r4", "r5")],
            exec_capture,
        )

        config = LangGraphOrchestratorBackendConfig(
            graph_type="plan_execute",
            nodes=[
                LangGraphNodeConfig(name="planner", model_id="plan"),
                LangGraphNodeConfig(name="executor", model_id="exec"),
            ],
            max_iterations=3,
        )

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(config)

        final_state = graph.invoke({
            "messages": [HumanMessage(content="5 steps but budget is 3")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        # Budget = 3 LLM calls: planner (1) + two executor calls (2 + 3)
        assert len(exec_capture) == 2
        assert final_state["iteration"] == 3
        assert final_state["current_step_index"] < 5


class TestStructuredPlanParser:
    """Unit tests for ``_parse_structured_plan``."""

    def test_parses_list_of_strings(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_plan,
        )

        plan = _parse_structured_plan('{"steps": ["first", "second"]}')
        assert [p.description for p in plan] == ["first", "second"]
        assert all(not p.completed for p in plan)

    def test_parses_list_of_objects(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_plan,
        )

        plan = _parse_structured_plan(
            '{"steps": [{"description": "A"}, {"description": "B"}]}',
        )
        assert [p.description for p in plan] == ["A", "B"]

    def test_extracts_from_prose(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_plan,
        )

        plan = _parse_structured_plan(
            'Here is the plan:\n{"steps": ["x"]}\nLet me know!',
        )
        assert [p.description for p in plan] == ["x"]

    def test_empty_on_unparseable(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_plan,
        )

        assert _parse_structured_plan("absolutely not json") == []
        assert _parse_structured_plan("") == []

    def test_skips_empty_descriptions(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_structured_plan,
        )

        plan = _parse_structured_plan('{"steps": ["", "real", "   "]}')
        assert [p.description for p in plan] == ["real"]


class TestExecutorVerdictParser:
    """Unit tests for ``_parse_executor_verdict``."""

    def test_parses_complete(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_executor_verdict,
        )

        v = _parse_executor_verdict('{"status": "complete", "answer": "done"}')
        assert v == {"status": "complete", "answer": "done", "reason": ""}

    def test_parses_replan_needed_with_reason(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_executor_verdict,
        )

        v = _parse_executor_verdict(
            '{"status": "replan_needed", "reason": "missing info"}',
        )
        assert v["status"] == "replan_needed"
        assert v["reason"] == "missing info"

    def test_parses_done_early(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_executor_verdict,
        )

        v = _parse_executor_verdict(
            '{"status": "done_early", "answer": "task done"}',
        )
        assert v["status"] == "done_early"
        assert v["answer"] == "task done"

    def test_plain_text_falls_back_to_complete(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_executor_verdict,
        )

        v = _parse_executor_verdict("just a plain answer")
        assert v["status"] == "complete"
        assert v["answer"] == "just a plain answer"

    def test_unknown_status_coerced_to_complete(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            _parse_executor_verdict,
        )

        v = _parse_executor_verdict('{"status": "mystery", "answer": "x"}')
        assert v["status"] == "complete"


class TestPlanExecuteAdaptivePattern:
    """Tests for the enhanced plan_execute topology: scratchpad, replan, done_early."""

    @staticmethod
    def _scripted_llm(responses: list, capture: list):
        from unittest.mock import MagicMock

        from langchain_core.messages import AIMessage

        mock = MagicMock()
        mock.bind_tools = MagicMock(return_value=mock)

        it = iter(responses)

        def _invoke(msgs):
            capture.append(list(msgs))
            try:
                r = next(it)
            except StopIteration:
                return AIMessage(content="")
            if isinstance(r, str):
                return AIMessage(content=r)
            return r

        mock.invoke = _invoke
        return mock

    @staticmethod
    def _plan_json(steps: list[str]) -> str:
        import json
        return json.dumps({"steps": steps})

    @staticmethod
    def _complete(answer: str) -> str:
        import json
        return json.dumps({"status": "complete", "answer": answer})

    @staticmethod
    def _replan(reason: str) -> str:
        import json
        return json.dumps({"status": "replan_needed", "reason": reason})

    @staticmethod
    def _done_early(answer: str) -> str:
        import json
        return json.dumps({"status": "done_early", "answer": answer})

    @staticmethod
    def _make_config(max_plan_revisions: int = 2):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )

        return LangGraphOrchestratorBackendConfig(
            graph_type="plan_execute",
            nodes=[
                LangGraphNodeConfig(name="planner", model_id="plan"),
                LangGraphNodeConfig(name="executor", model_id="exec"),
            ],
            max_iterations=50,
            max_plan_revisions=max_plan_revisions,
        )

    def test_executor_context_excludes_prior_step_chatter(self):
        """Executor on step 2 must not see step 1's raw tool-loop chatter.

        Prior step output comes in via a compact scratchpad instead.
        This is what caps context growth at O(N) rather than O(N²).
        """
        from unittest.mock import patch

        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm(
            [self._plan_json(["step 1", "step 2"])], [],
        )
        # step 1 does a tool call; step 2 is asked to produce a final answer
        exec_capture: list = []
        executor_llm = self._scripted_llm([
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "dummy_tool",
                    "args": {},
                    "id": "tc_step1",
                    "type": "tool_call",
                }],
            ),
            self._complete("step 1 done"),
            self._complete("step 2 done"),
        ], exec_capture)

        from unittest.mock import MagicMock
        tool = MagicMock()
        tool.name = "dummy_tool"
        tool.invoke = MagicMock(return_value="tool-ok")

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config(), internal_tools=[tool])

        graph.invoke({
            "messages": [HumanMessage(content="task")],
            "client_tools": [],
            "internal_tool_names": {"dummy_tool"},
            "iteration": 0,
        })

        # Step 2's executor invocation is exec_capture[2] (first=step1 tool_call,
        # second=step1 final after tool result, third=step2).
        step2_msgs = exec_capture[2]
        # The tool call message from step 1 must NOT appear in step 2's context
        has_step1_toolcall = any(
            isinstance(m, AIMessage) and getattr(m, "tool_calls", None)
            and any(tc.get("id") == "tc_step1" for tc in (m.tool_calls or []))
            for m in step2_msgs
        )
        has_step1_toolresult = any(isinstance(m, ToolMessage) for m in step2_msgs)
        assert not has_step1_toolcall, (
            "step 2's executor must not see step 1's raw tool call"
        )
        assert not has_step1_toolresult, (
            "step 2's executor must not see step 1's raw tool result"
        )
        # But it SHOULD see a compact scratchpad referencing step 1's result
        humans = [m for m in step2_msgs if isinstance(m, HumanMessage)]
        assert any(
            "Completed step 1" in (m.content or "")
            and "step 1 done" in (m.content or "")
            for m in humans
        ), "step 2 must see a scratchpad with step 1's compact result"

    def test_replan_needed_re_invokes_planner_and_appends_new_steps(self):
        """On ``replan_needed`` the planner runs again and new steps are appended."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_capture: list = []
        planner_llm = self._scripted_llm([
            self._plan_json(["step A", "step B"]),   # initial
            self._plan_json(["revised B prime", "extra C"]),  # replan
        ], planner_capture)
        executor_capture: list = []
        executor_llm = self._scripted_llm([
            self._complete("A done"),                          # step 1
            self._replan("mid-plan realised we need C"),       # step 2 asks for replan
            self._complete("B prime done"),                    # resumed plan[1] -> replan
            self._complete("C done"),                          # replan plan[2]
        ], executor_capture)

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="do it")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert len(planner_capture) == 2, "planner must run twice: initial + 1 replan"
        assert final_state["plan_revisions"] == 1
        descriptions = [s.description for s in final_state["plan"]]
        # Completed step A stays; B was replanned so step 2 is the replan's first step
        assert descriptions[0] == "step A"
        assert "revised B prime" in descriptions
        assert "extra C" in descriptions

    def test_replan_cap_prevents_infinite_replan_loop(self):
        """``max_plan_revisions`` bounds how many times the executor can force a replan."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_capture: list = []
        planner_llm = self._scripted_llm(
            [self._plan_json(["a"]) for _ in range(5)], planner_capture,
        )
        executor_capture: list = []
        # Executor always asks for replan
        executor_llm = self._scripted_llm(
            [self._replan("nope") for _ in range(10)], executor_capture,
        )

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config(max_plan_revisions=2))

        final_state = graph.invoke({
            "messages": [HumanMessage(content="loop forever?")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        # initial plan + up to 2 replans = at most 3 planner calls
        assert len(planner_capture) <= 3
        assert final_state["plan_revisions"] <= 2

    def test_done_early_short_circuits_remaining_steps(self):
        """``done_early`` must end the graph without running remaining steps."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm(
            [self._plan_json(["a", "b", "c", "d"])], [],
        )
        exec_capture: list = []
        executor_llm = self._scripted_llm([
            self._done_early("I already solved the whole thing"),
            self._complete("should never run"),
        ], exec_capture)

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="big task")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert len(exec_capture) == 1, "executor must run at most once on done_early"
        last_content = getattr(final_state["messages"][-1], "content", "")
        assert last_content == "I already solved the whole thing"

    def test_final_message_is_clean_answer_not_json(self):
        """``messages[-1].content`` must be the parsed answer, not the raw JSON."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([self._plan_json(["one"])], [])
        executor_llm = self._scripted_llm([self._complete("42")], [])

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="what is the answer?")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        last = final_state["messages"][-1]
        assert last.content == "42"
        assert "status" not in last.content, (
            "the clean final message must not contain the raw structured JSON"
        )

    def test_planner_error_yields_empty_plan_and_graceful_end(self):
        """A planner LLM exception must not crash the graph."""
        from unittest.mock import MagicMock, patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        broken_planner = MagicMock()
        broken_planner.bind_tools = MagicMock(return_value=broken_planner)
        broken_planner.invoke = MagicMock(side_effect=RuntimeError("boom"))

        exec_capture: list = []
        executor_llm = self._scripted_llm(
            [self._complete("never reached")], exec_capture,
        )

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[broken_planner, executor_llm],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="go")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert exec_capture == [], "executor must not run when planner failed"
        assert final_state["plan"] == []
        last_content = getattr(final_state["messages"][-1], "content", "")
        assert "Planner error" in last_content

    def test_executor_error_completes_step_with_error_message(self):
        """An executor LLM exception is captured as the step's result, not raised."""
        from unittest.mock import MagicMock, patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([self._plan_json(["a"])], [])
        broken_executor = MagicMock()
        broken_executor.bind_tools = MagicMock(return_value=broken_executor)
        broken_executor.invoke = MagicMock(side_effect=RuntimeError("kablooey"))

        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, broken_executor],
        ):
            graph = GraphBuilder.build(self._make_config())

        final_state = graph.invoke({
            "messages": [HumanMessage(content="go")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        })

        assert "Executor error" in final_state["plan"][0].result
        assert final_state["plan"][0].completed is True

    def test_interrupt_on_external_tool_preserves_plan_state(self):
        """External tool_calls must trigger interrupt; plan state persists in checkpointer."""
        from unittest.mock import patch

        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.checkpoint.memory import MemorySaver

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        planner_llm = self._scripted_llm([self._plan_json(["a", "b"])], [])
        # Step 1 emits an EXTERNAL tool_call (no matching internal tool) → interrupt
        executor_llm = self._scripted_llm([
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "external_tool",
                    "args": {"x": 1},
                    "id": "ext1",
                    "type": "tool_call",
                }],
            ),
        ], [])

        checkpointer = MemorySaver()
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(
                self._make_config(), internal_tools=[], checkpointer=checkpointer,
            )

        config = {
            "configurable": {"thread_id": "t1"},
            "recursion_limit": 100,
        }
        graph.invoke({
            "messages": [HumanMessage(content="do two steps")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
        }, config=config)

        snapshot = graph.get_state(config)
        # After step 1's external tool call we should be suspended mid-graph
        assert snapshot.next, (
            "graph must suspend (non-empty .next) when an external tool call fires"
        )
        # And the plan should still be in state, with step 1 still in-flight
        plan = snapshot.values.get("plan", [])
        assert len(plan) == 2
        assert snapshot.values.get("current_step_index") == 0


class TestReflexionTopology:
    """Tests for the reflexion graph topology."""

    @staticmethod
    def _scripted_llm(responses: list[str], capture: list):
        """Mock LLM that returns each element of ``responses`` in turn."""
        from unittest.mock import MagicMock

        from langchain_core.messages import AIMessage

        mock = MagicMock()
        mock.bind_tools = MagicMock(return_value=mock)

        it = iter(responses)

        def _invoke(msgs):
            capture.append(list(msgs))
            try:
                content = next(it)
            except StopIteration:
                content = ""
            return AIMessage(content=content)

        mock.invoke = _invoke
        return mock

    def test_pass_on_first_try_ends_immediately(self):
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        executor_capture: list = []
        critic_capture: list = []

        executor_llm = self._scripted_llm(["final answer"], executor_capture)
        critic_llm = self._scripted_llm(
            ['{"status": "pass", "issues": [], "patch": null}'], critic_capture,
        )

        config = LangGraphOrchestratorBackendConfig(
            graph_type="reflexion",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="critic", model_id="crit"),
            ],
            max_reflections=2,
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[executor_llm, critic_llm],
        ):
            graph = GraphBuilder.build(config)

        final_state = graph.invoke({
            "messages": [HumanMessage(content="solve it")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
            "reflection_count": 0,
            "last_verdict": "",
        })

        assert len(executor_capture) == 1
        assert len(critic_capture) == 1
        assert final_state["messages"][-1].content == "final answer"
        assert final_state["reflection_count"] == 0
        assert final_state["last_verdict"] == "pass"

    def test_fail_triggers_one_reflection_then_pass(self):
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        executor_capture: list = []
        critic_capture: list = []

        executor_llm = self._scripted_llm(
            ["first draft", "revised answer"], executor_capture,
        )
        critic_llm = self._scripted_llm([
            '{"status": "fail", "issues": ["wrong number"], "patch": "the answer is 42"}',
            '{"status": "pass", "issues": [], "patch": null}',
        ], critic_capture)

        config = LangGraphOrchestratorBackendConfig(
            graph_type="reflexion",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="critic", model_id="crit"),
            ],
            max_reflections=2,
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[executor_llm, critic_llm],
        ):
            graph = GraphBuilder.build(config)

        final_state = graph.invoke({
            "messages": [HumanMessage(content="solve it")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
            "reflection_count": 0,
            "last_verdict": "",
        })

        assert len(executor_capture) == 2, "executor should have been retried once"
        assert len(critic_capture) == 2
        assert final_state["messages"][-1].content == "revised answer"
        assert final_state["reflection_count"] == 1

    def test_max_reflections_caps_loop_and_keeps_executor_answer(self):
        """After ``max_reflections`` failed critiques, the loop ends with executor output."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        executor_capture: list = []
        critic_capture: list = []

        executor_llm = self._scripted_llm(
            ["draft-1", "draft-2", "draft-3"], executor_capture,
        )
        fail_verdict = (
            '{"status": "fail", "issues": ["nope"], "patch": "try again"}'
        )
        critic_llm = self._scripted_llm(
            [fail_verdict, fail_verdict, fail_verdict], critic_capture,
        )

        config = LangGraphOrchestratorBackendConfig(
            graph_type="reflexion",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="critic", model_id="crit"),
            ],
            max_reflections=1,
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[executor_llm, critic_llm],
        ):
            graph = GraphBuilder.build(config)

        final_state = graph.invoke({
            "messages": [HumanMessage(content="solve it")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
            "reflection_count": 0,
            "last_verdict": "",
        })

        assert len(executor_capture) == 2, (
            "max_reflections=1 allows one retry, not two"
        )
        assert final_state["last_verdict"] == "max_reached"
        assert final_state["messages"][-1].content == "draft-2"

    def test_fail_inserts_human_message_critique_before_retry(self):
        """The critic must insert a HumanMessage so the executor sees the critique."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage

        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            LangGraphNodeConfig,
            LangGraphOrchestratorBackendConfig,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        executor_capture: list = []
        critic_capture: list = []

        executor_llm = self._scripted_llm(
            ["first draft", "revised"], executor_capture,
        )
        critic_llm = self._scripted_llm([
            '{"status": "fail", "issues": ["bug X"], "patch": "fix bug X"}',
            '{"status": "pass", "issues": [], "patch": null}',
        ], critic_capture)

        config = LangGraphOrchestratorBackendConfig(
            graph_type="reflexion",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="critic", model_id="crit"),
            ],
            max_reflections=2,
        )
        with patch(
            "nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph._make_llm",
            side_effect=[executor_llm, critic_llm],
        ):
            graph = GraphBuilder.build(config)

        graph.invoke({
            "messages": [HumanMessage(content="solve it")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
            "reflection_count": 0,
            "last_verdict": "",
        })

        second_invocation = executor_capture[1]
        has_critique = any(
            isinstance(m, HumanMessage) and "Reviewer feedback" in (m.content or "")
            for m in second_invocation
        )
        assert has_critique, (
            "Executor retry must see a HumanMessage containing reviewer feedback"
        )


class TestLangGraphRecipeFactory:
    def test_single_agent_returns_config(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.single_agent()
        assert config.graph_type == "executor"
        assert len(config.nodes) == 1
        assert config.nodes[0].name == "executor"
        assert config.mcp_servers == []

    def test_single_agent_custom_model(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.single_agent(executor_model="custom-model")
        assert config.nodes[0].model_id == "custom-model"

    def test_single_agent_passes_credentials(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.single_agent(
            api_key="test-key", api_base="http://test:8000/v1",
        )
        assert config.api_key == "test-key"
        assert config.base_url == "http://test:8000/v1"

    def test_single_agent_accepts_mcp_servers(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
            MCPServerSpec,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        servers = [MCPServerSpec(name="fetch", command="uvx", args=["mcp-server-fetch"])]
        config = LangGraphRecipeFactory.single_agent(mcp_servers=servers)
        assert config.mcp_servers == servers

    def test_coder_returns_config(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.coder()
        assert config.graph_type == "executor"
        assert len(config.nodes) == 1
        assert config.mcp_servers == []

    def test_evaluator_optimizer_returns_config(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.evaluator_optimizer()
        assert config.graph_type == "evaluator"
        assert len(config.nodes) == 2
        node_names = {n.name for n in config.nodes}
        assert "executor" in node_names
        assert "reviewer" in node_names

    def test_evaluator_optimizer_custom_models(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.evaluator_optimizer(
            executor_model="model-a", reviewer_model="model-b",
        )
        by_name = {n.name: n for n in config.nodes}
        assert by_name["executor"].model_id == "model-a"
        assert by_name["reviewer"].model_id == "model-b"

    def test_evaluator_optimizer_default_reviewer_is_different_family(self):
        """Executor and reviewer should default to different model families."""
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.evaluator_optimizer()
        by_name = {n.name: n for n in config.nodes}
        executor_id = by_name["executor"].model_id.lower()
        reviewer_id = by_name["reviewer"].model_id.lower()
        assert executor_id != reviewer_id, (
            "Reviewer must differ from executor by default"
        )
        assert "nemotron" in reviewer_id or "claude" in reviewer_id, (
            "Default reviewer should be a different-family model for "
            "independent failure modes; got {!r}".format(reviewer_id)
        )

    def test_evaluator_optimizer_reviewer_uses_structured_json_prompt(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.evaluator_optimizer()
        reviewer = next(n for n in config.nodes if n.name == "reviewer")
        instructions = reviewer.instructions or ""
        assert "JSON" in instructions
        assert '"status"' in instructions
        assert '"patch"' in instructions

    def test_reflexion_returns_config(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.reflexion()
        assert config.graph_type == "reflexion"
        by_name = {n.name: n for n in config.nodes}
        assert set(by_name) == {"executor", "critic"}

    def test_reflexion_critic_is_different_family(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.reflexion()
        by_name = {n.name: n for n in config.nodes}
        executor_id = by_name["executor"].model_id.lower()
        critic_id = by_name["critic"].model_id.lower()
        assert executor_id != critic_id

    def test_reflexion_custom_models_and_bound(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.reflexion(
            executor_model="exec-m",
            critic_model="crit-m",
            max_reflections=4,
        )
        by_name = {n.name: n for n in config.nodes}
        assert by_name["executor"].model_id == "exec-m"
        assert by_name["critic"].model_id == "crit-m"
        assert config.max_reflections == 4

    def test_reflexion_recipe_is_registered(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        assert "reflexion" in LangGraphRecipeFactory.RECIPES
        factory = LangGraphRecipeFactory.get("reflexion")
        config = factory()
        assert config.graph_type == "reflexion"

    def test_cost_optimized_returns_config(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.cost_optimized()
        assert config.graph_type == "plan_execute"
        assert len(config.nodes) == 2
        by_name = {n.name: n for n in config.nodes}
        assert "planner" in by_name
        assert "executor" in by_name
        assert config.mcp_servers == []

    def test_cost_optimized_default_pattern_is_strong_planner_weak_executor(self):
        """Defaults pair a strong planner with a weak executor.

        Rationale: planning is the high-leverage task (a bad plan
        poisons the run), so it gets the strong model; each step in
        a well-decomposed plan is small enough for a weaker/cheaper
        model to execute.  If this default ever flips again, update
        the ``cost_optimized`` docstring's cost-shape discussion too.
        """
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.cost_optimized()
        by_name = {n.name: n for n in config.nodes}
        planner_id = by_name["planner"].model_id.lower()
        executor_id = by_name["executor"].model_id.lower()
        assert "gpt" in planner_id, (
            f"planner must be the strong model by default; got {planner_id!r}"
        )
        assert "nemotron" in executor_id, (
            f"executor must be the weak model by default; got {executor_id!r}"
        )

    def test_cost_optimized_planner_prompt_primes_for_weak_executor(self):
        """The planner's system prompt should frame decomposition for a weaker executor."""
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.cost_optimized()
        planner = next(n for n in config.nodes if n.name == "planner")
        instructions = planner.instructions or ""
        assert "weaker executor" in instructions.lower() or "less-capable" in instructions.lower(), (
            "planner prompt should explicitly acknowledge the weak-executor pairing"
        )
        # Still must require JSON output
        assert '"steps"' in instructions

    def test_cost_optimized_custom_models(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.cost_optimized(
            planner_model="cheap-llm", executor_model="expensive-llm",
        )
        by_name = {n.name: n for n in config.nodes}
        assert by_name["planner"].model_id == "cheap-llm"
        assert by_name["executor"].model_id == "expensive-llm"

    def test_plan_execution_returns_config(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.plan_execution()
        assert config.graph_type == "plan_execute"
        assert len(config.nodes) == 2
        node_names = {n.name for n in config.nodes}
        assert "planner" in node_names
        assert "executor" in node_names

    def test_plan_execution_custom_models(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        config = LangGraphRecipeFactory.plan_execution(
            planner_model="plan-llm", executor_model="exec-llm",
        )
        by_name = {n.name: n for n in config.nodes}
        assert by_name["planner"].model_id == "plan-llm"
        assert by_name["executor"].model_id == "exec-llm"

    def test_get_valid_preset(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        factory = LangGraphRecipeFactory.get("single_agent")
        config = factory()
        assert len(config.nodes) == 1

    def test_get_all_presets(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.graph import (
            GraphBuilder,
        )

        for recipe_id in LangGraphRecipeFactory.RECIPES:
            factory = LangGraphRecipeFactory.get(recipe_id)
            config = factory()
            assert config.graph_type in GraphBuilder.GRAPH_TYPES
            assert len(config.nodes) >= 1

    def test_get_invalid_preset_raises(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
            LangGraphRecipeFactory,
        )

        with pytest.raises(ValueError, match="Unknown LangGraph"):
            LangGraphRecipeFactory.get("nonexistent")


# ---------------------------------------------------------------------------
# Recipe integration (build_switchyard — V2 SwitchyardV2 factory)
# ---------------------------------------------------------------------------


class TestRecipeIntegration:
    def test_preset_creates_valid_switchyard_v2(self):
        from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator import (
            build_switchyard,
        )

        sw = build_switchyard(
            preset="single_agent",
            api_key="test-key",
            base_url="http://localhost:9999/v1",
        )
        assert isinstance(sw, SwitchyardV2)
        # V2 chain for the orchestrator: backend + translator.
        component_names = [type(c).__name__ for c in sw.iter_components()]
        assert component_names == [
            "LangGraphOrchestratorLLMBackend",
            "DefaultResponseTranslator",
        ]

    def test_config_creates_valid_switchyard_v2(self):
        from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator import (
            LangGraphRecipeFactory,
            build_switchyard,
        )

        config = LangGraphRecipeFactory.coder(
            api_key="test-key", api_base="http://localhost:9999/v1",
        )
        sw = build_switchyard(config=config)
        assert isinstance(sw, SwitchyardV2)

    def test_invalid_preset_raises(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator import (
            build_switchyard,
        )

        with pytest.raises(ValueError, match="Unknown LangGraph"):
            build_switchyard(preset="nonexistent", api_key="key")

    def test_no_preset_no_model_raises(self):
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator import (
            build_switchyard,
        )

        with pytest.raises(ValueError, match="executor_model is required"):
            build_switchyard(api_key="key")

    def test_individual_params(self):
        from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2
        from nemo_switchyard.internal_usage_cases.langgraph_orchestrator import (
            build_switchyard,
        )

        sw = build_switchyard(
            executor_model="gpt-4o",
            api_key="test-key",
            base_url="http://localhost:9999/v1",
        )
        assert isinstance(sw, SwitchyardV2)
