"""Unit tests for NemoSwitchyardLangGraphOrchestratorStrategy.

Tests are structured to mirror the Agents SDK orchestrator test file.
LangGraph imports are guarded so tests skip cleanly when the optional
``langgraph`` extra is not installed.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_switchyard.config.orchestrator.langgraph import (
    LangGraphCheckpointerConfig,
    LangGraphNodeConfig,
    MCPServerSpec,
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
)
from nemo_switchyard.core.proxy_context import ProxyContext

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
) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
    defaults: dict[str, Any] = {
        "nodes": [LangGraphNodeConfig(name="executor", model_id="gpt-4o")],
        "api_key": "test-key",
        "base_url": "http://localhost:9999/v1",
    }
    defaults.update(overrides)
    return NemoSwitchyardLangGraphOrchestratorStrategyConfig(**defaults)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestLangGraphConfig:
    def test_config_minimal(self):
        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig()
        assert config.graph_type == "executor"
        assert config.nodes == []
        assert config.mcp_servers == []
        assert config.max_iterations == 25

    def test_config_graph_type(self):
        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(graph_type="evaluator")
        assert config.graph_type == "evaluator"

    def test_config_with_nodes(self):
        nodes = [
            LangGraphNodeConfig(name="executor", model_id="gpt-4o"),
            LangGraphNodeConfig(name="planner", model_id="gpt-5.2"),
        ]
        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(nodes=nodes)
        assert len(config.nodes) == 2
        assert config.nodes[0].name == "executor"
        assert config.nodes[1].model_id == "gpt-5.2"

    def test_config_with_mcp_servers(self):
        servers = [
            MCPServerSpec(name="web-search", command="uvx", args=["duckduckgo-mcp-server"]),
        ]
        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(mcp_servers=servers)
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
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
        assert strategy._config is not None
        assert strategy._stats is not None

    def test_constructs_without_nodes_raises_on_graph_build(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            api_key="test-key",
            base_url="http://localhost:9999/v1",
        )
        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(config)
        with pytest.raises(ValueError, match="(?i)at least one node"):
            strategy._ensure_graph()

    def test_unknown_graph_type_raises(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="nonexistent",
            nodes=[LangGraphNodeConfig(name="executor", model_id="gpt-4o")],
            api_key="test-key",
            base_url="http://localhost:9999/v1",
        )
        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(config)
        with pytest.raises(ValueError, match="Unknown graph_type"):
            strategy._ensure_graph()

    @pytest.mark.skipif(
        True,
        reason="Requires ChatOpenAI import which triggers numpy segfault in CI",
    )
    def test_graph_built_lazily(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
        assert not strategy._graph_built
        strategy._ensure_graph()
        assert strategy._graph_built

    @pytest.mark.skipif(
        True,
        reason="Requires ChatOpenAI import which triggers numpy segfault in CI",
    )
    def test_graph_cached_after_first_build(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
        g1 = strategy._ensure_graph()
        g2 = strategy._ensure_graph()
        assert g1 is g2


# ---------------------------------------------------------------------------
# Thread ID and resume detection
# ---------------------------------------------------------------------------


class TestThreadIdAndResume:
    def test_thread_id_deterministic(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        data = {"messages": [{"role": "user", "content": "Hello"}]}
        id1 = NemoSwitchyardLangGraphOrchestratorStrategy._thread_id_from_request(data)
        id2 = NemoSwitchyardLangGraphOrchestratorStrategy._thread_id_from_request(data)
        assert id1 == id2
        assert len(id1) == 16

    def test_thread_id_different_for_different_messages(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        id1 = NemoSwitchyardLangGraphOrchestratorStrategy._thread_id_from_request(
            {"messages": [{"role": "user", "content": "Hello"}]},
        )
        id2 = NemoSwitchyardLangGraphOrchestratorStrategy._thread_id_from_request(
            {"messages": [{"role": "user", "content": "World"}]},
        )
        assert id1 != id2

    def test_is_resume_true(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        data = {"messages": [
            {"role": "user", "content": "Hello"},
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ]}
        assert NemoSwitchyardLangGraphOrchestratorStrategy._is_resume(data) is True

    def test_is_resume_false(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        data = {"messages": [{"role": "user", "content": "Hello"}]}
        assert NemoSwitchyardLangGraphOrchestratorStrategy._is_resume(data) is False

    def test_is_resume_empty_messages(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        assert NemoSwitchyardLangGraphOrchestratorStrategy._is_resume({"messages": []}) is False


# ---------------------------------------------------------------------------
# Response building
# ---------------------------------------------------------------------------


class TestResponseBuilding:
    def test_build_completion(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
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
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
        usage = CompletionUsage(
            prompt_tokens=10, completion_tokens=20, total_tokens=30,
        )
        response = strategy._build_completion(
            content="Test", model="gpt-4o", usage=usage,
        )
        assert response.usage is not None
        assert response.usage.prompt_tokens == 10

    def test_build_tool_calls_response(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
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
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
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
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
        stats = strategy.get_routing_stats()
        assert stats["total_requests"] == 0
        assert stats["models"] == {}

    def test_stats_record_usage(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_stats import (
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
        from nemo_switchyard.strategy.orchestrator.langgraph_stats import (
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
        from nemo_switchyard.strategy.orchestrator.langgraph_stats import (
            LangGraphOrchestratorStats,
        )

        stats = LangGraphOrchestratorStats()
        stats.record_request()
        stats.record_usage("model-a", 100, 50)
        stats.reset()
        assert stats.total_requests == 0
        assert stats.models == {}

    def test_strategy_reset_routing_stats(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
        strategy._stats.record_request()
        strategy._stats.record_usage("gpt-4o", 100, 50)
        assert strategy.get_routing_stats()["total_requests"] == 1
        strategy.reset_routing_stats()
        assert strategy.get_routing_stats()["total_requests"] == 0

    def test_get_endpoint_returns_routing_stats_endpoint(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
        endpoint = strategy.get_endpoint()
        assert endpoint is not None
        assert hasattr(endpoint, "register")

    def test_token_pct(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_stats import (
            LangGraphOrchestratorStats,
        )

        stats = LangGraphOrchestratorStats()
        stats.record_usage("model-a", 75, 25)
        stats.record_usage("model-b", 0, 0)

        result = stats.to_dict()
        assert result["models"]["model-a"]["token_pct"] == 100.0
        assert result["models"]["model-b"]["token_pct"] == 0.0


# ---------------------------------------------------------------------------
# Sync path raises
# ---------------------------------------------------------------------------


class TestSyncRaises:
    def test_sync_process_raises(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        with pytest.raises(NotImplementedError, match="async-only"):
            strategy.process(ctx, {"messages": [{"role": "user", "content": "Hi"}]})


# ---------------------------------------------------------------------------
# Graph state builder
# ---------------------------------------------------------------------------


class TestStateBuilder:
    def test_build_initial_state(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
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
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())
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


class TestAsyncProcess:
    async def test_non_streaming_returns_chat_completion(self):
        from langchain_core.messages import AIMessage

        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())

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

        strategy._graph = mock_graph
        strategy._graph_built = True

        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
        })

        assert response.object == "chat.completion"
        assert response.choices[0].message.content == "Hello! How can I help?"
        assert response.choices[0].finish_reason == "stop"
        assert ctx.metadata["_proxy_actual_model"] == "gpt-4o"

    async def test_interrupt_returns_tool_calls(self):
        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())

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

        strategy._graph = mock_graph
        strategy._graph_built = True

        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Run ls"}],
            "tools": [{
                "type": "function",
                "function": {"name": "shell_exec", "parameters": {}},
            }],
        })

        assert response.choices[0].finish_reason == "tool_calls"
        assert len(response.choices[0].message.tool_calls) == 1
        tc = response.choices[0].message.tool_calls[0]
        assert tc.function.name == "shell_exec"
        assert json.loads(tc.function.arguments) == {"cmd": "ls"}

    async def test_graph_config_sets_recursion_limit(self):
        """Graph invocation must pass a ``recursion_limit`` large enough that
        the manual ``iteration`` counter — not the framework super-step cap —
        is what fires in healthy runs."""
        from langchain_core.messages import AIMessage

        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        config = _make_config()
        config.max_iterations = 40
        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(config)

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

        strategy._graph = mock_graph
        strategy._graph_built = True

        ctx = ProxyContext()
        await strategy.aprocess(ctx, {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        })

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

        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        config = _make_config()
        config.max_iterations = 1
        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(config)

        mock_snapshot = MagicMock()
        mock_snapshot.next = []

        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "messages": [AIMessage(content="ok")], "iteration": 1,
        })
        mock_graph.aget_state = AsyncMock(return_value=mock_snapshot)
        strategy._graph = mock_graph
        strategy._graph_built = True

        ctx = ProxyContext()
        await strategy.aprocess(ctx, {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        })

        graph_config = mock_graph.ainvoke.call_args.kwargs["config"]
        assert graph_config["recursion_limit"] >= 25, (
            "recursion_limit floor should at least match LangGraph's default"
        )

    async def test_resume_invokes_with_command(self):
        from langchain_core.messages import AIMessage

        from nemo_switchyard.strategy.orchestrator.langgraph import (
            NemoSwitchyardLangGraphOrchestratorStrategy,
        )

        strategy = NemoSwitchyardLangGraphOrchestratorStrategy(_make_config())

        mock_result = {
            "messages": [AIMessage(content="Done")],
            "iteration": 2,
        }
        mock_snapshot = MagicMock()
        mock_snapshot.next = []

        mock_graph = AsyncMock()
        mock_graph.ainvoke = AsyncMock(return_value=mock_result)
        mock_graph.aget_state = AsyncMock(return_value=mock_snapshot)

        strategy._graph = mock_graph
        strategy._graph_built = True

        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "Run ls"},
                {"role": "tool", "tool_call_id": "call_1", "content": "file1 file2"},
            ],
        })

        assert response.choices[0].message.content == "Done"
        assert response.choices[0].finish_reason == "stop"
        call_args = mock_graph.ainvoke.call_args
        from langgraph.types import Command
        assert isinstance(call_args[0][0], Command)


# ---------------------------------------------------------------------------
# Recipe factory (LangGraph)
# ---------------------------------------------------------------------------


class TestGraphBuilder:
    """Test the GraphBuilder dispatcher directly."""

    def test_graph_types_list(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        assert "executor" in GraphBuilder.GRAPH_TYPES
        assert "evaluator" in GraphBuilder.GRAPH_TYPES
        assert "plan_execute" in GraphBuilder.GRAPH_TYPES
        assert "reflexion" in GraphBuilder.GRAPH_TYPES

    def test_unknown_graph_type_raises(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        config = _make_config(graph_type="nonexistent")
        with pytest.raises(ValueError, match="Unknown graph_type"):
            GraphBuilder.build(config)

    def test_empty_nodes_raises(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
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

        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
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

        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _prepend_system,
        )

        msgs = [HumanMessage(content="hi")]
        assert _prepend_system(msgs, None) is msgs
        assert _prepend_system(msgs, "") is msgs

    def test_does_not_mutate_input_list(self):
        from langchain_core.messages import HumanMessage

        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _prepend_system,
        )

        msgs = [HumanMessage(content="hi")]
        _prepend_system(msgs, "Sys prompt")
        assert len(msgs) == 1  # original untouched


class TestResolveInstructions:
    """Unit tests for the instructions precedence rule."""

    def test_node_specific_wins_over_orchestrator(self):
        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _resolve_instructions,
        )

        node = LangGraphNodeConfig(name="x", model_id="m", instructions="Node says.")
        cfg = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            orchestrator_instructions="Orchestrator says.",
        )
        assert _resolve_instructions(node, cfg) == "Node says."

    def test_falls_back_to_orchestrator_when_node_unset(self):
        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _resolve_instructions,
        )

        node = LangGraphNodeConfig(name="x", model_id="m")
        cfg = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            orchestrator_instructions="Orchestrator says.",
        )
        assert _resolve_instructions(node, cfg) == "Orchestrator says."

    def test_returns_none_when_neither_set(self):
        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _resolve_instructions,
        )

        node = LangGraphNodeConfig(name="x", model_id="m")
        cfg = NemoSwitchyardLangGraphOrchestratorStrategyConfig()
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        captured: list = []
        executor_llm = self._make_recording_llm("final answer", captured)

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="executor",
            nodes=[LangGraphNodeConfig(name="executor", model_id="exec")],
            orchestrator_instructions="You are an expert.",
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        executor_capture: list = []
        reviewer_capture: list = []
        executor_llm = self._make_recording_llm("draft", executor_capture)
        reviewer_llm = self._make_recording_llm("reviewed", reviewer_capture)

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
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
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        planner_capture: list = []
        executor_capture: list = []
        planner_llm = self._make_recording_llm("1. step one\n2. step two", planner_capture)
        executor_llm = self._make_recording_llm("final", executor_capture)

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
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
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
            side_effect=[planner_llm, executor_llm],
        ):
            graph = GraphBuilder.build(config)

        graph.invoke({
            "messages": [HumanMessage(content="build a cron job")],
            "client_tools": [],
            "internal_tool_names": set(),
            "iteration": 0,
            "plan": [],
            "current_step": 0,
        })

        assert planner_capture, "planner LLM should have been invoked"
        assert isinstance(planner_capture[0][0], SystemMessage)
        assert planner_capture[0][0].content == "You plan, not execute."

        assert executor_capture, "executor LLM should have been invoked"
        assert isinstance(executor_capture[0][0], SystemMessage)
        assert executor_capture[0][0].content == "Follow the plan precisely."

    def test_no_system_message_prepended_when_neither_set(self):
        """Graph still works if the recipe provides no instructions at all."""
        from unittest.mock import patch

        from langchain_core.messages import HumanMessage, SystemMessage

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        captured: list = []
        executor_llm = self._make_recording_llm("ok", captured)

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="executor",
            nodes=[LangGraphNodeConfig(name="executor", model_id="exec")],
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        captured: list = []
        llm = self._tool_calling_llm(captured)
        tool = self._dummy_tool()

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="executor",
            nodes=[LangGraphNodeConfig(name="executor", model_id="exec")],
            max_iterations=10,
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        captured: list = []
        llm = self._tool_calling_llm(captured)
        tool = self._dummy_tool()

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="executor",
            nodes=[LangGraphNodeConfig(name="executor", model_id="exec")],
            max_iterations=1,
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict(
            '{"status": "pass", "issues": [], "patch": null}',
        )
        assert verdict["status"] == "pass"
        assert verdict["issues"] == []
        assert verdict["patch"] is None

    def test_parses_clean_fail_verdict_with_patch(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict(
            '{"status": "fail", "issues": ["off-by-one"], "patch": "fixed answer"}',
        )
        assert verdict["status"] == "fail"
        assert verdict["issues"] == ["off-by-one"]
        assert verdict["patch"] == "fixed answer"

    def test_extracts_json_from_surrounding_prose(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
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
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict("this is definitely not json")
        assert verdict["status"] == "pass"
        assert verdict["patch"] is None

    def test_falls_back_to_pass_on_empty_input(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _parse_structured_verdict,
        )

        assert _parse_structured_verdict("")["status"] == "pass"
        assert _parse_structured_verdict(None)["status"] == "pass"  # type: ignore[arg-type]

    def test_falls_back_when_status_is_unknown(self):
        """Unknown status values default to pass (fail-safe)."""
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict('{"status": "maybe"}')
        assert verdict["status"] == "pass"

    def test_non_list_issues_coerced_to_empty(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            _parse_structured_verdict,
        )

        verdict = _parse_structured_verdict(
            '{"status": "fail", "issues": "not-a-list", "patch": "p"}',
        )
        assert verdict["issues"] == []

    def test_non_string_patch_becomes_none(self):
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        executor_capture: list = []
        reviewer_capture: list = []

        executor_llm = self._make_recording_llm("mid-loop", executor_capture)
        reviewer_llm = self._make_recording_llm(
            '{"status": "pass", "issues": [], "patch": null}', reviewer_capture,
        )

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="reviewer", model_id="rev"),
            ],
            max_iterations=1,
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        executor_llm = self._make_recording_llm(
            "The answer is 42.", [],
        )
        reviewer_llm = self._make_recording_llm(
            '{"status": "pass", "issues": [], "patch": null}', [],
        )

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="reviewer", model_id="rev"),
            ],
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        executor_llm = self._make_recording_llm("The answer is 41.", [])
        reviewer_llm = self._make_recording_llm(
            '{"status": "fail", "issues": ["off by one"], "patch": "The answer is 42."}',
            [],
        )

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="reviewer", model_id="rev"),
            ],
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        executor_llm = self._make_recording_llm("The answer is 42.", [])
        reviewer_llm = self._make_recording_llm("looks fine to me!", [])

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="evaluator",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="reviewer", model_id="rev"),
            ],
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        executor_capture: list = []
        critic_capture: list = []

        executor_llm = self._scripted_llm(["final answer"], executor_capture)
        critic_llm = self._scripted_llm(
            ['{"status": "pass", "issues": [], "patch": null}'], critic_capture,
        )

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="reflexion",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="critic", model_id="crit"),
            ],
            max_reflections=2,
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        executor_capture: list = []
        critic_capture: list = []

        executor_llm = self._scripted_llm(
            ["first draft", "revised answer"], executor_capture,
        )
        critic_llm = self._scripted_llm([
            '{"status": "fail", "issues": ["wrong number"], "patch": "the answer is 42"}',
            '{"status": "pass", "issues": [], "patch": null}',
        ], critic_capture)

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="reflexion",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="critic", model_id="crit"),
            ],
            max_reflections=2,
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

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

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="reflexion",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="critic", model_id="crit"),
            ],
            max_reflections=1,
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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

        from nemo_switchyard.config.orchestrator.langgraph import (
            LangGraphNodeConfig,
            NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import GraphBuilder

        executor_capture: list = []
        critic_capture: list = []

        executor_llm = self._scripted_llm(
            ["first draft", "revised"], executor_capture,
        )
        critic_llm = self._scripted_llm([
            '{"status": "fail", "issues": ["bug X"], "patch": "fix bug X"}',
            '{"status": "pass", "issues": [], "patch": null}',
        ], critic_capture)

        config = NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            graph_type="reflexion",
            nodes=[
                LangGraphNodeConfig(name="executor", model_id="exec"),
                LangGraphNodeConfig(name="critic", model_id="crit"),
            ],
            max_reflections=2,
        )
        with patch(
            "nemo_switchyard.strategy.orchestrator.langgraph_graph._make_llm",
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
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.single_agent()
        assert config.graph_type == "executor"
        assert len(config.nodes) == 1
        assert config.nodes[0].name == "executor"
        assert config.mcp_servers == []

    def test_single_agent_custom_model(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.single_agent(executor_model="custom-model")
        assert config.nodes[0].model_id == "custom-model"

    def test_single_agent_passes_credentials(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.single_agent(
            api_key="test-key", api_base="http://test:8000/v1",
        )
        assert config.api_key == "test-key"
        assert config.base_url == "http://test:8000/v1"

    def test_single_agent_accepts_mcp_servers(self):
        from nemo_switchyard.config.orchestrator.langgraph import MCPServerSpec
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        servers = [MCPServerSpec(name="fetch", command="uvx", args=["mcp-server-fetch"])]
        config = LangGraphRecipeFactory.single_agent(mcp_servers=servers)
        assert config.mcp_servers == servers

    def test_coder_returns_config(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.coder()
        assert config.graph_type == "executor"
        assert len(config.nodes) == 1
        assert config.mcp_servers == []

    def test_evaluator_optimizer_returns_config(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.evaluator_optimizer()
        assert config.graph_type == "evaluator"
        assert len(config.nodes) == 2
        node_names = {n.name for n in config.nodes}
        assert "executor" in node_names
        assert "reviewer" in node_names

    def test_evaluator_optimizer_custom_models(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.evaluator_optimizer(
            executor_model="model-a", reviewer_model="model-b",
        )
        by_name = {n.name: n for n in config.nodes}
        assert by_name["executor"].model_id == "model-a"
        assert by_name["reviewer"].model_id == "model-b"

    def test_evaluator_optimizer_default_reviewer_is_different_family(self):
        """Executor and reviewer should default to different model families."""
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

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
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.evaluator_optimizer()
        reviewer = next(n for n in config.nodes if n.name == "reviewer")
        instructions = reviewer.instructions or ""
        assert "JSON" in instructions
        assert '"status"' in instructions
        assert '"patch"' in instructions

    def test_reflexion_returns_config(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.reflexion()
        assert config.graph_type == "reflexion"
        by_name = {n.name: n for n in config.nodes}
        assert set(by_name) == {"executor", "critic"}

    def test_reflexion_critic_is_different_family(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.reflexion()
        by_name = {n.name: n for n in config.nodes}
        executor_id = by_name["executor"].model_id.lower()
        critic_id = by_name["critic"].model_id.lower()
        assert executor_id != critic_id

    def test_reflexion_custom_models_and_bound(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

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
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        assert "reflexion" in LangGraphRecipeFactory.RECIPES
        factory = LangGraphRecipeFactory.get("reflexion")
        config = factory()
        assert config.graph_type == "reflexion"

    def test_cost_optimized_returns_config(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.cost_optimized()
        assert config.graph_type == "plan_execute"
        assert len(config.nodes) == 2
        by_name = {n.name: n for n in config.nodes}
        assert "planner" in by_name
        assert "executor" in by_name
        assert config.mcp_servers == []

    def test_cost_optimized_default_pattern_is_cheap_planner(self):
        """Defaults should pair a cheap planner with an expensive executor."""
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.cost_optimized()
        by_name = {n.name: n for n in config.nodes}
        assert "nemotron" in by_name["planner"].model_id.lower()
        assert "gpt" in by_name["executor"].model_id.lower()

    def test_cost_optimized_custom_models(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.cost_optimized(
            planner_model="cheap-llm", executor_model="expensive-llm",
        )
        by_name = {n.name: n for n in config.nodes}
        assert by_name["planner"].model_id == "cheap-llm"
        assert by_name["executor"].model_id == "expensive-llm"

    def test_plan_execution_returns_config(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.plan_execution()
        assert config.graph_type == "plan_execute"
        assert len(config.nodes) == 2
        node_names = {n.name for n in config.nodes}
        assert "planner" in node_names
        assert "executor" in node_names

    def test_plan_execution_custom_models(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        config = LangGraphRecipeFactory.plan_execution(
            planner_model="plan-llm", executor_model="exec-llm",
        )
        by_name = {n.name: n for n in config.nodes}
        assert by_name["planner"].model_id == "plan-llm"
        assert by_name["executor"].model_id == "exec-llm"

    def test_get_valid_preset(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        factory = LangGraphRecipeFactory.get("single_agent")
        config = factory()
        assert len(config.nodes) == 1

    def test_get_all_presets(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory
        from nemo_switchyard.strategy.orchestrator.langgraph_graph import (
            GraphBuilder,
        )

        for recipe_id in LangGraphRecipeFactory.RECIPES:
            factory = LangGraphRecipeFactory.get(recipe_id)
            config = factory()
            assert config.graph_type in GraphBuilder.GRAPH_TYPES
            assert len(config.nodes) >= 1

    def test_get_invalid_preset_raises(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory

        with pytest.raises(ValueError, match="Unknown LangGraph"):
            LangGraphRecipeFactory.get("nonexistent")


# ---------------------------------------------------------------------------
# Recipe integration (NemoSwitchyardRecipes.orchestrator_langgraph_recipe)
# ---------------------------------------------------------------------------


class TestRecipeIntegration:
    def test_preset_creates_valid_chain(self):
        from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

        proxy = NemoSwitchyardRecipes.orchestrator_langgraph_recipe(
            preset="single_agent",
            api_key="test-key",
            base_url="http://localhost:9999/v1",
        )
        assert isinstance(proxy, NemoSwitchyard)
        assert len(proxy.strategies) == 3

    def test_config_creates_valid_chain(self):
        from nemo_switchyard.config.orchestrator.recipes import LangGraphRecipeFactory
        from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

        config = LangGraphRecipeFactory.coder(
            api_key="test-key", api_base="http://localhost:9999/v1",
        )
        proxy = NemoSwitchyardRecipes.orchestrator_langgraph_recipe(config=config)
        assert isinstance(proxy, NemoSwitchyard)

    def test_invalid_preset_raises(self):
        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

        with pytest.raises(ValueError, match="Unknown LangGraph"):
            NemoSwitchyardRecipes.orchestrator_langgraph_recipe(
                preset="nonexistent",
                api_key="key",
            )

    def test_no_preset_no_model_raises(self):
        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

        with pytest.raises(ValueError, match="executor_model is required"):
            NemoSwitchyardRecipes.orchestrator_langgraph_recipe(api_key="key")

    def test_individual_params(self):
        from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

        proxy = NemoSwitchyardRecipes.orchestrator_langgraph_recipe(
            executor_model="gpt-4o",
            api_key="test-key",
            base_url="http://localhost:9999/v1",
        )
        assert isinstance(proxy, NemoSwitchyard)
