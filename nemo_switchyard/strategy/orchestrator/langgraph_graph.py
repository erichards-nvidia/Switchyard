"""LangGraph orchestrator graph construction, checkpointer, and MCP lifecycle.

Contains the graph state schema, ``build_graph()`` factory, checkpointer
factory, and MCP server connection logic.  All deferred-import heavy —
``langgraph`` and ``langchain_*`` are imported inside functions so the
module can be imported without the optional extras installed.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from nemo_switchyard.config.orchestrator.langgraph import (
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class OrchestratorState:
    """TypedDict for the LangGraph orchestrator graph state.

    Defined lazily via :func:`state_schema` because importing
    ``langgraph`` is deferred to avoid hard dependency at import time.
    """


def state_schema() -> type:
    """Build and cache the TypedDict for graph state."""
    if hasattr(state_schema, "_cached"):
        return state_schema._cached  # type: ignore[attr-defined]

    from typing import TypedDict

    from langgraph.graph import add_messages

    class _OrchestratorState(TypedDict):
        messages: Annotated[list, add_messages]
        client_tools: list[dict]
        internal_tool_names: set[str]
        iteration: int

    state_schema._cached = _OrchestratorState  # type: ignore[attr-defined]
    return _OrchestratorState


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
    internal_tools: list[Any] | None = None,
    checkpointer: Any = None,
) -> Any:
    """Build and compile the orchestrator StateGraph.

    Parameters
    ----------
    config:
        Strategy configuration with node definitions and settings.
    internal_tools:
        LangChain ``BaseTool`` objects from MCP servers.
    checkpointer:
        LangGraph checkpointer for interrupt/resume support.

    Returns
    -------
    Compiled LangGraph ``StateGraph``.
    """
    node_configs = {n.name: n for n in config.nodes}
    executor_cfg = node_configs.get("executor")
    if not executor_cfg:
        if config.nodes:
            executor_cfg = config.nodes[0]
        else:
            raise ValueError("At least one node (executor) is required in config.nodes")

    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, StateGraph

    state_type = state_schema()
    graph = StateGraph(state_type)

    llm_kwargs: dict[str, Any] = {"model": executor_cfg.model_id}
    api_key = executor_cfg.api_key or config.api_key
    base_url = executor_cfg.base_url or config.base_url
    if api_key:
        llm_kwargs["api_key"] = api_key
    if base_url:
        llm_kwargs["base_url"] = base_url
    if executor_cfg.max_output_tokens:
        llm_kwargs["max_tokens"] = executor_cfg.max_output_tokens
    if executor_cfg.reasoning_effort:
        llm_kwargs["model_kwargs"] = {"reasoning_effort": executor_cfg.reasoning_effort}

    executor_llm = ChatOpenAI(**llm_kwargs)

    all_tools: list[Any] = list(internal_tools or [])

    def executor_node(state: dict) -> dict:
        msgs = state["messages"]
        client_tool_schemas = state.get("client_tools", [])

        bind_schemas = all_tools + client_tool_schemas
        llm = executor_llm.bind_tools(bind_schemas) if bind_schemas else executor_llm

        response = llm.invoke(msgs)
        return {"messages": [response], "iteration": state["iteration"] + 1}

    graph.add_node("executor", executor_node)

    def tool_handler(state: dict) -> dict:
        from langgraph.types import interrupt

        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        internal_tool_map = {t.name: t for t in all_tools}

        internal_results: list[Any] = []
        actual_internal: list[dict] = []
        actual_external: list[dict] = []
        for tc in tool_calls:
            if tc.get("name", "") in internal_tool_map:
                actual_internal.append(tc)
            else:
                actual_external.append(tc)

        from langchain_core.messages import ToolMessage
        for tc in actual_internal:
            try:
                tool = internal_tool_map[tc["name"]]
                result = tool.invoke(tc.get("args", {}))
                internal_results.append(ToolMessage(
                    content=str(result),
                    tool_call_id=tc["id"],
                ))
            except Exception as exc:
                internal_results.append(ToolMessage(
                    content=f"Error: {exc}",
                    tool_call_id=tc["id"],
                ))

        if actual_external:
            interrupt({
                "tool_calls": actual_external,
                "pending_internal_results": [
                    {"content": m.content, "tool_call_id": m.tool_call_id}
                    for m in internal_results
                ],
            })

        return {"messages": internal_results}

    graph.add_node("tool_handler", tool_handler)

    max_iterations = config.max_iterations

    def supervisor(state: dict) -> str:
        if state["iteration"] >= max_iterations:
            return END
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None)
        if not tool_calls:
            return END
        return "tool_handler"

    graph.set_entry_point("executor")
    graph.add_conditional_edges("executor", supervisor, {
        "tool_handler": "tool_handler",
        END: END,
    })
    graph.add_edge("tool_handler", "executor")

    compile_kwargs: dict[str, Any] = {}
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer

    return graph.compile(**compile_kwargs)


# ---------------------------------------------------------------------------
# Checkpointer factory
# ---------------------------------------------------------------------------

def build_checkpointer(config: NemoSwitchyardLangGraphOrchestratorStrategyConfig) -> Any:
    """Instantiate the checkpointer from config."""
    cfg = config.checkpointer
    if cfg.backend == "memory":
        from langgraph.checkpoint.memory import MemorySaver
        return MemorySaver()
    if cfg.backend == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver
        return SqliteSaver.from_conn_string(cfg.connection_string or ":memory:")
    if cfg.backend == "postgres":
        from langgraph.checkpoint.postgres import PostgresSaver
        return PostgresSaver.from_conn_string(cfg.connection_string or "")
    raise ValueError(f"Unknown checkpointer backend: {cfg.backend!r}")


# ---------------------------------------------------------------------------
# MCP lifecycle
# ---------------------------------------------------------------------------

async def connect_mcp(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
) -> tuple[Any, list[Any], set[str]]:
    """Start MCP servers and load tools as LangChain BaseTool objects.

    Returns ``(mcp_client, tools, internal_tool_names)``.
    """
    if not config.mcp_servers:
        return None, [], set()

    from langchain_mcp_adapters.client import MultiServerMCPClient

    server_configs: dict[str, dict[str, Any]] = {}
    for spec in config.mcp_servers:
        entry: dict[str, Any] = {"transport": spec.transport}
        if spec.transport == "stdio":
            if spec.command:
                entry["command"] = spec.command
            entry["args"] = spec.args
            if spec.env:
                entry["env"] = spec.env
        else:
            if spec.url:
                entry["url"] = spec.url
            if spec.headers:
                entry["headers"] = spec.headers
        server_configs[spec.name] = entry

    client = MultiServerMCPClient(server_configs)
    await client.__aenter__()
    tools = client.get_tools()

    filtered_tools = []
    for spec in config.mcp_servers:
        if spec.tool_filter is not None:
            allowed = set(spec.tool_filter)
            filtered_tools.extend(t for t in tools if t.name in allowed)
        else:
            server_tool_names = {t.name for t in tools}
            filtered_tools.extend(t for t in tools if t.name in server_tool_names)

    if not any(s.tool_filter for s in config.mcp_servers):
        filtered_tools = tools

    internal_names = {t.name for t in filtered_tools}
    return client, filtered_tools, internal_names
