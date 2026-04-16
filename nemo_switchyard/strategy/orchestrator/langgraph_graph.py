"""LangGraph orchestrator graph construction, checkpointer, and MCP lifecycle.

The ``GraphBuilder`` class dispatches ``config.graph_type`` to the right
topology-specific builder.  Shared helpers (``_make_llm``,
``_make_tool_handler``, ``_make_route_after_executor``) eliminate
duplication across builders.

Note on naming: the conditional-edge routing functions (e.g.
``route_after_executor``) are **not agents or LLM calls** — they are
pure-Python predicates that LangGraph invokes on the edge out of a node
to decide the next destination.  In LangGraph / multi-agent literature
"supervisor" denotes a centralized *LLM* orchestrator, so we avoid that
term here to prevent confusion.

All ``langgraph`` and ``langchain_*`` imports are deferred inside
functions so the module can be imported without the optional extras.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Annotated, Any

from nemo_switchyard.config.orchestrator.langgraph import (
    LangGraphNodeConfig,
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

def _state_schema() -> type:
    """Build and cache the base TypedDict for graph state.

    Uses the functional ``TypedDict(name, fields)`` syntax instead of a
    class body so types are resolved eagerly at creation time.  This is
    required because ``from __future__ import annotations`` (top of the
    module) makes class-body annotations lazy strings, and LangGraph's
    ``get_type_hints()`` call would then fail to resolve the
    ``add_messages`` name — it's imported inside this function and is
    therefore absent from the module globals that ``get_type_hints``
    uses as the evaluation namespace.
    """
    if hasattr(_state_schema, "_cached"):
        return _state_schema._cached  # type: ignore[attr-defined]

    from typing import TypedDict

    from langgraph.graph import add_messages

    _OrchestratorState = TypedDict("_OrchestratorState", {
        "messages": Annotated[list, add_messages],
        "client_tools": list[dict],
        "internal_tool_names": set[str],
        "iteration": int,
    })

    _state_schema._cached = _OrchestratorState  # type: ignore[attr-defined]
    return _OrchestratorState


def _plan_execute_state_schema() -> type:
    """State schema with an extra ``plan`` field for plan-execute topology.

    Uses the functional ``TypedDict`` syntax for the same reason as
    :func:`_state_schema` — see that function's docstring for details.
    """
    if hasattr(_plan_execute_state_schema, "_cached"):
        return _plan_execute_state_schema._cached  # type: ignore[attr-defined]

    from typing import TypedDict

    from langgraph.graph import add_messages

    _PlanExecuteState = TypedDict("_PlanExecuteState", {
        "messages": Annotated[list, add_messages],
        "client_tools": list[dict],
        "internal_tool_names": set[str],
        "iteration": int,
        "plan": list[str],
        "current_step": int,
    })

    _plan_execute_state_schema._cached = _PlanExecuteState  # type: ignore[attr-defined]
    return _PlanExecuteState


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_llm(
    node_cfg: LangGraphNodeConfig,
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
) -> Any:
    """Create a ``ChatOpenAI`` instance from a node config."""
    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {"model": node_cfg.model_id}
    api_key = node_cfg.api_key or config.api_key
    base_url = node_cfg.base_url or config.base_url
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    if node_cfg.max_output_tokens:
        kwargs["max_tokens"] = node_cfg.max_output_tokens
    if node_cfg.reasoning_effort:
        kwargs["model_kwargs"] = {"reasoning_effort": node_cfg.reasoning_effort}
    return ChatOpenAI(**kwargs)


def _prepend_system(
    state_messages: list[Any],
    instructions: str | None,
) -> list[Any]:
    """Return ``state_messages`` with a ``SystemMessage`` prepended.

    If ``instructions`` is falsy the input is returned unchanged.  The
    input list is never mutated — callers pass the returned list to
    ``llm.invoke`` without touching graph state, so the shared
    ``messages`` field (which uses the ``add_messages`` reducer) isn't
    polluted with per-node system prompts.
    """
    if not instructions:
        return state_messages
    from langchain_core.messages import SystemMessage
    return [SystemMessage(content=instructions), *state_messages]


def _resolve_instructions(
    node_cfg: LangGraphNodeConfig,
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
) -> str | None:
    """Pick the system prompt for a node.

    Node-specific ``instructions`` take precedence (used by specialised
    roles such as ``reviewer`` and ``planner``).  If unset, fall back
    to the strategy-level ``orchestrator_instructions`` so the generic
    executor still gets its persona.
    """
    return node_cfg.instructions or config.orchestrator_instructions


def _make_tool_handler(internal_tools: list[Any]) -> Callable[[dict], dict]:
    """Return a tool_handler node function.

    Classifies tool calls as internal (in ``internal_tools``) or external
    (client-provided).  Executes internal tools inline; calls
    ``interrupt()`` for external tools so the client can execute them.
    """
    def tool_handler(state: dict) -> dict:
        from langgraph.types import interrupt

        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        internal_tool_map = {t.name: t for t in internal_tools}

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
                    content=str(result), tool_call_id=tc["id"],
                ))
            except Exception as exc:
                internal_results.append(ToolMessage(
                    content=f"Error: {exc}", tool_call_id=tc["id"],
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

    return tool_handler


def _make_route_after_executor(max_iterations: int) -> Callable[[dict], str]:
    """Build the conditional-edge routing function for the executor node.

    This is **not an agent or an LLM call** — it is a pure-Python
    predicate that LangGraph invokes on the edge out of ``executor`` to
    pick the next destination:

    * ``iteration >= max_iterations`` → ``END`` (runaway guard).
    * Last message has ``tool_calls`` → ``"tool_handler"``.
    * Otherwise → ``END`` (LLM returned plain content, conversation done).
    """
    def route_after_executor(state: dict) -> str:
        from langgraph.graph import END

        if state["iteration"] >= max_iterations:
            return END
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return END
        return "tool_handler"

    return route_after_executor


def _get_node_config(
    name: str,
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
) -> LangGraphNodeConfig:
    """Look up a node by name, falling back to the first node."""
    by_name = {n.name: n for n in config.nodes}
    cfg = by_name.get(name)
    if cfg:
        return cfg
    if config.nodes:
        return config.nodes[0]
    raise ValueError(f"Node {name!r} not found and config.nodes is empty")


def _compile(graph: Any, checkpointer: Any) -> Any:
    """Compile a StateGraph with an optional checkpointer."""
    kwargs: dict[str, Any] = {}
    if checkpointer is not None:
        kwargs["checkpointer"] = checkpointer
    return graph.compile(**kwargs)


# ---------------------------------------------------------------------------
# Topology: executor (default)
#
#   executor ──[route_after_executor]──┬─→ tool_handler → executor  (loop)
#                                      └─→ END                      (done)
# ---------------------------------------------------------------------------

def _build_executor_graph(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
    internal_tools: list[Any] | None,
    checkpointer: Any,
) -> Any:
    from langgraph.graph import END, StateGraph

    executor_cfg = _get_node_config("executor", config)
    executor_llm = _make_llm(executor_cfg, config)
    executor_instr = _resolve_instructions(executor_cfg, config)
    all_tools = list(internal_tools or [])

    graph = StateGraph(_state_schema())

    def executor_node(state: dict) -> dict:
        bind_schemas = all_tools + state.get("client_tools", [])
        llm = executor_llm.bind_tools(bind_schemas) if bind_schemas else executor_llm
        response = llm.invoke(_prepend_system(state["messages"], executor_instr))
        return {"messages": [response], "iteration": state["iteration"] + 1}

    graph.add_node("executor", executor_node)
    graph.add_node("tool_handler", _make_tool_handler(all_tools))

    route_after_executor = _make_route_after_executor(config.max_iterations)
    graph.set_entry_point("executor")
    graph.add_conditional_edges("executor", route_after_executor, {
        "tool_handler": "tool_handler", END: END,
    })
    graph.add_edge("tool_handler", "executor")

    return _compile(graph, checkpointer)


# ---------------------------------------------------------------------------
# Topology: evaluator
#
#   executor ──[route_after_executor]──┬─→ tool_handler → executor  (loop)
#                                      └─→ reviewer → END
# ---------------------------------------------------------------------------

def _build_evaluator_graph(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
    internal_tools: list[Any] | None,
    checkpointer: Any,
) -> Any:
    from langgraph.graph import END, StateGraph

    executor_cfg = _get_node_config("executor", config)
    reviewer_cfg = _get_node_config("reviewer", config)
    executor_llm = _make_llm(executor_cfg, config)
    reviewer_llm = _make_llm(reviewer_cfg, config)
    executor_instr = _resolve_instructions(executor_cfg, config)
    reviewer_instr = _resolve_instructions(reviewer_cfg, config)
    all_tools = list(internal_tools or [])

    graph = StateGraph(_state_schema())

    def executor_node(state: dict) -> dict:
        bind_schemas = all_tools + state.get("client_tools", [])
        llm = executor_llm.bind_tools(bind_schemas) if bind_schemas else executor_llm
        response = llm.invoke(_prepend_system(state["messages"], executor_instr))
        return {"messages": [response], "iteration": state["iteration"] + 1}

    def reviewer_node(state: dict) -> dict:
        response = reviewer_llm.invoke(_prepend_system(state["messages"], reviewer_instr))
        return {"messages": [response], "iteration": state["iteration"] + 1}

    graph.add_node("executor", executor_node)
    graph.add_node("tool_handler", _make_tool_handler(all_tools))
    graph.add_node("reviewer", reviewer_node)

    max_iterations = config.max_iterations

    def route_after_executor(state: dict) -> str:
        if state["iteration"] >= max_iterations:
            return "reviewer"
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tool_handler"
        return "reviewer"

    graph.set_entry_point("executor")
    graph.add_conditional_edges("executor", route_after_executor, {
        "tool_handler": "tool_handler",
        "reviewer": "reviewer",
    })
    graph.add_edge("tool_handler", "executor")
    graph.add_edge("reviewer", END)

    return _compile(graph, checkpointer)


# ---------------------------------------------------------------------------
# Topology: plan_execute
#
#   planner → executor ──[route_after_executor]──┬─→ tool_handler → executor
#                                                ├─→ planner   (more steps)
#                                                └─→ END       (plan done)
# ---------------------------------------------------------------------------

def _build_plan_execute_graph(
    config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
    internal_tools: list[Any] | None,
    checkpointer: Any,
) -> Any:
    from langgraph.graph import END, StateGraph

    planner_cfg = _get_node_config("planner", config)
    executor_cfg = _get_node_config("executor", config)
    planner_llm = _make_llm(planner_cfg, config)
    executor_llm = _make_llm(executor_cfg, config)
    planner_instr = _resolve_instructions(planner_cfg, config)
    executor_instr = _resolve_instructions(executor_cfg, config)
    all_tools = list(internal_tools or [])

    graph = StateGraph(_plan_execute_state_schema())

    def planner_node(state: dict) -> dict:
        response = planner_llm.invoke(_prepend_system(state["messages"], planner_instr))
        plan_text = getattr(response, "content", "") or ""
        steps = [s.strip() for s in plan_text.split("\n") if s.strip()]
        return {
            "messages": [response],
            "plan": steps,
            "current_step": 0,
            "iteration": state["iteration"] + 1,
        }

    def executor_node(state: dict) -> dict:
        bind_schemas = all_tools + state.get("client_tools", [])
        llm = executor_llm.bind_tools(bind_schemas) if bind_schemas else executor_llm
        response = llm.invoke(_prepend_system(state["messages"], executor_instr))
        return {
            "messages": [response],
            "current_step": state.get("current_step", 0) + 1,
            "iteration": state["iteration"] + 1,
        }

    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("tool_handler", _make_tool_handler(all_tools))

    max_iterations = config.max_iterations

    def route_after_executor(state: dict) -> str:
        if state["iteration"] >= max_iterations:
            return END
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tool_handler"
        plan = state.get("plan", [])
        current = state.get("current_step", 0)
        if plan and current < len(plan):
            return "planner"
        return END

    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges("executor", route_after_executor, {
        "tool_handler": "tool_handler",
        "planner": "planner",
        END: END,
    })
    graph.add_edge("tool_handler", "executor")

    return _compile(graph, checkpointer)


# ---------------------------------------------------------------------------
# GraphBuilder dispatcher
# ---------------------------------------------------------------------------

_BuilderFn = Callable[
    [NemoSwitchyardLangGraphOrchestratorStrategyConfig, list[Any] | None, Any],
    Any,
]


class GraphBuilder:
    """Dispatches ``config.graph_type`` to the right topology builder.

    Usage::

        graph = GraphBuilder.build(config, internal_tools, checkpointer)
    """

    _BUILDERS: dict[str, _BuilderFn] = {
        "executor": _build_executor_graph,
        "evaluator": _build_evaluator_graph,
        "plan_execute": _build_plan_execute_graph,
    }

    GRAPH_TYPES: list[str] = list(_BUILDERS)

    @classmethod
    def build(
        cls,
        config: NemoSwitchyardLangGraphOrchestratorStrategyConfig,
        internal_tools: list[Any] | None = None,
        checkpointer: Any = None,
    ) -> Any:
        """Build and compile a graph for ``config.graph_type``."""
        builder = cls._BUILDERS.get(config.graph_type)
        if not builder:
            raise ValueError(
                f"Unknown graph_type {config.graph_type!r}. "
                f"Available: {cls.GRAPH_TYPES}"
            )
        if not config.nodes:
            raise ValueError(
                "At least one node (executor) is required in config.nodes"
            )
        return builder(config, internal_tools, checkpointer)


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
