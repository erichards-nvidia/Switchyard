"""Configuration for the LangGraph orchestrator strategy."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MCPServerSpec:
    """Describes an MCP server to attach to the orchestrator.

    Supports stdio (local subprocess) and HTTP (remote) transports.

    Attributes:
        name: Human-readable name for the server (used in logs and tool
            namespacing).
        transport: Transport protocol: ``"stdio"`` for local subprocess,
            ``"streamable_http"`` or ``"sse"`` for remote servers.
        command: Executable to launch (stdio only), e.g. ``"uvx"``.
        args: Command-line arguments (stdio only),
            e.g. ``["duckduckgo-mcp-server"]``.
        env: Extra environment variables for the subprocess (stdio only).
        url: Server URL (HTTP transports only).
        headers: Extra HTTP headers (HTTP transports only).
        cache_tools_list: Cache the tool schema from ``list_tools()``.
            Saves a round trip on every graph invocation.
        tool_filter: Allowlist of tool names to expose.  ``None`` exposes
            all tools from the server.
    """

    name: str
    transport: str = "stdio"

    # stdio transport
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None

    # HTTP transports
    url: str | None = None
    headers: dict[str, str] | None = None

    cache_tools_list: bool = True
    tool_filter: list[str] | None = None


@dataclass
class LangGraphNodeConfig:
    """Describes a node in the orchestrator graph.

    Each node wraps an LLM call.  The graph builder uses these to
    create ``ChatOpenAI`` instances and bind them to graph nodes.

    Attributes:
        name: Node identifier in the graph (e.g. ``"executor"``).
        model_id: Model name for the LLM backing this node.
        instructions: System prompt for this node.  ``None`` uses the
            strategy's default.
        api_key: API key override for this node's LLM.  ``None`` falls
            back to the strategy-level key.
        base_url: Base URL override for this node's LLM.  ``None`` falls
            back to the strategy-level URL.
        max_output_tokens: Maximum output tokens for this node's LLM.
            ``None`` uses the model default.
        reasoning_effort: Reasoning effort level (``"low"``, ``"medium"``,
            ``"high"``).  ``None`` leaves it unset.
    """

    name: str
    model_id: str
    instructions: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    max_output_tokens: int | None = None
    reasoning_effort: str | None = None


@dataclass
class LangGraphCheckpointerConfig:
    """Checkpointer settings for graph state persistence.

    The checkpointer enables ``interrupt()`` / ``Command(resume=...)``
    by saving the graph state between HTTP round trips.

    Attributes:
        backend: Storage backend: ``"memory"`` (default, in-process),
            ``"sqlite"``, or ``"postgres"``.
        connection_string: Database URL for sqlite/postgres backends.
            Ignored for ``"memory"``.
        ttl_seconds: Time-to-live for suspended graph states.  After
            this period, the state is eligible for eviction.
    """

    backend: str = "memory"
    connection_string: str | None = None
    ttl_seconds: int = 3600


@dataclass
class NemoSwitchyardLangGraphOrchestratorStrategyConfig:
    """Configuration for the LangGraph-based orchestrator strategy.

    Attributes:
        graph_type: Which graph topology to build.  ``"executor"`` is a
            single executor with tool loop (default).  ``"evaluator"``
            adds a reviewer node after the executor.  ``"plan_execute"``
            adds a planner node before the executor.  ``"reflexion"``
            runs an executor-critic loop with a bounded number of
            reflections; the critic emits a structured verdict and the
            executor retries on failure.
        nodes: LLM-backed nodes in the orchestrator graph.  At minimum,
            one node named ``"executor"`` is required.
        mcp_servers: MCP servers providing internal tools (web search,
            git, code sandbox, etc.).
        checkpointer: Graph state persistence config for interrupt/resume.
        orchestrator_instructions: System prompt prepended to every
            LLM call in the graph (executor, planner, reviewer, …)
            unless the node supplies its own ``instructions``.  ``None``
            means no system prompt is added at the strategy level.
        max_iterations: Hard limit on graph execution steps (prevents
            infinite loops).
        max_reflections: Maximum number of critic-executor round trips
            in the ``"reflexion"`` topology.  ``2`` means: executor runs,
            critic reviews (round 1), executor retries, critic reviews
            (round 2), END.  Capped independently of ``max_iterations``.
        max_plan_revisions: Maximum number of times the planner in the
            ``"plan_execute"`` topology may be re-invoked mid-plan when
            the executor signals ``status == "replan_needed"``.  ``2``
            means: initial plan + up to 2 replans.  Keeps adaptive
            planning bounded.
        api_key: Default API key for LLM nodes.  Individual
            ``LangGraphNodeConfig.api_key`` overrides take precedence.
        base_url: Default base URL for LLM nodes.  Individual
            ``LangGraphNodeConfig.base_url`` overrides take precedence.
    """

    graph_type: str = "executor"
    nodes: list[LangGraphNodeConfig] = field(default_factory=list)
    mcp_servers: list[MCPServerSpec] = field(default_factory=list)
    checkpointer: LangGraphCheckpointerConfig = field(
        default_factory=LangGraphCheckpointerConfig,
    )
    orchestrator_instructions: str | None = None
    max_iterations: int = 25
    max_reflections: int = 2
    max_plan_revisions: int = 2
    api_key: str | None = None
    base_url: str | None = None
