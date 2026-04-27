# LangGraph Orchestrator — Implementation Plan

Using LangGraph as an alternative orchestration engine for Switchyard,
solving the external tool passthrough limitation of the OpenAI Agents SDK.

See [orchestrator_harness.md](orchestrator_harness.md) for the broader
orchestrator design — MCP tool layer, centralized executor pattern, and
the Agents SDK implementation.

## Current layout (V2 foundation)

The LangGraph orchestrator has been ported from the V1 `NemoSwitchyardStrategy`
pattern to the V2 `LLMBackend` role and now lives under
`nemo_switchyard/internal_usage_cases/langgraph_orchestrator/`:

| Module | Role |
|--------|------|
| `backend.py` | `LangGraphOrchestratorLLMBackend(LLMBackend)` — the V2 backend. Drives the graph and wraps results as `CompletionChatResponse` / `StreamingChatResponse`. |
| `config.py` | `LangGraphOrchestratorBackendConfig`, `LangGraphNodeConfig`, `LangGraphCheckpointerConfig`, `MCPServerSpec`. |
| `graph.py` | Graph topologies (executor / evaluator / plan_execute / reflexion), `GraphBuilder`, `build_checkpointer`, `connect_mcp`, `PlanStep`. |
| `stats.py` | `LangGraphOrchestratorStats`, `StatsCallbackHandler`. |
| `recipes.py` | `LangGraphRecipeFactory` (six presets) and `build_switchyard(...)` — the V2 counterpart to the removed `NemoSwitchyardRecipes.orchestrator_langgraph_recipe`. |

The V1 paths (`strategy/orchestrator/`, `config/orchestrator/`) and the
V1 recipe `orchestrator_langgraph_recipe` have been removed.  The CLI
`nemo-switchyard-v1 orchestrator --engine langgraph` now constructs a
`SwitchyardV2` via `build_switchyard(...)` and serves it through the V2
endpoint set (which omits `/health` and `/v1/models` until they become
version-agnostic).

The rest of this document is the original implementation plan — kept for
history.  Where it references `strategy/orchestrator/...` or
`config/orchestrator/...` paths, substitute the V2 locations above.

## Problem recap

Switchyard exposes an OpenAI-compatible chat completions endpoint.  Clients
send `tools` in the request — terminal access, file I/O, etc.  The
orchestrator must invoke those client-defined tools and return them as
`tool_calls` responses so the client can execute them locally.

The OpenAI Agents SDK cannot propagate interruptions across nested
`Runner.run()` boundaries.  When a specialist (via `Agent.as_tool()`)
needs a client tool, the call is trapped inside the inner Runner.  See
[orchestrator_harness.md § External tool passthrough](orchestrator_harness.md#external-tool-passthrough-the-agents-sdk-limitation)
for the full analysis.

## Why LangGraph

LangGraph's `interrupt()` primitive solves this because the entire
multi-agent workflow runs as **one graph execution** — no nested Runner
loops.  `interrupt()` from anywhere in the graph (including sub-graph
tool nodes) propagates through the single runtime and is caught at the
top.

| | OpenAI Agents SDK | LangGraph |
|---|---|---|
| **Execution** | Nested `Runner.run()` loops | Single graph runtime |
| **Control flow** | Implicit (LLM decides) | Explicit (graph edges, conditional routing) |
| **Interrupt propagation** | Single-level only | Any depth (sub-graphs, tool functions) |
| **Checkpointing** | Limited `RunState` | First-class (memory, SQLite, Postgres) |
| **State** | Conversation history | Arbitrary typed dict |

## Target architecture

```
Client (Terminus-2, OpenClaw, any OpenAI-compatible agent)
│
│  POST /v1/chat/completions
│  {messages, tools: [tmux_send_keys, tmux_read_output, ...]}
│
▼
Switchyard — LangGraph orchestrator strategy
│
│  Graph: planner → executor → (loop or END) with conditional-edge routing
│
├── Internal tools (MCP, executed in Switchyard)
│   web-search, git, python-sandbox, docker, database
│   → called directly by graph nodes via langchain-mcp-adapters
│
└── External tools (client-defined, returned via interrupt)
    tmux_send_keys, tmux_read_output, ...
    → interrupt() pauses graph, Switchyard returns tool_calls response
    → client executes, sends result, graph resumes
```

From the client's perspective, Switchyard looks like a regular LLM
endpoint that sometimes returns `tool_calls`.  The client has no
knowledge of the internal graph, planner/executor split, or MCP
servers.

---

## Phase 1 — Dependencies + config dataclass

**Goal:** Add LangGraph packages and define the configuration surface.
No runtime code yet.

### Files

| File | Change |
|------|--------|
| `pyproject.toml` | Add `langgraph` optional extra |
| `config/orchestrator/langgraph.py` | New config dataclass |
| `config/orchestrator/__init__.py` | Export new types |

### `pyproject.toml`

```toml
[project.optional-dependencies]
langgraph = [
    "langgraph>=0.3",
    "langchain-mcp-adapters>=0.1",
    "langchain-openai>=0.3",
]
```

Separate from the `mcp-tools` extra (Phase 1 of orchestrator harness).
`langchain-openai` provides `ChatOpenAI`, the LangChain wrapper around
any OpenAI-compatible endpoint.

### `config/orchestrator/langgraph.py`

```python
@dataclass
class LangGraphNodeConfig:
    """Describes a node in the orchestrator graph."""
    name: str                       # "planner", "executor", "reviewer"
    model_id: str                   # model to use for this node
    instructions: str | None = None
    config: ModelConfig = field(default_factory=ModelConfig)

@dataclass
class LangGraphCheckpointerConfig:
    """Checkpointer settings for graph state persistence."""
    backend: str = "memory"         # "memory" | "sqlite" | "postgres"
    connection_string: str | None = None  # for sqlite/postgres
    ttl_seconds: int = 3600         # how long to keep suspended graphs

@dataclass
class NemoSwitchyardLangGraphOrchestratorStrategyConfig:
    """Config for the LangGraph-based orchestrator strategy."""
    nodes: list[LangGraphNodeConfig] = field(default_factory=list)
    mcp_servers: list[MCPServerSpec] = field(default_factory=list)
    checkpointer: LangGraphCheckpointerConfig = field(
        default_factory=LangGraphCheckpointerConfig,
    )
    orchestrator_instructions: str | None = None
    max_iterations: int = 25        # graph execution step limit
```

Reuses `MCPServerSpec` and `ModelConfig` / `ModelBackendConfig` from the
existing orchestrator config.

### Verify

```bash
uv sync --extra langgraph
python -c "from nemo_switchyard.config.orchestrator import NemoSwitchyardLangGraphOrchestratorStrategyConfig"
```

---

## Phase 2 — Graph state + minimal single-node graph

**Goal:** Build the smallest possible working graph: one executor node
that calls an LLM and returns a completion.  No MCP, no interrupt, no
multi-node routing.  Proves LangGraph works end-to-end.

### Files

| File | Change |
|------|--------|
| `strategy/orchestrator/langgraph.py` | New file: state definition, single-node graph builder |

### Graph state

```python
class OrchestratorState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    client_tools: list[dict]      # tool schemas from the HTTP request
    internal_tool_names: set[str] # names of MCP-provided tools
    iteration: int                # loop counter for max_iterations guard
```

`messages` uses LangGraph's `add_messages` reducer — appends new messages
instead of replacing.  `client_tools` is populated from the request and
never mutated by the graph.

### Single executor node

```python
def _make_executor_node(llm: BaseChatModel) -> Callable:
    def executor(state: OrchestratorState) -> dict:
        response = llm.invoke(state["messages"])
        return {"messages": [response], "iteration": state["iteration"] + 1}
    return executor

def build_graph(llm: BaseChatModel) -> StateGraph:
    graph = StateGraph(OrchestratorState)
    graph.add_node("executor", _make_executor_node(llm))
    graph.set_entry_point("executor")
    graph.add_edge("executor", END)
    return graph.compile()
```

### Verify

```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o", api_key=..., base_url=...)
app = build_graph(llm)
result = app.invoke({
    "messages": [("user", "Hello")],
    "client_tools": [],
    "internal_tool_names": set(),
    "iteration": 0,
})
assert result["messages"][-1].content  # got a response
```

---

## Phase 3 — Strategy shell (NemoSwitchyardStrategy contract)

**Goal:** Wrap the graph in a proper strategy class that plugs into the
Switchyard chain.  Non-streaming only.  The strategy accepts a chat
completions request dict and returns a `ChatCompletion`.

### Files

| File | Change |
|------|--------|
| `strategy/orchestrator/langgraph.py` | Add `NemoSwitchyardLangGraphOrchestratorStrategy` class |
| `strategy/orchestrator/__init__.py` | Export new strategy + re-export `OrchestratorStats` |
| `strategy/__init__.py` | Export new strategy |
| `nemo_switchyard/__init__.py` | Export new strategy + config |

### Strategy class outline

```python
class NemoSwitchyardLangGraphOrchestratorStrategy(NemoSwitchyardStrategy):
    def __init__(self, config: NemoSwitchyardLangGraphOrchestratorStrategyConfig):
        self._config = config
        self._graph = None          # compiled graph, built lazily or at init
        self._checkpointer = None   # set up from config.checkpointer

    def process(self, ctx: ProxyContext, data: Any) -> Any:
        raise NotImplementedError("Use aprocess — LangGraph is async-only")

    async def aprocess(self, ctx: ProxyContext, data: Any) -> Any:
        # 1. Extract messages + client tools from request dict
        # 2. Build OrchestratorState
        # 3. Run graph: result = await self._graph.ainvoke(state, config=...)
        # 4. Convert final messages to ChatCompletion
        return chat_completion
```

### Request translation

The existing Agents SDK strategy has `_prepare_input(data)` to convert
chat completions messages to SDK input items.  The LangGraph strategy
needs an equivalent that converts to LangChain `BaseMessage` objects:

```python
def _messages_to_langchain(messages: list[dict]) -> list[BaseMessage]:
    """Convert OpenAI chat completions messages to LangChain messages."""
    # system → SystemMessage
    # user → HumanMessage
    # assistant → AIMessage (with tool_calls if present)
    # tool → ToolMessage
```

### Response translation

```python
def _result_to_chat_completion(state: OrchestratorState, model: str) -> ChatCompletion:
    """Convert final graph state to an OpenAI ChatCompletion."""
    last_msg = state["messages"][-1]
    # AIMessage.content → choice.message.content
    # AIMessage.tool_calls → choice.message.tool_calls (external only)
    # AIMessage.usage_metadata → usage
```

### Verify

```bash
# Plug into a Switchyard chain and hit the endpoint
nemo-switchyard-v1 orchestrator --engine langgraph --orchestrator-model gpt-4o
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}]}'
# → 200 with ChatCompletion JSON
```

---

## Phase 4 — Multi-node graph (executor loop with conditional routing)

**Goal:** Add a conditional edge out of the executor that decides
whether to continue executing (via a tool handler) or finish.  The
executor loops back to itself through this routing decision after each
LLM turn.  This is the core agent loop.

> **Naming note.** In LangGraph / multi-agent literature the term
> *supervisor* denotes a centralized **LLM** orchestrator that routes
> work to sub-agents (see `langgraph-supervisor`).  The function
> described below is a pure-Python predicate on a conditional edge —
> no LLM is invoked — so we call it ``route_after_executor`` rather
> than a "supervisor" to avoid that conflation.

### Files

| File | Change |
|------|--------|
| `strategy/orchestrator/langgraph.py` | Conditional edge, routing function, loop |

### Graph topology

```
START → executor ─┬─→ END                       (no tool_calls, or iter ≥ max)
                  │
                  └─→ tool_handler → executor   (loop)
```

### Routing function (edge predicate, not a node)

``route_after_executor`` inspects the last message: if the LLM returned
content with no tool calls, route to END.  If it returned tool calls,
route to the tool-handling node (Phase 5–6).  If max iterations
exceeded, route to END.

```python
def route_after_executor(state: OrchestratorState) -> str:
    last = state["messages"][-1]
    if state["iteration"] >= max_iterations:
        return END
    if not last.tool_calls:
        return END
    return "tool_handler"
```

### Conditional edges

```python
graph.add_conditional_edges("executor", route_after_executor, {
    "tool_handler": "tool_handler",
    END: END,
})
graph.add_edge("tool_handler", "executor")
```

### Optional: planner node

For recipes that want explicit planning (plan-and-execute pattern), a
planner node can be added before the executor.  The planner LLM
generates a step-by-step plan stored in state; the executor follows
it.  This is recipe-configurable, not hardcoded.

### Verify

```python
# Send a multi-step task, observe the routing in LangGraph traces
result = await graph.ainvoke(state)
assert state["iteration"] > 1  # multiple executor turns happened
```

---

## Phase 5 — Internal tools via MCP

**Goal:** Connect MCP servers, load their tools, and let the executor
call them.  Internal tool calls are executed inside Switchyard — the
client never sees them.

### Files

| File | Change |
|------|--------|
| `strategy/orchestrator/langgraph.py` | MCP lifecycle, tool loading, tool handler node |

### MCP lifecycle

```python
async def _connect_mcp(self) -> list[BaseTool]:
    """Start MCP servers and load tools as LangChain BaseTool objects."""
    self._mcp_client = MultiServerMCPClient(...)
    await self._mcp_client.__aenter__()
    tools = await self._mcp_client.get_tools()
    self._internal_tool_names = {t.name for t in tools}
    return tools

async def _disconnect_mcp(self) -> None:
    if self._mcp_client:
        await self._mcp_client.__aexit__(None, None, None)
```

Called at server startup / shutdown (lifespan events in
`nemo_switchyard_server.py` or via the strategy's own init/cleanup).

### Tool handler node

Handles internal tool calls by executing them via MCP:

```python
def _make_tool_handler(internal_tools: dict[str, BaseTool]) -> Callable:
    async def tool_handler(state: OrchestratorState) -> dict:
        last = state["messages"][-1]
        tool_messages = []
        for tc in last.tool_calls:
            tool = internal_tools[tc["name"]]
            result = await tool.ainvoke(tc["args"])
            tool_messages.append(ToolMessage(
                content=str(result),
                tool_call_id=tc["id"],
            ))
        return {"messages": tool_messages}
    return tool_handler
```

### Bind tools to the executor LLM

```python
all_tool_schemas = internal_tools + client_tool_schemas
llm_with_tools = llm.bind_tools(all_tool_schemas)
```

The executor node uses `llm_with_tools` so the model sees both internal
and client tools in its function calling schema.

### Updated graph

```
START → executor ─┬─→ END                       (no tool_calls, or iter ≥ max)
                  │
                  └─→ tool_handler ─→ executor  (loop)
                         │
                         ├─ internal tool_calls → invoke inline
                         └─ external tool_calls → interrupt()
```

### Verify

```python
# Send a task requiring web search
result = await graph.ainvoke({
    "messages": [("user", "What is the weather in SF?")],
    "client_tools": [],
    "internal_tool_names": {"search", "fetch_content"},
    "iteration": 0,
})
# Executor should have called the DuckDuckGo MCP tool internally
```

---

## Phase 6 — External tool passthrough (interrupt / resume)

**Goal:** The key feature.  When the executor calls a client-defined
tool, `interrupt()` suspends the graph and Switchyard returns a
`tool_calls` response.  The next request resumes the graph with the
tool result.

### Files

| File | Change |
|------|--------|
| `strategy/orchestrator/langgraph.py` | Split tool handler, interrupt logic, resume path |

### Classifying tool calls

The tool handler inspects each tool call and routes it:

```python
async def tool_handler(state: OrchestratorState) -> dict:
    last = state["messages"][-1]
    internal_results = []
    external_calls = []

    for tc in last.tool_calls:
        if tc["name"] in state["internal_tool_names"]:
            result = await internal_tools[tc["name"]].ainvoke(tc["args"])
            internal_results.append(ToolMessage(
                content=str(result), tool_call_id=tc["id"],
            ))
        else:
            external_calls.append(tc)

    if external_calls:
        # Pause graph — return tool calls to client
        interrupt({"tool_calls": external_calls, "pending": internal_results})

    return {"messages": internal_results}
```

### Interrupt → HTTP response

In `aprocess()`, catch the interrupt and convert it:

```python
async def aprocess(self, ctx: ProxyContext, data: Any) -> Any:
    thread_id = self._thread_id_from_request(data)
    config = {"configurable": {"thread_id": thread_id}}

    if self._is_resume(data):
        # Client sent tool results — resume the suspended graph
        tool_results = self._extract_tool_results(data)
        result = await self._graph.ainvoke(
            Command(resume=tool_results), config=config,
        )
    else:
        state = self._build_initial_state(data)
        result = await self._graph.ainvoke(state, config=config)

    # Check if graph was interrupted (external tool call)
    snapshot = await self._graph.aget_state(config)
    if snapshot.next:  # graph is suspended, not finished
        interrupt_data = snapshot.tasks[0].interrupts[0].value
        return self._build_tool_calls_response(interrupt_data, data)

    return self._result_to_chat_completion(result, data)
```

### Thread ID derivation

The graph needs a stable thread ID to resume from the correct checkpoint.
Derive it from the conversation: hash of the first user message +
a counter, or a client-provided `x-request-id` header.

```python
def _thread_id_from_request(self, data: dict) -> str:
    messages = data.get("messages", [])
    # Hash first N messages for stability across tool-call round trips
    key = json.dumps(messages[:3], sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:16]
```

### Resume detection

A request is a resume if the last message is a `tool` role message
whose `tool_call_id` matches a pending interrupt:

```python
def _is_resume(self, data: dict) -> bool:
    messages = data.get("messages", [])
    return bool(messages) and messages[-1].get("role") == "tool"
```

### Checkpointer setup

```python
def _build_checkpointer(self):
    cfg = self._config.checkpointer
    if cfg.backend == "memory":
        from langgraph.checkpoint.memory import MemorySaver
        return MemorySaver()
    elif cfg.backend == "sqlite":
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        return AsyncSqliteSaver.from_conn_string(cfg.connection_string)
    elif cfg.backend == "postgres":
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        return AsyncPostgresSaver.from_conn_string(cfg.connection_string)
```

### Full execution flow

```
1.  Client POST {messages: ["Install nginx"], tools: [tmux_send_keys]}

2.  aprocess() → graph.ainvoke(initial_state, thread_id="abc123")
    executor → calls tmux_send_keys → tool_handler → interrupt()

3.  Graph suspended.  aprocess() reads snapshot, builds:
    ← ChatCompletion(tool_calls=[{name: "tmux_send_keys", ...}],
                     finish_reason="tool_calls")

4.  Client executes tool, sends:
    POST {messages: [..., tool_result], tools: [tmux_send_keys]}

5.  aprocess() detects resume → graph.ainvoke(Command(resume=...), thread_id="abc123")
    executor continues → route_after_executor → ... → END

6.  ← ChatCompletion(content="Done", finish_reason="stop")
```

### Verify

```python
# Round trip: request → tool_calls → resume → completion
resp1 = await strategy.aprocess(ctx, {
    "messages": [{"role": "user", "content": "run ls"}],
    "tools": [{"type": "function", "function": {"name": "shell", ...}}],
})
assert resp1.choices[0].finish_reason == "tool_calls"

resp2 = await strategy.aprocess(ctx, {
    "messages": [..., tool_call_msg, {"role": "tool", "content": "file1 file2"}],
    "tools": [{"type": "function", "function": {"name": "shell", ...}}],
})
assert resp2.choices[0].finish_reason == "stop"
```

---

## Phase 7 — Streaming

**Goal:** Support `stream: true`.  `aprocess()` returns an async
generator of `ChatCompletionChunk` objects, matching the existing
Agents SDK strategy's streaming contract.

### Files

| File | Change |
|------|--------|
| `strategy/orchestrator/langgraph.py` | `_astream()` method, streaming interrupt handling |

### Streaming path

```python
async def aprocess(self, ctx, data):
    if data.get("stream"):
        return self._astream(ctx, data)
    # ... non-streaming path unchanged ...

async def _astream(self, ctx, data):
    config = {"configurable": {"thread_id": thread_id}}

    async for event in self._graph.astream_events(state, config=config):
        if event["event"] == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            yield ChatCompletionChunk(...)  # delta with content token

    # After stream ends, check for interrupt
    snapshot = await self._graph.aget_state(config)
    if snapshot.next:
        interrupt_data = snapshot.tasks[0].interrupts[0].value
        yield self._build_tool_calls_chunk(interrupt_data)

    yield self._build_final_chunk(finish_reason="stop", usage=...)
```

### Streaming interrupt

When the graph interrupts mid-stream (external tool call), the stream
must emit a chunk with `tool_calls` delta and `finish_reason="tool_calls"`,
then end.  The client treats this the same as a non-streaming tool_calls
response — execute the tool, send results, get a new stream.

### Verify

```bash
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o", "stream": true, "messages": [...]}'
# → SSE stream of chunks, then [DONE]
```

---

## Phase 8 — Stats tracking

**Goal:** Per-model token attribution matching the existing
`OrchestratorStats` / `_StatsTrackingModel` API.  The
`/v1/routing/stats` endpoint works with the LangGraph strategy.

### Files

| File | Change |
|------|--------|
| `strategy/orchestrator/langgraph.py` | Stats callback, `get_routing_stats()`, `get_endpoint()` |

### Approach: LangGraph callback handler

LangGraph supports LangChain callbacks.  A custom callback handler
intercepts `on_llm_end` events and extracts token usage per model:

```python
class StatsCallbackHandler(AsyncCallbackHandler):
    def __init__(self, stats: OrchestratorStats, lock: asyncio.Lock):
        self._stats = stats
        self._lock = lock

    async def on_llm_end(self, response: LLMResult, **kwargs):
        model = kwargs.get("invocation_params", {}).get("model", "unknown")
        usage = response.llm_output.get("token_usage", {})
        async with self._lock:
            self._stats.record(model, usage["prompt_tokens"], usage["completion_tokens"])
```

Pass the callback when invoking the graph:

```python
result = await self._graph.ainvoke(state, config={
    "configurable": {"thread_id": thread_id},
    "callbacks": [self._stats_callback],
})
```

### Reuse existing types

`OrchestratorStats` and `_ModelStats` from the Agents SDK strategy are
pure data containers.  Extract them to a shared module
(`strategy/orchestrator/stats.py`) so both strategies can import them.

### Endpoint

```python
def get_endpoint(self):
    return RoutingStatsEndpoint(self)

def get_routing_stats(self) -> dict:
    return self._stats.snapshot()

def reset_routing_stats(self) -> None:
    self._stats.reset()
```

### Verify

```bash
# Make a few requests, then check stats
curl http://localhost:4000/v1/routing/stats
# → {"models": {"gpt-4o": {"requests": 3, "prompt_tokens": 150, ...}}}
```

---

## Phase 9 — Recipes + CLI integration

**Goal:** Users can select the LangGraph orchestrator via recipes and
the CLI.  Both strategies coexist — recipes pick which one to use.

### Files

| File | Change |
|------|--------|
| `config/orchestrator/recipes.py` | Add LangGraph recipe methods |
| `core/recipes.py` | `orchestrator_recipe()` supports `engine` param |
| `server/run_server.py` | `--engine` flag on `orchestrator` subcommand |
| `nemo_switchyard/__init__.py` | Export new strategy + config |

### Recipe factory methods

```python
class OrchestratorRecipeFactory:
    # ... existing Agents SDK recipes ...

    @staticmethod
    def tb2_langgraph(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        executor_model: str = "gpt-4o",
        mcp_servers: list[MCPServerSpec] | None = None,
        max_iterations: int = 25,
    ) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """TB2 with LangGraph orchestrator + MCP tools."""
        if mcp_servers is None:
            mcp_servers = [
                MCPServerSpec(name="web-search", command="uvx",
                              args=["duckduckgo-mcp-server"]),
                MCPServerSpec(name="fetch", command="uvx",
                              args=["mcp-server-fetch"]),
                MCPServerSpec(name="python-sandbox", command="uvx",
                              args=["mcp-python-exec-sandbox"]),
                MCPServerSpec(name="docker", command="uvx",
                              args=["mcp-server-docker"]),
            ]
        return NemoSwitchyardLangGraphOrchestratorStrategyConfig(
            nodes=[
                LangGraphNodeConfig(name="executor", model_id=executor_model),
            ],
            mcp_servers=mcp_servers,
            max_iterations=max_iterations,
            # ... orchestrator instructions, delegation guidance ...
        )

    @staticmethod
    def swe_bench_langgraph(...) -> NemoSwitchyardLangGraphOrchestratorStrategyConfig:
        """SWE-bench with LangGraph orchestrator + git MCP tools."""
        ...
```

### CLI integration

```bash
# New --engine flag (default: agents-sdk for backward compat)
nemo-switchyard-v1 orchestrator --preset tb2 --engine langgraph
nemo-switchyard-v1 orchestrator --preset swe_bench --engine langgraph

# Existing commands unchanged
nemo-switchyard-v1 orchestrator --preset tb2  # still uses Agents SDK
```

In `run_server.py`:

```python
parser.add_argument("--engine", choices=["agents-sdk", "langgraph"],
                    default="agents-sdk")
```

In `core/recipes.py`:

```python
@staticmethod
def orchestrator_recipe(
    *,
    engine: str = "agents-sdk",
    preset: str | None = None,
    config: ... = None,
    **kwargs,
) -> NemoSwitchyard:
    if engine == "langgraph":
        strategy_cls = NemoSwitchyardLangGraphOrchestratorStrategy
        # resolve config from preset or kwargs
    else:
        strategy_cls = NemoSwitchyardAgentsSdkOrchestratorStrategy
        # existing logic
```

### Exports

Add to `nemo_switchyard/__init__.py` `__all__`:

- `NemoSwitchyardLangGraphOrchestratorStrategy`
- `NemoSwitchyardLangGraphOrchestratorStrategyConfig`
- `LangGraphNodeConfig`
- `LangGraphCheckpointerConfig`

### Verify

```bash
nemo-switchyard-v1 orchestrator --preset tb2 --engine langgraph --port 4000
curl http://localhost:4000/v1/health  # → 200
curl -X POST http://localhost:4000/v1/chat/completions \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"hello"}]}'
# → ChatCompletion response
```

---

## Phase summary

| Phase | What it delivers | Depends on | Key risk |
|-------|-----------------|------------|----------|
| 1 | Dependencies + config | — | Version conflicts with existing deps |
| 2 | Minimal graph (single node, runs LLM) | 1 | LangChain ↔ OpenAI message format gaps |
| 3 | Strategy class (non-streaming `/v1/chat/completions`) | 2 | Request/response translation correctness |
| 4 | Multi-node graph with conditional-edge routing | 3 | Routing logic (when to stop looping) |
| 5 | Internal MCP tools (web search, git, etc.) | 4 | MCP server lifecycle + tool schema conversion |
| 6 | **External tool passthrough** (interrupt/resume) | 5 | Thread ID stability, checkpointer correctness |
| 7 | Streaming | 6 | Streaming interrupts, chunk format |
| 8 | Stats tracking | 3 | Callback timing for accurate token counts |
| 9 | Recipes + CLI | 6, 8 | Backward compat with existing orchestrator CLI |

Phases 1–3 produce a functional but basic LangGraph strategy.
Phase 6 is the main deliverable — external tool passthrough.
Phases 7–9 bring feature parity with the Agents SDK orchestrator.

## Open questions

1. **Thread ID stability** — hashing the first N messages works for
   simple flows but breaks if the client reorders or modifies earlier
   messages between round trips.  A client-provided `x-request-id` or
   `x-thread-id` header is more robust but requires client cooperation.

2. **Mixed tool calls** — if one LLM turn produces both internal and
   external tool calls, Phase 6 executes the internal ones and interrupts
   for the external ones.  The internal results are stashed in the
   interrupt payload and replayed on resume.  Edge case: what if the
   internal tool execution fails?  Should we still interrupt for the
   external call or error immediately?

3. **Checkpointer memory pressure** — the in-memory checkpointer grows
   unboundedly.  `ttl_seconds` config enables periodic cleanup, but the
   cleanup mechanism needs implementation (background task or LRU eviction).

4. **langchain-openai vs raw httpx** — `ChatOpenAI` wraps httpx and adds
   LangChain message types.  The existing strategy uses the OpenAI SDK
   directly.  If `ChatOpenAI` has limitations (e.g., missing model params,
   response format issues), we may need a custom `BaseChatModel` that
   wraps our own `LLMClientPool`.
