# LangGraph Orchestrator Strategy

Using LangGraph as an alternative orchestration engine for Switchyard,
solving the external tool passthrough limitation of the OpenAI Agents SDK.

See [orchestrator_harness.md](orchestrator_harness.md) for the broader
orchestrator design — MCP tool layer, centralized executor pattern, and
the Agents SDK implementation (Phase 1).

## Problem recap: external tool passthrough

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

LangGraph is a graph-based state machine framework for agent workflows.
Its `interrupt()` primitive solves the nested tool propagation problem
because the entire multi-agent workflow runs as **one graph execution**
— there are no nested Runner loops.  When `interrupt()` is called
anywhere in the graph (including inside a sub-graph tool node), a
special exception propagates through the **single runtime** and is
caught at the top.

| | OpenAI Agents SDK | LangGraph |
|---|---|---|
| **Execution** | Nested `Runner.run()` loops | Single graph runtime |
| **Control flow** | Implicit (LLM decides) | Explicit (graph edges, conditional routing) |
| **Interrupt propagation** | Single-level only | Any depth (sub-graphs, tool functions) |
| **Checkpointing** | Limited `RunState` | First-class (memory, SQLite, Postgres) |
| **State** | Conversation history | Arbitrary typed dict |

## How MCP integrates with LangGraph

MCP servers connect via `langchain-mcp-adapters`, which converts MCP
tool schemas into LangChain-compatible `BaseTool` objects.  These tools
are assigned to graph nodes and executed within Switchyard — the same
Python-native MCP servers from the earlier design (DuckDuckGo, Fetch,
Git, Python sandbox, Docker, Database).

```python
from langchain_mcp_adapters.client import MultiServerMCPClient

async with MultiServerMCPClient({
    "web-search": {"url": "http://localhost:8001/sse", "transport": "sse"},
    "git":        {"url": "http://localhost:8002/sse", "transport": "sse"},
}) as client:
    internal_tools = await client.get_tools()
```

MCP servers can use stdio transport (subprocesses, like the current
design) or HTTP/SSE transport (remote, for shared infrastructure).
The adapter handles both.

## Architecture: internal vs external tools

```
Client (Terminus-2, OpenClaw, any OpenAI-compatible agent)
│
│  POST /v1/chat/completions
│  {messages, tools: [tmux_send_keys, tmux_read_output, ...]}
│
▼
Switchyard — LangGraph orchestrator strategy
│
│  Graph: supervisor → planner → executor → (loop or END)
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

## Execution flow for a TB2 task

```
1.  Client POST {messages: ["Install nginx on port 8080"],
                  tools: [tmux_send_keys, tmux_read_output]}

2.  Graph starts → supervisor → planner node
    Planner LLM: "Step 1: install nginx, Step 2: edit config"

3.  Graph continues → executor node
    Executor LLM (with internal + external tools visible):
    "I need to run: apt-get install -y nginx"
    Calls tmux_send_keys("apt-get install -y nginx")

4.  interrupt() fires inside the tool proxy
    Graph execution SUSPENDS, state checkpointed

5.  Switchyard maps interrupt → HTTP response:
    ← {tool_calls: [{name: "tmux_send_keys", args: {...}}],
        finish_reason: "tool_calls"}

6.  Client executes tmux_send_keys locally (Docker container)
    Reads output: "Setting up nginx (1.24.0)..."

7.  Client POST {messages: [..., tool_call, tool_result],
                  tools: [tmux_send_keys, tmux_read_output]}

8.  Switchyard resumes graph with Command(resume=tool_result)
    Executor continues: "nginx installed, now edit config"
    Calls tmux_send_keys("sed -i 's/listen 80/listen 8080/' ...")

9.  Steps 4-8 repeat for each external tool call

10. Executor done → supervisor → END
    ← {content: "Nginx configured on port 8080",
        finish_reason: "stop"}
```

From the client's perspective, Switchyard looks like a regular LLM
endpoint that sometimes returns `tool_calls`.  The client has no
knowledge of the internal graph, planner/executor split, or MCP
servers.  The entire orchestration is transparent.

## Graph structure

The graph is static; the execution path is dynamic.  Client tools
are runtime data flowing through the state, not hardcoded:

```python
class OrchestratorState(TypedDict):
    messages: Annotated[list, add_messages]
    client_tools: list[dict]      # from the HTTP request, dynamic
    plan: str | None
    next: str

def executor_node(state: OrchestratorState):
    # Internal tools from MCP + external tools from client
    all_tools = internal_tools + state["client_tools"]
    response = llm.invoke(state["messages"], tools=all_tools)

    if response.tool_calls:
        for tc in response.tool_calls:
            if tc.name in internal_tool_names:
                # Execute internally via MCP
                result = execute_mcp_tool(tc)
            else:
                # External tool — pause and return to client
                result = interrupt({"tool_calls": [tc]})
        ...
```

## Dependencies

LangGraph adds:
- `langgraph>=0.3` — graph runtime, checkpointing
- `langchain-mcp-adapters>=0.1` — MCP-to-LangChain tool bridge
- `langchain-core` — base tool/message types (pulled in by adapters)

The existing MCP server packages (`duckduckgo-mcp-server`,
`mcp-server-git`, etc.) remain unchanged.

## Migration path

The LangGraph orchestrator would be a **new strategy**, not a
replacement for the existing Agents SDK orchestrator.  Both can
coexist:

- `NemoSwitchyardOrchestratorStrategy` — current, Agents SDK-based
- `NemoSwitchyardLangGraphOrchestratorStrategy` — new, LangGraph-based

Recipes select which strategy to use.  The external API is identical
— both expose `/v1/chat/completions` with the same request/response
format.  The difference is internal: the LangGraph strategy supports
external tool passthrough from any depth, while the Agents SDK
strategy requires client tools on the orchestrator only.

## Open questions

1. **Checkpointer for stateless HTTP** — the LangGraph strategy must
   map `interrupt()` / `Command(resume=...)` to the stateless chat
   completions protocol.  Option A: use an in-memory checkpointer keyed
   by a request-scoped thread ID derived from the conversation.
   Option B: encode the `RunState` in the response and reconstruct on
   the next request.  Option A is simpler; Option B is truly stateless
   but adds payload size.

2. **Stats tracking** — the current Agents SDK orchestrator uses
   `_StatsTrackingModel` wrappers for per-model token attribution.
   The LangGraph strategy needs an equivalent — likely via LangGraph's
   callback/hook system or a custom LLM wrapper.

3. **MCP transport choice** — the Agents SDK design uses stdio
   transport (subprocesses).  LangGraph via `langchain-mcp-adapters`
   supports both stdio and HTTP/SSE.  HTTP/SSE avoids subprocess
   management but requires running MCP servers as separate processes.
   Which transport to default to?

## Implementation plan (Phase 2)

| File | Change |
|------|--------|
| `pyproject.toml` | Add `langgraph>=0.3`, `langchain-mcp-adapters>=0.1` |
| `strategy/langgraph_orchestrator.py` | New strategy: LangGraph graph with supervisor/planner/executor nodes |
| `config/langgraph_orchestrator.py` | Config dataclass: graph structure, MCP servers, checkpointer settings |
| `config/orchestrator_recipes.py` | Add LangGraph-based recipes alongside existing Agents SDK recipes |

Adds external tool passthrough via `interrupt()`.  Clients see the
same OpenAI-compatible API — the only difference is that tool calls
from any depth in the graph propagate back to the client correctly.

Both strategies coexist.  The Agents SDK orchestrator remains the
default for simple delegation scenarios.  The LangGraph orchestrator
is used when external tool passthrough is required (TB2 with terminal
access, SWE-bench with client-side file editing).
