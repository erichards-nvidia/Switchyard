# Orchestrator Harness: Tool-Equipped Specialist Agents

Extending the orchestrator strategy to support specialist agents with
**real tools** — web search, git analysis, code execution — that work
with **any model backend** (Qwen, Nemotron, Llama, GPT, etc.).

## Background

The orchestrator strategy (`NemoSwitchyardOrchestratorStrategy`) wraps the
OpenAI Agents SDK.  Today, each specialist is a pure LLM: a
`ModelDescriptor` produces an `OpenAIChatCompletionsModel`, the SDK wraps
it in an `Agent`, and `Agent.as_tool()` exposes it to the orchestrator.

```
Orchestrator (Chat Completions)
├── quick_tasks  → Agent(model=Nemotron)  → .as_tool()
├── planner      → Agent(model=GPT-5.2)   → .as_tool()
└── reviewer     → Agent(model=GPT-5.2)   → .as_tool()
```

This works well for delegation, but specialists have no capabilities beyond
the LLM itself — no web access, no code execution, no external data.

## Design choice: MCP as the tool layer

The Agents SDK offers two mechanisms for giving agents tools:

| Mechanism | Execution | Model requirement | Our own code? |
|-----------|-----------|-------------------|---------------|
| **OpenAI hosted tools** (`WebSearchTool`, `CodeInterpreterTool`, etc.) | Server-side at OpenAI | Responses API → **OpenAI models only** | None |
| **MCP servers** (`MCPServerStdio`, `MCPServerStreamableHttp`, etc.) | Local process or remote HTTP | Chat Completions function calling → **any model** | None |

We choose **MCP** as the primary tool layer because:

1. **Model-agnostic** — works with Qwen, Nemotron, Llama, or any model
   that supports function calling via Chat Completions.  No Responses API
   dependency.
2. **No custom tool code** — we don't write a web searcher, file explorer,
   or code runner.  We plug in well-maintained open source MCP servers.
3. **Standard protocol** — MCP (Model Context Protocol) is an open
   standard with broad industry adoption.
4. **SDK support is built-in** — the Agents SDK already has
   `MCPServerStdio`, `MCPServerStreamableHttp`, `MCPServerSse`, and
   `MCPServerManager` with tool filtering, caching, approval flows, and
   tracing.

## Design choice: centralized executor, not distributed specialists

Two competing patterns exist for tool-equipped agents:

| | Centralized executor | Distributed specialists |
|---|---|---|
| **Structure** | One agent with all MCP servers attached | Many agents, each with one MCP server |
| **Tool count per agent** | ~15–20 (all servers combined) | 2–4 per specialist |
| **Context** | Full conversation context preserved | Orchestrator must re-describe the task to each specialist |
| **Coordination overhead** | None | Orchestrator↔specialist round trip per delegation |
| **Tool selection** | Model picks from full toolset | Orchestrator picks the right specialist, then specialist picks tool |

We choose the **centralized executor** pattern.

### Why centralized wins here

**1. Our tool count is small.**  The 6 MCP servers we identified expose
~15–20 tools total.  Research shows tool selection accuracy stays high
below ~25–30 tools (TaskBench/NeurIPS 2024: 96% accuracy at 1 tool,
degrades to 39% at 6, but that's 6 *semantically confusable* tools —
our tools are categorically distinct: search vs git vs execute vs docker).
The degradation threshold that matters is ~83–91 tools (2026 phase
transition study).  We're nowhere near that.

**2. No information loss.**  When the orchestrator delegates to a
specialist via `Agent.as_tool()`, the specialist sees *only* the text
the orchestrator passes — no conversation history, no system prompt, no
prior context.  The orchestrator must re-describe everything.  This is
the single biggest source of errors in our existing orchestrator recipes.
A centralized executor sees the full context natively.

**3. Sequential reasoning dominates our workloads.**  Google/MIT's late
2025 study across 180 agent configurations found that multi-agent
variants degrade performance by 39–70% on sequential reasoning tasks.
TB2 and SWE-bench tasks are fundamentally sequential: read → understand
→ plan → act → verify.  Distributing this across specialists fragments
the reasoning chain.

**4. Multi-agent SWE-bench wins come from best-of-N, not specialization.**
The top multi-agent results (Verdent AI 76.1%, Agyn 72.2%) achieve their
edge through parallel diverse *attempts* with majority voting — running
the same task N times with different strategies and picking the best
result.  This is a cost-scaling strategy, not an architectural one.  We
can do best-of-N at the switchyard level (multiple `Runner.run` calls)
without distributed specialists.  Specialization-based multi-agent
architectures do not show the same advantage.

**5. Lower latency.**  Each specialist delegation adds a round trip:
orchestrator LLM call → serialize task → specialist LLM call → deserialize
result.  With centralized execution, the model calls MCP tools directly
in its own execution loop — one fewer LLM call per tool use.

### When to reconsider

Distributed specialists become worthwhile when:
- Tool count exceeds ~30 and semantic overlap causes confusion
- The backing model is weaker and struggles with tool selection from the
  full set (splitting tools across specialists simplifies each agent's job)
- Tools require conflicting system prompts or personas

The `ToolAgentDescriptor` config supports both patterns — a recipe can
declare one centralized executor or many focused specialists.

## MCP server ecosystem

We prefer **Python-native** MCP servers (installable via `pip`/`uv`,
launched via `uvx`) to keep the entire stack in Python.  No Node.js or
`npx` required.

### Python-native servers (recommended)

All installable via `pip install` or `uv pip install`.  Launched via
`uvx <package>` — a single command, no global install needed.

| Server | PyPI package | Capability | API key? | Downloads/month |
|--------|-------------|-----------|----------|-----------------|
| **DuckDuckGo Search** | `duckduckgo-mcp-server` | Web search + content fetch via DuckDuckGo | **No** | 61k |
| **Fetch** | `mcp-server-fetch` | Fetch & extract any web page to markdown | No | 698k |
| **Git** | `mcp-server-git` | Git log, diff, blame, show, branch, status | No | official |
| **Python Sandbox** | `mcp-python-exec-sandbox` | Sandboxed Python execution (Docker/bubblewrap) | No | — |
| **Docker** | `mcp-server-docker` | Container inspect, compose, debug, volumes | No | 693 stars |
| **Database** | `database-mcp-server` | SQLite / PostgreSQL / MySQL queries + schema | No | — |

**`duckduckgo-mcp-server`** (983 stars) — the recommended default for web
search.  Zero API keys, DuckDuckGo-backed, provides `search` (web search
with rate limiting) and `fetch_content` (extract page text).  Python
3.10+.

**`mcp-server-fetch`** (698k downloads/month) — official MCP reference
server for web content extraction.  Fetches any URL, converts HTML to
clean markdown.  Python 3.10+.

**`mcp-server-git`** (official, maintained by Anthropic) — the most
impactful server for SWE-bench.  Provides `git_log`, `git_diff`,
`git_blame`, `git_show`, `git_status`, `git_add`, `git_commit`,
`git_create_branch`, `git_checkout`.  Understanding commit history and
blame tells you *why* code is the way it is — the key to fixing
regressions.  Python 3.10+.

**`mcp-python-exec-sandbox`** — sandboxed Python code execution.  Each
script runs in an ephemeral isolated environment:
- **Docker** on macOS — spins up a container per execution
- **bubblewrap** on Linux — OS-level namespace isolation, no Docker needed
- Dependencies declared inline (PEP 723) and resolved via `uv` per
  execution — zero host pollution
- Provides `execute_python`, `check_environment`, `validate_script` tools
- Python 3.13+ for the server process; scripts can target 3.13–3.15

**`mcp-server-docker`** (693 stars) — Docker container management for
TB2 systems tasks.  Inspect running containers, manage compose stacks,
debug networking, handle volumes.  Useful for any task involving
containerized services.

**`database-mcp-server`** — multi-database MCP server supporting SQLite,
PostgreSQL, and MySQL.  Read-only by default with parameterized queries,
query timeouts, and row limits.  Useful for TB2 database administration
tasks and SWE-bench issues involving database-backed applications.

### Reference servers (npm, optional)

If Node.js is available, the official `modelcontextprotocol/servers` repo
provides additional servers via `npx`:

| Server | Package | Capability | API key? |
|--------|---------|-----------|----------|
| **Brave Search** | `@modelcontextprotocol/server-brave-search` | Web search via Brave | Yes (free tier) |
| **Filesystem** | `@modelcontextprotocol/server-filesystem` | Read/write/search files in a directory | No |
| **Memory** | `@modelcontextprotocol/server-memory` | Persistent knowledge graph | No |

## How MCP integrates with the Agents SDK

The SDK's `Agent` accepts an `mcp_servers` parameter.  When the agent
runs, the SDK calls `list_tools()` on each MCP server, converts the MCP
tool schemas to Chat Completions function definitions, and handles the
tool-call loop automatically.

```python
from agents import Agent, OpenAIChatCompletionsModel
from agents.mcp import MCPServerStdio

async with MCPServerStdio(
    name="web-search",
    params={"command": "uvx", "args": ["duckduckgo-mcp-server"]},
    cache_tools_list=True,
) as search_server:
    specialist = Agent(
        name="web_researcher",
        model=OpenAIChatCompletionsModel(
            model="qwen-72b",
            openai_client=nim_client,
        ),
        instructions="Search the web to answer questions. Cite sources.",
        mcp_servers=[search_server],
    )
```

This works because:
- The SDK discovers tools from the MCP server via `list_tools()`
- Tool schemas are converted to Chat Completions function definitions
- The model emits function calls; the SDK routes them to the MCP server
- Results are fed back to the model — standard function calling loop
- **No Responses API required**

## Architecture

```
Orchestrator (Chat Completions, any model)
│
│  Pure LLM specialists (existing)
├── quick_tasks    → Agent(model=Nemotron)                      → .as_tool()
├── planner        → Agent(model=GPT-5.2)                       → .as_tool()
│
│  Centralized tool executor (new)
└── toolbox        → Agent(model=Qwen, mcp=[all servers])       → .as_tool()
                     search + fetch + git + python-sandbox
                     + docker + database

        ┌──────────────────────────────────────────────────────┐
        │              MCP Server Layer (all Python-native)     │
        │                                                       │
        │  uvx duckduckgo-mcp-server      → web search          │
        │  uvx mcp-server-fetch           → page extraction     │
        │  uvx mcp-server-git             → repo history/diffs  │
        │  uvx mcp-python-exec-sandbox    → sandboxed Python    │
        │  uvx mcp-server-docker          → container mgmt      │
        │  uvx database-mcp-server        → SQL queries          │
        └──────────────────────────────────────────────────────┘
```

A single toolbox executor has all MCP servers attached.  The orchestrator
delegates tasks that need tool access to it.  The executor sees the full
context the orchestrator passes, picks the right tool(s) from its ~15–20
available functions, and returns the result.

## Implementation plan

Four changes, each building on the last:

1. New `ToolAgentDescriptor` config dataclass
2. Builder loop + MCP lifecycle in the strategy
3. `OrchestratorRoles` factory methods for centralized executors
4. Recipe integration

### Step 1 — `ToolAgentDescriptor` config

In `config/orchestrator.py`:

```python
@dataclass
class MCPServerSpec:
    """Describes an MCP server to attach to a specialist agent.

    Supports stdio (local subprocess) and HTTP (remote) transports.
    """

    name: str
    transport: str = "stdio"  # "stdio" | "streamable_http" | "sse"

    # stdio transport
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None

    # HTTP transports
    url: str | None = None
    headers: dict[str, str] | None = None

    cache_tools_list: bool = True
    tool_filter: list[str] | None = None  # allowed tool names, None = all


@dataclass
class ToolAgentDescriptor:
    """Describes a specialist agent with MCP tools.

    Unlike ModelDescriptor (which wraps a bare LLM), this creates an Agent
    with MCP servers attached.  Works with any model backend.
    """

    model_id: str
    tool_name: str
    description: str
    mcp_servers: list[MCPServerSpec] = field(default_factory=list)
    instructions: str | None = None
    config: ModelConfig = field(default_factory=ModelConfig)

```

Add to `NemoSwitchyardOrchestratorStrategyConfig`:

```python
@dataclass
class NemoSwitchyardOrchestratorStrategyConfig:
    # ... existing fields ...
    tool_agents: list[ToolAgentDescriptor] = field(default_factory=list)
```

### Step 2 — Builder loop + MCP lifecycle in the strategy

In `NemoSwitchyardOrchestratorStrategy.__init__`, after the existing
`ModelDescriptor` loop:

```python
from agents.mcp import MCPServerStdio, MCPServerStreamableHttp, MCPServerSse

self._mcp_servers: list[Any] = []  # track for lifecycle management

for spec in config.tool_agents:
    mcp_servers = _build_mcp_servers(spec)
    self._mcp_servers.extend(mcp_servers)

    sdk_model = spec.to_sdk_model()  # reuse ModelDescriptor pattern
    tracked_model = _StatsTrackingModel(
        sdk_model, spec.model_id, self._stats, self._stats_lock,
    )

    agent_kwargs: dict[str, Any] = {
        "name": spec.tool_name,
        "model": tracked_model,
        "instructions": (
            spec.instructions
            or config.default_specialist_instructions
            or _DEFAULT_SPECIALIST_INSTRUCTIONS
        ),
    }

    if mcp_servers:
        agent_kwargs["mcp_servers"] = mcp_servers

    specialist = Agent(**agent_kwargs)
    tools.append(specialist.as_tool(
        tool_name=spec.tool_name,
        tool_description=spec.description,
    ))
```

Helper:

```python
def _build_mcp_servers(spec: ToolAgentDescriptor) -> list:
    """Build MCP server instances from a ToolAgentDescriptor."""
    from agents.mcp import (
        MCPServerSse,
        MCPServerStdio,
        MCPServerStreamableHttp,
        create_static_tool_filter,
    )

    servers = []
    for mcp in spec.mcp_servers:
        tool_filter = None
        if mcp.tool_filter:
            tool_filter = create_static_tool_filter(
                allowed_tool_names=mcp.tool_filter,
            )

        if mcp.transport == "stdio":
            servers.append(MCPServerStdio(
                name=mcp.name,
                params={
                    "command": mcp.command,
                    "args": mcp.args,
                    **({"env": mcp.env} if mcp.env else {}),
                },
                cache_tools_list=mcp.cache_tools_list,
                tool_filter=tool_filter,
            ))
        elif mcp.transport == "streamable_http":
            servers.append(MCPServerStreamableHttp(
                name=mcp.name,
                params={
                    "url": mcp.url,
                    **({"headers": mcp.headers} if mcp.headers else {}),
                },
                cache_tools_list=mcp.cache_tools_list,
                tool_filter=tool_filter,
            ))
        elif mcp.transport == "sse":
            servers.append(MCPServerSse(
                name=mcp.name,
                params={
                    "url": mcp.url,
                    **({"headers": mcp.headers} if mcp.headers else {}),
                },
                cache_tools_list=mcp.cache_tools_list,
                tool_filter=tool_filter,
            ))
        else:
            raise ValueError(f"Unknown MCP transport: {mcp.transport!r}")

    return servers
```

MCP lifecycle — servers need `connect()` / `cleanup()`:

```python
async def _connect_mcp_servers(self) -> None:
    """Connect all MCP servers.  Called once at startup."""
    for server in self._mcp_servers:
        await server.connect()

async def _cleanup_mcp_servers(self) -> None:
    """Shut down all MCP servers."""
    for server in self._mcp_servers:
        try:
            await server.cleanup()
        except Exception:
            logger.debug("MCP server cleanup failed", exc_info=True)
```

The server startup code (`run_server.py` or `run_orchestrator_server.py`)
should call `_connect_mcp_servers()` at startup and
`_cleanup_mcp_servers()` at shutdown.

### Step 3 — `OrchestratorRoles` factory methods

Each factory returns a single `ToolAgentDescriptor` with *all* relevant
MCP servers attached — the centralized executor pattern.

In `config/orchestrator_recipes.py`:

```python
class OrchestratorRoles:

    # ... existing pure-LLM roles (quick_tasks, planner, reviewer, etc.) ...

    @staticmethod
    def tb2_toolbox(
        model_id: str = "gpt-4o",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 32_000,
        sandbox_backend: str | None = None,
    ) -> ToolAgentDescriptor:
        """Centralized executor for TB2 — all systems tools in one agent.

        MCP servers: web search, page fetch, Python sandbox, Docker,
        database.  The single agent picks the right tool for each
        subtask without orchestrator re-description overhead.
        """
        sandbox_args = ["mcp-python-exec-sandbox"]
        if sandbox_backend:
            sandbox_args.extend(["--sandbox-backend", sandbox_backend])

        return ToolAgentDescriptor(
            model_id=model_id,
            tool_name="toolbox",
            description=(
                "A tool-equipped executor for systems tasks.  Has "
                "access to web search, page fetching, Python code "
                "execution (sandboxed), Docker container management, "
                "and database queries.  Delegate any task that needs "
                "real tool access — looking up docs, running code, "
                "inspecting containers, querying databases."
            ),
            mcp_servers=[
                MCPServerSpec(
                    name="web-search", command="uvx",
                    args=["duckduckgo-mcp-server"],
                ),
                MCPServerSpec(
                    name="fetch", command="uvx",
                    args=["mcp-server-fetch"],
                ),
                MCPServerSpec(
                    name="python-sandbox", command="uvx",
                    args=sandbox_args,
                ),
                MCPServerSpec(
                    name="docker", command="uvx",
                    args=["mcp-server-docker"],
                ),
                MCPServerSpec(
                    name="database", command="uvx",
                    args=["database-mcp-server"],
                ),
            ],
            instructions=(
                "You are a tool-equipped executor.  You have access "
                "to web search, page fetching, sandboxed Python "
                "execution, Docker management, and database queries.  "
                "Pick the right tool for the job.  Be precise and "
                "return actionable results."
            ),
            config=ModelConfig(
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def swe_bench_toolbox(
        model_id: str = "gpt-4o",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 32_000,
        repo_path: str = ".",
        sandbox_backend: str | None = None,
    ) -> ToolAgentDescriptor:
        """Centralized executor for SWE-bench — all code repair tools in one agent.

        MCP servers: git, web search, page fetch, Python sandbox.
        Git analysis is the biggest unlock — understanding commit
        history and blame reveals original intent.
        """
        sandbox_args = ["mcp-python-exec-sandbox"]
        if sandbox_backend:
            sandbox_args.extend(["--sandbox-backend", sandbox_backend])

        return ToolAgentDescriptor(
            model_id=model_id,
            tool_name="toolbox",
            description=(
                "A tool-equipped executor for code repair tasks.  Has "
                "access to Git repository analysis (log, diff, blame, "
                "show), web search, page fetching, and Python code "
                "execution (sandboxed).  Delegate any task that needs "
                "tool access — tracing regressions, looking up docs, "
                "testing fixes."
            ),
            mcp_servers=[
                MCPServerSpec(
                    name="git", command="uvx",
                    args=["mcp-server-git", "--repository", repo_path],
                ),
                MCPServerSpec(
                    name="web-search", command="uvx",
                    args=["duckduckgo-mcp-server"],
                ),
                MCPServerSpec(
                    name="fetch", command="uvx",
                    args=["mcp-server-fetch"],
                ),
                MCPServerSpec(
                    name="python-sandbox", command="uvx",
                    args=sandbox_args,
                ),
            ],
            instructions=(
                "You are a tool-equipped executor for code repair.  "
                "You have access to Git analysis (log, diff, blame, "
                "show), web search, page fetching, and sandboxed "
                "Python execution.  When investigating a bug, use "
                "git_log and git_blame to understand history, web "
                "search to look up library docs, and the Python "
                "sandbox to test fixes.  Be precise and return "
                "actionable results."
            ),
            config=ModelConfig(
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )
```

### Step 4 — Recipe integration

```python
class OrchestratorRecipeFactory:

    @staticmethod
    def tb2_with_tools(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        orchestrator_model: str = "openai/openai/gpt-5.2",
        tool_model: str = "gpt-4o",
        specialists: list[ModelDescriptor] | None = None,
        tool_agents: list[ToolAgentDescriptor] | None = None,
        max_delegation_depth: int = 5,
        orchestrator_reasoning_effort: str | None = "medium",
    ) -> NemoSwitchyardOrchestratorStrategyConfig:
        """TerminalBench 2.0 with centralized tool executor."""
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [OrchestratorRoles.quick_tasks(backend=backend)]
        if tool_agents is None:
            tool_agents = [
                OrchestratorRoles.tb2_toolbox(tool_model, backend=backend),
            ]

        return NemoSwitchyardOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            tool_agents=tool_agents,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            orchestrator_reasoning_effort=orchestrator_reasoning_effort,
            # ... delegation guidance, specialist instructions ...
        )

    @staticmethod
    def swe_bench_with_tools(
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        orchestrator_model: str = "openai/openai/gpt-5.2",
        tool_model: str = "gpt-4o",
        repo_path: str = ".",
        specialists: list[ModelDescriptor] | None = None,
        tool_agents: list[ToolAgentDescriptor] | None = None,
        max_delegation_depth: int = 5,
        orchestrator_reasoning_effort: str | None = "medium",
    ) -> NemoSwitchyardOrchestratorStrategyConfig:
        """SWE-bench with centralized tool executor."""
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [OrchestratorRoles.quick_edits(backend=backend)]
        if tool_agents is None:
            tool_agents = [
                OrchestratorRoles.swe_bench_toolbox(
                    tool_model, backend=backend, repo_path=repo_path,
                ),
            ]

        return NemoSwitchyardOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=specialists,
            tool_agents=tool_agents,
            orchestrator_api_key=api_key,
            orchestrator_base_url=api_base,
            max_delegation_depth=max_delegation_depth,
            orchestrator_reasoning_effort=orchestrator_reasoning_effort,
            # ... delegation guidance, specialist instructions ...
        )
```

## Stats tracking

MCP-based specialists still use `OpenAIChatCompletionsModel`, so the
existing `_StatsTrackingModel` wrapper works unchanged — per-model token
attribution tracks the LLM calls.  MCP tool execution time is not
currently tracked but could be added via SDK `RunHooks` or MCP server
tracing.

## Delegation guidance updates

With a centralized toolbox executor, the orchestrator's delegation
guidance is simpler — one tool to describe instead of five:

```
You have a `toolbox` tool — an executor with access to web search,
page fetching, Git analysis, Python code execution, Docker management,
and database queries.

Delegate to `toolbox` when:
- The task needs current information (docs, error messages, changelogs)
- You need to understand repository history (diffs, blame, commits)
- You want to verify code by running it
- The task involves Docker containers or databases
- You need any real tool access beyond pure reasoning

Handle yourself when:
- The task is pure reasoning, planning, or text generation
- You can answer confidently from your training data
- The task is trivial follow-up that doesn't need tools

Include complete context in your delegation — the toolbox has no
access to conversation history.
```

## Dependencies

The MCP protocol plumbing is already present — `openai-agents>=0.13.0`
depends on `mcp>=1.19.0`.  The only new dependencies are the MCP server
packages (the actual tools).  Add them as an optional extra in
`pyproject.toml`:

```toml
[project.optional-dependencies]
mcp-tools = [
    "duckduckgo-mcp-server>=0.1.2",
    "mcp-server-fetch>=2025.1.17",
    "mcp-server-git>=2026.1.14",
    "mcp-python-exec-sandbox>=0.1.8",
    "mcp-server-docker>=0.1.0",
    "database-mcp-server",
]
```

Install via `uv sync --extra mcp-tools`.  MCP servers are launched at
runtime via `uvx <package>` — `uvx` resolves and runs the package in an
isolated environment, so a global install is not strictly required, but
having them in the venv avoids cold-start latency on first launch.

## External tool passthrough: the Agents SDK limitation

### The problem

Switchyard exposes an OpenAI-compatible chat completions endpoint.  Clients
(Terminus-2, OpenClaw, Claude Code) send `tools` in the request — terminal
access, file I/O, or any capability the client owns.  The orchestrator
must be able to **invoke those client-defined tools** and return them as
proper `tool_calls` responses so the client can execute them locally.

This creates two classes of tools:

| | Internal tools | External tools (client-defined) |
|---|---|---|
| **Defined by** | Orchestrator config (specialists, MCP servers) | Client request `tools` field |
| **Executed by** | Switchyard (inside the strategy) | Client (Terminus-2, OpenClaw, etc.) |
| **Lifecycle** | Fixed at construction time | Per-request, arbitrary |

When a sub-agent needs an external tool, the call must propagate back
through the HTTP boundary as a `tool_calls` response.

### Why the OpenAI Agents SDK can't do this

The SDK's `Runner.run()` manages a tool execution loop: the LLM emits
tool calls, the Runner executes them, feeds results back, and loops.
This works when the Runner owns all tools.

The SDK does have a pause/resume mechanism (`needs_approval` +
`RunState`), which works for **single-level** execution — the Runner
pauses, you approve/reject, it resumes.

The problem is **nested Runners**.  When the orchestrator delegates to
a specialist via `Agent.as_tool()`, the SDK runs a **nested**
`Runner.run()` for that specialist.  If the specialist wants to call
a client tool:

```
Client ← HTTP → Orchestrator Runner.run()
                      │
                      │ tool_call: specialist.as_tool()
                      ▼
                 Specialist Runner.run()  (nested)
                      │
                      │ tool_call: client tool  ← wants terminal access
                      ▼
                      ??? trapped inside the nested Runner
                      The interrupt cannot propagate up through
                      the as_tool() wrapper to the outer Runner
                      or back to the HTTP response.
```

The `as_tool()` wrapper waits for the inner Runner to complete.  An
interruption inside the inner Runner doesn't bubble up to the outer
one — it's trapped.  There is no mechanism in the SDK to propagate
interruptions across nested Runner boundaries.

### Workaround: client tools on the orchestrator only

Within the current SDK, external tools can only be registered on the
**orchestrator agent itself**, not on sub-agents.  The orchestrator
mediates: specialists generate text recommendations, and the
orchestrator acts on them by calling client tools directly.

This works but constrains the architecture — specialists cannot
directly use client tools.  If a specialist's analysis suggests
running a terminal command, it must say so in text, and the
orchestrator must interpret that and issue the tool call in its
next turn.

### The deeper issue: agent-as-application vs agent-as-service

The SDK was designed for the **agent-as-application** pattern: the
agent IS the client, it owns all tools, everything runs in one
process.  Switchyard uses the **agent-as-service** pattern: the
orchestrator sits behind an API, serves external clients that own
their own tools, and must speak the standard `tool_calls` protocol
back to them.  This is a fundamentally different execution model
that the SDK's nested Runner architecture doesn't support.

## Proposed: LangGraph as the orchestration engine

### Why LangGraph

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

### How MCP integrates with LangGraph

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

### Architecture: internal vs external tools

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

### Execution flow for a TB2 task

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

### Graph structure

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

### Dependencies

LangGraph adds:
- `langgraph>=0.3` — graph runtime, checkpointing
- `langchain-mcp-adapters>=0.1` — MCP-to-LangChain tool bridge
- `langchain-core` — base tool/message types (pulled in by adapters)

The existing MCP server packages (`duckduckgo-mcp-server`,
`mcp-server-git`, etc.) remain unchanged.

### Migration path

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

## Considered and deferred: OpenHands tools

We evaluated integrating OpenHands' tool libraries (`openhands-tools`,
formerly `openhands-aci`) or the full OpenHands agent (`openhands-sdk`).

**Why not their tools:**  The outer agent framework (Harbor for TB2,
Claude Code for SWE-bench) already provides shell execution and file
editing.  Our orchestrator augments with *additional* capabilities
(search, git, sandbox) — it doesn't need to reimplement the base coding
tools.  The one genuine gap is OpenHands' **Tree-sitter linter** that
validates edits before committing (prevents wasted debugging loops).
If this proves valuable, we can add a lightweight `@function_tool`
or MCP server for tree-sitter linting without taking on the full
`openhands-tools` dependency (Python 3.12+, tree-sitter grammars,
flake8).

**Why not their agent:**  `openhands-sdk` depends on LiteLLM (which
this project explicitly removed), brings a heavy dependency surface
(Docker workspace, agent server), and is a black box to our
orchestrator — no visibility into token usage via `_StatsTrackingModel`,
no control over reasoning effort or model selection through
`LLMClientPool`.

If we ever want OpenHands as the outer agent runtime (instead of Harbor),
that's a separate decision at the deployment layer, not a library
dependency.

## Open questions

1. **MCP server process management** — stdio servers are subprocesses.
   Should they be managed by the strategy (current plan), by the server
   startup code, or by an `MCPServerManager`?

2. **Latency** — MCP tool calls add round trips.  Should we expose
   timeout config on `MCPServerSpec`?  The SDK already supports
   `client_session_timeout_seconds` on HTTP transports.

3. **Docker requirement** — `mcp-python-exec-sandbox` needs Docker on
   macOS or bubblewrap on Linux.  Should we document this as a
   prerequisite, or make the sandbox optional?

4. **Scaling past 30 tools** — if future MCP servers push the tool
   count past ~30, revisit the centralized decision and consider
   splitting into 2–3 domain-specific executors.

5. **LangGraph checkpointer for stateless HTTP** — the LangGraph
   strategy must map `interrupt()` / `Command(resume=...)` to the
   stateless chat completions protocol.  Option A: use an in-memory
   checkpointer keyed by a request-scoped thread ID derived from the
   conversation.  Option B: encode the `RunState` in the response and
   reconstruct on the next request.  Option A is simpler; Option B
   is truly stateless but adds payload size.

6. **LangGraph + stats tracking** — the current Agents SDK orchestrator
   uses `_StatsTrackingModel` wrappers for per-model token attribution.
   The LangGraph strategy needs an equivalent — likely via LangGraph's
   callback/hook system or a custom LLM wrapper.

7. **MCP transport choice** — the Agents SDK design uses stdio
   transport (subprocesses).  LangGraph via `langchain-mcp-adapters`
   supports both stdio and HTTP/SSE.  HTTP/SSE avoids subprocess
   management but requires running MCP servers as separate processes.
   Which transport to default to?

## Summary

### Phase 1: MCP tool layer (Agents SDK)

| File | Change |
|------|--------|
| `pyproject.toml` | Add `mcp-tools` optional extra (6 packages) |
| `config/orchestrator.py` | Add `MCPServerSpec`, `ToolAgentDescriptor`, add `tool_agents` field to config |
| `strategy/orchestrator.py` | Add `_build_mcp_servers()`, builder loop, MCP lifecycle |
| `config/orchestrator_recipes.py` | Add `tb2_toolbox()`, `swe_bench_toolbox()` to `OrchestratorRoles` |
| `config/orchestrator_recipes.py` | Add `tb2_with_tools`, `swe_bench_with_tools` to `OrchestratorRecipeFactory` |

Adds internal MCP tools to the existing Agents SDK orchestrator.
Client tools live on the orchestrator agent only (SDK limitation).

### Phase 2: LangGraph orchestrator strategy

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
