# Orchestrator Harness: Tool-Equipped Specialist Agents

Extending the orchestrator strategy to support specialist agents with
**real tools** — web search, file operations, code execution — that work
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
| **Git** | `@modelcontextprotocol/server-git` | Git log, diff, blame, branch ops | No |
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
├── quick_tasks     → Agent(model=Nemotron)                            → .as_tool()
├── planner         → Agent(model=GPT-5.2)                            → .as_tool()
│
│  MCP-equipped specialists (new)
├── web_researcher  → Agent(model=Qwen, mcp=[search, fetch])          → .as_tool()
├── git_analyst     → Agent(model=Qwen, mcp=[git])                    → .as_tool()
├── code_runner     → Agent(model=Qwen, mcp=[python-sandbox])         → .as_tool()
├── docker_ops      → Agent(model=Qwen, mcp=[docker])                 → .as_tool()
└── db_analyst      → Agent(model=Qwen, mcp=[database])               → .as_tool()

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

The MCP servers are managed as async context managers.  They start when the
strategy initializes and shut down when it's torn down.

## Implementation plan

Four changes, each building on the last:

1. New `ToolAgentDescriptor` config dataclass
2. Builder loop + MCP lifecycle in the strategy
3. `OrchestratorRoles` factory methods for tool-equipped roles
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

Helpers:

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

In `config/orchestrator_recipes.py`:

```python
class OrchestratorRoles:

    # ... existing roles (quick_tasks, planner, reviewer, etc.) ...

    @staticmethod
    def web_researcher(
        model_id: str = "gpt-4o",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 16_000,
    ) -> ToolAgentDescriptor:
        """Web research specialist — searches the web via MCP.

        Uses duckduckgo-mcp-server (983 stars, zero API keys, Python-native)
        for search and mcp-server-fetch for full page extraction.
        """
        return ToolAgentDescriptor(
            model_id=model_id,
            tool_name="web_search",
            description=(
                "Search the web for current information: documentation, "
                "API references, release notes, news, Stack Overflow "
                "answers, and any publicly available data.  Use when "
                "the task requires information beyond the model's "
                "training data."
            ),
            mcp_servers=[
                MCPServerSpec(
                    name="web-search",
                    transport="stdio",
                    command="uvx",
                    args=["duckduckgo-mcp-server"],
                ),
                MCPServerSpec(
                    name="fetch",
                    transport="stdio",
                    command="uvx",
                    args=["mcp-server-fetch"],
                ),
            ],
            instructions=(
                "You are a web research specialist.  Use the search "
                "tool to find relevant pages, then use the fetch tool "
                "to extract full content when needed.  Cite URLs.  "
                "Be concise and factual."
            ),
            config=ModelConfig(
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def code_runner(
        model_id: str = "gpt-4o",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 32_000,
        sandbox_backend: str | None = None,
        default_timeout: int = 30,
    ) -> ToolAgentDescriptor:
        """Code execution specialist — runs Python in a sandbox via MCP.

        Uses mcp-python-exec-sandbox (Docker on macOS, bubblewrap on Linux).
        Each execution is ephemeral: dependencies resolved via uv per-run,
        zero host pollution.
        """
        args = ["mcp-python-exec-sandbox"]
        if sandbox_backend:
            args.extend(["--sandbox-backend", sandbox_backend])
        if default_timeout != 30:
            args.extend(["--default-timeout", str(default_timeout)])

        return ToolAgentDescriptor(
            model_id=model_id,
            tool_name="code_runner",
            description=(
                "Execute Python code in a sandboxed environment.  Use "
                "for calculations, data analysis, testing snippets, "
                "verifying outputs, or any task that benefits from "
                "running actual code.  Dependencies are installed "
                "automatically — declare them inline via PEP 723 "
                "or pass them in the dependencies parameter."
            ),
            mcp_servers=[
                MCPServerSpec(
                    name="python-sandbox",
                    transport="stdio",
                    command="uvx",
                    args=args,
                ),
            ],
            instructions=(
                "You are a code execution specialist.  Write and run "
                "Python code to solve the task.  Declare any pip "
                "dependencies using PEP 723 inline metadata:\n"
                "  # /// script\n"
                "  # dependencies = [\"pandas\", \"requests\"]\n"
                "  # ///\n"
                "Return the output and interpret the results."
            ),
            config=ModelConfig(
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def git_analyst(
        model_id: str = "gpt-4o",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 32_000,
        repo_path: str = ".",
    ) -> ToolAgentDescriptor:
        """Git analyst specialist — reads repo history, diffs, blame via MCP.

        Uses mcp-server-git (official, maintained by Anthropic).
        Critical for SWE-bench: understanding commit history and blame
        reveals original intent, which is the key to fixing regressions.
        """
        return ToolAgentDescriptor(
            model_id=model_id,
            tool_name="git_analyst",
            description=(
                "Analyze a Git repository: read commit history, view "
                "diffs between branches or commits, blame specific "
                "lines to find when and why they changed, inspect "
                "individual commits, and check working tree status.  "
                "Use when you need to understand the history of a "
                "codebase or trace a regression."
            ),
            mcp_servers=[
                MCPServerSpec(
                    name="git",
                    transport="stdio",
                    command="uvx",
                    args=["mcp-server-git", "--repository", repo_path],
                ),
            ],
            instructions=(
                "You are a Git analyst specialist.  Use git tools to "
                "understand repository history.  When investigating a "
                "bug, use git_log to find relevant commits, git_show "
                "to read commit contents, git_diff to compare versions, "
                "and git_blame to trace line authorship.  Summarize "
                "your findings clearly."
            ),
            config=ModelConfig(
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def docker_ops(
        model_id: str = "gpt-4o",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 16_000,
    ) -> ToolAgentDescriptor:
        """Docker operations specialist — container management via MCP.

        Uses mcp-server-docker (693 stars).  Useful for TB2 tasks
        involving containerized services.
        """
        return ToolAgentDescriptor(
            model_id=model_id,
            tool_name="docker_ops",
            description=(
                "Manage Docker containers: list running containers, "
                "inspect container details, view logs, manage compose "
                "stacks, handle volumes and networks.  Use for tasks "
                "involving containerized services or Docker debugging."
            ),
            mcp_servers=[
                MCPServerSpec(
                    name="docker",
                    transport="stdio",
                    command="uvx",
                    args=["mcp-server-docker"],
                ),
            ],
            instructions=(
                "You are a Docker operations specialist.  Use the "
                "Docker tools to inspect, manage, and debug containers "
                "and compose stacks.  Be precise with container IDs "
                "and service names."
            ),
            config=ModelConfig(
                max_output_tokens=max_output_tokens, backend=backend,
            ),
        )

    @staticmethod
    def db_analyst(
        model_id: str = "gpt-4o",
        *,
        backend: ModelBackendConfig | None = None,
        max_output_tokens: int = 16_000,
        db_url: str = "sqlite:///data.db",
    ) -> ToolAgentDescriptor:
        """Database analyst specialist — SQL queries via MCP.

        Uses database-mcp-server (SQLite/PostgreSQL/MySQL).
        Read-only by default with parameterized queries.
        """
        return ToolAgentDescriptor(
            model_id=model_id,
            tool_name="db_analyst",
            description=(
                "Query and inspect databases: run SQL queries, "
                "inspect table schemas, list tables, and analyze "
                "data.  Supports SQLite, PostgreSQL, and MySQL.  "
                "Use for database administration tasks or when the "
                "task involves understanding data in a database."
            ),
            mcp_servers=[
                MCPServerSpec(
                    name="database",
                    transport="stdio",
                    command="uvx",
                    args=["database-mcp-server", "--db-url", db_url],
                ),
            ],
            instructions=(
                "You are a database analyst specialist.  Use SQL "
                "queries to inspect schemas, explore data, and "
                "answer questions about database contents.  Prefer "
                "SELECT queries; avoid mutations unless explicitly "
                "asked."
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
        """TerminalBench 2.0 with tool-equipped specialists.

        Default tool agents:
          - web_researcher: look up docs, error messages, how-to guides
          - code_runner: verify regex, parse logs, test snippets
          - docker_ops: inspect/manage containers for Docker-related tasks
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [OrchestratorRoles.quick_tasks(backend=backend)]
        if tool_agents is None:
            tool_agents = [
                OrchestratorRoles.web_researcher(tool_model, backend=backend),
                OrchestratorRoles.code_runner(tool_model, backend=backend),
                OrchestratorRoles.docker_ops(tool_model, backend=backend),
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
        """SWE-bench with tool-equipped specialists.

        Default tool agents:
          - git_analyst: trace regressions via log/diff/blame/show
          - web_researcher: look up library docs, changelogs, similar issues
          - code_runner: test fixes in isolation before committing
        """
        backend = _backend(api_key, api_base)

        if specialists is None:
            specialists = [OrchestratorRoles.quick_edits(backend=backend)]
        if tool_agents is None:
            tool_agents = [
                OrchestratorRoles.git_analyst(
                    tool_model, backend=backend, repo_path=repo_path,
                ),
                OrchestratorRoles.web_researcher(tool_model, backend=backend),
                OrchestratorRoles.code_runner(tool_model, backend=backend),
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

When tool-equipped specialists are present, the orchestrator's delegation
guidance should mention them.  Example addition:

```
You have tool-equipped specialists.  Use the right one for the job:

`web_search` — search the web and fetch page content.
  USE when: you need current docs, API references, error messages,
  release notes, or any information beyond your training data.
  SKIP when: you can answer confidently from memory.

`git_analyst` — read repository history, diffs, blame.
  USE when: you need to understand why code changed, trace a
  regression, find the commit that introduced a bug, or compare
  branches.
  SKIP when: you just need to read the current file contents.

`code_runner` — execute Python in a sandbox.
  USE when: you need to verify a calculation, test a snippet,
  parse data, or produce empirical results.
  SKIP when: the task is pure code generation with no need to run it.

`docker_ops` — manage Docker containers and compose stacks.
  USE when: the task involves inspecting, starting, stopping, or
  debugging containerized services.
  SKIP when: the task has nothing to do with containers.

`db_analyst` — query and inspect databases (SQLite/PostgreSQL/MySQL).
  USE when: the task involves database schema, data inspection,
  or SQL queries.
  SKIP when: no database is involved.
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

## Open questions

1. **MCP server process management** — stdio servers are subprocesses.
   Should they be managed by the strategy (current plan), by the server
   startup code, or by an `MCPServerManager`?

2. **Latency** — MCP tool calls add round trips.  Should we expose
   timeout config on `MCPServerSpec`?  The SDK already supports
   `client_session_timeout_seconds` on HTTP transports.

3. **Tool filtering** — `MCPServerSpec.tool_filter` exposes an allowlist.
   Should we also support blocklists or dynamic filters (per-run)?

4. **Docker requirement** — `mcp-python-exec-sandbox` needs Docker on
   macOS or bubblewrap on Linux.  Should we document this as a
   prerequisite, or make the code runner role conditional on Docker
   availability?

## Summary

| File | Change |
|------|--------|
| `pyproject.toml` | Add `mcp-tools` optional extra (6 packages) |
| `config/orchestrator.py` | Add `MCPServerSpec`, `ToolAgentDescriptor`, add `tool_agents` field to config |
| `strategy/orchestrator.py` | Add `_build_mcp_servers()`, builder loop, MCP lifecycle |
| `config/orchestrator_recipes.py` | Add 5 roles to `OrchestratorRoles`: `web_researcher`, `code_runner`, `git_analyst`, `docker_ops`, `db_analyst` |
| `config/orchestrator_recipes.py` | Add `tb2_with_tools`, `swe_bench_with_tools` to `OrchestratorRecipeFactory` |

The entire stack is Python-native and model-agnostic.  No custom tool
implementations — we plug in well-maintained open source MCP servers.
The pattern stays consistent with the existing `ModelDescriptor` /
`OrchestratorRoles` / `OrchestratorRecipeFactory` architecture.
