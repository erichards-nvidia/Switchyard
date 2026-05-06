# Installation Guide

Switchyard supports modular installation based on your use case. Install only the dependencies you need.

## Core Installation (Library Only)

For applications that use Switchyard as a Python library for routing and recipe composition:

```bash
pip install switchyard
```

**Includes:**
- Core routing logic
- All recipe factories (Passthrough, RandomRouting, RouteLLM, etc.)
- Format translation engine (Anthropic ↔ OpenAI)
- Request/response processors

**Does NOT include:**
- FastAPI / Uvicorn (server)
- prompt-toolkit (CLI launcher)
- routellm (GPU/ML stack for intelligent routing)

**Use case:** Library users, middleware plugins, embedded integrations.

## Optional Extras

### `[server]` — Run as a Proxy Server

Add FastAPI and Uvicorn to run Switchyard as a standalone HTTP proxy:

```bash
pip install switchyard[server]
```

**Adds:**
- FastAPI
- Uvicorn with standard extras
- sse-starlette (for SSE streaming)

**Use case:** Deploying Switchyard as a service, e2e proxy operations.

### `[cli]` — Claude Code Launcher

Add terminal UI support for the `switchyard launch claude` command:

```bash
pip install switchyard[cli]
```

**Adds:**
- prompt-toolkit (terminal UI framework)
- ShellTUI for interactive rendering

**Use case:** Running Claude Code with Switchyard routing.

### `[gpu]` — Intelligent Routing with RouteLLM

Add GPU/ML stack for cost-optimized routing based on semantic classification:

```bash
pip install switchyard[gpu]
```

**Adds:**
- routellm (semantic classifier)
- torch, transformers, scikit-learn, scipy, tokenizers, datasets, pandas (~800 MB)

**Use case:** Using `RouteLLMFactory` for strong/weak model routing based on request complexity.

### `[intake]` — Intake Sink for nemo-platform

Add the NeMo Platform SDK auth/config and POST client used by `switchyard launch ... --enable-intake`:

```bash
pip install switchyard[intake]
```

**Adds:**
- nemo-platform

**Use case:** Forwarding request/response traces to a NeMo Platform intake endpoint.

## Combined Extras

### Full Installation

All optional dependencies for complete feature set:

```bash
pip install switchyard[all]
```

Equivalent to: `switchyard[server,cli,gpu,intake]`

### Common Combinations

**Middleware plugin (no server/CLI, may want routing):**
```bash
pip install switchyard                  # Core only (no RouteLLM)
pip install switchyard[gpu]             # With RouteLLM support
```

**Proxy server without launcher:**
```bash
pip install switchyard[server]
```

**Full Claude Code integration:**
```bash
pip install switchyard[cli]             # Includes core
```

**Production deployment with all features:**
```bash
pip install switchyard[all]
```

## Dependency Structure

### Core (Always Installed)
```
- openai>=2.30.0
- anthropic>=0.94.1
- httpx>=0.28.0
- pydantic>=2.0.0
```

### Optional Dependencies
| Extra | Size | Purpose |
|-------|------|---------|
| `[server]` | ~50 MB | HTTP proxy (FastAPI + Uvicorn) |
| `[cli]` | ~5 MB | Terminal UI (prompt-toolkit) |
| `[gpu]` | ~800 MB | Intelligent routing (routellm + torch + transformers) |
| `[intake]` | ~10 MB | NeMo Platform intake sink |

## Embedding in Your Own Application

### For Custom Applications

Embed Switchyard with minimal overhead:

```python
from switchyard import SwitchyardRecipes

# Core library only — no server/CLI dependencies
switchyard = SwitchyardRecipes.passthrough_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)
```

## Troubleshooting

### Import Error: "No module named 'fastapi'"

You're trying to run the HTTP server without the `[server]` extra:

```bash
# Install with server support
pip install switchyard[server]
```

```python
from switchyard import Switchyard                                       # OK (core)
from switchyard.server.switchyard_app import build_switchyard_app   # needs [server]
```

### Import Error: "No module named 'routellm'"

You're trying to use `RouteLLMFactory` without the `[gpu]` extra:

```bash
# Install with GPU/ML stack
pip install switchyard[gpu]
```

```python
from switchyard.lib.factories.random_routing import RandomRoutingPresets  # OK (core)
from switchyard.lib.factories.routellm import RouteLLMFactory             # needs [gpu]
```

### Import Error: "No module named 'prompt_toolkit'"

You're trying to run the CLI launcher without the `[cli]` extra:

```bash
# Install CLI support
pip install switchyard[cli]
```

```python
from switchyard import Switchyard                                  # OK (core)
from switchyard.cli.launchers.claude_code_launcher import launch_claude  # needs [cli]
```

## Development

For development with all testing tools, use `uv` (recommended):

```bash
uv sync                  # core + dev tooling (dev is uv's default group)
uv sync --all-extras     # add every user-facing extra as well
```

Or with pip ≥ 25.1 from a checkout:

```bash
pip install -e ".[all]"
pip install --group dev .
```

This includes:
- Core + all optional extras
- pytest, ruff, mypy, respx for testing

> **Note:** dev tooling lives in a PEP 735 dependency group, not an extra,
> so `pip install switchyard[dev]` is **not supported** and dev tooling
> never appears in the published wheel's METADATA (it's invisible to
> downstream vulnerability scans).

## Version Compatibility

Switchyard requires Python 3.10 or later.

Supported versions:
- Python 3.10
- Python 3.11
- Python 3.12
- Python 3.13
