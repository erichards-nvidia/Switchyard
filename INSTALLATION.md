# Installation Guide

Switchyard supports modular installation based on your use case. Install only the dependencies you need.

## Core Installation (Library Only)

For applications that use Switchyard as a Python library for routing and recipe composition:

```bash
pip install switchyard
```

**Includes:**
- Core routing logic and V2 foundation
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

Add terminal UI support for the `nemo-switchyard launch claude` command:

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

**Use case:** Using RouteLLMFactory for strong/weak model routing based on request complexity.

## Combined Extras

### Full Installation

All optional dependencies for complete feature set:

```bash
pip install switchyard[all]
```

Equivalent to: `switchyard[server,cli,gpu]`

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
| `[gpu]` | ~800 MB | Intelligent routing (routellm + torch) |

## Platform Integration

### For IGW Middleware Plugins

Your `pyproject.toml`:

```toml
[project]
dependencies = [
    "nemo-plugin",
    "pydantic>=2.0.0",
    "switchyard",        # Core only
    # OR if using RouteLLMFactory:
    # "switchyard[gpu]",
]

[project.entry-points."nemo.inference_middleware"]
my-middleware = "my_package.middleware:MyMiddleware"
```

**Why no `[server]` or `[cli]`?**
- IGW host provides its own HTTP server
- Middleware doesn't run the launcher
- Only core routing + recipe logic needed

### For Custom Applications

Embed Switchyard with minimal overhead:

```python
from switchyard.lib.factories.passthrough.recipe import PassthroughRecipe

# Core library only — no server/CLI dependencies
recipe = PassthroughRecipe(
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

# Or if embedding in your own app, import from core only
from switchyard.core.switchyard import SwitchyardV2  # ✓ Works
from switchyard.server.app import build_app          # ✗ Needs [server]
```

### Import Error: "No module named 'routellm'"

You're trying to use RouteLLMFactory without the `[gpu]` extra:

```bash
# Install with GPU/ML stack
pip install switchyard[gpu]

# Or use a different recipe
from switchyard.lib.factories.random_routing.recipe import RandomRoutingFactory  # ✓ Works
from switchyard.lib.factories.routellm.recipe import RouteLLMFactory             # ✗ Needs [gpu]
```

### Import Error: "No module named 'prompt_toolkit'"

You're trying to run the CLI launcher without the `[cli]` extra:

```bash
# Install CLI support
pip install switchyard[cli]

# Or use the library API directly
from switchyard.core.switchyard import SwitchyardV2  # ✓ Works
from switchyard.cli.launchers.claude_code_launcher import launch_claude  # ✗ Needs [cli]
```

## Development

For development with all testing tools:

```bash
pip install switchyard[all]
pip install -e ".[dev]"
```

This includes:
- Core + all optional extras
- pytest, ruff, mypy, respx for testing

## Version Compatibility

Switchyard requires Python 3.10 or later.

Supported versions:
- Python 3.10
- Python 3.11
- Python 3.12
- Python 3.13
