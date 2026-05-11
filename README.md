<p align="center">
  <img src="assets/logo.png" alt="Switchyard" width="400">
</p>

# Switchyard

Typed, composable LLM routing and format translation for Python. Route traffic between multiple LLM providers, translate between OpenAI and Anthropic APIs, collect usage statistics, and build complex request/response pipelines — all with strong typing and minimal boilerplate.

**Why Switchyard?** Point coding agents like **Claude Code** and **Codex** at any open-source model — Switchyard transparently translates between OpenAI Chat, Anthropic Messages, and OpenAI Responses formats, so each agent keeps speaking its native API while requests are served by vLLM, NVIDIA NIM, Ollama, or any OpenAI-compatible endpoint. The same proxy can also **route across multiple models** — random splits for A/B benchmarking, RouteLLM for cost-optimized strong/weak routing, or a custom router you wire in.

## Features

- **Protocol Translation** — convert between OpenAI Chat, Anthropic Messages, and OpenAI Responses formats
- **Multi-Backend Routing** — random routing, RouteLLM cost-optimized routing, or custom routers
- **Strong Types** — typed request/response containers for OpenAI, Anthropic, and Responses APIs
- **Four-Role Chain** — composable RequestProcessor → LLMBackend → ResponseProcessor → ResponseTranslator architecture
- **One-Command Launchers** — `switchyard launch claude` and `switchyard launch codex` spin up a local proxy and drop you into the target CLI
- **Statistics & Telemetry** — collect per-request stats (latency, tokens, cost) and export to observability backends
- **Health-Aware Routing** — multi-endpoint routing with automatic fallback on failed backends

## Quick Start

Install from PyPI:

```bash
pip install switchyard
```

### 1. Launch Claude Code or Codex through Switchyard

```bash
export OPENAI_API_KEY="your-openai-key"
switchyard launch claude --base-url https://api.openai.com/v1
switchyard launch codex --base-url https://api.openai.com/v1
```

This starts a local proxy on an auto-picked port, injects the right env vars into the target CLI, and drops you into the interactive shell. Interactive Claude Code and Codex launches show live request/token totals in the status footer. Exit the CLI → proxy shuts down automatically.

### 2. Run a standalone proxy server

```bash
export OPENAI_API_KEY="your-openai-key"
switchyard passthrough --port 4000 --inbound both
```

Now point any OpenAI or Anthropic client at `http://localhost:4000`:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### 3. Use as a Python library

```python
from switchyard import OpenAIChatRequest, SwitchyardRecipes
import asyncio

switchyard = SwitchyardRecipes.passthrough_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)

async def main():
    request = OpenAIChatRequest({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
    })
    response = await switchyard.call(request)
    print(response.body)

asyncio.run(main())
```

## Architecture

Switchyard routes requests through a **four-role chain**:

```
RequestProcessor* → LLMBackend → ResponseProcessor* → ResponseTranslator
```

Each role has a single async method:

| Role | Method | Purpose |
|------|--------|---------|
| `RequestProcessor` | `async process(ctx, request)` | Pre-process request (auth, routing decisions, rate-limiting) |
| `LLMBackend` | `async call(ctx, request)` | Make the actual LLM API call |
| `ResponseProcessor` | `async process(ctx, response)` | Post-process response (logging, stats collection) |
| `ResponseTranslator` | `async translate(ctx, request, response)` | Convert response to client's inbound format |

Request and response types are **strongly typed** (`ChatRequest`, `ChatResponse` with OpenAI/Anthropic/Responses subtypes), so you get IDE autocompletion and type checking across the chain.

**Recipes** pre-wire common configurations (passthrough, random routing, etc.) — see `switchyard/lib/recipes.py`.

For details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Installation Options

Install from PyPI:

```bash
pip install switchyard
```

Optional extras:

```bash
pip install "switchyard[server]"   # FastAPI / Uvicorn HTTP endpoints
pip install "switchyard[cli]"      # Interactive CLI launchers (Claude / Codex)
pip install "switchyard[gpu]"      # RouteLLM cost-optimized routing (drags torch + transformers)
pip install "switchyard[intake]"   # Intake sink for nemo-platform
pip install "switchyard[all]"      # Everything above
```

See [INSTALLATION.md](INSTALLATION.md) for a full breakdown of what each extra adds.

## Documentation

- **[GETTING_STARTED.md](docs/GETTING_STARTED.md)** — step-by-step setup, first request, troubleshooting
- **[ARCHITECTURE.md](docs/ARCHITECTURE.md)** — chain internals, custom processors, extending Switchyard
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — dev setup, testing, CI gates, PR process
- **[DEVELOPMENT.md](DEVELOPMENT.md)** — project structure, benchmarks, conventions
- **[AGENTS.md](AGENTS.md)** — full design philosophy and architectural patterns

## Supported Providers

- **OpenAI** — Chat Completions API
- **Anthropic** — Claude Messages API
- **OpenAI Responses API** — structured output / reasoning
- **OpenAI-compatible APIs** — vLLM, Ollama, Azure, etc. (anything with `/v1/chat/completions`)

## Requirements

- Python 3.10+
- macOS or Linux
- API keys for your chosen backend (OpenAI, Anthropic, etc.)

## Community

- **Issues** — [GitHub Issues](https://github.com/NVIDIA-dev/switchyard/issues)
- **Code of Conduct** — [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Contributing** — [CONTRIBUTING.md](CONTRIBUTING.md)

## License

[Apache 2.0 License](LICENSE) — copyright NVIDIA Corporation
