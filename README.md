<p align="center">
  <img src="assets/logo.png" alt="Switchyard" width="400">
</p>

# Switchyard

Typed, composable LLM routing and format translation for Python. Route traffic between multiple LLM providers, translate between OpenAI and Anthropic APIs, collect usage statistics, and build complex request/response pipelines — all with strong typing and minimal boilerplate.

**Why Switchyard?** Point coding agents like **Claude Code** and **Codex** at any open-source model — Switchyard transparently translates between OpenAI Chat, Anthropic Messages, and OpenAI Responses formats, so each agent keeps speaking its native API while requests are served by vLLM, NVIDIA NIM, Ollama, or any OpenAI-compatible endpoint. The same proxy can also **route across multiple models** — random splits for A/B benchmarking, RouteLLM for cost-optimized strong/weak routing, or a custom router you wire in.

**The CLI is intentionally minimal**: pick a single model (`--model X`) or layer in a YAML bundle of routes (`--routing-profiles FILE`). Every routing policy lives in YAML — no per-policy subcommands or launcher flags.

## Features

- **Protocol Translation** — convert between OpenAI Chat, Anthropic Messages, and OpenAI Responses formats
- **Multi-Backend Routing** — random routing, deterministic LLM-classifier routing, RouteLLM cost-optimized routing, or custom routers
- **Strong Types** — typed request/response containers for OpenAI, Anthropic, and Responses APIs
- **Composable Chain** — RequestProcessor → LLMBackend → ResponseProcessor → TranslationEngine architecture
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

For zero-config **LLM-classifier strong/weak routing** (content-aware, not a coin flip — each turn is rated and dispatched to the right tier):

```bash
export NVIDIA_API_KEY="your-nvidia-key"
switchyard launch claude --deterministic
switchyard launch codex --deterministic
```

`--deterministic` wires the launcher to the [LLM-classifier routing chain](docs/claude_code_routing.md#deterministic-llm-classifier-routing) with a validated coding-agent trio (Opus 4.7 strong + DeepSeek V4 Pro weak + DeepSeek V4 Flash classifier) — no model flags required. Override any tier with `--model` / `--weak-model` / `--classifier-model` / `--profile`.

This starts a local proxy on an auto-picked port, injects the right env vars into the target CLI, and drops you into the interactive shell. Interactive Claude Code and Codex launches show live request/token totals in the status footer. Exit the CLI → proxy shuts down automatically.

### 2. Declare a whole bundle of routes in YAML

The only standalone proxy surface is `switchyard serve --routing-profiles`. Write a YAML bundle of routes, and Switchyard registers each one as its own chain on the same port. Every routing policy (random, RouteLLM, latency-aware, passthrough, noop) lives in YAML — there are no policy-specific CLI subcommands.

```yaml
# routes.yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://integrate.api.nvidia.com/v1
  format: openai

routes:
  # Alias a single backend model under a friendlier name.
  fast-nemotron:
    type: model
    target: nvidia/nvidia/nemotron-nano-9b-v2

  # Hydrate the entire NVIDIA-hub catalog into /v1/models via discovery.
  nvidia-catalog:
    type: passthrough
    discover: true

  # Weighted routing between two tiers.
  smart-cascade:
    type: random_routing
    strong: nvidia/moonshotai/kimi-k2.5
    weak: nvidia/nvidia/nemotron-nano-9b-v2
    strong_probability: 0.3
```

#### Serve the bundle directly

```bash
switchyard serve --routing-profiles routes.yaml --port 4000
curl http://localhost:4000/v1/models    # lists every registered route
```

#### Layer the bundle onto a launcher

`--routing-profiles` works with `switchyard launch claude` and `switchyard launch codex`. The launcher registers its own `--model` chain, then merges the YAML entries on top (YAML wins on id conflict):

```bash
# Bundle only — no --model needed; initial agent model is the first YAML route.
switchyard launch codex --routing-profiles routes.yaml

# Single-model launcher + YAML extras layered on top.
switchyard launch codex \
    --model openai/openai/gpt-5.2 \
    --routing-profiles routes.yaml
```

**Expected behavior:**

- `/v1/models` and the agent's in-app `/model` picker list every YAML route plus the launcher's own `--model` chain.
- YAML routes with the same id as the launcher-registered route override the launcher's chain (YAML wins).
- `--model` is optional when `--routing-profiles` is given; the launcher uses the first registered YAML route as the initial selection.
- The launcher footer always shows the active model with its own request/token counts, plus an aggregate switchyard total. Errors surface inline (e.g. `7 req (2 err)`).
- `/v1/routing/stats` aggregates token usage across every chain in the registry.

See the [Route Bundle schema](./switchyard/cli/route_bundle.py) for every supported route kind (`model`, `passthrough`, `random_routing`, `routellm`, `latency_service`, `noop`) and field.

### 3. Use as a Python library

```python
import asyncio

from switchyard import ChatRequest, SwitchyardRecipes

switchyard = SwitchyardRecipes.passthrough_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)

async def main():
    request = ChatRequest.openai_chat({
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
RequestProcessor* → LLMBackend → ResponseProcessor* → TranslationEngine
```

Each role has a single async method:

| Role | Method | Purpose |
|------|--------|---------|
| `RequestProcessor` | `async process(ctx, request)` | Pre-process request (auth, routing decisions, rate-limiting) |
| `LLMBackend` | `async call(ctx, request)` | Make the actual LLM API call |
| `ResponseProcessor` | `async process(ctx, response)` | Post-process response (logging, stats collection) |
| `TranslationEngine` | `async translate(ctx, request, response)` | Convert response to client's inbound format |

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
