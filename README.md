<p align="center">
  <img src="assets/logo.png" alt="Nemo Switchyard" width="400">
</p>

# Nemo Switchyard: The Extensible Control Plane for LLM Traffic

Switchyard is a specialized library designed to decouple enterprise applications from specific LLM providers. Rather than being a monolithic tool, Switchyard acts as a high-performance orchestration layer that intercepts traffic and provides the infrastructure to transition from costly, closed-source models to a diversified, open-source ecosystem.

### The "Bring Your Own Logic" Architecture

Switchyard is built as a modular hook system. We provide the robust "pipes" and interception points, allowing you to plug in your preferred external solutions.

- **Router Loading (Not Router Implementation):** Switchyard does not dictate what router is used to route your traffic. Instead, it provides the loading mechanism to integrate external routers, allowing you to execute complex, custom logic to determine where a request should land.

- **Evaluation Hooks:** We don't define what a "good" response looks like. Switchyard offers evaluation hooks to seamlessly export data to external benchmarking tools or trigger automated evaluation pipelines in real time.

- **Universal Compatibility:** Whether your team is using OpenCode, Claude Code, or custom agent workflows, Switchyard acts as a transparent intermediary that captures and directs traffic without breaking the developer loop.

## Features

- **Strategy Pattern** — Chain strategies together (routing, translation, logging, debugging, A/B testing)
- **Protocol Translation** — Bidirectional conversion between OpenAI and Anthropic API formats
- **OpenAI & Anthropic Servers** — Run as a drop-in proxy for OpenCode, Claude Code, or any compatible client
- **One-command V2 Launchers** — Configure NVIDIA Inference Hub once, then launch Claude Code or Codex through Switchyard with a local proxy automatically managed for you
- **RL Data Logging** — Capture streaming and non-streaming conversation traces for reinforcement learning
- **RouteLLM Integration** — Cost-optimized routing between strong and weak models
- **A/B Model Comparison** — Sample traffic to compare two models with offline analysis
- **Benchmark Suite** — Evaluate proxy overhead across BFCL, HLE, GAIA, TerminalBench, and SWE-bench

## Requirements

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- macOS or Linux

## Quick Start

### Installation

```bash
git clone https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard.git
cd nemo-switchyard

# Run setup (installs uv if needed, creates .venv)
./setup.sh

# Activate the virtual environment
source .venv/bin/activate
```

#### Setup Options

```bash
./setup.sh              # Basic installation
./setup.sh --dev        # Development (pytest, ruff, mypy)
./setup.sh --test       # Dev + Claude CLI + OpenCode CLI
./setup.sh --python 3.12 --dev  # Specify Python version
```

#### Direct uv Commands

```bash
uv sync                 # Basic install (creates .venv)
uv sync --extra dev     # Development dependencies
```

### Run the V2 CLI

The default `nemo-switchyard` CLI is the V2 stack. It includes a first-run
configuration flow, model discovery from NVIDIA Inference Hub, one-command
launchers for Claude Code and Codex, server subcommands for passthrough and
random routing, and verify checks.

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"

# Save provider settings and choose launch defaults.
nemo-switchyard configure

# Start a local proxy and launch Claude Code through it.
nemo-switchyard launch claude

# Start a local proxy and launch Codex through it.
nemo-switchyard launch codex
```

`configure` stores non-secret defaults in
`~/.config/nemo-switchyard/config.json` and API keys in
`~/.config/nemo-switchyard/credentials.json`. Credentials are stored separately
with owner-only file permissions. The default provider is NVIDIA Inference Hub
at `https://inference-api.nvidia.com/v1`.

You can also pass one-off values without saving new launch defaults:

```bash
nemo-switchyard launch claude \
  --model azure/anthropic/claude-opus-4-7

nemo-switchyard launch claude \
  --preset opus_kimi \
  --strong-probability 0.5

nemo-switchyard launch codex \
  --model <model-id>
```

Useful configuration flags:

```bash
nemo-switchyard configure --show
nemo-switchyard configure --reset
nemo-switchyard configure --target claude
nemo-switchyard configure --target codex
nemo-switchyard configure --no-model-discovery
nemo-switchyard configure --no-tui
```

The V2 CLI can also run long-lived proxy servers directly:

```bash
# Direct proxy to one OpenAI-compatible backend. Serves OpenAI Chat,
# OpenAI Responses, and Anthropic Messages endpoints.
nemo-switchyard passthrough --port 4000
nemo-switchyard passthrough --inbound both --port 4000

# Weighted strong/weak routing with a preset.
nemo-switchyard random-routing \
  --preset opus_nemotron_super \
  --strong-probability 0.5 \
  --port 4000

# Manual strong/weak routing.
nemo-switchyard random-routing \
  --strong-model openai/openai/openai/gpt-5.2 \
  --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
  --strong-probability 0.5 \
  --port 4000
```

| Subcommand | Description | Use With |
|------------|-------------|----------|
| `passthrough` | Direct proxy to a single OpenAI-compatible backend (serves OpenAI Chat, Responses, and Anthropic Messages simultaneously) | OpenAI clients, Codex, Claude Code |
| `random-routing` | Weighted-coin strong/weak routing for benchmarks | TerminalBench, PinchBench, SWE-bench |
| `launch claude` | Start a proxy + spawn Claude Code in one terminal | Claude Code |
| `launch codex` | Start a proxy + spawn OpenAI Codex CLI in one terminal | Codex |
| `verify {proxy,claude,codex}` | E2E install checklist (pass/fail per step) | Smoke tests, CI readiness |

Subcommands that are still V1-only (`opencode`, `routellm`, `orchestrator`, `vllm-router`, `recipe`) live under `nemo-switchyard-v1` until they're ported.

```bash
export OPENAI_API_KEY="your-api-key"

# OpenAI-compatible passthrough (V2 default)
nemo-switchyard passthrough --port 4000

# Anthropic-compatible passthrough (V2 default)
nemo-switchyard passthrough --inbound anthropic --port 4000

# Both OpenAI and Anthropic endpoints (V2 default)
nemo-switchyard passthrough --inbound both --port 4000

# OpenCode server (V1 only — RL logging enabled by default)
nemo-switchyard-v1 opencode --port 4000

# RouteLLM routing (V1 only)
nemo-switchyard-v1 routellm --strong-model gpt-4o --weak-model gpt-4o-mini --port 4000

# vLLM Semantic Router (V1 only)
nemo-switchyard-v1 vllm-router --api-key $OPENAI_API_KEY --port 4000

# Claude Code recipe (V1 — random 50/50 routing, one-liner)
nemo-switchyard-v1 recipe claude-code --api-key $NVIDIA_API_KEY
```

### Claude Code Integration

Install from NVIDIA's internal GitLab PyPI registry and route Claude Code
traffic with the V2 launcher:

```bash
# Install from nv-shared Artifactory
pip install nemo-switchyard \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple

export NVIDIA_API_KEY="your-nvidia-api-key"
nemo-switchyard configure --target claude
nemo-switchyard launch claude
```

For random routing through a committed preset:

```bash
nemo-switchyard launch claude \
  --preset opus_kimi \
  --strong-probability 0.5
```

PinchBench shows 50/50 random routing achieves 90.0% top accuracy vs 88.7% all-strong — quality indistinguishable from direct Opus 4.6.

See [docs/claude_code_routing.md](docs/claude_code_routing.md) for legacy V1
recipe details and additional background.

### Codex Integration

The V2 Codex launcher starts a local Switchyard proxy and injects a temporary
Codex provider configuration for that process. It does not edit
`~/.codex/config.toml`.

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"
nemo-switchyard configure --target codex
nemo-switchyard launch codex
```

You can forward Codex arguments after `--`:

```bash
nemo-switchyard launch codex -- --version
nemo-switchyard launch codex -- exec "say hello"
```

Legacy entry points still work as backward-compatible wrappers (they invoke V1):

```bash
nemo-switchyard-openai --port 4000       # → nemo-switchyard-v1 passthrough --inbound openai
nemo-switchyard-anthropic --port 4000    # → nemo-switchyard-v1 passthrough --inbound anthropic
nemo-switchyard-opencode --port 4000     # → nemo-switchyard-v1 opencode
```

#### RL Logging with NVIDIA Backend

```bash
export OPENAI_API_KEY="your-nvidia-api-key"

nemo-switchyard-v1 passthrough \
  --inbound anthropic \
  --port 8080 \
  --base-url "https://integrate.api.nvidia.com/v1" \
  --model "nvidia/openai/gpt-oss-120b" \
  --enable-rl-logging \
  --rl-log-dir "./traces"

# Point Claude Code to the proxy
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
claude "Your prompt here"
```

## Usage as a Python Library

### Basic Completion with OpenAI Client Strategy

```python
from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.strategy import NemoSwitchyardOpenAIClientStrategy

config = NemoSwitchyardOpenAIClientStrategyConfig(
    api_key="your-api-key",
    base_url="https://api.openai.com/v1",
    model="gpt-4",
)

strategies = [NemoSwitchyardOpenAIClientStrategy(config)]
switchyard = NemoSwitchyard(strategies)

# Synchronous
response = switchyard.completion(
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)

# Asynchronous
response = await switchyard.acompletion(
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### RouteLLM Strategy (Cost Optimization)

Requires `uv sync --extra gpu` and `OPENAI_API_KEY` set.

```python
from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardRouteLLMStrategy,
    NemoSwitchyardRouteLLMStrategyConfig,
)

config = NemoSwitchyardRouteLLMStrategyConfig(
    router_type="mf",
    strong_model="gpt-4",
    weak_model="gpt-3.5-turbo",
    threshold=0.5,
)

strategies = [NemoSwitchyardRouteLLMStrategy(config)]
switchyard = NemoSwitchyard(strategies)

response = switchyard.completion(
    messages=[{"role": "user", "content": "What is 2+2?"}]
)
```

### Model Comparison (A/B Testing)

```python
from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardModelComparisonStrategy,
    NemoSwitchyardModelComparisonStrategyConfig,
    NemoSwitchyardOpenAIClientStrategyConfig,
    NemoSwitchyardRequestBufferStrategy,
)

config = NemoSwitchyardModelComparisonStrategyConfig(
    base_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
        api_key="...", model="gpt-4o"
    ),
    comparison_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
        api_key="...", model="gpt-4o-mini"
    ),
    sampling_rate=0.1,
    log_dir="./logs/model_comparison",
)

strategies = [
    NemoSwitchyardRequestBufferStrategy(),
    NemoSwitchyardModelComparisonStrategy(config),
]
switchyard = NemoSwitchyard(strategies)

response = switchyard.completion(messages=[...])
```

### Strategy Chaining

Strategies execute in order. Place translation strategies at the edges and the LLM call strategy in the middle:

```python
from nemo_switchyard import NemoSwitchyard
from nemo_switchyard.strategy import (
    NemoSwitchyardAnthropicToOpenAIStrategy,
    NemoSwitchyardOpenAIClientStrategy,
    NemoSwitchyardOpenAIToAnthropicStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardDebugStrategy,
)

strategies = [
    NemoSwitchyardDebugStrategy(debug_config),             # Log input
    NemoSwitchyardAnthropicToOpenAIStrategy(config),       # Translate request
    NemoSwitchyardRequestBufferStrategy(),                 # Buffer for logging
    NemoSwitchyardOpenAIClientStrategy(openai_config),     # Make LLM call
    NemoSwitchyardStreamingDataLoggingStrategy(log_config),# Log traces
    NemoSwitchyardOpenAIToAnthropicStrategy(config),       # Translate response
    NemoSwitchyardDebugStrategy(debug_config),             # Log output
]
switchyard = NemoSwitchyard(strategies)
```

See `examples/` for more complete examples.

## Available Strategies

### LLM Provider Strategies

| Strategy | Description |
|----------|-------------|
| `OpenAIClientStrategy` | Direct OpenAI SDK client with custom `base_url` support (NVIDIA NIM, Azure, vLLM) |
| `RouteLLMStrategy` | Intelligent routing between strong/weak models based on query complexity |

### Translation Strategies

| Strategy | Description |
|----------|-------------|
| `AnthropicToOpenAIStrategy` | Convert Anthropic Messages API requests to OpenAI Chat Completions format |
| `OpenAIToAnthropicStrategy` | Convert OpenAI responses back to Anthropic Messages format |

### Logging Strategies

| Strategy | Description |
|----------|-------------|
| `StreamingDataLoggingStrategy` | Capture streaming responses as JSON traces (one file per request) |
| `StatsStrategy` | Track and accumulate token usage statistics |

### Utility Strategies

| Strategy | Description |
|----------|-------------|
| `ModelComparisonStrategy` | A/B test two models; sample traffic, log both responses for offline comparison |
| `RequestBufferStrategy` | Store original request in context for downstream strategies |
| `DebugStrategy` | Print request/response to terminal |
| `NoOpStrategy` | Pass-through (testing/placeholder) |

## Log Processors

The streaming data logging strategy supports pluggable processors for formatting log entries:

| Processor | Format | Use Case |
|-----------|--------|----------|
| `MessageHistoryProcessor` | Conversation history with messages, tools, token counts | General RL training data |
| `PairProcessor` | Request-response pairs with session/request IDs, system info | OpenCode trace collection |

## Project Structure

```
nemo-switchyard/
├── nemo_switchyard/
│   ├── __init__.py                        # Public API exports
│   ├── core/                              # V1 core library (no server dependencies)
│   │   ├── nemo_switchyard.py             # Main NemoSwitchyard class
│   │   ├── proxy_context.py               # Shared context for strategy chain
│   │   ├── exceptions.py                  # Custom exceptions
│   │   ├── recipes.py                     # Pre-built strategy configurations
│   │   ├── llm_client.py                  # LLM client abstractions
│   │   ├── cost_estimator.py              # Token-cost bookkeeping
│   │   └── router_plugin.py               # Abstract router plugin interface
│   ├── config/                            # V1 strategy configuration dataclasses
│   │   ├── openai_client.py
│   │   ├── routellm.py
│   │   └── ...
│   ├── server/
│   │   ├── server.py                      # FastAPI app factory and uvicorn launcher
│   │   ├── run_server.py                  # Unified V1 CLI: nemo-switchyard-v1
│   │   ├── endpoint_sets.py               # InboundFormat enum + build_endpoints()
│   │   └── endpoints/
│   │       ├── openai_endpoint.py         # /v1/chat/completions
│   │       ├── openai_responses_endpoint.py # /v1/responses
│   │       ├── anthropic_endpoint.py      # /v1/messages
│   │       └── ...                        # health, models, routing stats
│   ├── foundation/                        # V2 typed chain, CLI, launchers, recipes
│   │   ├── chat_request/                  # Typed request containers
│   │   ├── chat_response/                 # Typed response containers
│   │   ├── translation/                   # Request/response conversion engines
│   │   ├── cli/
│   │   │   ├── switchyard_v2_cli.py       # V2 CLI: nemo-switchyard
│   │   │   ├── config/user_config.py      # User-level defaults + credentials
│   │   │   ├── model_catalog/             # GET /models discovery + default selection
│   │   │   └── tui/                       # Interactive model/config selection
│   │   ├── launchers/                     # Claude Code and Codex supervisors
│   │   ├── infra/                         # SwitchyardV2 roles, backends, endpoints
│   │   ├── server/                        # V2 app factory and shared server plumbing
│   │   └── usage_cases/                   # Production V2 wirings
│   ├── strategy/                          # V1 strategy implementations
│   └── log_format/
│       ├── log_entry.py                   # Abstract base
│       ├── message_history.py             # Conversation history format
│       └── pair.py                        # Request-response pair format
├── examples/                              # Usage examples
├── tests/
│   ├── test_*.py                          # Unit tests
│   └── offline_production_tests/          # End-to-end integration tests
├── benchmark/                             # Benchmark suite (BFCL, HLE, GAIA, etc.)
├── secrets/                               # API keys (git-ignored)
├── setup.sh
└── pyproject.toml
```

## Development

```bash
./setup.sh --dev
source .venv/bin/activate

# Run unit tests
pytest tests/ -v

# Lint and type check
ruff check .
mypy nemo_switchyard
```

### Integration Tests

Integration tests run the full server flow with real API calls against the NVIDIA inference API.

```bash
# Set credentials
export NVIDIA_API_KEY="your-key"
# Or use secrets file:
cp secrets/secrets.template.json secrets/secrets.json

# Run integration tests
pytest tests/offline_production_tests/ -v

# Install test CLI dependencies (Claude CLI, OpenCode CLI)
./setup.sh --test
```

See [tests/offline_production_tests/README.md](tests/offline_production_tests/README.md) for details.

### Benchmarks

```bash
./setup.sh --benchmark
source .venv/bin/activate

# List available benchmarks
nemo-switchyard-benchmark --list

# Run a specific benchmark
nemo-switchyard-benchmark --benchmark bfcl

# Run all benchmarks
nemo-switchyard-benchmark --all

# Compare against a baseline
nemo-switchyard-benchmark --benchmark bfcl --compare-baseline ./benchmark/results/baseline.json
```

See [benchmark/readme.md](benchmark/readme.md) for details.

## Human-AI Development Convention

This project uses a structured human-AI collaboration model. The table below defines who leads each phase of work depending on the type of task.

| Task Type | What to do (architecture) | How to do (details, APIs) | Do it (coding) |
|-----------|---------------------------|---------------------------|----------------|
| **Core infra** (pipeline, abstract base classes) | Human Lead | Human Lead | AI Lead |
| **General classes** (e.g. logging processor) | Human Lead | Human <-> AI Co-lead | AI Lead |
| **Testing** (unit, integration) | Human <-> AI Co-lead | AI Lead | AI Lead |
| **General improvement** (grounded in usage cases) | Human Lead | Human <-> AI Co-lead | AI Lead |
| **Bug fixing** (critical logic bugs) | Human <-> AI Co-lead | AI Lead | AI Lead |

**Definitions:**

- **Human Lead** — Human makes the decision. AI may provide information, but the human owns the outcome.
- **Human <-> AI Co-lead** — Human prompts AI, reviews the response, and makes a quick judgment call. Both contribute, but human has final say.
- **AI Lead** — AI drives the work autonomously. Leverage agents to iterate directly on the repo; human reviews the result.

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | API key for OpenAI or compatible APIs |
| `OPENAI_API_BASE` / `OPENAI_BASE_URL` | Base URL for OpenAI-compatible API |
| `ANTHROPIC_API_KEY` | API key for Anthropic Claude |
| `NVIDIA_API_KEY` | API key for NVIDIA inference API |
| `TARGET_MODEL` | Override the target model |

## Documentation

- [OpenCode Server Manual](run_switchyard_opencode_manual.md)
- [Anthropic Server Manual](run_switchyard_anthropic_manual.md)
- [Integration Tests](tests/offline_production_tests/README.md)
- [Benchmark Suite](benchmark/readme.md)
- [Secrets Setup](secrets/README.md)

## License

MIT
