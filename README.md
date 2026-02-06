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
./setup.sh --benchmark  # Benchmark dependencies
./setup.sh --routellm   # RouteLLM support
./setup.sh --test       # Dev + Claude CLI + OpenCode CLI
./setup.sh --all        # All optional dependencies
./setup.sh --python 3.12 --dev  # Specify Python version
```

#### Direct uv Commands

```bash
uv sync                 # Basic install (creates .venv)
uv sync --extra dev     # Development dependencies
uv sync --extra routellm
uv sync --extra benchmark
uv sync --all-extras    # Everything
```

### Run the Server

Three CLI entry points are available:

| Command | API Format | Endpoint | Use With |
|---------|------------|----------|----------|
| `nemo-switchyard-openai` | OpenAI | `/v1/chat/completions` | OpenAI clients |
| `nemo-switchyard-anthropic` | Anthropic | `/v1/messages` | Claude Code, Anthropic clients |
| `nemo-switchyard-opencode` | OpenAI | `/v1/chat/completions` | OpenCode CLI (RL logging on by default) |

```bash
# OpenAI-compatible server
export OPENAI_API_KEY="your-api-key"
nemo-switchyard-openai --port 4000

# Anthropic-compatible server
export OPENAI_API_KEY="your-api-key"
nemo-switchyard-anthropic --port 4000

# OpenCode server (RL logging enabled by default)
export OPENAI_API_KEY="your-api-key"
nemo-switchyard-opencode --port 4000
```

Or use the shell scripts:

```bash
./run_switchyard_openai.sh
./run_switchyard_anthropic.sh
./run_switchyard_opencode.sh
```

#### RL Logging with NVIDIA Backend

```bash
export OPENAI_API_KEY="your-nvidia-api-key"
export OPENAI_API_BASE="https://integrate.api.nvidia.com/v1"
export TARGET_MODEL="nvidia/openai/gpt-oss-120b"

nemo-switchyard-anthropic \
  --port 8080 \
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

### LiteLLM Strategy (100+ Providers)

Requires `uv sync --extra litellm`.

```python
from nemo_switchyard import NemoSwitchyard, NemoSwitchyardLiteLLMStrategy

strategies = [NemoSwitchyardLiteLLMStrategy()]
switchyard = NemoSwitchyard(strategies)

response = switchyard.completion(
    model="openai/gpt-4",
    messages=[{"role": "user", "content": "Hello!"}],
    temperature=0.7,
    max_tokens=256,
)
```

### RouteLLM Strategy (Cost Optimization)

Requires `uv sync --extra routellm` and `OPENAI_API_KEY` set.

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
| `LiteLLMStrategy` | Unified access to 100+ LLM providers via LiteLLM (optional dependency) |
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
| `RLDataLoggingStrategy` | Capture non-streaming responses in JSONL format (SFT, preference, conversational) |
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
│   ├── nemo_switchyard.py                 # Main NemoSwitchyard class
│   ├── proxy_context.py                   # Shared context for strategy chain
│   ├── nemo_switchyard_exceptions.py      # Custom exceptions
│   ├── nemo_switchyard_*_config.py        # Strategy configuration dataclasses
│   ├── server/
│   │   ├── nemo_switchyard_server.py      # FastAPI app factory and uvicorn launcher
│   │   ├── nemo_switchyard_server_config.py
│   │   ├── run_openai_server.py           # CLI: nemo-switchyard-openai
│   │   ├── run_anthropic_server.py        # CLI: nemo-switchyard-anthropic
│   │   ├── run_opencode_server.py         # CLI: nemo-switchyard-opencode
│   │   └── endpoints/
│   │       ├── openai_endpoint.py         # /v1/chat/completions
│   │       └── anthropic_endpoint.py      # /v1/messages
│   ├── strategy/                          # All strategy implementations
│   ├── translation/
│   │   └── anthropic_openai.py            # Bidirectional format conversion
│   └── processor/
│       ├── log_entry_processor.py         # Abstract base
│       ├── message_history_processor.py   # Conversation history format
│       └── pair_processor.py              # Request-response pair format
├── examples/                              # Usage examples
├── tests/
│   ├── test_processors.py                 # Unit tests
│   ├── test_benchmark_utils.py
│   └── offline_production_tests/          # End-to-end integration tests
├── benchmark/                             # Benchmark suite (BFCL, HLE, GAIA, etc.)
├── secrets/                               # API keys (git-ignored)
├── run_switchyard_openai.sh
├── run_switchyard_anthropic.sh
├── run_switchyard_opencode.sh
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

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | API key for OpenAI or compatible APIs |
| `OPENAI_API_BASE` / `OPENAI_BASE_URL` | Base URL for OpenAI-compatible API |
| `ANTHROPIC_API_KEY` | API key for Anthropic Claude |
| `NVIDIA_API_KEY` | API key for NVIDIA inference API |
| `TARGET_MODEL` | Override the target model for LiteLLM strategy |

## Documentation

- [OpenCode Server Manual](run_switchyard_opencode_manual.md)
- [Anthropic Server Manual](run_switchyard_anthropic_manual.md)
- [Integration Tests](tests/offline_production_tests/README.md)
- [Benchmark Suite](benchmark/readme.md)
- [Secrets Setup](secrets/README.md)

## License

MIT
