# Nemo Switchyard

A chainable LLM routing service with strategy pattern for intelligent model switching and RL data collection.

## Features

- **Strategy Pattern** — Chain multiple strategies together (routing, caching, logging, etc.)
- **LiteLLM Integration** — Access 100+ LLM providers with a unified interface
- **RouteLLM Integration** — Intelligent model routing to reduce costs while maintaining quality
- **OpenAI & Anthropic Compatible Server** — Run as a standalone server
- **RL Data Logging** — Capture conversation traces for reinforcement learning training
- **Streaming Support** — Full streaming support with response capture for RL logging

## Requirements

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- **Supported Platforms:** macOS, Linux

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard.git
cd nemo-switchyard

# Run setup
./setup.sh

# Activate the virtual environment
source .venv/bin/activate
```

#### Setup Options

```bash
# Development installation (includes pytest, ruff, mypy)
./setup.sh --dev

# Benchmark installation (includes benchmark dependencies)
./setup.sh --benchmark

# With RouteLLM support
./setup.sh --routellm

# All optional dependencies
./setup.sh --all

# Specify Python version
./setup.sh --python 3.12 --dev

# Show all options
./setup.sh --help
```

### Direct uv Commands (if uv is already installed)

If you already have [uv](https://github.com/astral-sh/uv) installed, you can skip the setup script:

```bash
# Basic installation (creates .venv automatically)
uv sync

# With development dependencies
uv sync --extra dev

# With RouteLLM support
uv sync --extra routellm

# With benchmark dependencies
uv sync --extra benchmark

# All optional dependencies
uv sync --all-extras

# Run commands in the virtual environment
uv run pytest
uv run nemo-switchyard-openai --help
```

### Installation with pip

If you prefer to use pip instead of uv:

```bash
# Basic installation
uv pip install .

# With RouteLLM support
uv pip install ".[routellm]"

# Development installation
uv pip install -e ".[dev]"

# Full installation (all features)
uv pip install ".[all]"
```

## Usage

### As a Python Library

#### Basic Example with LiteLLM Strategy

```python
from nemo_switchyard import NemoSwitchyard, NemoSwitchyardLiteLLMStrategy

# Create switchyard with LiteLLM strategy
strategies = [NemoSwitchyardLiteLLMStrategy()]
switchyard = NemoSwitchyard(strategies)

# Synchronous completion
response = switchyard.completion(
    model="openai/gpt-4",
    messages=[{"role": "user", "content": "Hello!"}],
    temperature=0.7,
    max_tokens=256,
)
print(response.choices[0].message.content)

# Asynchronous completion
response = await switchyard.acompletion(
    model="openai/gpt-4",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

#### Using OpenAI Client Strategy

For direct OpenAI SDK usage with custom endpoints:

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

response = switchyard.completion(
    messages=[{"role": "user", "content": "Hello!"}]
)
```

#### Using RouteLLM Strategy

> **Note**: RouteLLM requires the `OPENAI_API_KEY` environment variable to be set.

```python
import os
os.environ["OPENAI_API_KEY"] = "your-api-key"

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

#### Model Comparison Strategy (A/B Testing)

Compare responses from two models for offline analysis:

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
    sampling_rate=0.1,  # Compare 10% of traffic
    log_dir="./logs/model_comparison",
)

strategies = [
    NemoSwitchyardRequestBufferStrategy(),
    NemoSwitchyardModelComparisonStrategy(config),
]
switchyard = NemoSwitchyard(strategies)

# Requests may be sampled for comparison; logs written to log_dir
response = switchyard.completion(messages=[...])
```

### As a Server

Two server modes are available depending on your client's API format:

| Server | Endpoint | Use With |
|--------|----------|----------|
| `nemo-switchyard-openai` | `/v1/chat/completions` | OpenCode, OpenAI clients |
| `nemo-switchyard-anthropic` | `/v1/messages` | Claude Code, Anthropic clients |

**Quick start:**

```bash
# OpenAI-compatible server (for OpenCode)
export OPENAI_API_KEY="your-api-key"
./run_switchyard_opencode.sh

# Anthropic-compatible server (for Claude Code)
export ANTHROPIC_API_KEY="your-api-key"
./run_switchyard_anthropic.sh
```

**With NVIDIA backend and RL logging:**

```bash
# Start proxy with NVIDIA Inference API and trace collection
export OPENAI_API_KEY="your-nvidia-api-key"
export OPENAI_API_BASE="https://inference-api.nvidia.com/v1"
export TARGET_MODEL="nvidia/openai/gpt-oss-120b"

./run_switchyard_anthropic.sh \
  --port 8080 \
  --enable-rl-logging \
  --rl-log-dir "./traces"

# In another terminal, point Claude Code to the proxy
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
claude "Your prompt here"
```

**Detailed documentation:**
- [OpenCode Server Manual](run_switchyard_opencode_manual.md) — Full setup for OpenCode CLI
- [Anthropic Server Manual](run_switchyard_anthropic_manual.md) — Full setup for Claude Code CLI

See `examples/` directory for more complete examples.

## Available Strategies

| Strategy | Description | Use Case |
|----------|-------------|----------|
| `LiteLLM` | Unified LLM provider access (100+ providers) | Backend routing |
| `OpenAIClient` | Direct OpenAI SDK client | OpenAI-compatible backends |
| `RouteLLM` | Intelligent routing between strong/weak models | Cost optimization |
| `ModelComparison` | A/B testing between two models with logging | Model evaluation |
| `StreamingDataLogging` | Capture streaming responses for RL training | Data collection |
| `RLDataLogging` | Capture non-streaming responses for RL training | Data collection |
| `RequestBuffer` | Store original request in context | Logging support |
| `Debug` | Print request/response to terminal | Debugging |
| `Stats` | Request statistics and logging | Monitoring |

## Project Structure

```
nemo-switchyard/
├── nemo_switchyard/
│   ├── __init__.py
│   ├── nemo_switchyard.py              # Main switchyard class
│   ├── proxy_context.py                # Request context
│   ├── server/
│   │   ├── nemo_switchyard_server.py   # FastAPI server
│   │   ├── run_opencode_server.py      # OpenCode entry point
│   │   ├── run_anthropic_server.py     # Anthropic entry point
│   │   └── endpoints/
│   │       ├── openai_endpoint.py      # /v1/chat/completions
│   │       └── anthropic_endpoint.py   # /v1/messages
│   └── strategy/
│       ├── nemo_switchyard_strategy.py           # Base class
│       ├── nemo_switchyard_litellm_strategy.py
│       ├── nemo_switchyard_openai_client_strategy.py
│       ├── nemo_switchyard_streaming_data_logging_strategy.py
│       ├── nemo_switchyard_rl_data_logging_strategy.py
│       └── ...
├── tests/
│   └── integration/                    # End-to-end tests
├── examples/
├── secrets/                            # API keys (git-ignored)
├── tmp/                                # Test data (git-ignored)
├── run_switchyard_opencode.sh          # OpenCode launcher
├── run_switchyard_opencode_manual.md   # OpenCode documentation
├── run_switchyard_anthropic.sh         # Anthropic launcher
├── run_switchyard_anthropic_manual.md  # Anthropic documentation
└── setup.sh
```

## Development

```bash
# Install with dev dependencies
./setup.sh --dev
source .venv/bin/activate

# Run unit tests
pytest tests/ -v

# Run integration tests (requires API credentials)
pytest tests/offline_production_tests/ -v

# Lint and type check
ruff check .
mypy nemo_switchyard
```

### Integration Tests

Integration tests verify the full server flow with real API calls.

**Setup:**
```bash
# Option 1: Environment variable
export NVIDIA_API_KEY="your-key"

# Option 2: Secrets file
cp secrets/secrets.template.json secrets/secrets.json
# Edit secrets/secrets.json with your credentials
```

**Run:**
```bash
pytest tests/offline_production_tests/ -v
```

See [tests/offline_production_tests/README.md](tests/offline_production_tests/README.md) for details.

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | API key for OpenAI or compatible APIs |
| `OPENAI_BASE_URL` | Base URL for OpenAI-compatible API |
| `ANTHROPIC_API_KEY` | API key for Anthropic Claude |
| `NVIDIA_API_KEY` | API key for NVIDIA inference API |

## Documentation

- [OpenCode Server Manual](run_switchyard_opencode_manual.md)
- [Anthropic Server Manual](run_switchyard_anthropic_manual.md)
- [Offline Production Tests](tests/offline_production_tests/README.md)
- [Secrets Setup](secrets/README.md)

## License

MIT
