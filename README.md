# Adaptive Inference Proxy

A chainable LLM proxy service with strategy pattern for intelligent model routing and RL data collection.

## Features

- **Strategy Pattern** — Chain multiple strategies together (routing, caching, logging, etc.)
- **LiteLLM Integration** — Access 100+ LLM providers with a unified interface
- **RouteLLM Integration** — Intelligent model routing to reduce costs while maintaining quality
- **OpenAI & Anthropic Compatible Server** — Run as a standalone proxy server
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
git clone https://gitlab-master.nvidia.com/aire/agents/adaptive-inference-proxy.git
cd adaptive-inference-proxy

# Run setup
./setup.sh

# Activate the virtual environment
source .venv/bin/activate
```

#### Setup Options

```bash
<<<<<<< HEAD
./setup.sh --dev       # Development dependencies (pytest, ruff, mypy)
./setup.sh --routellm  # RouteLLM support
./setup.sh --all       # All optional dependencies
./setup.sh --help      # Show all options
=======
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
uv run adaptive-llm-proxy-openai --help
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
from adaptive_llm_proxy import (
    AdaptiveLLMProxy,
    AdaptiveLLMProxyConfig,
    AdaptiveLLMProxyStrategyEnum,
    AdaptiveLLMProxyLiteLLMStrategyConfig,
)

# Create configuration
config = AdaptiveLLMProxyConfig(
    strategies=[AdaptiveLLMProxyStrategyEnum.LITELLM],
    strategy_configs={
        AdaptiveLLMProxyStrategyEnum.LITELLM: AdaptiveLLMProxyLiteLLMStrategyConfig(
            model="openai/gpt-4",
            api_base="https://api.openai.com/v1",
        )
    }
)

# Create proxy
proxy = AdaptiveLLMProxy(config)

# Synchronous completion
response = proxy.completion(
    messages=[{"role": "user", "content": "Hello!"}],
    temperature=0.7,
    max_tokens=256,
)
print(response.choices[0].message.content)

# Asynchronous completion
response = await proxy.acompletion(
    messages=[{"role": "user", "content": "Hello!"}],
)
```

#### Using YAML Configuration

Create a config file `config.yaml`:

```yaml
strategies:
  - litellm

strategy_configs:
  litellm:
    model: openai/gpt-4
    api_base: https://api.openai.com/v1
    timeout: 30.0
    max_retries: 2
```

Load and use:

```python
from adaptive_llm_proxy import AdaptiveLLMProxy, AdaptiveLLMProxyConfig

config = AdaptiveLLMProxyConfig.from_yaml("config.yaml")
proxy = AdaptiveLLMProxy(config)

response = proxy.completion(
    messages=[{"role": "user", "content": "Hello!"}]
)
```

#### Using RouteLLM Strategy

> **Note**: RouteLLM requires the `OPENAI_API_KEY` environment variable to be set.

```python
import os
os.environ["OPENAI_API_KEY"] = "your-api-key"

from adaptive_llm_proxy import (
    AdaptiveLLMProxy,
    AdaptiveLLMProxyConfig,
    AdaptiveLLMProxyStrategyEnum,
    AdaptiveLLMProxyRouteLLMStrategyConfig,
)

config = AdaptiveLLMProxyConfig(
    strategies=[AdaptiveLLMProxyStrategyEnum.ROUTELLM],
    strategy_configs={
        AdaptiveLLMProxyStrategyEnum.ROUTELLM: AdaptiveLLMProxyRouteLLMStrategyConfig(
            router_type="mf",
            strong_model="gpt-4",
            weak_model="gpt-3.5-turbo",
            threshold=0.5,
        )
    }
)

proxy = AdaptiveLLMProxy(config)
response = proxy.completion(
    messages=[{"role": "user", "content": "What is 2+2?"}]
)
>>>>>>> main
```

### As a Proxy Server

Two server modes are available depending on your client's API format:

| Server | Endpoint | Use With |
|--------|----------|----------|
| `adaptive-llm-proxy-openai` | `/v1/chat/completions` | OpenCode, OpenAI clients |
| `adaptive-llm-proxy-anthropic` | `/v1/messages` | Claude Code, Anthropic clients |

**Quick start:**

```bash
# OpenAI-compatible server (for OpenCode)
export OPENAI_API_KEY="your-api-key"
./run_proxy_open_code.sh

# Anthropic-compatible server (for Claude Code)
export ANTHROPIC_API_KEY="your-api-key"
./run_proxy_anthropic.sh
```

**Detailed documentation:**
- [OpenCode Proxy Manual](run_proxy_open_code_manual.md) — Full setup for OpenCode CLI
- [Anthropic Proxy Manual](run_proxy_anthropic_manual.md) — Full setup for Claude Code CLI

### As a Python Library

```python
from adaptive_llm_proxy import AdaptiveLLMProxy
from adaptive_llm_proxy.strategy import AdaptiveLLMProxyLiteLLMStrategy

strategies = [AdaptiveLLMProxyLiteLLMStrategy()]
proxy = AdaptiveLLMProxy(strategies)

# Synchronous
response = proxy.completion(
    model="openai/gpt-4",
    messages=[{"role": "user", "content": "Hello!"}],
)

# Asynchronous
response = await proxy.acompletion(
    model="openai/gpt-4",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

See `examples/` directory for more complete examples.

## Available Strategies

| Strategy | Description | Use Case |
|----------|-------------|----------|
| `LiteLLM` | Unified LLM provider access (100+ providers) | Backend routing |
| `OpenAIClient` | Direct OpenAI SDK client | OpenAI-compatible backends |
| `RouteLLM` | Intelligent routing between strong/weak models | Cost optimization |
| `StreamingDataLogging` | Capture streaming responses for RL training | Data collection |
| `RLDataLogging` | Capture non-streaming responses for RL training | Data collection |
| `RequestBuffer` | Store original request in context | Logging support |
| `Debug` | Print request/response to terminal | Debugging |
| `Stats` | Request statistics and logging | Monitoring |

## Project Structure

```
adaptive-inference-proxy/
├── adaptive_llm_proxy/
│   ├── __init__.py
│   ├── adaptive_llm_proxy.py              # Main proxy class
│   ├── proxy_context.py                   # Request context
│   ├── server/
│   │   ├── adaptive_llm_proxy_server.py   # FastAPI server
│   │   ├── run_opencode_server.py         # OpenCode entry point
│   │   ├── run_anthropic_server.py        # Anthropic entry point
│   │   └── endpoints/
│   │       ├── openai_endpoint.py         # /v1/chat/completions
│   │       └── anthropic_endpoint.py      # /v1/messages
│   └── strategy/
│       ├── adaptive_llm_proxy_strategy.py           # Base class
│       ├── adaptive_llm_proxy_litellm_strategy.py
│       ├── adaptive_llm_proxy_openai_client_strategy.py
│       ├── adaptive_llm_proxy_streaming_data_logging_strategy.py
│       ├── adaptive_llm_proxy_rl_data_logging_strategy.py
│       └── ...
├── tests/
│   └── integration/                       # End-to-end tests
├── examples/
├── secrets/                               # API keys (git-ignored)
├── tmp/                                   # Test data (git-ignored)
├── run_proxy_open_code.sh                 # OpenCode launcher
├── run_proxy_open_code_manual.md          # OpenCode documentation
├── run_proxy_anthropic.sh                 # Anthropic launcher
├── run_proxy_anthropic_manual.md          # Anthropic documentation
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
mypy adaptive_llm_proxy
```

### Integration Tests

Integration tests verify the full proxy flow with real API calls.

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

- [OpenCode Proxy Manual](run_proxy_open_code_manual.md)
- [Anthropic Proxy Manual](run_proxy_anthropic_manual.md)
- [Offline Production Tests](tests/offline_production_tests/README.md)
- [Secrets Setup](secrets/README.md)

## License

MIT
