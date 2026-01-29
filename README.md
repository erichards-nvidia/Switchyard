# Adaptive Inference Proxy

A chainable LLM proxy service with strategy pattern for intelligent model routing.

Adaptive Inference Proxy acts as a drop-in replacement for LiteLLM, allowing you to route requests through a chain of strategies before making the actual LLM call.

## Features

- **Strategy Pattern** — Chain multiple strategies together (routing, caching, logging, etc.)
- **LiteLLM Integration** — Access 100+ LLM providers with a unified interface
- **RouteLLM Integration** — Intelligent model routing to reduce costs while maintaining quality
- **OpenAI & Anthropic Compatible Server** — Run as a standalone proxy server
- **YAML Configuration** — Configure strategies via YAML files or programmatically
- **Sync & Async** — Full support for both synchronous and asynchronous operations

## Requirements

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- **Supported Platforms:** macOS, Linux

## Quick Start

### Installation with uv (Recommended)

The setup script auto-detects your operating system and handles platform-specific configuration.

#### macOS

```bash
# Clone the repository
git clone https://gitlab-master.nvidia.com/aire/agents/adaptive-inference-proxy.git
cd adaptive-inference-proxy

# Run setup (requires Xcode Command Line Tools)
./setup.sh

# Activate the virtual environment
source .venv/bin/activate
```

> **Note:** On macOS, the script will check for Xcode Command Line Tools and prompt you to install them if missing.

#### Linux

```bash
# Clone the repository
git clone https://gitlab-master.nvidia.com/aire/agents/adaptive-inference-proxy.git
cd adaptive-inference-proxy

# Ensure curl is installed (for uv installation)
# Ubuntu/Debian: sudo apt-get install curl
# Fedora/RHEL:   sudo dnf install curl
# Arch:          sudo pacman -S curl

# Run setup
./setup.sh

# Activate the virtual environment
source .venv/bin/activate
```

#### Setup Options

The setup script supports the following options on both platforms:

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
```

### As a Proxy Server

Run Adaptive Inference Proxy as a standalone server. Choose the script based on which API format you need:

```bash
# Start server with OpenAI format (/v1/chat/completions)
adaptive-llm-proxy-openai --port 8080

# Start server with Anthropic format (/v1/messages)
adaptive-llm-proxy-anthropic --port 8080
```

Each server exposes a single endpoint:
- `adaptive-llm-proxy-openai` → `/v1/chat/completions` (OpenAI/LiteLLM compatible)
- `adaptive-llm-proxy-anthropic` → `/v1/messages` (Anthropic compatible)

#### Claude Proxy with Custom OpenAI Backend (e.g., NVIDIA Inference API)

This example shows how to run an Anthropic-compatible proxy that forwards requests to an OpenAI-compatible backend like NVIDIA's inference API. This is useful for tools like Claude Code that expect the Anthropic API format.

```bash
# Set environment variables for the backend
export OPENAI_API_BASE=https://inference-api.nvidia.com/v1
export OPENAI_API_KEY=your-nvidia-api-key

# Start the Claude-compatible proxy with RL data logging
uv run adaptive-llm-proxy-anthropic --port 8080 --enable-rl-logging

# Or without RL logging
uv run adaptive-llm-proxy-anthropic --port 8080
```

**CLI Options:**

| Option | Description |
|--------|-------------|
| `--host` | Host to bind to (default: 0.0.0.0) |
| `--port`, `-p` | Port to bind to (default: 4000) |
| `--reload` | Enable auto-reload for development |
| `--enable-rl-logging` | Enable RL data logging for training data collection |
| `--rl-log-dir` | Directory for RL data logs (default: ./rl_data) |

**Testing with curl:**

```bash
curl -X POST http://localhost:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: any-key" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "nvidia/openai/gpt-oss-120b",
    "max_tokens": 1024,
    "stream": true,
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ]
  }'
```

**Using with Claude Code:**

Configure Claude Code to use your proxy as a custom API endpoint:

```bash
# In Claude Code settings or environment
export ANTHROPIC_BASE_URL=http://localhost:8080
export ANTHROPIC_API_KEY=any-key
```

## Available Strategies

| Strategy | Description | Optional Dependency |
|----------|-------------|---------------------|
| `LITELLM` | Unified LLM provider access (100+ providers) | Included |
| `ROUTELLM` | Intelligent routing between strong/weak models | `uv pip install ".[routellm]"` |
| `STATS` | Request statistics and logging | Included |

## Configuration Reference

### LiteLLM Strategy Config

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `model` | str | None | Model name (e.g., `openai/gpt-4`) |
| `api_base` | str | None | Custom API base URL |
| `api_key` | str | None | API key (or use env var) |
| `timeout` | float | None | Request timeout in seconds |
| `max_retries` | int | 2 | Maximum retry attempts |
| `drop_params` | bool | True | Drop unsupported params |

### RouteLLM Strategy Config

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `router_type` | str | "mf" | Router type: `mf`, `bert`, `sw_ranking` |
| `strong_model` | str | "gpt-4" | Model for complex queries |
| `weak_model` | str | "gpt-3.5-turbo" | Model for simple queries |
| `threshold` | float | 0.5 | Routing threshold (0.0-1.0) |

## Project Structure

```
adaptive_llm_proxy/
├── __init__.py                 # Package exports
├── adaptive_llm_proxy.py       # Main proxy class
├── adaptive_llm_proxy_config.py    # Configuration classes
├── server/                     # Proxy server implementation
│   ├── adaptive_llm_proxy_server.py
│   └── endpoints/              # API endpoints
│       ├── openai_endpoint.py
│       └── anthropic_endpoint.py
└── strategy/                   # Strategy implementations
    ├── adaptive_llm_proxy_litellm_strategy.py
    ├── adaptive_llm_proxy_routellm_strategy.py
    └── adaptive_llm_proxy_stats_strategy.py
```

## Examples

See the `examples/` directory for complete examples:

- `adaptive_llm_proxy_example.py` — Basic usage with RouteLLM
- `adaptive_llm_proxy_litellm_example.py` — LiteLLM with NVIDIA API

## Development

```bash
# Install with dev dependencies
./setup.sh --dev
source .venv/bin/activate

# Or use uv directly
uv sync --extra dev

# Run tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=adaptive_llm_proxy

# Lint code
uv run ruff check .

# Type check
uv run mypy adaptive_llm_proxy
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | API key for OpenAI or compatible APIs |
| `ANTHROPIC_API_KEY` | API key for Anthropic Claude |

## License

MIT
