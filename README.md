# NemoLLMProxy

A chainable LLM proxy service with strategy pattern for intelligent model routing.

NemoLLMProxy acts as a drop-in replacement for LiteLLM, allowing you to route requests through a chain of strategies before making the actual LLM call.

## Features

- **Strategy Pattern**: Chain multiple strategies together (routing, caching, logging, etc.)
- **LiteLLM Integration**: Access 100+ LLM providers with a unified interface
- **RouteLLM Integration**: Intelligent model routing to reduce costs while maintaining quality
- **YAML Configuration**: Configure strategies via YAML files or programmatically
- **Sync & Async**: Full support for both synchronous and asynchronous operations

## Installation

### Basic Installation (LiteLLM only)

```bash
pip install .
```

### With RouteLLM Support

```bash
pip install ".[routellm]"
```

### Development Installation

```bash
pip install -e ".[dev]"
```

### Full Installation (all features)

```bash
pip install ".[all]"
```

## Quick Start

### Using LiteLLM Strategy

```python
from nemo_llm_proxy import (
    NemoLLMProxy,
    NemoLLMProxyConfig,
    NemoLLMProxyStrategyEnum,
    NemoLLMProxyLiteLLMStrategyConfig,
)

# Create configuration
config = NemoLLMProxyConfig(
    strategies=[NemoLLMProxyStrategyEnum.LITELLM],
    strategy_configs={
        NemoLLMProxyStrategyEnum.LITELLM: NemoLLMProxyLiteLLMStrategyConfig(
            model="openai/nvidia/nvidia/Nemotron-3-Nano-30B-A3B",
            api_base="https://inference-api.nvidia.com",
        )
    }
)

# Create proxy
proxy = NemoLLMProxy(config)

# Make completion request (sync)
response = proxy.completion(
    messages=[{"role": "user", "content": "Hello!"}],
    temperature=0.7,
    max_tokens=256,
)
print(response.choices[0].message.content)

# Make completion request (async)
response = await proxy.acompletion(
    messages=[{"role": "user", "content": "Hello!"}],
)
```

### Using YAML Configuration

Create a config file `config.yaml`:

```yaml
strategies:
  - litellm

strategy_configs:
  litellm:
    model: openai/nvidia/nvidia/Nemotron-3-Nano-30B-A3B
    api_base: https://inference-api.nvidia.com
    timeout: 30.0
    max_retries: 2
```

Load and use:

```python
from nemo_llm_proxy import NemoLLMProxy, NemoLLMProxyConfig

config = NemoLLMProxyConfig.from_yaml("config.yaml")
proxy = NemoLLMProxy(config)

response = proxy.completion(
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### Using RouteLLM Strategy

> **Note**: RouteLLM requires the `OPENAI_API_KEY` environment variable to be set.

```python
import os
os.environ["OPENAI_API_KEY"] = "your-api-key"

from nemo_llm_proxy import (
    NemoLLMProxy,
    NemoLLMProxyConfig,
    NemoLLMProxyStrategyEnum,
    NemoLLMProxyRouteLLMStrategyConfig,
)

config = NemoLLMProxyConfig(
    strategies=[NemoLLMProxyStrategyEnum.ROUTELLM],
    strategy_configs={
        NemoLLMProxyStrategyEnum.ROUTELLM: NemoLLMProxyRouteLLMStrategyConfig(
            router_type="mf",
            strong_model="gpt-4",
            weak_model="gpt-3.5-turbo",
            threshold=0.5,
        )
    }
)

proxy = NemoLLMProxy(config)
response = proxy.completion(
    messages=[{"role": "user", "content": "What is 2+2?"}]
)
```

## Available Strategies

| Strategy | Description | Optional Dependency |
|----------|-------------|---------------------|
| `LITELLM` | Unified LLM provider access (100+ providers) | Included |
| `ROUTELLM` | Intelligent routing between strong/weak models | `pip install ".[routellm]"` |

## Configuration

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
| `router_type` | str | "mf" | Router type: "mf", "bert", "sw_ranking" |
| `strong_model` | str | "gpt-4" | Model for complex queries |
| `weak_model` | str | "gpt-3.5-turbo" | Model for simple queries |
| `threshold` | float | 0.5 | Routing threshold (0.0-1.0) |

## Examples

See the `examples/` directory for complete examples:

- `nemo_llm_proxy_example.py` - Basic usage with RouteLLM
- `nemo_llm_proxy_litellm_example.py` - LiteLLM with NVIDIA API

## Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | API key for OpenAI, NVIDIA, or other compatible APIs |
| `ANTHROPIC_API_KEY` | API key for Anthropic Claude |

## License

MIT
