# Router Plugin Architecture

NemoSwitchyard supports pluggable routers through a simple abstract interface. A router plugin handles one concern — **deciding which model should serve a request** — while the framework handles the rest (LLM calls, context trimming, stats, streaming).

## Architecture

```
Request
  │
  ▼
┌──────────────────────────────────────────┐
│  NemoSwitchyardPluginRouterStrategy      │
│  (LLM call plumbing: LiteLLM, context    │
│   trimming, stats, request sanitization) │
│                                          │
│   ┌──────────────────────────────────┐   │
│   │  NemoSwitchyardRouterPlugin      │   │
│   │  (your routing logic here)       │   │
│   │                                  │   │
│   │  route(prompt, messages)         │   │
│   │       → RoutingDecision(model)   │   │
│   └──────────────────────────────────┘   │
└──────────────────────────────────────────┘
  │
  ▼
LiteLLM → LLM Backend
```

**Key files:**

| File | Purpose |
|------|---------|
| `nemo_switchyard/router_plugin.py` | `NemoSwitchyardRouterPlugin` ABC and `RoutingDecision` dataclass |
| `nemo_switchyard/nemo_switchyard_plugin_router_strategy_config.py` | `PluginRouterStrategyConfig` — LLM call settings (api_base, api_key, etc.) |
| `nemo_switchyard/strategy/nemo_switchyard_plugin_router_strategy.py` | `NemoSwitchyardPluginRouterStrategy` — wraps any plugin into a full strategy |
| `nemo_switchyard/plugins/` | Concrete plugin implementations |

## Writing a Custom Plugin

### 1. Implement the interface

```python
from nemo_switchyard.router_plugin import NemoSwitchyardRouterPlugin, RoutingDecision

class MyRouter(NemoSwitchyardRouterPlugin):
    @property
    def name(self) -> str:
        return "my-router"

    def route(self, prompt, messages, **kwargs):
        if prompt and "math" in prompt.lower():
            return RoutingDecision(model="gpt-4o", metadata={"reason": "math"})
        return RoutingDecision(model="gpt-4o-mini", metadata={"reason": "simple"})
```

### 2. Wire it into the strategy

```python
from nemo_switchyard.strategy.nemo_switchyard_plugin_router_strategy import (
    NemoSwitchyardPluginRouterStrategy,
)
from nemo_switchyard.nemo_switchyard_plugin_router_strategy_config import (
    PluginRouterStrategyConfig,
)

strategy = NemoSwitchyardPluginRouterStrategy(
    config=PluginRouterStrategyConfig(
        default_model="gpt-4o",
        api_base="https://api.openai.com/v1",
        api_key="sk-...",
    ),
    router=MyRouter(),
)
```

### 3. Run it as a server

```python
from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.server.nemo_switchyard_server import NemoSwitchyardServer
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig
from nemo_switchyard.server.endpoints import HealthEndpoint, OpenAIChatEndpoint

server = NemoSwitchyardServer(
    switchyard=NemoSwitchyard([strategy]),
    endpoints=[HealthEndpoint(), OpenAIChatEndpoint()],
    config=NemoSwitchyardServerConfig(host="0.0.0.0", port=4000),
)
server.serve()
```

### Plugin interface

| Method | Required | Description |
|--------|----------|-------------|
| `route(prompt, messages, **kwargs)` | Yes | Return a `RoutingDecision` with the target model |
| `aroute(prompt, messages, **kwargs)` | No | Async version of `route` (defaults to sync) |
| `initialize()` | No | One-time setup (load models, open connections) |
| `name` | No | Human-readable name for logs/stats (defaults to class name) |
| `get_stats()` | No | Return custom metrics for the `/v1/routing/stats` endpoint |
| `reset_stats()` | No | Reset custom metrics |
| `shutdown()` | No | Cleanup hook (close connections, release resources) |

## Included Plugin: vLLM Semantic Router

Routes requests through a running [vLLM Semantic Router](https://github.com/vllm-project/semantic-router) instance. The vLLM-SR service classifies queries using local BERT models and priority-based decision rules across multiple signal types (keywords, embeddings, domains).

### Prerequisites

#### 1. Install the vLLM-SR CLI

```bash
# Clone the semantic-router repo
git clone https://github.com/vllm-project/semantic-router.git
cd semantic-router

# Create and activate a virtualenv
python -m venv vsr
source vsr/bin/activate

# Install the vllm-sr CLI tool
cd src/vllm-sr
pip install -e .
cd ../..
```

#### 2. Set your API key

```bash
# NVIDIA Inference API key (vllm-sr passes this into the container)
export OPENAI_API_KEY="nvapi-..."
```

#### 3. Start the vLLM-SR service

```bash
# Using the NVIDIA config (routes to nvidia/openai/gpt-oss-120b and gpt-oss-20b)
vllm-sr serve --config config.nvidia.yaml
```

This pulls the `ghcr.io/vllm-project/semantic-router/vllm-sr:latest` Docker image and starts the router container. On first run it downloads the BERT classification models. Startup takes ~1-2 minutes.

Once healthy, the Classification API is available at `http://localhost:8081/api/v1/classify/intent`.

#### 4. Verify it's running

```bash
curl -s http://localhost:8081/api/v1/classify/intent \
    -H "Content-Type: application/json" \
    -d '{"text": "What is 2+2?"}' | python3 -m json.tool
```

You should see a JSON response with `recommended_model`, `routing_decision`, `classification`, and `matched_signals` fields.

#### Requirements

- Docker (the vLLM-SR service runs as a container)
- Python 3.10+ (for the `vllm-sr` CLI)
- `OPENAI_API_KEY` set to your NVIDIA API key

### Quick start

```bash
python -m nemo_switchyard.server.run_vllm_sr_server \
    --classification-url http://localhost:8081/api/v1/classify/intent \
    --default-model openai/nvidia/openai/gpt-oss-120b \
    --api-base https://inference-api.nvidia.com/v1 \
    --api-key "$OPENAI_API_KEY" \
    --model-mapping '{"nvidia/openai/gpt-oss-120b":"openai/nvidia/openai/gpt-oss-120b","nvidia/openai/gpt-oss-20b":"openai/nvidia/openai/gpt-oss-20b"}' \
    --port 4000
```

The server prints copy-pasteable curl and TerminalBench commands on startup.

### Programmatic usage

```python
from nemo_switchyard.nemo_switchyard_recipes import NemoSwitchyardRecipes

switchyard = NemoSwitchyardRecipes.vllm_semantic_router_recipe(
    classification_url="http://localhost:8081/api/v1/classify/intent",
    default_model="openai/nvidia/openai/gpt-oss-120b",
    api_base="https://inference-api.nvidia.com/v1",
    api_key="nvapi-...",
    model_mapping={
        "nvidia/openai/gpt-oss-120b": "openai/nvidia/openai/gpt-oss-120b",
        "nvidia/openai/gpt-oss-20b": "openai/nvidia/openai/gpt-oss-20b",
    },
)
```

### Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--classification-url` | `http://localhost:8081/api/v1/classify/intent` | vLLM-SR classification endpoint |
| `--default-model` | `openai/nvidia/openai/gpt-oss-120b` | Fallback when classification fails |
| `--api-base` | None | LLM backend URL |
| `--api-key` | None | LLM backend API key |
| `--model-mapping` | None | JSON map of vLLM-SR model names → LiteLLM model names |
| `--classification-timeout` | 10.0 | HTTP timeout for classification requests (seconds) |
| `--max-context-tokens` | 0 | Max input tokens for context trimming (0 = disabled) |
| `--port` | 4000 | Server port |

## Testing

```bash
# Unit tests (mocked, no external services needed)
uv run pytest tests/test_plugin_router.py -v

# Live integration test against a running vLLM-SR instance
python test_vllm_sr_live.py --classify-only

# Full pipeline (classification + LLM call)
OPENAI_API_KEY=nvapi-... python test_vllm_sr_live.py
```
