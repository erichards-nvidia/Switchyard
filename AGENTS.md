# AGENTS.md — Nemo Switchyard

Nemo Switchyard is a Python control plane library for LLM traffic orchestration. It sits between client applications (OpenCode, Claude Code, OpenAI clients) and LLM backends, providing strategy-chained request processing: routing, protocol translation, logging, A/B testing, and more.

## Project Structure

```
nemo_switchyard/
├── core/                               # Core library (no server dependencies)
│   ├── nemo_switchyard.py              # Orchestrator — chains strategies, injects LLMClientPool
│   ├── proxy_context.py                # Shared request context (ProxyContext dataclass)
│   ├── nemo_switchyard_recipes.py      # Pre-built strategy configurations
│   ├── nemo_switchyard_exceptions.py   # Custom exception hierarchy
│   ├── llm_client.py                   # LLM client abstractions (OpenAILLMClient, AnthropicHTTPClient, LiteLLMClient)
│   ├── llm_client_pool.py             # Shared client registry — dispatches calls by model name
│   └── router_plugin.py               # Abstract router plugin interface
├── config/                             # Strategy configuration dataclasses
│   ├── nemo_switchyard_openai_client_strategy_config.py
│   ├── nemo_switchyard_routellm_strategy_config.py
│   ├── nemo_switchyard_model_comparison_strategy_config.py
│   ├── nemo_switchyard_streaming_data_logging_strategy_config.py
│   ├── nemo_switchyard_debug_strategy_config.py
│   ├── nemo_switchyard_plugin_router_strategy_config.py
│   ├── nemo_switchyard_stats_strategy_config.py
│   └── nemo_switchyard_translator_strategy_config.py
├── strategy/                           # Strategy implementations (the core abstraction)
│   ├── nemo_switchyard_strategy.py     # Abstract base class — read this first
│   ├── nemo_switchyard_openai_client_strategy.py
│   ├── nemo_switchyard_routellm_strategy.py
│   ├── nemo_switchyard_anthropic_to_openai_strategy.py
│   ├── nemo_switchyard_openai_to_anthropic_strategy.py
│   ├── nemo_switchyard_streaming_data_logging_strategy.py
│   ├── nemo_switchyard_model_comparison_strategy.py
│   ├── nemo_switchyard_plugin_router_strategy.py
│   ├── nemo_switchyard_request_buffer_strategy.py
│   ├── nemo_switchyard_stats_strategy.py
│   ├── nemo_switchyard_debug_strategy.py
│   └── request_preparation_mixin.py    # Shared request pre-processing helpers
├── translation/                        # Pure format conversion functions
│   ├── anthropic_openai.py             # Anthropic <-> OpenAI message/tool translation
│   └── responses_openai.py             # Responses API <-> Chat Completions
├── processor/                          # Pluggable log entry formatters
│   ├── log_entry_processor.py          # Abstract base
│   ├── message_history_processor.py    # Full conversation history format
│   └── pair_processor.py              # Request-response pair format
└── server/                             # FastAPI HTTP layer
    ├── nemo_switchyard_server.py        # App factory, CORS, exception handlers
    ├── run_server.py                    # Unified CLI: nemo-switchyard (subcommands below)
    ├── endpoint_sets.py                 # InboundFormat enum + build_endpoints() factory
    ├── run_openai_server.py             # Compat wrapper → nemo-switchyard passthrough --inbound openai
    ├── run_anthropic_server.py          # Compat wrapper → nemo-switchyard passthrough --inbound anthropic
    ├── run_opencode_server.py           # Compat wrapper → nemo-switchyard opencode
    ├── run_router_server.py             # Compat wrapper → nemo-switchyard routellm
    ├── run_vllm_sr_server.py            # Compat wrapper → nemo-switchyard vllm-router
    └── endpoints/                       # Route handlers
        ├── openai_endpoint.py           # POST /v1/chat/completions
        ├── openai_responses_endpoint.py # POST /v1/responses
        ├── anthropic_endpoint.py        # POST /v1/messages
        ├── health_endpoint.py           # GET /v1/health
        ├── models_endpoint.py           # GET /v1/models
        └── routing_stats_endpoint.py    # GET /v1/routing/stats
```

Key directories outside the library:
- `examples/` — Usage examples for the library API
- `tests/` — Unit tests (pytest)
- `tests/offline_production_tests/` — Integration tests (require API keys)
- `benchmark/` — Benchmark suite (BFCL, HLE, GAIA, TerminalBench, SWE-bench). See `docs/terminal_bench_testing.md` and `docs/swe_bench_testing.md` for running subsets.

## Tech Stack

- **Python 3.10+**, async-first (asyncio)
- **FastAPI + Uvicorn** for HTTP serving, **sse-starlette** for SSE streaming
- **OpenAI SDK** (`openai>=1.0.0`) as the LLM client
- **RouteLLM** for intelligent cost-optimized routing
- **uv** as the package manager (preferred over pip)
- **pytest + pytest-asyncio** for testing
- **ruff** for linting, **mypy** for type checking

## Setup

```bash
./setup.sh              # Basic install (creates .venv via uv)
./setup.sh --dev        # Dev dependencies (pytest, ruff, mypy)
source .venv/bin/activate
```

Or directly:
```bash
uv sync                 # Basic
uv sync --extra dev     # Dev
```

## Commands

### Running the Server

The unified `nemo-switchyard` CLI has four subcommands:

```bash
# Set API key for the backend
export OPENAI_API_KEY="your-key"

# Direct passthrough (OpenAI or Anthropic inbound format)
nemo-switchyard passthrough --port 4000                    # OpenAI format (default)
nemo-switchyard passthrough --inbound anthropic --port 4000 # Anthropic format
nemo-switchyard passthrough --inbound both --port 4000      # Both formats

# OpenCode trace collection (always-on RL logging)
nemo-switchyard opencode --port 4000

# RouteLLM routing between strong/weak models
nemo-switchyard routellm --strong-model gpt-4o --weak-model gpt-4o-mini

# vLLM Semantic Router
nemo-switchyard vllm-router --classification-url http://localhost:8080/api/v1/classify/intent
```

Old entry points still work as backward-compatible wrappers:

```bash
nemo-switchyard-openai --port 4000       # → nemo-switchyard passthrough --inbound openai
nemo-switchyard-anthropic --port 4000    # → nemo-switchyard passthrough --inbound anthropic
nemo-switchyard-opencode --port 4000     # → nemo-switchyard opencode
```

### Testing

```bash
# Unit tests — no API keys needed
pytest tests/ -v

# Run a single test file
pytest tests/test_responses_openai_translation.py -v

# Run a single test
pytest tests/test_processors.py::test_message_history_processor -v

# Integration tests — requires OPENAI_API_KEY or NVIDIA_API_KEY
pytest tests/offline_production_tests/ -v -x

# Lint
ruff check .
ruff check nemo_switchyard/path/to/file.py    # Single file

# Type check
mypy nemo_switchyard
```

All tests stop on first failure by default (`-x` in pyproject.toml). Override with `--no-x`.

Async test mode is `auto` — no need for `@pytest.mark.asyncio` decorators.

### Benchmarks

```bash
nemo-switchyard-benchmark --list                    # List available benchmarks
nemo-switchyard-benchmark --benchmark bfcl          # Run specific benchmark
nemo-switchyard-benchmark --all                     # Run all
```

## Architecture: Strategy Chain Pattern

Everything flows through a linear chain of `NemoSwitchyardStrategy` subclasses. Each strategy receives a `ProxyContext` and data, transforms it, and passes it along.

```
Request → [Strategy A] → [Strategy B] → [Strategy C] → Response
              ↕                ↕               ↕
          ProxyContext    ProxyContext    ProxyContext
                    \         |         /
                     ---- LLMClientPool ----
                    /         |         \
            OpenAILLMClient  AnthropicHTTPClient  LiteLLMClient
```

### Strategy base class (`strategy/nemo_switchyard_strategy.py`)

Every strategy must implement:
- `process(ctx, data)` — sync processing
- `aprocess(ctx, data)` — async processing

Optional overrides:
- `aprocess_responses(ctx, data)` — Responses API handling (defaults to `aprocess`)
- `list_models()` / `alist_models()` — model listing
- `get_endpoint()` — contribute HTTP routes to the server
- `set_client_pool(pool)` — receive the shared `LLMClientPool` (called by `NemoSwitchyard`)

### LLMClientPool (`core/llm_client_pool.py`)

A shared registry of LLM client instances. Strategies call `pool.completion()` / `pool.acompletion()` / `pool.aresponses()` and the pool dispatches to the right client based on the model name.

- **`OpenAILLMClient`** — wraps the OpenAI SDK (`openai.OpenAI` / `openai.AsyncOpenAI`)
- **`AnthropicHTTPClient`** — direct HTTPX client for Anthropic's Messages API
- **`LiteLLMClient`** — wraps `litellm.completion` / `litellm.acompletion` for multi-provider routing

The pool is created by the server CLI, passed to `NemoSwitchyard(strategies, client_pool=pool)`, and injected into each strategy's `set_client_pool()` method. Strategies that need LLM calls use `self._pool` when available, falling back to their own internal client for standalone (library) mode.

### ProxyContext

`ProxyContext` is a shared dataclass with a `metadata: dict` for cross-strategy state. Common keys:
- `"original_request"` — stored by `RequestBufferStrategy`
- `"response"` — stored after LLM call

### Adding a new strategy

1. Create `nemo_switchyard/strategy/nemo_switchyard_<name>_strategy.py`
2. Subclass `NemoSwitchyardStrategy`, implement `process()` and `aprocess()`
3. If it needs config, create a matching `nemo_switchyard/config/nemo_switchyard_<name>_strategy_config.py` dataclass
4. Export from `nemo_switchyard/strategy/__init__.py` and `nemo_switchyard/__init__.py`
5. Add to `__all__` in both files
6. Write tests in `tests/test_<name>_strategy.py`

### Translation layer (`translation/`)

Pure functions — no classes. Two modules:
- `anthropic_openai.py` — converts messages, tools, tool calls between Anthropic and OpenAI formats
- `responses_openai.py` — converts between OpenAI Responses API and Chat Completions format

## Code Style

- **Line length**: 100 chars (ruff config, E501 ignored for pragmatism)
- **Target version**: Python 3.10 — use `X | Y` union syntax, not `Union[X, Y]`
- **Imports**: sorted by ruff (`I` rules enabled). Use `TYPE_CHECKING` guard for circular imports.
- **Naming**: Strategy classes follow `NemoSwitchyard<Name>Strategy`. Configs follow `NemoSwitchyard<Name>StrategyConfig`.
- **Type hints**: Use throughout. The project has `py.typed` marker.
- **Async**: Prefer async paths. Every strategy has both sync and async methods.
- **Testing**: Use `respx` for HTTP mocking, `pytest-mock` for general mocking. Tests use `asyncio_mode = "auto"`.

### Example: good strategy pattern

```python
class NemoSwitchyardFooStrategy(NemoSwitchyardStrategy):
    def __init__(self, config: NemoSwitchyardFooStrategyConfig):
        self._config = config

    def process(self, ctx: ProxyContext, data: Any) -> Any:
        # Transform data, use ctx.metadata for cross-strategy state
        return data

    async def aprocess(self, ctx: ProxyContext, data: Any) -> Any:
        return self.process(ctx, data)
```

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | API key for OpenAI-compatible backends |
| `OPENAI_BASE_URL` | Base URL for OpenAI-compatible API |
| `ANTHROPIC_API_KEY` | API key for Anthropic Claude |
| `NVIDIA_API_KEY` | API key for NVIDIA NIM |
| `TARGET_MODEL` | Override target model name |
| `HF_TOKEN` | HuggingFace token (for benchmark GAIA dataset) |

## Boundaries

### Always do
- Run `ruff check .` and `pytest tests/` before considering work complete
- Follow the strategy chain pattern for new functionality
- Export new public classes from `__init__.py` with `__all__`
- Write unit tests for new strategies and translation functions
- Use `ProxyContext.metadata` for cross-strategy communication

### Ask first
- Modifying `pyproject.toml` dependencies
- Changes to the unified server CLI (`run_server.py`) or subcommand structure
- Adding new HTTP endpoints
- Changing the `NemoSwitchyardStrategy` base class interface or `LLMClientPool` dispatch logic

### Never do
- Commit API keys, tokens, or secrets
- Modify files in `tests/offline_production_tests/` without confirming API access
- Remove or rename existing public API exports (breaking change)
- Add `litellm` as a dependency — the project replaced it with custom translation
