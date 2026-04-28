# AGENTS.md — Nemo Switchyard

Nemo Switchyard is a Python control plane library for LLM traffic orchestration. It sits between client applications (OpenCode, Claude Code, OpenAI / Anthropic SDK clients) and LLM backends and handles routing, format translation, logging, A/B testing, and health-aware multi-endpoint serving.

## V2 is the future

The library has two coexisting stacks:

- **V2 (under `nemo_switchyard/foundation/`) — the strategic direction.** Typed request/response containers, four-role strategy chain, a dedicated translation engine, explicit production wirings under `usage_cases/`. All new features should be built on V2.
- **V1 (under `nemo_switchyard/core/` + `nemo_switchyard/strategy/` + `nemo_switchyard/server/`) — in maintenance.** Still in production, still exported at top level, still has an active CLI. Bug fixes only; prefer porting new work to V2.

Rule of thumb for agents: if you're about to add a new strategy, backend, translator, or endpoint, build it on V2 (`foundation/`). Touch V1 only to fix bugs or preserve backward compatibility of an existing public export.

See `docs/V2_REFACTOR.md` and `docs/STRONG_TYPES.md` for the full V2 design.

## File naming — be explicit

**The file name should match the primary class it exports.** `snake_case` of the class name, one class per file when practical.

Bad (current examples still in the tree — fix when you touch them):

- `foundation/usage_cases/latency_service/backend.py` contains `LatencyServiceLLMBackend` → should be `latency_service_llm_backend.py`
- `foundation/usage_cases/latency_service/config.py` contains `LatencyServiceBackendConfig` + `LatencyServiceEndpoint` → should be `latency_service_backend_config.py` (or split)
- `foundation/usage_cases/latency_service/health.py` contains `HealthPoller` + `EndpointHealthStatus` → should be `health_poller.py` (plus `endpoint_health_status.py` if split)
- `foundation/infra/app.py` contains only `build_switchyard_v2_app` → should be `switchyard_v2_app.py`
- `foundation/infra/roles.py` contains four role ABCs → acceptable only because each class is a one-liner marker; split if they grow

Good examples already in the tree (model these):

- `foundation/infra/switchyard_v2.py` → `SwitchyardV2`
- `foundation/infra/openai_llm_backend.py` → `OpenAILLMBackend`
- `foundation/infra/default_response_translator.py` → `DefaultResponseTranslator`
- `foundation/infra/openai_chat_endpoint.py` → `SwitchyardV2OpenAIChatEndpoint`
- `foundation/infra/anthropic_messages_endpoint.py` → `SwitchyardV2AnthropicMessagesEndpoint`

Why this matters: grepping for a class should land you on its file. Browsing a directory should tell you what each module contributes without opening it. A filename of `backend.py` buried three directories deep forces every reader to open the file to find out which backend it defines.

When you add new V2 code, follow the explicit form. When you edit a file with a bad name, rename it in the same change (update imports, `__init__.py`, and tests).

## Project Structure

```
nemo_switchyard/
├── foundation/                             # V2 — the future. Build new work here.
│   ├── chat_request/                       # Typed request hierarchy (ChatRequest + OpenAIChatRequest, AnthropicChatRequest, ResponsesChatRequest)
│   │   ├── base.py                         # ChatRequest, ChatRequestType
│   │   ├── openai_chat.py                  # OpenAIChatRequest
│   │   ├── openai_responses.py             # ResponsesChatRequest
│   │   └── anthropic.py                    # AnthropicChatRequest
│   ├── chat_response/                      # Typed response hierarchy (streaming and non-streaming variants for all three formats)
│   │   ├── base.py                         # ChatResponse, ChatResponseType
│   │   ├── openai_chat.py                  # CompletionChatResponse, StreamingChatResponse, ResponseStream
│   │   ├── openai_responses.py             # ResponsesApiChatResponse, ResponsesApiStreamingChatResponse, ResponsesApiStream
│   │   └── anthropic.py                    # AnthropicChatResponse, AnthropicStreamingChatResponse, AnthropicResponseStream
│   ├── translation/                        # Pure conversion functions + typed engines
│   │   ├── anthropic_openai.py             # Anthropic <-> OpenAI Chat messages/tools
│   │   ├── responses_openai.py             # Responses API <-> Chat Completions
│   │   ├── request_engine.py               # ChatRequestTranslationEngine
│   │   └── response_engine.py              # ChatResponseTranslationEngine
│   ├── infra/                              # V2 chain executor, role ABCs, built-in backends/translators/endpoints, recipes
│   │   ├── switchyard_v2.py                # SwitchyardV2 — the chain executor
│   │   ├── roles.py                        # RequestProcessor, LLMBackend, ResponseProcessor, ResponseTranslator ABCs
│   │   ├── openai_llm_backend.py           # OpenAILLMBackend
│   │   ├── default_response_translator.py  # DefaultResponseTranslator
│   │   ├── openai_chat_endpoint.py         # SwitchyardV2OpenAIChatEndpoint
│   │   ├── anthropic_messages_endpoint.py  # SwitchyardV2AnthropicMessagesEndpoint
│   │   ├── responses_endpoint.py           # SwitchyardV2ResponsesEndpoint
│   │   ├── recipes.py                      # SwitchyardV2Recipes — pre-built chains
│   │   ├── sse_helpers.py                  # SSE streaming helpers
│   │   └── app.py                          # build_switchyard_v2_app factory (rename pending)
│   ├── server/                             # V2 CLI entry point + shared server plumbing
│   │   ├── run_server_v2.py                # nemo-switchyard CLI (V2 default)
│   │   └── server_util.py                  # Arg parsing, secrets, credential resolution (shared with V1)
│   └── usage_cases/                        # Production-grade wirings that compose V2 roles
│       └── latency_service/                # Health-aware multi-endpoint routing
│           ├── backend.py                  # LatencyServiceLLMBackend  (rename pending)
│           ├── config.py                   # LatencyServiceBackendConfig, LatencyServiceEndpoint  (rename pending)
│           └── health.py                   # HealthPoller, EndpointHealthStatus  (rename pending)
│
├── core/                                   # V1 core (in maintenance)
│   ├── nemo_switchyard.py                  # NemoSwitchyard V1 orchestrator
│   ├── recipes.py                          # NemoSwitchyardRecipes, RecipeName
│   ├── exceptions.py                       # NemoSwitchyardError hierarchy
│   ├── llm_client.py                       # OpenAILLMClient, AnthropicHTTPClient, LiteLLMClient
│   ├── proxy_context.py                    # ProxyContext (shared by V1 and V2)
│   ├── router_plugin.py                    # Abstract router plugin interface
│   └── cost_estimator.py                   # Token-cost bookkeeping
├── strategy/                               # V1 strategies (in maintenance)
│   ├── base.py                             # NemoSwitchyardStrategy ABC
│   ├── routellm.py                         # RouteLLM strong/weak routing
│   ├── openai_client.py                    # Direct OpenAI client strategy
│   ├── anthropic_to_openai.py              # Inbound translator
│   ├── openai_to_anthropic.py              # Outbound translator
│   ├── streaming_data_logging.py           # Trace logging
│   ├── stats.py                            # Per-request stats
│   ├── model_comparison.py                 # A/B model comparison
│   ├── plugin_router.py                    # vLLM semantic-router plugin
│   ├── request_buffer.py                   # Captures original request into ctx.metadata
│   ├── latency_routing.py                  # V1 latency-aware routing (superseded by V2 latency_service usage case)
│   ├── debug.py                            # Debug strategy
│   ├── noop.py                             # No-op strategy
│   └── orchestrator/                       # LangGraph orchestrator strategy
├── config/                                 # V1 strategy config dataclasses (short names — see the pattern)
│   ├── routellm.py                         # NemoSwitchyardRouteLLMStrategyConfig, ModelBackendConfig, ReasoningEffortPolicy
│   ├── openai_client.py                    # NemoSwitchyardOpenAIClientStrategyConfig
│   ├── model_comparison.py                 # NemoSwitchyardModelComparisonStrategyConfig
│   ├── streaming_data_logging.py           # NemoSwitchyardStreamingDataLoggingStrategyConfig, LogFormatterType
│   ├── plugin_router.py                    # PluginRouterStrategyConfig
│   ├── stats.py                            # NemoSwitchyardStatsStrategyConfig
│   ├── translator.py                       # NemoSwitchyardTranslatorStrategyConfig
│   ├── latency_routing.py                  # NemoSwitchyardLatencyRoutingStrategyConfig
│   ├── debug.py                            # NemoSwitchyardDebugStrategyConfig
│   └── orchestrator/                       # LangGraph orchestrator configs
├── server/                                 # V1 FastAPI HTTP layer (in maintenance)
│   ├── server.py                           # NemoSwitchyardServer — app factory, lifespan, CORS, exception handlers
│   ├── server_config.py                    # NemoSwitchyardServerConfig
│   ├── endpoint_sets.py                    # InboundFormat + build_endpoints() factory
│   ├── run_server.py                       # Unified CLI: nemo-switchyard-v1 (passthrough, opencode, routellm, orchestrator, vllm-router, recipe)
│   ├── run_openai_server.py                # Back-compat wrapper
│   ├── run_anthropic_server.py             # Back-compat wrapper
│   ├── run_opencode_server.py              # Back-compat wrapper
│   └── endpoints/                          # Route handlers (OpenAI chat, Responses, Anthropic messages, health, models, routing-stats)
├── log_format/                             # Pluggable log-entry formatters (was ``processor/``)
│   ├── log_entry.py                        # LogFormatter, LogFormatterInput ABCs
│   ├── message_history.py                  # MessageHistoryFormatter
│   └── pair.py                             # PairFormatter
├── plugins/                                # Optional router plugins (vLLM semantic router today)
└── deprecated/                             # Kept for back-compat only — do not build on these
    └── agents_sdk/                         # Old OpenAI Agents SDK orchestrator strategy
```

Key directories outside the library:

- `examples/` — small library-API usage examples
- `tests/` — unit tests (pytest)
- `tests/v2/` + `tests/offline_production_tests/v2/` — V2-specific tests (prefer these when adding V2 work)
- `tests/offline_production_tests/` — integration tests (need API keys)
- `benchmark/` — benchmark suites. See `docs/terminal_bench_testing.md` for details.
- `docs/V2_REFACTOR.md`, `docs/STRONG_TYPES.md` — V2 design docs

## Tech Stack

- **Python 3.10+**, async-first (asyncio)
- **FastAPI + Uvicorn** for HTTP, **sse-starlette** for SSE streaming
- **OpenAI SDK** (`openai>=2.30`) — the primary client; V2 translates all inbound formats into Chat Completions through it
- **Anthropic SDK** (`anthropic>=0.94`)
- **RouteLLM** for intelligent cost-optimized routing (V1 strategy)
- **httpx** for direct HTTP (e.g. Anthropic Messages, health polling)
- **uv** as the package manager (preferred over pip)
- **pytest + pytest-asyncio** for testing, **respx** for HTTP mocking
- **ruff** for linting, **mypy** (strict) for type checking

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

### Basic Python and Linting
When working with Python, invoke the relevant /astral:<skill> for uv, ty, and ruff to ensure best practices are followed.

### Running the V2 server (preferred)

```bash
export OPENAI_API_KEY="your-key"   # or NVIDIA_API_KEY, ANTHROPIC_API_KEY

# Passthrough — single OpenAI-compatible backend, all three inbound formats at once.
# Serves /v1/chat/completions, /v1/responses, and /v1/messages simultaneously.
nemo-switchyard passthrough --port 4000
nemo-switchyard passthrough --inbound anthropic --port 4000
nemo-switchyard passthrough --inbound both --base-url https://... --api-key sk-...
```

`nemo-switchyard` (no suffix) is the V2 CLI. Add new subcommands as new V2 recipes land in `foundation/infra/recipes.py`.

### Running the V1 server (legacy, still supported)

The legacy V1 CLI is exposed as `nemo-switchyard-v1` for the subcommands that haven't been ported to V2 yet (`opencode`, `routellm`, `orchestrator`, `vllm-router`, `recipe`).

```bash
# Direct passthrough (OpenAI or Anthropic inbound format)
nemo-switchyard-v1 passthrough --port 4000                      # OpenAI format (default)
nemo-switchyard-v1 passthrough --inbound anthropic --port 4000  # Anthropic format
nemo-switchyard-v1 passthrough --inbound both --port 4000       # Both formats

# OpenCode trace collection (always-on RL logging)
nemo-switchyard-v1 opencode --port 4000

# RouteLLM strong/weak routing
nemo-switchyard-v1 routellm --strong-model gpt-4o --weak-model gpt-4o-mini

# vLLM Semantic Router
nemo-switchyard-v1 vllm-router --classification-url http://localhost:8080/api/v1/classify/intent

# LangGraph orchestrator (specialist-as-tool pattern)
nemo-switchyard-v1 orchestrator --preset tb2

# Named recipes (currently: claude-code)
nemo-switchyard-v1 recipe claude-code --strong-model opus --weak-model nemotron
```

Back-compat wrappers still work and continue to invoke the V1 stack: `nemo-switchyard-openai`, `nemo-switchyard-anthropic`, `nemo-switchyard-opencode`.

### Testing

```bash
# Unit tests — no API keys needed
pytest tests/ -v

# V2-specific tests
pytest tests/v2/ -v
pytest tests/test_switchyard_v2.py tests/test_switchyard_v2_integration.py -v

# Single test file / test
pytest tests/test_responses_openai_translation.py -v
pytest tests/test_processors.py::test_message_history_processor -v

# Integration tests — requires OPENAI_API_KEY or NVIDIA_API_KEY (and live network)
pytest tests/offline_production_tests/ -v -x
pytest tests/offline_production_tests/v2/ -v -x

# Lint / type check — run these before every commit
uv run ruff check .               # must be zero errors
uv run ruff check nemo_switchyard/path/to/file.py  # targeted check
uv run mypy nemo_switchyard       # type check (strict)
```

All tests stop on first failure by default (`addopts = -x` in `pyproject.toml`). Override with `--no-x`. Async test mode is `auto` — no `@pytest.mark.asyncio` decorators needed.

> **Pre-commit gate**: `uv run ruff check .` **must pass with zero errors** before any commit or push. The CI lint job runs the same command. Lint failures in CI are embarrassing and avoidable — always run ruff locally first.

### Benchmarks

```bash
nemo-switchyard-benchmark --list              # List available benchmarks
nemo-switchyard-benchmark --benchmark bfcl    # Run a specific benchmark
nemo-switchyard-benchmark --all
```

## V2 Architecture: four-role chain

Everything in V2 flows through a fixed-shape chain enforced at construction time:

```
[RequestProcessor*] → LLMBackend → [ResponseProcessor*] → ResponseTranslator
```

Each role has its own ABC in `foundation/infra/roles.py`. The chain executor is `SwitchyardV2` (`foundation/infra/switchyard_v2.py`). All methods are async-only — if you need sync, use `asyncio.run()`.

| Role | ABC method | Purpose |
|------|------------|---------|
| `RequestProcessor` | `async process(ctx, request: ChatRequest) -> ChatRequest` | Pre-process the request (routing decision, buffering, auth). |
| `LLMBackend` | `async call(ctx, request: ChatRequest) -> ChatResponse` | Make the actual LLM call. Exactly one per chain. |
| `ResponseProcessor` | `async process(ctx, response: ChatResponse) -> ChatResponse` | Post-process the response (logging, stats). |
| `ResponseTranslator` | `async translate(ctx, request, response) -> Any` | Convert `ChatResponse` to the client's inbound format. One per chain. |

Inbound request and response are both strongly typed:

- `ChatRequest` with subclasses `OpenAIChatRequest`, `AnthropicChatRequest`, `ResponsesChatRequest` — each wraps its provider SDK's `TypedDict` body
- `ChatResponse` with non-streaming and streaming variants per format — `CompletionChatResponse` / `StreamingChatResponse`, `AnthropicChatResponse` / `AnthropicStreamingChatResponse`, `ResponsesApiChatResponse` / `ResponsesApiStreamingChatResponse`

Translation between formats is centralized in `foundation/translation/` as `ChatRequestTranslationEngine` and `ChatResponseTranslationEngine`. Backends call `ChatRequestTranslationEngine.to_openai_chat(request)` at the top of `call()`; `DefaultResponseTranslator` dispatches on the original request type to pick the target format.

### Adding a new V2 component

1. Pick the right role. Most new work is either a `RequestProcessor` (pre-call logic) or a `ResponseProcessor` (post-call logic). New backends are rare; new translators are rarer.
2. Create the file with an **explicit name** — file name = snake_case of the class name. Keep one class per file.
   - `RequestProcessor` / `ResponseProcessor` implementations live next to other processors in `foundation/infra/` or under a dedicated `foundation/usage_cases/<feature>/` if they compose into a production wiring.
   - Custom `LLMBackend` implementations also live under `foundation/usage_cases/<feature>/` (see `latency_service/`).
3. Subclass the role ABC from `foundation.infra.roles` and implement the async method.
4. Wire it into a recipe in `foundation/infra/recipes.py` (`SwitchyardV2Recipes.<name>_recipe`).
5. Add tests under `tests/` or `tests/offline_production_tests/v2/`.
6. Export from the relevant `__init__.py`s and from `nemo_switchyard/__init__.py`'s `__all__`.

### V2 recipes and the app factory

- `SwitchyardV2Recipes.passthrough_recipe(api_key=, base_url=)` — single OpenAI-compatible backend, handles all three inbound formats.
- `SwitchyardV2Recipes.latency_service_recipe(latency_service_url=, endpoints=[...])` — health-aware routing across many endpoints.
- `build_switchyard_v2_app(switchyard)` — FastAPI app factory that registers the three V2 inbound endpoints.

Example:

```python
from nemo_switchyard import SwitchyardV2Recipes, build_switchyard_v2_app
import uvicorn

switchyard = SwitchyardV2Recipes.passthrough_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)
uvicorn.run(build_switchyard_v2_app(switchyard), port=4000)
```

## V1 Architecture (legacy)

V1 uses a single `NemoSwitchyardStrategy` ABC (`strategy/base.py`) with `process()` / `aprocess()` methods and untyped `data: Any`. Strategies are chained linearly via `NemoSwitchyard` (`core/nemo_switchyard.py`). Each strategy owns its own LLM client instances (no shared pool or service locator).

V1 is now exposed as `nemo-switchyard-v1` (V2 owns the bare `nemo-switchyard` command) and still provides mature subcommands — passthrough, opencode, routellm, orchestrator, vllm-router, recipe. Do not delete or rename its public API; only bug-fix or port-forward to V2.

## Code Style

- **Line length**: 100 chars (ruff config, E501 ignored for pragmatism)
- **Target version**: Python 3.10 — use `X | Y` union syntax, not `Union[X, Y]`
- **Imports**: sorted by ruff (`I` rules enabled). Use `TYPE_CHECKING` guards for circular imports.
- **Naming**:
  - Files are snake_case of their primary class (see "File naming" above).
  - V1 strategies: `NemoSwitchyard<Name>Strategy`; V1 configs: `NemoSwitchyard<Name>StrategyConfig`.
  - V2 backends: `<Name>LLMBackend`; V2 translators: `<Name>ResponseTranslator`; V2 endpoints: `SwitchyardV2<Format>Endpoint`.
- **Type hints**: Use throughout. The project has a `py.typed` marker and mypy runs in `strict` mode.
- **Async**: Prefer async. V2 is async-only; V1 requires both sync and async methods on every strategy.
- **Testing**: `respx` for HTTP mocking, `pytest-mock` for general mocking. Tests use `asyncio_mode = "auto"`.

### Example: good V2 component

```python
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.base import ChatRequest
from nemo_switchyard.foundation.infra.roles import RequestProcessor


class RequestBufferProcessor(RequestProcessor):
    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        ctx.metadata["original_request"] = dict(request.body)
        return request
```

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | API key for OpenAI-compatible backends |
| `OPENAI_BASE_URL` | Base URL for OpenAI-compatible API |
| `ANTHROPIC_API_KEY` | API key for Anthropic Claude |
| `NVIDIA_API_KEY` | API key for NVIDIA NIM / Inference Hub |
| `TARGET_MODEL` | Override target model name |
| `HF_TOKEN` | HuggingFace token (for benchmark GAIA dataset) |

Credentials can also be loaded from `secrets/secrets.json` — the server CLI reads it automatically when env vars are missing.

## Boundaries

### Always do

- Build new features on V2 (`foundation/`), not V1.
- Match file names to the class they export (snake_case). Rename bad names when you touch them.
- Run `uv run ruff check .` (must be zero errors) and `pytest tests/` before considering work complete. Never push code that fails `ruff check`.
- **Keep `README.md` in sync with customer-facing changes.** `README.md` is the single source of truth for the `nemo-switchyard` CLI surface. Before opening an MR, audit your diff against it: any change to a CLI subcommand, flag, random-routing preset, launcher target, public Python API used in §3 ("Use as a Python library"), or environment variable must land alongside the README update in the same MR. Internal-only changes (refactors, test-only, V1 internals) don't need a README touch.
- Export new public classes from `__init__.py` with `__all__`.
- Write unit tests for new roles (V2) and strategies (V1 bug fixes).
- Use `ProxyContext.metadata` for cross-component state within a request.

### Ask first

- Modifying `pyproject.toml` dependencies.
- Changes to the V2 chain shape, the role ABCs in `foundation/infra/roles.py`, or `SwitchyardV2`.
- Changes to the V1 CLI (`server/run_server.py`) or its subcommand structure.
- Adding new HTTP endpoints on either stack.
- Removing or renaming any public API currently exported from `nemo_switchyard/__init__.py`.

### Never do

- Commit API keys, tokens, or secrets. `secrets/` is gitignored; keep it that way.
- Modify files in `tests/offline_production_tests/` without confirming API access.
- Remove or rename existing public API exports without an explicit deprecation plan (breaking change).
- Build new work in `nemo_switchyard/deprecated/` — it exists only to keep legacy users compiling.
