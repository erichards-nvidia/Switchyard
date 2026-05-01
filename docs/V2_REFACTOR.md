# Nemo Switchyard Refactor Plan: Typed Chain Architecture

**Origin:** Lessons from Experiments 06–08 and production usage.

Python with `--workers N` handles production LLM traffic fine (~35k
req/s with 64 workers). The current architecture works — the next
step is tightening the abstractions.

This is a refactor, not a rewrite. The goal is surgical: improve the
abstractions, keep the working strategy implementations.

---

## 1. Typed Role System

> **Full specification:** [STRONG_TYPES.md](STRONG_TYPES.md) — Part 3 (Strategy Roles)

### Summary

Replace the single `NemoSwitchyardStrategy` ABC with four distinct
roles: `RequestProcessor`, `LLMBackend`, `ResponseProcessor`,
`ResponseTranslator`. The chain executor enforces the shape:
`[RequestProcessor*] → LLMBackend → [ResponseProcessor*] → ResponseTranslator`.

`LLMBackend.call()` returns `ChatResponse` (not `Any`) — the universal
response type. `ResponseTranslator` sits at the end and converts
`ChatResponse` to whatever format the client expects (Anthropic,
Responses API, etc.), making endpoints paper-thin.

See STRONG_TYPES.md for the ABC definitions, the migration table
mapping every existing strategy to its new role, and the
`DefaultResponseTranslator` example.

---

## 2. Typed Request and Response Containers

> **Full specification:** [STRONG_TYPES.md](STRONG_TYPES.md) — Parts 1 (ChatRequest) and 2 (ChatResponse)

### Summary

Replace `data: Any` with typed containers. `ChatRequest` is an abstract
base class with three native-format subclasses (`OpenAIChatRequest`,
`AnthropicChatRequest`, `ResponsesChatRequest`). Requests flow through
the chain in their native format — translation happens on demand via
`ChatRequestTranslationEngine`, only when a strategy needs a different
format.

Key decisions (see STRONG_TYPES.md for full rationale):
- **Native format in body** — avoids double translation when client and backend formats match
- **SDK types as body** — each subclass wraps its provider's `TypedDict` (`CompletionCreateParamsBase`, `ResponseCreateParamsBase`, `MessageCreateParamsBase`) for full autocomplete and type checking
- **Minimal abstract base** — only `request_type`/`response_type` on each ABC; no forced common field conventions
- **`ChatResponse`** follows the same pattern — abstract base with `CompletionChatResponse` (wraps `ChatCompletion`) and `StreamingChatResponse` (wraps `ResponseStream` with composable tap/map)

---

## 3. Per-Stage Timeouts and Retries

### Existing

The current `NemoSwitchyard.acompletion()` is:

```python
async def acompletion(self, **kwargs):
    ctx = ProxyContext()
    data = kwargs
    for strategy in self._strategies:
        data = await strategy.aprocess(ctx, data)
    return data
```

No timeouts. No retries. If a strategy hangs, the whole request hangs.
If the backend fails, it's up to the backend strategy to retry internally.

Per-stage timeouts catch real bugs: a request processor accidentally
making a slow HTTP call, a response processor blocking on a full log
buffer. Timeouts make these failures fast and obvious instead of
silent hangs.

Retry logic in the chain executor (not in individual backends) means
every backend gets retries for free. The retry excludes the request
processing chain — no point re-running logging and translation on a
retry.

### Next

Add a `ChainConfig` and put timeout/retry logic in the executor:

```python
@dataclass
class ChainConfig:
    request_processor_timeout_s: float = 5.0   # 5s — some request processors do lightweight HTTP (auth, routing classifiers)
    backend_timeout_s: float = 300.0             # 5min — LLM calls are slow
    response_processor_timeout_s: float = 5.0   # 5s — post-processing
    backend_retries: int = 3
    retry_base_delay_s: float = 0.1    # 100ms, doubles each retry
```

**Why 5s, not 100ms for request processors:** A tighter timeout assumes
request processors never do I/O. In practice, request processors
may call lightweight HTTP services (routing classifiers, feature flags,
auth). 100ms is too aggressive for real deployments. Individual
middlewares can specify tighter timeouts via per-middleware overrides
on the builder (see section 4).

### Retriability

Not all errors should be retried. A 401 from bad credentials fails
identically on every attempt. Only transient failures justify retries:

```python
def is_retriable(exc: Exception) -> bool:
    """Only retry transient failures."""
    if isinstance(exc, asyncio.TimeoutError):
        return True
    if isinstance(exc, httpx.ConnectError | httpx.ReadTimeout):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in (429, 500, 502, 503, 504)
    return False
```

The executor becomes:

```python
async def call(self, request: ChatRequest) -> ChatResponse:
    ctx = ProxyContext()

    # Request processors — each gets request_processor_timeout
    for proc in self._request_processors:
        request = await asyncio.wait_for(
            proc.process(ctx, request),
            timeout=self._config.request_processor_timeout_s,
        )

    # LLM backend — retries with exponential backoff, only on transient errors
    last_error = None
    for attempt in range(self._config.backend_retries + 1):
        try:
            raw = await asyncio.wait_for(
                self._backend.call(ctx, request),
                timeout=self._config.backend_timeout_s,
            )
            break
        except Exception as e:
            if not is_retriable(e):
                raise  # non-transient — fail immediately
            last_error = e
            if attempt < self._config.backend_retries:
                await asyncio.sleep(self._config.retry_base_delay_s * (2 ** attempt))
    else:
        raise RetriesExhausted(attempts=attempt + 1, source=last_error)

    # Response translator — converts raw backend output to ChatResponse
    response = await self._response_translator.translate(ctx, raw)

    # Response processors — each gets response_processor_timeout
    for proc in self._response_processors:
        response = await asyncio.wait_for(
            proc.process(ctx, response),
            timeout=self._config.response_processor_timeout_s,
        )

    return response
```

The per-stage timeout overhead is unmeasurable (<0.01ms). The retries
with backoff save us from transient backend failures. This is free
reliability.

---

## 4. Builder Pattern for Chain Construction

### Existing

Currently chains are built as flat lists:

```python
switchyard = NemoSwitchyard([
    RequestBufferStrategy(),
    AnthropicToOpenAIStrategy(),
    OpenAIClientStrategy(config),
    OpenAIToAnthropicStrategy(),
    StatsStrategy(config),
])
```

Nothing prevents you from putting the translator after the client, or
omitting the client entirely. The orchestrator accepts whatever you give it.

### Next

The builder pattern makes chain construction self-documenting and
validated. The backend is a required constructor argument — you can't
forget it. Request processors and response processors are explicitly
ordered. The type system prevents mixing them up.

```python
class Switchyard:
    @staticmethod
    def builder(backend: LLMBackend) -> SwitchyardBuilder: ...

class SwitchyardBuilder:
    def __init__(self, backend: LLMBackend) -> None:
        if not isinstance(backend, LLMBackend):
            raise TypeError(f"Expected LLMBackend, got {type(backend).__name__}")
        ...

    def response_translator(self, t: ResponseTranslator) -> SwitchyardBuilder:
        """Set the translator that converts raw backend output to ChatResponse.

        Optional — defaults to OpenAIResponseTranslator if not set.
        """
        ...

    def request_processor(self, f: RequestProcessor, *, timeout_s: float | None = None) -> SwitchyardBuilder:
        if not isinstance(f, RequestProcessor):
            raise TypeError(f"Expected RequestProcessor, got {type(f).__name__}")
        ...  # timeout_s overrides ChainConfig.request_processor_timeout_s for this middleware

    def response_processor(self, b: ResponseProcessor, *, timeout_s: float | None = None) -> SwitchyardBuilder:
        if not isinstance(b, ResponseProcessor):
            raise TypeError(f"Expected ResponseProcessor, got {type(b).__name__}")
        ...  # timeout_s overrides ChainConfig.response_processor_timeout_s for this middleware

    def config(self, c: ChainConfig) -> SwitchyardBuilder: ...
    def build(self) -> Switchyard: ...
```

`build()` defaults the translator to `OpenAIResponseTranslator()` if
none was set — the common case (OpenAI-compatible backends) needs zero
extra configuration.

**Runtime isinstance checks are essential.** Python's type system is
advisory — mypy catches `builder.request_processor(some_response_processor)` but not
everyone runs mypy, and the YAML config path bypasses types entirely.
The builder is the last line of defense: illegal states are caught at
construction time, not request time.

Before the full builder lands, the same shape exists as first-class
pipeline sugar. The pipelines are composites that implement the same
role ABCs as their children, so `SwitchyardV2` does not need separate
constructor parameters for them:

```python
request_processors = (
    RequestPipeline()
    .then(RequestBufferProcessor())
    .then(RouteLLMProcessor(routellm_config))
)

response_processors = (
    ResponsePipeline()
    .then(StatsResponseProcessor(stats_accumulator))
    .then(StreamingDataLoggingProcessor(trace_config))
)

switchyard = SwitchyardV2(
    request_processors=request_processors,
    backend=OpenAILLMBackend(config),
    response_processors=response_processors,
    translator=DefaultResponseTranslator(),
)
```

Each pipeline validates its children at construction time and in
`.then()`, then runs them in order via the role method:
`RequestPipeline.process()` or `ResponsePipeline.process()`.

Per-middleware `timeout_s` overrides let a routing classifier request processor
use 500ms while a request buffer uses the default 5s.

Usage — common case (OpenAI-compatible backend, default translator):

```python
switchyard = (
    Switchyard.builder(OpenAILLMBackend(config))
    .request_processor(RequestBuffer())
    .request_processor(RouteLLMRouter(routellm_config), timeout_s=0.5)
    .response_processor(Stats(stats_config))
    .config(ChainConfig(backend_timeout_s=600))
    .build()  # OpenAIResponseTranslator is the default
)
```

Usage — custom backend with its own translator:

```python
switchyard = (
    Switchyard.builder(AnthropicLLMBackend(config))
    .response_translator(AnthropicResponseTranslator())
    .request_processor(RequestBuffer())
    .response_processor(Stats(stats_config))
    .build()
)
```

In Python we don't get compile-time guarantees — "illegal states
unrepresentable" becomes "illegal states caught at construction time."
That's still a massive improvement over the current "illegal states
discovered at request time."

---

## 5. Structured Error Hierarchy

### Existing

The current server catches exceptions from the OpenAI SDK, httpx, asyncio,
and ValueError, mapping each to HTTP status codes in a long
`try/except` chain in the server layer. Strategies raise whatever they
want — there's no common error type.

### Next

Define a single error hierarchy with variants for each failure mode.
The server maps error types to HTTP status codes in one place — no
mystery exceptions.

```python
class SwitchyardError(Exception):
    """Base for all switchyard errors."""

class ProviderError(SwitchyardError):
    """Upstream LLM returned an error."""
    def __init__(self, message: str, status_code: int | None = None): ...

class RoutingError(SwitchyardError):
    """Routing decision failed."""

class TranslationError(SwitchyardError):
    """Format conversion failed."""

class TimeoutError(SwitchyardError):
    """A pipeline stage exceeded its timeout."""
    def __init__(self, stage: str, timeout_s: float): ...

class RetriesExhausted(SwitchyardError):
    """Backend failed after all retry attempts."""
    def __init__(self, attempts: int, source: Exception): ...
```

Then in the server, one mapping:

```python
ERROR_STATUS_MAP = {
    ProviderError: lambda e: e.status_code or 502,
    RoutingError: 500,
    TranslationError: 400,
    TimeoutError: 504,
    RetriesExhausted: 502,
}
```

This makes the server's error handler ~20 lines instead of ~60. More
importantly, errors are self-documenting — when a test fails with
`RetriesExhausted(attempts=3, source=TimeoutError(stage="backend",
timeout_s=300))`, you know exactly what happened without reading logs.

---

## 6. Multi-Worker Support

### Existing

`server.serve()` calls `uvicorn.run()` with a single worker. Experiment
08 showed that 64 uvicorn workers reach 35k req/s — but there's no way
to configure this through the existing API.

### Next

Experiment 08 proved that multi-worker uvicorn is the simplest path
to production throughput. No SHM, no custom transport. Just
`--workers 64`.

Add `workers` to `NemoSwitchyardServerConfig`:

```python
@dataclass
class NemoSwitchyardServerConfig:
    host: str = "0.0.0.0"
    port: int = 4000
    workers: int = 1
```

And pass it through to uvicorn:

```python
def serve(self):
    app = self.create_app()
    if self._config.workers > 1:
        uvicorn.run(
            "module:app",  # must be import string for multiprocess
            host=self._config.host,
            port=self._config.port,
            workers=self._config.workers,
        )
    else:
        uvicorn.run(app, host=self._config.host, port=self._config.port)
```

Add `--workers` to the CLI.

**Why from Experiment 08:** 64 uvicorn workers matched 600 SHM workers
in throughput. Custom transports give zero advantage for workloads
where Python makes HTTP calls to backends. Workers are the answer.

---

## 7. Config-Driven Server

### Existing

The server layer is 1,245 lines across 9 files:

```
run_server.py              — 1,100 lines (unified CLI with 6 subcommands)
run_openai_server.py       —    24 lines (compat wrapper)
run_anthropic_server.py    —    24 lines (compat wrapper)
run_opencode_server.py     —    24 lines (compat wrapper)
run_router_server.py       —    24 lines (compat wrapper)
run_vllm_sr_server.py      —    24 lines (compat wrapper)
run_orchestrator_server.py —    24 lines (compat wrapper)
run_dynamo_server.py       —     0 lines (empty)
```

`run_server.py` is a 1,100-line argparse maze. Each subcommand
(passthrough, opencode, routellm, vllm-router, orchestrator, dynamo)
does the same thing: parse args → resolve credentials → construct
strategy configs → build strategy list → call `_build_and_serve`. The
RouteLLM subcommand alone is 200+ lines of arg-to-config wiring with
monkey-patching.

Six compat wrappers exist just to rewrite `sys.argv` and forward to
the unified CLI. They add nothing except legacy entry points.

### Next

The builder pattern makes wiring self-documenting (see section 4). The
config file should be the composition — argparse shouldn't replicate it.

**1. Config file is the primary interface.** The config file declares
the full chain — middleware types, backend, timeouts, server settings.
No "recipes" or "subcommands" needed — the config *is* the recipe:

```yaml
# switchyard.yaml
server:
  port: 4000
  workers: 8
  inbound: openai

chain:
  request_processors:
    - type: request_buffer
    - type: routellm
      strong_model: gpt-4o
      weak_model: gpt-4o-mini
      threshold: 0.6

  llm_backend:
    type: openai
    api_key: ${OPENAI_API_KEY}       # env var interpolation
    base_url: ${OPENAI_BASE_URL}

  response_processors:
    - type: stats
    - type: streaming_data_logging
      log_dir: ./rl_data

timeouts:
  request_processor: 0.1
  backend: 300
  response_processor: 5

retries:
  count: 3
  base_delay: 0.1
```

The loader maps `type:` strings to middleware classes via a registry:

```python
MIDDLEWARE_REGISTRY: dict[str, type[RequestProcessor | LLMBackend | ResponseTranslator | ResponseProcessor]] = {
    "request_buffer": RequestBuffer,
    "routellm": RouteLLMRouter,
    "anthropic_to_openai": AnthropicToOpenAI,
    "stats": Stats,
    "streaming_data_logging": StreamingDataLogging,
    "openai": OpenAILLMBackend,
    "latency_routing": LatencyRoutingLLMBackend,
    "orchestrator": OrchestratorLLMBackend,
    ...
}
```

Each middleware class implements a `from_config()` classmethod that
validates its own config block:

```python
class RouteLLMRouter(RequestProcessor):
    @classmethod
    def from_config(cls, config: dict[str, Any]) -> RouteLLMRouter:
        required = {"strong_model", "weak_model"}
        missing = required - config.keys()
        if missing:
            raise ConfigError(f"routellm: missing required fields: {missing}")
        unknown = config.keys() - {"strong_model", "weak_model", "threshold", "router"}
        if unknown:
            raise ConfigError(f"routellm: unknown fields: {unknown}")
        return cls(NemoSwitchyardRouteLLMStrategyConfig(**config))
```

This means:
- A typo in YAML (`type: reqest_buffer`) → clear error at load time
- Wrong kwargs (`strong_mdoel`) → clear error naming the bad field
- `nemo-switchyard validate --config switchyard.yaml` checks everything
  without starting the server

Env var interpolation (`${VAR}`) is resolved at load time. Unset env
vars fail immediately: "OPENAI_API_KEY is referenced in switchyard.yaml
but not set in environment." No `None` leaking into the OpenAI SDK.

**2. CLI becomes minimal.** Three args total:

```bash
nemo-switchyard                              # reads ./switchyard.yaml
nemo-switchyard --config /etc/switchyard.yaml
nemo-switchyard --port 4001 --workers 1      # overrides for dev
```

The CLI only handles: `--config`, `--port`, `--workers`, `--host`.
Everything else lives in the config file. This replaces 1,100 lines
of argparse with ~50 lines.

**3. Auto-detection.** On startup with no `--config`, search for:
1. `./switchyard.yaml`
2. `./switchyard.toml`
3. `./config/switchyard.yaml`

If no config file found, fall back to a sensible default (passthrough
to `$OPENAI_BASE_URL` with `$OPENAI_API_KEY`).

**4. Keep recipe functions as library API.** Recipes are still useful
for programmatic use — just not for the CLI:

```python
# Library mode — no config file, no server
from switchyard.lib.factories import passthrough
switchyard = passthrough(api_key="...", base_url="...")
response = await switchyard.call(request)
```

**5. Drop compat wrappers.** The 6 `run_*_server.py` files become
entry-point aliases in `pyproject.toml` that pass a default config:

```toml
[project.scripts]
nemo-switchyard = "nemo_switchyard.server.cli:main"
nemo-switchyard-openai = "nemo_switchyard.server.cli:main"  # same thing
```

**Target:** `run_server.py` (1,100 lines) → `cli.py` (~50 lines) +
`config_loader.py` (~150 lines) + `from_config()` methods across
middleware classes (~200 lines total) + recipe files (~30 lines each).

**Realistic expectations:** The 1,100 lines aren't just argparse —
they're also credential resolution, env var handling, model config
construction, and validation logic. That logic moves to
`config_loader.py` and `from_config()` methods, not disappears. Net
savings: ~400 lines, not ~1,050. The win is structure and clarity,
not line count.

---

## 8. Native Format for All Inbound APIs

> **Full specification:** [STRONG_TYPES.md](STRONG_TYPES.md) — Design Principle + Part 1 (ChatRequest, "How each chain stage sees ChatRequest")

### Summary

Requests stay in their native format (Anthropic, Chat Completions, or
Responses API) through the chain. Each endpoint constructs the matching
`ChatRequest` subclass directly — no up-front translation. Strategies
that need a specific format call `ChatRequestTranslationEngine` on
demand.

This eliminates `aprocess_responses()` as a separate method and avoids
double translation when inbound and backend formats match. Adding a new
inbound format requires one new `ChatRequest` subclass and translation
functions to/from the OpenAI Chat hub format. See STRONG_TYPES.md for
the full flow diagram, per-stage walkthrough, and format matrix.

---

## 9. Translation Engines

**Ideal owner:** Eric Liu

> **Full specification:** [STRONG_TYPES.md](STRONG_TYPES.md) — Parts 4 and 5

### Summary

Two translation engines, each with one job:

- **`ChatRequestTranslationEngine`** (`translation/request_engine.py`)
  — on-demand conversion between `ChatRequest` subclasses. Injected
  into strategies. Methods: `to_openai_chat()`, `to_anthropic()`,
  `to_responses()` — each a no-op when already the target type.

- **`ChatResponseTranslationEngine`** (`translation/response_engine.py`)
  — converts `ChatResponse` to the client's expected format. Injected
  into `ResponseTranslator`. Methods: `translate()`,
  `translate_stream()`.

Both wrap the existing pure functions in `anthropic_openai.py` and
`responses_openai.py` — facades, not rewrites. OpenAI Chat Completions
serves as the hub format for two-step conversions. See STRONG_TYPES.md
for the full class definitions, end-to-end flows, and format matrices.

---

## 10. Sync Path and Auxiliary Methods

### Sync path: drop it

The current base class has both `process()` and `aprocess()`. The new
ABCs are async-only. This is deliberate:

- The server is async (FastAPI + uvicorn)
- Every LLM client call is async
- The sync `process()` methods in the current code are either trivial
  wrappers (`return self.process(ctx, data)` — wrong, sync calling
  sync) or unused
- No production caller uses the sync path

If someone needs sync, `asyncio.run()` exists. We're not maintaining
two copies of every method.

### Auxiliary methods: where they land

The current base class has several methods beyond `process()`:

| Method | New home | Reason |
|--------|----------|--------|
| `list_models()` / `alist_models()` | `LLMBackend` | Only backends know what models are available |
| `aroute_only()` | `RequestProcessor` (optional) | Only routing request processors have a "dry run" mode |
| `get_client_info()` | `LLMBackend` | Client info belongs to the thing that has a client |
| `is_ready()` | All three ABCs (optional, default `True`) | Any middleware might have a readiness check |
| `get_endpoint()` | Removed — endpoints are server concerns | Middleware shouldn't contribute HTTP routes |

`get_endpoint()` deserves explanation: the current design lets strategies
register their own HTTP endpoints. This couples the strategy layer to
FastAPI. In the new architecture, endpoints live in `server/endpoints/`
and call the chain. If a middleware needs a custom endpoint (e.g.,
`/v1/routing/stats`), the endpoint module reads from the middleware's
public state — the middleware doesn't know about HTTP.

---

## Execution Order

| Phase | What                                    | Risk   | Depends on |
|-------|-----------------------------------------|--------|------------|
| 1     | Define `ChatRequest`, `ChatResponse`, `ResponseStream`, `InboundFormat` | Low | —     |
| 2     | Define `RequestProcessor`, `LLMBackend`, `ResponseTranslator`, `ResponseProcessor` ABCs | Low | Phase 1   |
| 3     | Define `SwitchyardError` hierarchy + `is_retriable()` | Low | —   |
| 4     | Build `ChatRequestTranslationEngine` + `ChatResponseTranslationEngine` | Low | 1 |
| 5     | Build chain executor with timeouts/retries | Medium | 1, 2, 3 |
| 6     | Build `SwitchyardBuilder` with runtime checks | Low | 5       |
| 7     | Migrate strategies one at a time        | Medium | 2, 5      |
| 8     | Add `--workers` to server               | Low    | — **(done)** |
| 9     | Update server error handling            | Low    | 3          |
| 10a   | Recipe functions using builder (additive) | Low  | 6, 7       |
| 10b   | New CLI (`--config`) alongside old subcommands | Medium | 10a  |
| 10c   | Deprecation warnings on old subcommands | Low    | 10b (separate PR, after soak) |
| 11    | Config file loader + `from_config()` methods | Medium | 10a    |
| 12    | Drop compat wrappers                    | Low    | 10b        |
| 13    | Remove old `NemoSwitchyardStrategy`     | High   | 7 complete |

Phase 8 (`--workers`) is done — shipped in this session.

Phases 1–6 are the foundation — can be built and tested without
touching existing strategies. Phase 4 (translation engines) is low risk
since they wrap existing, tested translation functions.

Phase 7 is the migration — one strategy at a time, keeping the old
interface working until all are ported. **Depends on Phase 5** (not
just Phase 2) because migrated strategies need the executor for
integration tests. Unit tests can run with Phase 2 alone, but you
can't verify the chain works end-to-end without the executor.

Phase 10 is split into three sub-phases to avoid a big-bang server
change:
- **10a:** Implement recipe functions using the builder API. Additive —
  nothing breaks, old server code still works.
- **10b:** Wire the new `nemo-switchyard --config` CLI alongside the
  old subcommands. Both work simultaneously. Users can migrate at their
  own pace.
- **10c:** Add deprecation warnings to old subcommands. This is a
  separate PR, merged after a soak period. Don't rush it.

Phase 13 is the cleanup — only after everything is migrated and tested.
The old `NemoSwitchyardStrategy` ABC should be a thin deprecated wrapper
for a transition period before full removal.

---

## What We're NOT Changing

- **FastAPI / uvicorn** — the HTTP layer works fine
- **OpenAI SDK as LLM client** — no reason to replace it
- **ProxyContext.metadata** — still needed for cross-middleware state
- **Translation functions** — pure functions, already well-structured
- **Test infrastructure** — pytest + respx stays
- **Endpoint modules** — the composable endpoint pattern is good

## What We're Explicitly Dropping

- **Sync `process()` methods** — async-only ABCs. `asyncio.run()` if you need sync.
- **`get_endpoint()` on strategies** — endpoints are server concerns, not middleware concerns.
- **Six compat wrapper scripts** — replaced by entry-point aliases in `pyproject.toml` (Phase 12).

---

## Future Work

### GPU Strategy Scaling

When `--workers 64` is enabled, each uvicorn worker process loads its own
copy of everything — including GPU models. A ModernBERT semantic router
loaded 64 times would exhaust GPU memory instantly.

**What the benchmarks taught us:**

Experiment 08 showed that the transport between the routing layer and
backends doesn't matter when backends take 5ms+ — localhost HTTP is
indistinguishable from SHM at that scale. Experiment 03 confirmed SHM
adds <0.1ms, but localhost HTTP adds ~0.1-0.5ms, which is equally
invisible for real workloads.

SHM+eventfd is Linux-only (`eventfd` doesn't exist on macOS/Windows).
Localhost HTTP works everywhere and gives you health checks, independent
deployment, and observability for free.

**Approach:**

GPU-bound strategies (semantic routers, embedding models) should run as
their own FastAPI/uvicorn apps — separate processes, separate ports:

```
uvicorn worker 1 ─┐
uvicorn worker 2 ─┼── POST http://localhost:8080/route ──→ GPU router app (1 process, 1 GPU)
uvicorn worker N ─┘
```

The GPU app is a normal FastAPI service. The main switchyard workers
call it over localhost HTTP via a `RequestProcessor` that does
`await httpx_client.post(gpu_router_url)`.

Scaling options for the GPU app:
- **Multiple workers per GPU** — small models (ModernBERT ~400MB) can
  fit many instances on one GPU. `--workers N` just works if each
  worker loads its own copy and the GPU has headroom.
- **Single worker + dynamic batching** — one process collects requests
  over a short time window (e.g. 5ms), runs one batched forward pass,
  fans out results. Higher throughput per GPU, lower per-request
  overhead, but adds p50 latency equal to the batch window.
- **Hybrid** — few workers (2-4) each doing batched inference. Best of
  both: parallelism across workers, efficiency within each batch.

Benefits over SHM+eventfd:
- **Cross-platform** — works on Linux, macOS, Windows
- **Independent scaling** — GPU app scales with GPUs, HTTP app scales
  with `--workers`
- **Independent deployment** — GPU app can be on a different machine,
  updated independently, health-checked separately
- **Same latency** — localhost HTTP round-trip (~0.3ms) is invisible
  next to GPU inference time (1-10ms for ModernBERT)

Implement only when a GPU strategy is added.

---

## `foundation/infra/` physical layout

The chain executor, role ABCs, and built-in implementations live under
`foundation/infra/`. The folder is organized by **role** (not by feature) so
a file's location answers "what kind of thing is this?" at a glance:

```
foundation/infra/
├── __init__.py              # public re-exports (stable surface)
├── roles.py                 # the 4 role ABCs — chain contract
├── request_pipeline.py      # RequestPipeline composite
├── response_pipeline.py     # ResponsePipeline composite
├── switchyard_v2.py         # chain executor
├── recipes.py               # SwitchyardV2Recipes
├── stats_accumulator.py     # shared state (no role) — top-level
│
├── backends/                # LLMBackend implementations + LLMBackendTuning config
│   ├── openai_llm_backend.py
│   ├── anthropic_native_llm_backend.py
│   ├── stats_llm_backend.py
│   └── llm_backend_tuning.py
├── translators/             # ResponseTranslator implementations
│   └── default_response_translator.py
├── processors/              # Request/Response processor implementations
│   ├── stats_request_processor.py
│   └── stats_response_processor.py
└── endpoints/               # HTTP endpoint classes + their SSE helpers
    ├── openai_chat_endpoint.py
    ├── anthropic_messages_endpoint.py
    ├── responses_endpoint.py
    ├── stats_endpoint.py
    └── sse_helpers.py
```

The FastAPI app factory (`build_switchyard_v2_app`) lives at
`foundation/server/switchyard_v2_app.py` alongside the V2 CLI, not under
`infra/` — infra is the chain; server is the HTTP layer.

Rule of thumb when adding a new class: file name = snake_case of the class;
place it next to files of the same role. Feature-bundled folders belong
under `foundation/usage_cases/`, not inside `infra/`.

## Reference

- Experiment 06: single-worker Python baseline
- Experiment 07: SHM Python worker scaling (600 workers = 34k req/s)
- Experiment 08: uvicorn scaling (64 workers = 35k req/s, SHM unnecessary)
