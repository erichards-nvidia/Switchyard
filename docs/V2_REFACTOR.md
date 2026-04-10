# Nemo Switchyard Refactor Plan: Typed Chain Architecture

**Origin:** Lessons from the Rust rewrite (nemo-switchyard-rs) and Experiments 06–08.

The Rust rewrite proved that Python with `--workers N` handles production
LLM traffic fine (~35k req/s with 64 workers vs 53k for Rust). The rewrite
is being shelved — but its architecture exposed real problems in the Python
codebase that are worth fixing independent of language.

This plan brings the Rust design back to Python as a refactor, not a
rewrite. The goal is surgical: change the abstractions, keep the working
strategy implementations.

---

## Problem 1: Everything Is a "Strategy"

### What's wrong

Every strategy implements the same `process(ctx, data) -> Any` interface.
A logging strategy and an OpenAI backend strategy have the same type
signature, but they do fundamentally different things. The chain executor
(`NemoSwitchyard.acompletion`) treats them identically — iterate and call.

This means:
- **No compile-time or lint-time guarantee** that a chain has exactly one
  backend. You can build a chain with zero backends (silent no-op) or two
  backends (second one processes the first's response as if it's a request).
- **`data: Any` everywhere.** Request processors receive a request dict and return a
  request dict. LLM backends receive a request dict and return a response. But
  the type system doesn't know this — it's all `Any → Any`.
- **No place to put retries.** The chain executor doesn't know which
  strategy is the backend, so it can't retry just that step. Retries live
  inside individual strategies (LatencyRoutingStrategy, RouteLLMStrategy),
  duplicated and inconsistent.

### What Rust taught us

The Rust codebase splits the pipeline into three traits:

```rust
trait Forward  { async fn process(&self, request) -> Result<Request>; }
trait Backend  { async fn call(&self, request) -> Result<Response>; }
trait Backward { async fn process(&self, response) -> Result<Response>; }
```

The chain executor (`Switchyard.call`) enforces the shape:
`[Forward*] → Backend → [Backward*]`. Exactly one backend. Request type
flows in, response type flows out. The executor owns retries and timeouts
at each stage boundary.

### What to do

Replace the single `NemoSwitchyardStrategy` ABC with three:

```python
class RequestProcessor(ABC):
    """Pre-processes requests before the LLM call."""
    @abstractmethod
    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest: ...

class LLMBackend(ABC):
    """Makes the actual LLM call. Exactly one per chain."""
    @abstractmethod
    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse: ...

class ResponseProcessor(ABC):
    """Post-processes responses after the LLM call."""
    @abstractmethod
    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse: ...
```

**Why from Rust:** The trait split wasn't just aesthetic. It made illegal
states unrepresentable — you couldn't build a Switchyard without a backend,
and you couldn't accidentally put a logger where a backend should go. Every
bug we caught in Rust around "wrong strategy order" simply couldn't exist.

### Migration path

| Current Strategy                    | Becomes                  | Reason                                                     |
|-------------------------------------|--------------------------|------------------------------------------------------------|
| `RequestBufferStrategy`             | `RequestProcessor`      | Stores original request, passes through                    |
| `DebugStrategy`                     | `DebugRequestProcessor` + `DebugResponseProcessor` | Two classes sharing config (see Bidirectional Middleware below) |
| `AnthropicToOpenAIStrategy`         | `RequestProcessor`      | Translates request format before backend                   |
| `OpenAIToAnthropicStrategy`         | `ResponseProcessor`     | Translates response format after backend                   |
| `StreamingDataLoggingStrategy`      | `ResponseProcessor`     | Logs response data                                         |
| `StatsStrategy`                     | `ResponseProcessor`     | Counts tokens from response                                |
| `OpenAIClientStrategy`              | `LLMBackend`      | Makes the LLM call — the universal backend                 |
| `RouteLLMStrategy`                  | `RequestProcessor`      | Routing decision only — picks model, sets `request.model`  |
| `PluginRouterStrategy`              | `RequestProcessor`      | Routing decision only — plugin picks model/endpoint        |
| `ModelComparisonStrategy`           | `RequestProcessor`      | A/B assignment only — picks which model to use             |
| `LatencyRoutingStrategy`            | `LLMBackend`      | **Cannot split** — must measure the call to track latency  |
| `OrchestratorStrategy`              | `LLMBackend`      | **Cannot split** — multi-turn agent loop is the call       |

**Key insight:** Most "routing" strategies don't need to own the LLM
call. They make a decision (which model? which endpoint?) and mutate
`request.model` or `request.body["base_url"]`. The actual call is always
`OpenAILLMBackend`.

This means a RouteLLM chain becomes:

```python
switchyard = (
    Switchyard.builder(OpenAILLMBackend(config))
    .request_processor(RequestBuffer())
    .request_processor(RouteLLMRouter(routellm_config))   # sets request.model
    .response_processor(Stats(stats_config))
    .build()
)
```

Instead of RouteLLM owning its own LiteLLM/OpenAI client internally.

**Bidirectional middleware pattern:**

Some middleware naturally brackets the backend call — observability, tracing, timing.
DebugStrategy is the first example, but any future metrics/tracing middleware will
need this too. The solution is two classes sharing config, not a fourth ABC:

```python
@dataclass
class DebugConfig:
    verbose: bool = False

class DebugRequestProcessor(RequestProcessor):
    def __init__(self, config: DebugConfig) -> None:
        self._config = config

    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        log.info("Request: model=%s stream=%s", request.model, request.stream)
        return request

class DebugResponseProcessor(ResponseProcessor):
    def __init__(self, config: DebugConfig) -> None:
        self._config = config

    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        log.info("Response: streaming=%s", response.is_streaming)
        return response
```

The builder gets `.observe()` sugar that registers both halves:

```python
debug_config = DebugConfig(verbose=True)
switchyard = (
    Switchyard.builder(OpenAILLMBackend(config))
    .observe(DebugRequestProcessor(debug_config), DebugResponseProcessor(debug_config))
    .build()
)
```

`.observe(fwd, bwd)` is just `.request_processor(fwd).response_processor(bwd)` — pure convenience.
Don't add a `BidirectionalMiddleware` ABC. A fourth category undermines the
three-way split that makes the architecture valuable.

**Strategies that cannot split:**
- `LatencyRoutingStrategy` — the routing decision depends on measuring
  the backend call's latency. The select → call → record cycle is
  atomic. Splitting would require a round-trip to report latency back.
- `OrchestratorStrategy` — the Agents SDK `Runner` makes multiple LLM
  calls in a loop (tool use, delegation). The entire loop is the backend.

---

## Problem 2: `Any` In, `Any` Out

### What's wrong

`process(ctx, data) -> Any` means every strategy must defensively check
what it received. There's no way to know from the signature whether `data`
is a request dict, a ChatCompletion object, a streaming iterator, or
something else entirely.

In practice: request processors always receive `dict` (the raw request JSON), and
LLM backends always return either `ChatCompletion` or
`AsyncIterator[ChatCompletionChunk]`. But this is convention, not contract.

### What Rust taught us

Rust used `CreateChatCompletionRequest` as the forward type and
`Response` (enum of Complete | Stream) as the backward type. The compiler
enforced that forwards couldn't return responses and backends couldn't
return requests.

### What to do

Define typed containers. All inbound request formats (Anthropic Messages,
OpenAI Responses API, OpenAI Chat Completions) are translated to Chat
Completions at the endpoint layer before entering the chain. The chain
only ever sees one format.

```python
from openai.types.chat.completion_create_params import CompletionCreateParamsBase

class InboundFormat(Enum):
    """Which API format the original client request used."""
    CHAT_COMPLETIONS = "chat_completions"
    RESPONSES = "responses"
    ANTHROPIC = "anthropic"

@dataclass
class ChatRequest:
    """Typed request flowing through the chain. Always Chat Completions format.

    All inbound formats are translated to Chat Completions at the endpoint
    layer. The body is the OpenAI SDK's own TypedDict — a plain dict at
    runtime, but with full field-level type annotations for static analysis.

    Fields fall into three categories:
    1. translated_from — which inbound format produced this request
    2. body — strongly typed Chat Completions params (the core payload)
    3. extra fields — request-related metadata extracted for convenience

    Switchyard-internal state (routing decisions, retry counts, timing)
    belongs on ProxyContext.metadata, not here. ChatRequest is the
    *client's request*, ProxyContext is the *chain's state*.
    """

    # --- 1. Origin tracking ---
    translated_from: InboundFormat

    # --- 2. Strongly typed Chat Completions body ---
    body: CompletionCreateParamsBase    # OpenAI SDK TypedDict — zero runtime cost,
                                        # full autocomplete + type checking.
                                        # At runtime this is just a dict, so
                                        # **request.body unpacks directly into
                                        # client.chat.completions.create().

    # --- 3. Extra fields (request-related, not switchyard-related) ---
    model: str                          # extracted from body for routing convenience
    stream: bool = False                # extracted from body for response handling
    original_body: dict[str, Any] | None = None  # raw pre-translation body for logging
```

**Why `CompletionCreateParamsBase` instead of `dict[str, Any]`:**

`CompletionCreateParamsBase` is a `TypedDict` from the OpenAI SDK. At
runtime it IS a `dict` — no serialization cost, no Pydantic overhead,
no impedance mismatch. But at development time:
- `request.body["temperature"]` — editor knows this is `float | None`
- `request.body["temprature"]` — typo caught by mypy/pyright
- `request.body["messages"]` — autocomplete shows the full field list
- `**request.body` unpacks directly into the SDK's `create()` call

The SDK already defines every Chat Completions field with proper types.
We get strong typing for free by reusing their `TypedDict` instead of
maintaining our own `dict[str, Any]`.

**Why `translated_from` instead of a `format` field:**

The old design carried `format` so the LLMBackend could dispatch to
different SDK methods. With canonical format, the body is always Chat
Completions — the backend always calls `chat.completions.create()`.
The `translated_from` field exists for two reasons:
1. The endpoint layer needs it to translate the *response* back to
   whatever format the client expects (Anthropic, Responses, etc.)
2. Logging processors can record which API the client used

It does NOT affect how request processors or the LLM backend handle
the request — they always see Chat Completions.

**Why `original_body` lives on ChatRequest, not ProxyContext:**

`original_body` is a property of the client's request — "what did the
client actually send?" It's not chain execution state. A logging
response processor that writes RL training data wants the raw Anthropic
request alongside the response. Putting it on `ChatRequest` keeps
request data together; `ProxyContext.metadata` is for cross-processor
coordination (routing decisions, timing, retry state).

**What about fields lost in translation?**

Responses API fields like `previous_response_id`, `conversation`, and
`truncation` have no Chat Completions equivalent. They are preserved
in `original_body` for logging but do not flow through the chain. This
is acceptable because:
- Backend targets (vLLM, NIM) only support Chat Completions anyway
- If a client needs full Responses API fidelity, they call OpenAI
  directly — Switchyard's value is routing and observability, not
  Responses API passthrough
- The few Responses-specific features that matter (`reasoning_effort`)
  already exist as Chat Completions fields in the current SDK

```python
@dataclass
class ChatResponse:
    """Typed wrapper for the response flowing back through the chain."""
    body: ChatCompletion | None = None
    stream: ResponseStream | None = None

    @property
    def is_streaming(self) -> bool:
        return self.stream is not None
```

### ResponseStream: composable response processing over streams

The key design problem with response processors is that multiple
processors may need access to the same stream. A logging response processor
and a translation response processor both need to see every chunk. A raw
`AsyncIterator` can only be consumed once — two consumers fight.

```python
class ResponseStream:
    """
    Wraps an async chunk iterator with composable taps and transforms.

    Backward middlewares don't consume the stream directly. They register
    taps (observe chunks) or maps (transform chunks). The stream is
    consumed once, at the server layer, and all registered callbacks fire
    in order.
    """

    def __init__(self, source: AsyncIterator[ChatCompletionChunk]) -> None:
        self._source = source
        self._taps: list[Callable[[ChatCompletionChunk], Awaitable[None]]] = []
        self._maps: list[Callable[[ChatCompletionChunk], Awaitable[ChatCompletionChunk]]] = []

    def tap(self, callback: Callable[[ChatCompletionChunk], Awaitable[None]]) -> ResponseStream:
        """Register a callback that observes every chunk (logging, metrics)."""
        self._taps.append(callback)
        return self

    def map(self, fn: Callable[[ChatCompletionChunk], Awaitable[ChatCompletionChunk]]) -> ResponseStream:
        """Register a transform applied to every chunk (translation, filtering)."""
        self._maps.append(fn)
        return self

    async def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        async for chunk in self._source:
            # Taps observe (side effects only, can't modify)
            for tap in self._taps:
                await tap(chunk)
            # Maps transform in sequence
            for map_fn in self._maps:
                chunk = await map_fn(chunk)
            yield chunk
```

This means response processors compose cleanly:

```python
class LoggingResponseProcessor(ResponseProcessor):
    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        if response.is_streaming:
            response.stream.tap(self._log_chunk)  # observe, don't consume
        return response

class TranslationResponseProcessor(ResponseProcessor):
    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        if response.is_streaming:
            response.stream.map(self._translate_chunk)  # transform in place
        return response
```

The stream is consumed once at the server layer when chunks are sent to
the client. All taps and maps fire in registration order. No consumer
fights.

**Why from Rust:** The `Response` enum (Complete | Stream) was one of the
best decisions in the Rust codebase. Backward middleware could
pattern-match on response type and handle streaming correctly. In the
current Python code, strategies have to `isinstance()` check whether
they got a ChatCompletion or an async iterator — and several get it wrong
(silently passing through a stream they should have wrapped).

The `ResponseStream` wrapper goes further than Rust — Rust used
ownership transfer between stages. Python doesn't have ownership, so we
need an explicit composition model. Taps and maps give us that.

---

## Problem 3: No Per-Stage Timeouts or Retries

### What's wrong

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

The `Switchyard.builder()` in Rust had:
- `forward_timeout: 100ms` — any forward middleware that takes >100ms is
  a bug (it shouldn't be doing I/O)
- `backend_timeout: 300s` — LLM calls can be slow, but not infinite
- `backward_timeout: 5s` — post-processing shouldn't be slow
- `backend_retries: 3` with exponential backoff (100ms, 200ms, 400ms)

### What Rust taught us

Per-stage timeouts caught real bugs: a forward middleware accidentally
making an HTTP call (should have been in a backend), a backward middleware
blocking on a full log buffer. The timeouts made these failures fast and
obvious instead of silent hangs.

The retry logic in the chain executor (not in individual backends) meant
every backend got retries for free — including ones that didn't implement
their own. And the retry excluded the forward chain — no point re-running
logging and translation on a retry.

### What to do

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

**Why 5s, not 100ms for request processors:** The 100ms timeout from the Rust
codebase assumed request processors never do I/O. In practice, Python request processors
may call lightweight HTTP services (routing classifiers, feature flags,
auth). 100ms is too aggressive for real deployments. Individual
middlewares can specify tighter timeouts via per-middleware overrides
on the builder (see Problem 4).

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
            response = await asyncio.wait_for(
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

    # Response processors — each gets response_processor_timeout
    for proc in self._response_processors:
        response = await asyncio.wait_for(
            proc.process(ctx, response),
            timeout=self._config.response_processor_timeout_s,
        )

    return response
```

**Why from Rust:** We benchmarked the Rust chain executor at 53k req/s.
The per-stage timeout overhead was unmeasurable (<0.01ms). The retries
with backoff saved us from transient backend failures in every benchmark
run. This is free reliability.

---

## Problem 4: Builder Pattern for Chain Construction

### What's wrong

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

### What Rust taught us

The builder pattern made chain construction self-documenting and validated:

```rust
let switchyard = Switchyard::builder(backend)     // backend is required
    .forward(LoggingForward)                      // optional forwards
    .forward(AnthropicToOpenAI)
    .backward(LoggingBackward)                    // optional backwards
    .backward_timeout(Duration::from_secs(10))    // per-stage config
    .build();
```

The backend is a required constructor argument — you can't forget it.
Forwards and backwards are explicitly ordered. The type system prevents
mixing them up.

### What to do

```python
class Switchyard:
    @staticmethod
    def builder(backend: LLMBackend) -> SwitchyardBuilder: ...

class SwitchyardBuilder:
    def __init__(self, backend: LLMBackend) -> None:
        if not isinstance(backend, LLMBackend):
            raise TypeError(f"Expected LLMBackend, got {type(backend).__name__}")
        ...

    def request_processor(self, f: RequestProcessor, *, timeout_s: float | None = None) -> SwitchyardBuilder:
        if not isinstance(f, RequestProcessor):
            raise TypeError(f"Expected RequestProcessor, got {type(f).__name__}")
        ...  # timeout_s overrides ChainConfig.request_processor_timeout_s for this middleware

    def response_processor(self, b: ResponseProcessor, *, timeout_s: float | None = None) -> SwitchyardBuilder:
        if not isinstance(b, ResponseProcessor):
            raise TypeError(f"Expected ResponseProcessor, got {type(b).__name__}")
        ...  # timeout_s overrides ChainConfig.response_processor_timeout_s for this middleware

    def observe(self, fwd: RequestProcessor, bwd: ResponseProcessor) -> SwitchyardBuilder:
        """Sugar for bidirectional middleware. Just calls .request_processor(fwd).response_processor(bwd)."""
        return self.request_processor(fwd).response_processor(bwd)

    def config(self, c: ChainConfig) -> SwitchyardBuilder: ...
    def build(self) -> Switchyard: ...
```

**Runtime isinstance checks are essential.** Python's type system is
advisory — mypy catches `builder.request_processor(some_response_processor)` but not
everyone runs mypy, and the YAML config path bypasses types entirely.
The builder is the last line of defense: illegal states are caught at
construction time, not request time.

Per-middleware `timeout_s` overrides let a routing classifier request processor
use 500ms while a request buffer uses the default 5s.

Usage:

```python
switchyard = (
    Switchyard.builder(OpenAILLMBackend(config))
    .request_processor(RequestBuffer())
    .request_processor(RouteLLMRouter(routellm_config), timeout_s=0.5)  # classifier may do HTTP
    .observe(DebugRequestProcessor(debug_cfg), DebugResponseProcessor(debug_cfg))
    .response_processor(Stats(stats_config))
    .config(ChainConfig(backend_timeout_s=600))
    .build()
)
```

**Why from Rust:** The builder caught two bugs during development: a
benchmark binary that forgot to add a backend (caught at compile time),
and a test that put a request processor in the response processor slot (type
error). In Python we don't get compile-time guarantees — "illegal states
unrepresentable" becomes "illegal states caught at construction time."
That's still a massive improvement over the current "illegal states
discovered at request time."

---

## Problem 5: Error Handling Is Ad-Hoc

### What's wrong

The current server catches exceptions from the OpenAI SDK, httpx, asyncio,
and ValueError, mapping each to HTTP status codes in a long
`try/except` chain in the server layer. Strategies raise whatever they
want — there's no common error type.

### What Rust taught us

A single `SwitchyardError` enum with variants for each failure mode:

```rust
enum SwitchyardError {
    Provider(String),          // upstream LLM error
    Routing(String),           // routing decision failed
    Translation(String),       // format conversion failed
    NoBackend,                 // chain misconfiguration
    Timeout { stage, timeout }, // per-stage timeout
    RetriesExhausted { attempts, source }, // all retries failed
}
```

The server mapped error variants to HTTP status codes in one place. Every
middleware returned `Result<T, SwitchyardError>` — no mystery exceptions.

### What to do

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

**Why from Rust:** The Rust error enum made the server's error handler 20
lines instead of 60. More importantly, it made errors self-documenting —
when a test failed with `RetriesExhausted { attempts: 3, source: Timeout
{ stage: "backend", timeout: 300s } }`, you knew exactly what happened
without reading logs.

---

## Problem 6: No Multi-Worker Support

### What's wrong

`server.serve()` calls `uvicorn.run()` with a single worker. Experiment
08 showed that 64 uvicorn workers reach 35k req/s — but there's no way
to configure this through the existing API.

### What Rust taught us

This isn't a Rust lesson per se — it's an Experiment 08 lesson. The
benchmark proved that multi-worker uvicorn is the simplest path to
production throughput. No Rust, no SHM, no custom transport. Just
`--workers 64`.

### What to do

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

**Why from Experiment 08:** 64 uvicorn workers matched 600 SHM Python
workers in throughput. The entire Rust SHM transport gave zero advantage
for workloads where Python makes HTTP calls to backends. Workers are the
answer.

---

## Problem 7: GPU Strategies Don't Scale with Workers

### What's wrong (future problem)

When `--workers 64` is enabled, each uvicorn worker process loads its own
copy of everything — including GPU models. A ModernBERT semantic router
loaded 64 times would exhaust GPU memory instantly.

### What the benchmarks taught us

Experiment 08 showed that the transport between the routing layer and
backends doesn't matter when backends take 5ms+ — localhost HTTP is
indistinguishable from SHM at that scale. Experiment 03 confirmed SHM
adds <0.1ms, but localhost HTTP adds ~0.1-0.5ms, which is equally
invisible for real workloads.

SHM+eventfd is Linux-only (`eventfd` doesn't exist on macOS/Windows).
Localhost HTTP works everywhere and gives you health checks, independent
deployment, and observability for free.

### What to do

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

The right choice depends on model size vs GPU memory and latency
requirements. All three are standard patterns — no custom transport
needed.

Benefits over SHM+eventfd:
- **Cross-platform** — works on Linux, macOS, Windows
- **Independent scaling** — GPU app scales with GPUs, HTTP app scales
  with `--workers`
- **Independent deployment** — GPU app can be on a different machine,
  updated independently, health-checked separately
- **No custom transport** — standard HTTP, standard tooling (curl,
  load balancers, metrics)
- **Same latency** — localhost HTTP round-trip (~0.3ms) is invisible
  next to GPU inference time (1-10ms for ModernBERT)

This is a future concern — implement only when a GPU strategy is added.

**Why from Experiments 03 + 08:** SHM's <0.1ms advantage over localhost
HTTP is unmeasurable in any workload where the worker does real compute.
The complexity cost of a custom Linux-only transport isn't justified.

---

## Problem 8: Server Code Is Fragmented and Bloated

### What's wrong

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

### What the Rust codebase showed

The Rust `main.rs` was 20 lines: read env → pick backend → build chain
→ serve. The builder pattern made wiring self-documenting. There was no
argparse because the chain composition was the configuration.

### What to do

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
MIDDLEWARE_REGISTRY: dict[str, type[RequestProcessor | LLMBackend | ResponseProcessor]] = {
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
from nemo_switchyard.recipes import passthrough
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

## Problem 9: Responses API Has No Path Through the New Architecture

### What's wrong

The current codebase has `aprocess_responses()` as a separate method on
every strategy, and `aresponses()` on the orchestrator. The Responses
API (`POST /v1/responses`) has different semantics than Chat Completions
— different request shape, different response shape, different streaming
format.

The new ABCs only show `process()` / `call()`. Where does the Responses
API go?

### Decision: canonical format — translate at the edges, not in the chain

All inbound formats are translated to Chat Completions at the endpoint
layer. The chain only ever sees Chat Completions. Translation back to
the client's format happens at the endpoint layer on the response path.

```
Anthropic /v1/messages ──→ anthropic_to_openai() ──┐
                                                    │
Responses /v1/responses ─→ responses_to_completions() ──→ ChatRequest ──→ [chain] ──→ ChatResponse
                                                    │
Completions /v1/chat/completions ─→ passthrough ───┘
                                                        ↓
                                          endpoint translates response back
                                          using request.translated_from
```

This means:

1. **At the inbound endpoint:** Each endpoint translates its format to
   Chat Completions using the existing translation functions
   (`convert_anthropic_request_to_openai`,
   `convert_responses_request_to_chat_completions`). The Chat
   Completions endpoint passes through. The raw original body is
   stored in `request.original_body` for logging.

2. **In RequestProcessor:** Every request processor sees the same
   format — `CompletionCreateParamsBase`. No format checks needed.
   `request.body["messages"]` always exists. `request.body["tools"]`
   is always OpenAI format. A routing processor just sets
   `request.body["model"]` and moves on.

3. **In LLMBackend:** Always calls `chat.completions.create(**request.body)`.
   No format dispatch:
   ```python
   class OpenAILLMBackend(LLMBackend):
       async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
           result = await self._client.chat.completions.create(**request.body)
           if isinstance(result, AsyncStream):
               return ChatResponse(stream=ResponseStream(result))
           return ChatResponse(body=result)
   ```
   If a future `AnthropicLLMBackend` needs to send Anthropic-format
   requests to Claude's API, it translates internally — the chain
   still sees Chat Completions in and Chat Completions out.

4. **In ResponseProcessor:** Every response processor sees
   `ChatCompletion` or `ResponseStream` of `ChatCompletionChunk`. No
   format-conditional parsing. Logging, stats, translation — all work
   with one response type.

5. **At the outbound endpoint:** The endpoint checks
   `request.translated_from` and translates the response back:
   ```python
   # In the Anthropic endpoint handler
   chat_response = await switchyard.call(chat_request)
   anthropic_response = convert_openai_response_to_anthropic(chat_response.body)
   return JSONResponse(anthropic_response)
   ```

**Why not format-aware dispatch?** The previous version of this doc
proposed carrying `format` on `ChatRequest` and having every processor
and the backend check it. This creates N code paths per processor,
where N is the number of supported formats. With canonical format,
every processor has exactly one code path. Adding a new inbound format
(e.g., Google Gemini) requires one translation function — zero changes
to any processor or backend.

**Why this works despite information loss:** The Responses API has
~15 fields with no Chat Completions equivalent (`previous_response_id`,
`conversation`, `truncation`, etc.). These are preserved in
`request.original_body` for logging, but don't flow through the chain.
This is acceptable because backend targets (vLLM, NIM, OpenAI-
compatible endpoints) only support Chat Completions. The few
Responses-specific features that matter (like `reasoning_effort`)
already exist as Chat Completions fields in the current OpenAI SDK.

---

## Problem 10: Sync Path and Auxiliary Methods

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
| 1     | Define `ChatRequest`, `ChatResponse`, `ResponseStream` | Low | —     |
| 2     | Define `RequestProcessor`, `LLMBackend`, `ResponseProcessor` ABCs | Low | Phase 1   |
| 3     | Define `SwitchyardError` hierarchy + `is_retriable()` | Low | —   |
| 4     | Build chain executor with timeouts/retries | Medium | 1, 2, 3 |
| 5     | Build `SwitchyardBuilder` with runtime checks | Low | 4       |
| 6     | Migrate strategies one at a time        | Medium | 2, 4      |
| 7     | Add `--workers` to server               | Low    | — **(done)** |
| 8     | Update server error handling            | Low    | 3          |
| 9a    | Recipe functions using builder (additive) | Low  | 5, 6       |
| 9b    | New CLI (`--config`) alongside old subcommands | Medium | 9a  |
| 9c    | Deprecation warnings on old subcommands | Low    | 9b (separate PR, after soak) |
| 10    | Config file loader + `from_config()` methods | Medium | 9a    |
| 11    | Drop compat wrappers                    | Low    | 9b         |
| 12    | Remove old `NemoSwitchyardStrategy`     | High   | 6 complete |

Phase 7 (`--workers`) is done — shipped in this session.

Phases 1–5 are the foundation — can be built and tested without
touching existing strategies.

Phase 6 is the migration — one strategy at a time, keeping the old
interface working until all are ported. **Depends on Phase 4** (not
just Phase 2) because migrated strategies need the executor for
integration tests. Unit tests can run with Phase 2 alone, but you
can't verify the chain works end-to-end without the executor.

Phase 9 is split into three sub-phases to avoid a big-bang server
change:
- **9a:** Implement recipe functions using the builder API. Additive —
  nothing breaks, old server code still works.
- **9b:** Wire the new `nemo-switchyard --config` CLI alongside the
  old subcommands. Both work simultaneously. Users can migrate at their
  own pace.
- **9c:** Add deprecation warnings to old subcommands. This is a
  separate PR, merged after a soak period. Don't rush it.

Phase 12 is the cleanup — only after everything is migrated and tested.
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
- **Six compat wrapper scripts** — replaced by entry-point aliases in `pyproject.toml` (Phase 11).

---

## Reference

- Rust chain executor: `nemo-switchyard-rs/src/chain.rs`
- Rust traits: `nemo-switchyard-rs/src/traits.rs`
- Rust error types: `nemo-switchyard-rs/src/error.rs`
- Rust latency router: `nemo-switchyard-rs/src/middleware/backends/latency_router.rs`
- Experiment 06: single-worker Python vs Rust baseline
- Experiment 07: SHM Python worker scaling (600 workers = 34k req/s)
- Experiment 08: uvicorn scaling (64 workers = 35k req/s, SHM unnecessary)
