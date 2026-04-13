# Strong Types: ChatRequest, ChatResponse, Strategy Roles, and Translation

**Extracted from:** [V2_REFACTOR.md](V2_REFACTOR.md) (Sections 1, 2, 8, 9)

This document defines the typed data contracts for Nemo Switchyard's
refactored chain architecture. Five pieces:

1. **ChatRequest** — abstract base with SDK-typed native-format subclasses
2. **ChatResponse** — abstract base with completion and streaming subclasses
3. **Strategy Roles** — the four ABCs that every strategy transforms into
4. **ChatRequestTranslationEngine** — on-demand conversion between request formats
5. **ChatResponseTranslationEngine** — outbound response format conversion

These are Phases 1, 2, and 4 in the [execution order](V2_REFACTOR.md#execution-order)
— the foundation that every other phase depends on.

---

## Design Principle: Native Format with On-Demand Translation

Requests flow through the chain in their **native format**. Each
endpoint constructs the corresponding `ChatRequest` subclass directly
from the raw body — no up-front translation. Translation happens
on demand, only when a strategy needs a different format than what
it received.

```
Anthropic /v1/messages ──────→ AnthropicChatRequest ──┐
                                                      │
Responses /v1/responses ─────→ ResponsesChatRequest ──┼──→ [chain] ──→ ChatResponse
                                                      │
Completions /v1/chat/completions → OpenAIChatRequest ─┘
                                                       ↑
                                         strategies call ChatRequestTranslationEngine
                                         only when they need a different format
```

**Why native format instead of canonical format?**

The previous design translated everything to Chat Completions at the
edge. This forces double translation when the inbound and backend
formats match — e.g., a Responses API client hitting a Responses-capable
backend goes Responses → Chat Completions → Responses for zero benefit.

Native format solves this:
- **Zero translation** when client and backend formats match (passthrough)
- **Single translation** when they differ (strategy calls `ChatRequestTranslationEngine`)
- **No information loss** — format-specific fields like Responses API's
  `previous_response_id` are preserved as first-class data, not stashed
  in an `original_body` escape hatch

**Why lean on SDK types instead of our own abstractions?**

Each provider's SDK already defines a comprehensive `TypedDict` for its
request params — `CompletionCreateParamsBase` (OpenAI Chat),
`ResponseCreateParamsBase` (OpenAI Responses),
`MessageCreateParamsBase` (Anthropic). These give full IDE autocomplete,
type-checked field access, and direct SDK `**unpack` with zero runtime
cost. Defining our own `model`, `stream`, `body` abstractions on the
base class would:
1. Duplicate what the SDK types already provide
2. Create synchronization problems (is `request.model` or
   `request.body["model"]` authoritative?)
3. Produce a half-baked abstraction that doesn't cover format-specific
   fields anyway

Instead, the base class is minimal — just `request_type` for
introspection. All field access goes through the SDK-typed `body`
property on each subclass, which IS the source of truth.

---

## 1. ChatRequest

### Type Enum

```python
class ChatRequestType(Enum):
    """Identifies the wire format of a ChatRequest subclass."""
    OPENAI_CHAT = "openai_chat"
    OPENAI_RESPONSES = "openai_responses"
    ANTHROPIC = "anthropic"
```

### Abstract Base

```python
class ChatRequest(ABC):
    """Abstract base for all request formats flowing through the chain.

    The base class is intentionally minimal — it carries no format-specific
    fields and does not enforce a common field interface (no model, stream,
    or body). Each subclass wraps its SDK's native TypedDict and exposes
    a strongly typed ``body`` property with full autocomplete.

    Strategies interact with requests in one of two ways:
    1. Accept a specific subclass (isinstance narrowing) when they need
       format-specific field access.
    2. Call ChatRequestTranslationEngine to convert to the format they need.

    Switchyard-internal state (routing decisions, retry counts, timing)
    belongs on ProxyContext/ChainContext, not here. ChatRequest is the
    *client's request*; ChainContext is the *chain's state*.
    """

    @property
    @abstractmethod
    def request_type(self) -> ChatRequestType:
        """Identifies this request's wire format.

        Useful for logging, serialization, match statements, and metrics
        labels. For dispatch logic in strategies and translation engines,
        prefer isinstance checks — they're what the type system understands.
        """
        ...
```

### Concrete Subclasses

Each subclass wraps the official SDK `TypedDict` for its format. At
runtime the body is a plain `dict` — zero serialization cost, direct
`**unpack` into SDK `create()` calls. At development time the
`TypedDict` gives full autocomplete, field-level types, and typo
detection.

#### `OpenAIChatRequest`

```python
from openai.types.chat.completion_create_params import CompletionCreateParamsBase

class OpenAIChatRequest(ChatRequest):
    """OpenAI Chat Completions format request.

    body is CompletionCreateParamsBase — the OpenAI SDK's TypedDict.
    At runtime it's a plain dict, so **request.body unpacks directly
    into client.chat.completions.create().
    """

    def __init__(self, body: CompletionCreateParamsBase):
        self._body = body

    @property
    def request_type(self) -> ChatRequestType:
        return ChatRequestType.OPENAI_CHAT

    @property
    def body(self) -> CompletionCreateParamsBase:
        return self._body
```

Field access through the SDK type:
- `request.body["model"]` — editor knows this is `str | ChatModel`
- `request.body["messages"]` — `Iterable[ChatCompletionMessageParam]`
- `request.body["temperature"]` — `float | None`
- `request.body["temprature"]` — typo caught by mypy/pyright
- `**request.body` unpacks directly into `client.chat.completions.create()`

#### `ResponsesChatRequest`

```python
from openai.types.responses.response_create_params import ResponseCreateParamsBase

class ResponsesChatRequest(ChatRequest):
    """OpenAI Responses API format request.

    body is ResponseCreateParamsBase — the OpenAI SDK's TypedDict for
    the Responses API. All Responses-specific fields (previous_response_id,
    conversation, truncation, reasoning, etc.) are first-class typed
    fields on the body.
    """

    def __init__(self, body: ResponseCreateParamsBase):
        self._body = body

    @property
    def request_type(self) -> ChatRequestType:
        return ChatRequestType.OPENAI_RESPONSES

    @property
    def body(self) -> ResponseCreateParamsBase:
        return self._body
```

Field access through the SDK type:
- `request.body["model"]` — `ResponsesModel`
- `request.body["input"]` — `str | ResponseInputParam`
- `request.body["instructions"]` — `str | None`
- `request.body["previous_response_id"]` — `str | None`
- `request.body["truncation"]` — `Literal["auto", "disabled"] | None`
- `request.body["reasoning"]` — `Reasoning | None`
- `**request.body` unpacks directly into `client.responses.create()`

Fields like `previous_response_id`, `conversation`, and `truncation`
that had no Chat Completions equivalent are now first-class SDK-typed
fields — not stashed in an `original_body` dict.

#### `AnthropicChatRequest`

```python
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anthropic.types.message_create_params import MessageCreateParamsBase

class AnthropicChatRequest(ChatRequest):
    """Anthropic Messages API format request.

    body is MessageCreateParamsBase — the Anthropic SDK's TypedDict.
    Imported under TYPE_CHECKING since anthropic is not a runtime
    dependency (the project uses AnthropicHTTPClient, not the SDK
    client). At runtime the body is a plain dict.
    """

    def __init__(self, body: MessageCreateParamsBase):
        self._body = body

    @property
    def request_type(self) -> ChatRequestType:
        return ChatRequestType.ANTHROPIC

    @property
    def body(self) -> MessageCreateParamsBase:
        return self._body
```

Field access through the SDK type (when anthropic SDK is available
for type checking):
- `request.body["model"]` — `str`
- `request.body["messages"]` — `Iterable[MessageParam]` (content blocks)
- `request.body["system"]` — `str | Iterable[TextBlockParam]`
- `request.body["max_tokens"]` — `int` (required in Anthropic format)
- `request.body["stream"]` — `bool`

The `TYPE_CHECKING` guard means the Anthropic SDK is only needed for
static analysis, not at runtime. The project already uses a raw HTTP
client (`AnthropicHTTPClient`) for Anthropic API calls — the SDK is
not a runtime dependency.

### Why no common interface on the base class

The base class does **not** define abstract properties for `model`,
`stream`, or `body`. Reasons:

1. **SDK types already provide typed field access.** `request.body["model"]`
   is type-checked on each subclass through the SDK's `TypedDict`. Adding
   `request.model` creates a second path to the same data with
   synchronization questions.

2. **`body` has different types per subclass.** `CompletionCreateParamsBase`,
   `ResponseCreateParamsBase`, and `MessageCreateParamsBase` are three
   different `TypedDicts` with different field sets. A common
   `body: dict[str, Any]` on the base would throw away all the SDK
   typing benefits.

3. **`stream` has different semantics.** In Chat Completions it's
   `bool`. In Responses API it's `Literal[True] | Literal[False] | None`
   with different streaming behavior. Forcing a common `bool` property
   hides these differences.

4. **Strategies that need field access should be explicit about which
   format they handle.** An `isinstance` check or a `ChatRequestTranslationEngine`
   call is more honest than pretending all formats have the same shape.

### How strategies access request data

**Pattern 1: Format-agnostic via ChatRequestTranslationEngine.** Strategy converts
to the format it knows, accesses fields through the SDK type:

```python
class RouteLLMRouter(RequestProcessor):
    async def process(self, ctx, request: ChatRequest) -> ChatRequest:
        openai_req = self._engine.to_openai_chat(request)
        original_model = openai_req.body["model"]
        routed_model = self._pick_model(original_model)
        openai_req.body["model"] = routed_model
        return openai_req
```

**Pattern 2: Format-specific via isinstance.** Strategy handles each
format it supports directly:

```python
class RequestBuffer(RequestProcessor):
    async def process(self, ctx, request: ChatRequest) -> ChatRequest:
        ctx.metadata["original_request"] = request  # store as-is, any format
        return request
```

**Pattern 3: Backend with passthrough.** Backend checks if the request
is already its native format — no-op passthrough if so:

```python
class OpenAILLMBackend(LLMBackend):
    async def call(self, ctx, request: ChatRequest):
        openai_req = self._engine.to_openai_chat(request)
        return await self._client.chat.completions.create(**openai_req.body)

class ResponsesLLMBackend(LLMBackend):
    async def call(self, ctx, request: ChatRequest):
        resp_req = self._engine.to_responses(request)
        return await self._client.responses.create(**resp_req.body)
```

---

## 2. ChatResponse

### Type Enum

```python
class ChatResponseType(Enum):
    """Identifies whether a ChatResponse is streaming or non-streaming."""
    COMPLETION = "completion"
    STREAM = "stream"
```

### Abstract Base

```python
class ChatResponse(ABC):
    """Abstract base for all response formats flowing through the chain.

    Mirrors the ChatRequest pattern — minimal base class with a
    response_type enum for introspection. Two concrete subclasses handle
    the fundamentally different consumption patterns of non-streaming
    (random access) vs streaming (single-pass iteration) responses.

    Response processors dispatch via isinstance to handle each variant.
    """

    @property
    @abstractmethod
    def response_type(self) -> ChatResponseType:
        """Identifies whether this is a completion or streaming response.

        Useful for logging, serialization, and match statements. For
        dispatch logic in response processors, prefer isinstance checks.
        """
        ...
```

### Concrete Subclasses

#### `CompletionChatResponse`

```python
from openai.types.chat import ChatCompletion

class CompletionChatResponse(ChatResponse):
    """Non-streaming response wrapping the OpenAI SDK's ChatCompletion.

    Direct access to SDK-typed fields — response.body.choices,
    response.body.usage, response.body.model — with full autocomplete
    and type checking.
    """

    def __init__(self, body: ChatCompletion):
        self._body = body

    @property
    def response_type(self) -> ChatResponseType:
        return ChatResponseType.COMPLETION

    @property
    def body(self) -> ChatCompletion:
        return self._body
```

Field access through the SDK type:
- `response.body.choices` — `list[Choice]`
- `response.body.usage` — `CompletionUsage | None`
- `response.body.model` — `str`
- `response.body.id` — `str`

#### `StreamingChatResponse`

```python
class StreamingChatResponse(ChatResponse):
    """Streaming response wrapping a ResponseStream.

    The ResponseStream provides composable tap (observe) and map
    (transform) operations that execute lazily as chunks flow through.
    Single-consume — the stream can only be iterated once.
    """

    def __init__(self, stream: ResponseStream):
        self._stream = stream

    @property
    def response_type(self) -> ChatResponseType:
        return ChatResponseType.STREAM

    @property
    def stream(self) -> ResponseStream:
        return self._stream
```

### ResponseStream

`ResponseStream` is the composable wrapper used internally by
`StreamingChatResponse`. It wraps `AsyncIterator[ChatCompletionChunk]`
from the OpenAI SDK.

```python
class ResponseStream:
    """Composable wrapper around AsyncIterator[ChatCompletionChunk].

    Supports tap (observe) and map (transform) operations that execute
    lazily as chunks flow through. Multiple processors can attach their
    taps without buffering the entire stream. Single-consume — iterating
    a second time raises RuntimeError.
    """

    def __init__(self, stream: AsyncIterator[ChatCompletionChunk]): ...

    def tap(self, fn: Callable[[ChatCompletionChunk], Awaitable[None]]) -> ResponseStream:
        """Observe each chunk (logging, stats). Does not modify the chunk."""
        ...

    def map(self, fn: Callable[[ChatCompletionChunk], Awaitable[ChatCompletionChunk]]) -> ResponseStream:
        """Transform each chunk. Returns a new ResponseStream."""
        ...

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]: ...
```

### How response processors use ChatResponse

Response processors dispatch on the subclass via `isinstance`:

```python
class StatsProcessor(ResponseProcessor):
    async def process(self, ctx, response: ChatResponse) -> ChatResponse:
        match response:
            case CompletionChatResponse():
                self._record(response.body.usage)
                return response
            case StreamingChatResponse():
                response.stream.tap(self._count_tokens)  # lazy — no buffering
                return response
```

### How ChatResponse flows through the chain

See Part 3 (Strategy Roles) for the full chain shape and role
definitions. In summary:

1. **LLMBackend** wraps SDK output into `CompletionChatResponse` or
   `StreamingChatResponse` and returns `ChatResponse`.
2. **ResponseProcessors** dispatch via `isinstance` for variant-specific
   handling (logging, stats, etc.).
3. **ResponseTranslator** converts `ChatResponse` to the format the
   client expects, using the original `ChatRequest` subclass type to
   determine the target format.

---

## 3. Strategy Roles

The current `NemoSwitchyardStrategy` ABC uses a single
`process(ctx, data) -> Any` interface for everything — logging,
routing, backend calls, format translation. The type system can't
distinguish them, so the chain executor can't enforce structure, own
retries, or catch misconfiguration.

### Chain Shape

The refactored pipeline has four distinct roles:

```
[RequestProcessor*] → LLMBackend → [ResponseProcessor*] → ResponseTranslator
```

- **RequestProcessor** — zero or more, pre-process the request
- **LLMBackend** — exactly one, makes the LLM call, returns `ChatResponse`
- **ResponseProcessor** — zero or more, post-process the response
- **ResponseTranslator** — exactly one, translates `ChatResponse` to
  the format the client expects (Anthropic, Responses API, etc.)

The executor owns retries and timeouts at each stage boundary.

### Role ABCs

```python
class RequestProcessor(ABC):
    """Pre-processes requests before the LLM call.

    Receives and returns ChatRequest (any subclass). Format-agnostic
    processors work with the abstract base; format-specific ones use
    isinstance or ChatRequestTranslationEngine.
    """
    @abstractmethod
    async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest: ...

class LLMBackend(ABC):
    """Makes the actual LLM call. Exactly one per chain.

    Receives ChatRequest, returns ChatResponse. The backend wraps its
    SDK output into CompletionChatResponse or StreamingChatResponse.
    Uses ChatRequestTranslationEngine to convert the request to its native format
    if needed.
    """
    @abstractmethod
    async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse: ...

class ResponseProcessor(ABC):
    """Post-processes responses after the LLM call.

    Receives and returns ChatResponse. Dispatches via isinstance to
    CompletionChatResponse or StreamingChatResponse for variant-specific
    handling (logging, stats, etc.).
    """
    @abstractmethod
    async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse: ...

class ResponseTranslator(ABC):
    """Translates ChatResponse to the format the client expects.

    Sits at the end of the chain. Uses the original ChatRequest to
    determine the target format — if the request was an
    AnthropicChatRequest, translate the response to Anthropic format.
    If OpenAIChatRequest, pass through. This makes the endpoint layer
    paper-thin: construct ChatRequest, call chain, return result.
    """
    @abstractmethod
    async def translate(
        self, ctx: ChainContext, request: ChatRequest, response: ChatResponse,
    ) -> Any: ...
```

### Why `LLMBackend.call()` returns `ChatResponse`

With the universal `ChatResponse` base class (`CompletionChatResponse`
and `StreamingChatResponse`), backends can wrap their SDK output
directly — no intermediate `Any` type needed:

```python
class OpenAILLMBackend(LLMBackend):
    async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse:
        openai_req = self._engine.to_openai_chat(request)
        result = await self._client.chat.completions.create(**openai_req.body)
        if isinstance(result, AsyncStream):
            return StreamingChatResponse(ResponseStream(result))
        return CompletionChatResponse(result)
```

Backends are still thin (3 lines). The wrapping is trivial because
the backend already knows which SDK it called. This gives the entire
chain — from `RequestProcessor` through `ResponseProcessor` — fully
typed contracts with no `Any` in the pipeline until the final
`ResponseTranslator` output.

### Why `ResponseTranslator` takes the original request

The translator needs to know **what format the client expects**. That
information lives on the `ChatRequest` subclass — if the client sent
an `AnthropicChatRequest`, they expect an Anthropic response. The
translator dispatches on the request type:

```python
class DefaultResponseTranslator(ResponseTranslator):
    async def translate(
        self, ctx: ChainContext, request: ChatRequest, response: ChatResponse,
    ) -> Any:
        match request:
            case OpenAIChatRequest():
                # Passthrough — client expects Chat Completions format
                if isinstance(response, CompletionChatResponse):
                    return response.body
                return response  # streaming handled by endpoint
            case AnthropicChatRequest():
                if isinstance(response, CompletionChatResponse):
                    return convert_openai_response_to_anthropic(response.body)
                # streaming: wrap chunks in Anthropic event format
                ...
            case ResponsesChatRequest():
                if isinstance(response, CompletionChatResponse):
                    return convert_chat_response_to_responses(
                        response.body, request.body,
                    )
                ...
```

This moves all outbound format logic from the endpoint handlers into
the chain, making endpoints paper-thin:

```python
@router.post("/v1/messages")
async def anthropic_messages(body: dict[str, Any]):
    request = AnthropicChatRequest(body)
    return await switchyard.call(request)  # chain handles everything
```

### Migration Path

Every existing strategy maps to exactly one role:

| Current Strategy                    | Becomes                  | Reason                                                     |
|-------------------------------------|--------------------------|------------------------------------------------------------|
| `RequestBufferStrategy`             | `RequestProcessor`      | Stores original request, passes through                    |
| `AnthropicToOpenAIStrategy`         | `RequestProcessor`      | Translates request format before backend                   |
| `OpenAIToAnthropicStrategy`         | `ResponseTranslator`    | Translates response to client format (now at end of chain) |
| `StreamingDataLoggingStrategy`      | `ResponseProcessor`     | Logs response data                                         |
| `StatsStrategy`                     | `ResponseProcessor`     | Counts tokens from response                                |
| `OpenAIClientStrategy`              | `LLMBackend`            | Makes the LLM call — the universal backend                 |
| `RouteLLMStrategy`                  | `RequestProcessor`      | Routing decision only — picks model, sets model on body    |
| `PluginRouterStrategy`              | `RequestProcessor`      | Routing decision only — plugin picks model/endpoint        |
| `ModelComparisonStrategy`           | `RequestProcessor`      | A/B assignment only — picks which model to use             |
| `LatencyRoutingStrategy`            | `LLMBackend`            | **Cannot split** — must measure the call to track latency  |
| `OrchestratorStrategy`              | `LLMBackend`            | **Cannot split** — multi-turn agent loop is the call       |

**Key insight:** Most "routing" strategies don't need to own the LLM
call. They make a decision (which model? which endpoint?) and mutate
the model field on the request body. The actual call is always
`OpenAILLMBackend`.

**Strategies that cannot split:**
- `LatencyRoutingStrategy` — the routing decision depends on measuring
  the backend call's latency. The select-call-record cycle is atomic.
- `OrchestratorStrategy` — the Agents SDK `Runner` makes multiple LLM
  calls in a loop (tool use, delegation). The entire loop is the backend.

---

## 4. ChatRequestTranslationEngine

On-demand conversion between `ChatRequest` subclasses. Injected into
strategies (backends, routers) that need a specific request format.

### Existing

Translation functions are standalone functions spread across two modules:

```
translation/
├── anthropic_openai.py    # 4 functions: request/response × 2 directions
└── responses_openai.py    # 2 functions: request in, response out
```

Each endpoint and strategy imports and calls these functions directly.

### Scope: translate inbound to Chat Completions only

The backend is always an OpenAI Chat Completions endpoint. Every
inbound request — regardless of wire format — must be converted to
Chat Completions before the `LLMBackend` can call the upstream LLM.
This means the engine only needs **to_openai_chat()**. We do not need
`to_anthropic()` or `to_responses()` — no strategy today converts a
request *into* those formats.

Phase 1 implements the two inbound translations that exist today and
raises `NotImplementedError` for everything else:

- **Responses API → Chat Completions**: `convert_responses_request_to_chat_completions` (exists)
- **Anthropic Messages → Chat Completions**: `convert_anthropic_request_to_openai` (exists)
- **Chat Completions → Chat Completions**: passthrough (no-op)

### Next

```python
class ChatRequestTranslationEngine:
    """Converts any ChatRequest to OpenAI Chat Completions format.

    The backend always speaks Chat Completions, so every inbound
    request must be converted before the LLM call. Strategies call
    to_openai_chat() and the engine dispatches on the request subclass.

    Phase 1 supports:
    - OpenAIChatRequest: passthrough
    - ResponsesChatRequest → OpenAIChatRequest: direct translation
    - AnthropicChatRequest → OpenAIChatRequest: direct translation

    to_anthropic() and to_responses() raise NotImplementedError — no
    strategy needs to convert *into* those formats today.
    """

    def to_openai_chat(self, request: ChatRequest) -> OpenAIChatRequest:
        """Convert any ChatRequest to OpenAI Chat Completions format.

        No-op if request is already OpenAIChatRequest.
        """
        if isinstance(request, OpenAIChatRequest):
            return request
        if isinstance(request, AnthropicChatRequest):
            body = convert_anthropic_request_to_openai(**request.body)
            return OpenAIChatRequest(body)
        if isinstance(request, ResponsesChatRequest):
            body = convert_responses_request_to_chat_completions(request.body)
            return OpenAIChatRequest(body)
        raise NotImplementedError(
            f"Request translation to OpenAI Chat not implemented for {type(request).__name__}"
        )

    def to_anthropic(self, request: ChatRequest) -> AnthropicChatRequest:
        """Convert any ChatRequest to Anthropic Messages format.

        Not implemented in Phase 1 — no strategy needs to produce
        Anthropic-format requests today.
        """
        if isinstance(request, AnthropicChatRequest):
            return request
        raise NotImplementedError(
            f"Request translation to Anthropic not implemented for {type(request).__name__}. "
            "Add when an Anthropic-native backend is introduced."
        )

    def to_responses(self, request: ChatRequest) -> ResponsesChatRequest:
        """Convert any ChatRequest to OpenAI Responses API format.

        Not implemented in Phase 1 — no strategy needs to produce
        Responses-format requests today.
        """
        if isinstance(request, ResponsesChatRequest):
            return request
        raise NotImplementedError(
            f"Request translation to Responses API not implemented for {type(request).__name__}. "
            "Add when a Responses-native backend is introduced."
        )
```

### No-op passthrough pattern

Every `to_*` method checks `isinstance` first and returns the request
unchanged if it's already the target type. Strategies can always call
the engine without checking the type themselves:

```python
class OpenAILLMBackend(LLMBackend):
    async def call(self, ctx, request: ChatRequest) -> ChatResponse:
        openai_req = self._req_engine.to_openai_chat(request)
        result = await self._client.chat.completions.create(**openai_req.body)
        if isinstance(result, AsyncStream):
            return StreamingChatResponse(ResponseStream(result))
        return CompletionChatResponse(result)
```

### Request format matrix

The backend always speaks Chat Completions. Only the `to_openai_chat()`
column is implemented in Phase 1:

| From \ To | OpenAI Chat | Anthropic | Responses |
|---|---|---|---|
| **OpenAI Chat** | passthrough | `NotImplementedError` | `NotImplementedError` |
| **Anthropic** | `convert_anthropic_request_to_openai` (exists) | passthrough | `NotImplementedError` |
| **Responses** | `convert_responses_request_to_chat_completions` (exists) | `NotImplementedError` | passthrough |

Two-step translations (e.g. Anthropic → Responses via Chat Completions
as hub) can be added later if a non-Chat-Completions backend is
introduced. For now, only the conversions we actually need are
implemented.

### Where this lives

`nemo_switchyard/translation/request_engine.py`. Wraps the existing
pure functions in `anthropic_openai.py` and `responses_openai.py`.

---

## 5. ChatResponseTranslationEngine

Converts `ChatResponse` to the format the client expects. Injected
into (or used by) the `ResponseTranslator` at the end of the chain.

### Why a centralized response translator?

Today each endpoint owns its own outbound conversion: `anthropic_endpoint.py`
calls `convert_openai_response_to_anthropic`, `openai_responses_endpoint.py`
calls `convert_chat_response_to_responses`, and `openai_endpoint.py` passes
through. This means format-translation logic is scattered across three
endpoint files, duplicated between streaming and non-streaming paths, and
impossible to test in isolation from HTTP concerns.

The `ChatResponseTranslationEngine` centralizes all outbound format
conversion into one place. Every response — streaming or non-streaming —
flows through the same engine, dispatched by the original `ChatRequest`
subclass type. This gives us:

- **One place** to add, test, and audit format translations
- **Consistent error handling** — unsupported translations raise
  `NotImplementedError` instead of silently producing malformed output
- **Decoupled from HTTP** — the engine is a pure function layer;
  endpoints just call `chain.call(request)` and return the result

### Scope: same-mode translation only

The engine translates between **wire formats** (Chat Completions,
Responses API, Anthropic Messages) but does **not** convert between
**delivery modes** (non-streaming ↔ streaming). A non-streaming
`CompletionChatResponse` is translated to a non-streaming response in
the target format. A `StreamingChatResponse` is translated to a
streaming response in the target format. Cross-mode conversion
(e.g. synthesizing SSE from a non-streaming response) is out of scope
for the engine — that belongs in the endpoint layer if needed at all.

### Implementation: Chat Completions as hub format

The backend always returns Chat Completions format (`ChatCompletion` or
`AsyncIterator[ChatCompletionChunk]`). The engine translates **from**
Chat Completions **to** the client's format. This means we need:

- **Chat Completions → Chat Completions**: passthrough (no-op)
- **Chat Completions → Responses API**: translate
- **Chat Completions → Anthropic Messages**: translate

We do **not** need Responses → Anthropic, Anthropic → Responses, or
any other cross-format response translation — the backend always
produces Chat Completions.

### Phase 1 implementation

Start with the two translations we need today, and raise
`NotImplementedError` for anything else:

```python
class ChatResponseTranslationEngine:
    """Converts ChatResponse from Chat Completions format to the client's expected format.

    Dispatches on the ChatRequest subclass type to determine the target
    format. The backend always produces Chat Completions format, so
    this engine only needs to translate *from* Chat Completions.

    Phase 1 supports:
    - OpenAIChatRequest: passthrough (both streaming and non-streaming)
    - ResponsesChatRequest: Chat Completions → Responses API (both modes)
    - AnthropicChatRequest: Chat Completions → Anthropic Messages (both modes)
    """

    def translate(
        self, request: ChatRequest, response: CompletionChatResponse,
    ) -> dict[str, Any] | ChatCompletion:
        """Translate a non-streaming Chat Completions response to the client's format."""
        if isinstance(request, OpenAIChatRequest):
            return response.body
        if isinstance(request, ResponsesChatRequest):
            return convert_chat_response_to_responses(response.body, request.body)
        if isinstance(request, AnthropicChatRequest):
            return convert_openai_response_to_anthropic(response.body)
        raise NotImplementedError(
            f"Non-streaming response translation not implemented for {type(request).__name__}"
        )

    def translate_stream(
        self, request: ChatRequest, response: StreamingChatResponse,
    ) -> AsyncIterator[str]:
        """Translate a streaming Chat Completions response to the client's format."""
        if isinstance(request, OpenAIChatRequest):
            return _passthrough_openai_stream(response.stream)
        if isinstance(request, ResponsesChatRequest):
            return _stream_chat_completions_to_responses(response.stream, request.body)
        if isinstance(request, AnthropicChatRequest):
            return stream_openai_to_anthropic(response.stream, request.body["model"])
        raise NotImplementedError(
            f"Streaming response translation not implemented for {type(request).__name__}"
        )
```

### How `ResponseTranslator` uses it

`DefaultResponseTranslator` delegates to the engine:

```python
class DefaultResponseTranslator(ResponseTranslator):
    def __init__(self, resp_engine: ChatResponseTranslationEngine):
        self._resp_engine = resp_engine

    async def translate(
        self, ctx: ChainContext, request: ChatRequest, response: ChatResponse,
    ) -> Any:
        match response:
            case CompletionChatResponse():
                return self._resp_engine.translate(request, response)
            case StreamingChatResponse():
                return self._resp_engine.translate_stream(request, response)
```

### Response format matrix

The backend always produces Chat Completions format. The engine
translates outbound to the client's format:

| ChatRequest type | Non-streaming | Streaming |
|---|---|---|
| `OpenAIChatRequest` | passthrough | passthrough |
| `ResponsesChatRequest` | `convert_chat_response_to_responses` | `_stream_chat_completions_to_responses` (exists in endpoint, needs extraction) |
| `AnthropicChatRequest` | `convert_openai_response_to_anthropic` | `stream_openai_to_anthropic` (exists) |

All other combinations (e.g. Anthropic backend response → Responses
client) raise `NotImplementedError`. These can be added later if
we introduce non-Chat-Completions backends.

### Where this lives

`nemo_switchyard/translation/response_engine.py`. Wraps the existing
pure functions in `anthropic_openai.py` and `responses_openai.py`.

---

## End-to-End Flows

**Zero-translation passthrough** (Responses client, Responses-capable backend):

```
Client (Responses API)
  → endpoint creates ResponsesChatRequest(body)
  → RouteLLMRouter: req_engine.to_openai_chat(), reads model, sets model
  → ResponsesLLMBackend: req_engine.to_responses() — no-op if still
    ResponsesChatRequest, or translates back if router changed it
  → ResponseTranslator: resp_engine.translate() — passthrough
  → response returned as-is to client
```

**Single translation** (Anthropic client, OpenAI backend):

```
Client (Anthropic)
  → endpoint creates AnthropicChatRequest(body)
  → RouteLLMRouter: req_engine.to_openai_chat(), translates once
  → OpenAILLMBackend: req_engine.to_openai_chat() — no-op, already translated
  → ResponseTranslator: resp_engine.translate() converts to Anthropic format
  → response returned to client
```

### Thin endpoints

With the full chain handling both request and response translation,
endpoints are paper-thin:

```python
@router.post("/v1/messages")
async def anthropic_messages(body: dict[str, Any]):
    request = AnthropicChatRequest(body)
    return await switchyard.call(request)  # chain handles everything

@router.post("/v1/chat/completions")
async def chat_completions(body: dict[str, Any]):
    request = OpenAIChatRequest(body)
    return await switchyard.call(request)

@router.post("/v1/responses")
async def responses(body: dict[str, Any]):
    request = ResponsesChatRequest(body)
    return await switchyard.call(request)
```

### Why two engines, not one?

Different consumers, different lifecycles:
- `ChatRequestTranslationEngine` is injected into **strategies**
  (backends, routers) — used during request processing
- `ChatResponseTranslationEngine` is injected into the
  **ResponseTranslator** — used at the end of the chain for outbound
  format conversion

Splitting them keeps each engine focused on one job. Adding translation
metrics, validation, or caching can be done independently per engine.

### Adding a new format

One new `ChatRequest` subclass + direct translation functions to/from
OpenAI Chat (the hub format) + one row in each matrix. No processor
or backend changes.

---

## 6. Migration Plan

The migration is incremental — V1 (`NemoSwitchyard`) and V2
(`SwitchyardV2`) coexist until all features are ported. Each phase
produces working, testable code. No big-bang rewrite.

### Phase 1: Translation Engines

Implement the two engine classes that wrap existing pure functions.
These have **zero dependencies** on V2 core classes — they just
centralize the translation functions that are already scattered across
endpoints.

1. **`ChatRequestTranslationEngine`** (`translation/request_engine.py`)
   - `to_openai_chat()`: passthrough + Anthropic → Chat Completions +
     Responses → Chat Completions
   - `to_anthropic()` / `to_responses()`: passthrough only, else
     `NotImplementedError`
   - Unit tests against existing test fixtures in
     `test_responses_openai_translation.py` and
     `test_anthropic_openai_translation.py`

2. **`ChatResponseTranslationEngine`** (`translation/response_engine.py`)
   - `translate()`: passthrough + Chat Completions → Responses +
     Chat Completions → Anthropic
   - `translate_stream()`: passthrough + Chat Completions stream →
     Responses SSE + Chat Completions stream → Anthropic SSE
   - Extract `_stream_responses_sse` from `openai_responses_endpoint.py`
     into a reusable pure function

Both engines are usable standalone — existing V1 endpoints can
adopt them immediately to reduce code duplication, even before V2
exists.

### Phase 2: Core Classes

Implement the type system and role ABCs. These are leaf classes with
no dependency on the V2 executor.

1. **`ChatRequest` hierarchy** (`core/chat_request.py`)
   - `ChatRequestType` enum
   - `ChatRequest` ABC
   - `OpenAIChatRequest`, `ResponsesChatRequest`, `AnthropicChatRequest`

2. **`ChatResponse` hierarchy** (`core/chat_response.py`)
   - `ChatResponseType` enum
   - `ChatResponse` ABC
   - `CompletionChatResponse`, `StreamingChatResponse`
   - `ResponseStream` composable wrapper

3. **Role ABCs** (`core/roles.py`)
   - `RequestProcessor`, `LLMBackend`, `ResponseProcessor`,
     `ResponseTranslator`

4. **`ChainContext`** — replaces `ProxyContext` (or extends it for
   backward compatibility)

Unit tests for each: construction, `isinstance` dispatch,
`request_type` / `response_type` enums, `ResponseStream` tap/map.

### Phase 3: SwitchyardV2 Executor

Implement the chain executor that enforces the
`[RequestProcessor*] → LLMBackend → [ResponseProcessor*] → ResponseTranslator`
shape.

1. **`SwitchyardV2`** (`core/switchyard_v2.py`)
   - Constructor validates chain shape (processors, exactly one backend,
     exactly one translator)
   - `async call(request: ChatRequest) -> Any` — runs the chain
   - Injects `ChatRequestTranslationEngine` into strategies that need it
   - Injects `LLMClientPool` into backends (same as V1)

2. **`DefaultResponseTranslator`** — uses `ChatResponseTranslationEngine`

3. **`OpenAILLMBackend`** — wraps `OpenAILLMClient` / `LLMClientPool`,
   returns `ChatResponse`

At this point V2 can run the simplest possible chain:
`OpenAILLMBackend → DefaultResponseTranslator` (passthrough, no
processors). Integration test: spin up V2 with this chain and hit
`/v1/chat/completions`.

### Phase 4: Migrate Features One at a Time

Port existing V1 strategies to V2 roles, one feature per PR. Each
PR adds the V2 role implementation, wires it into recipes, and adds
tests. V1 strategies remain untouched — V1 and V2 coexist.

Suggested order (simplest / most-used first):

| Order | Feature | V1 Strategy | V2 Role | Why this order |
|-------|---------|-------------|---------|----------------|
| 4a | **Passthrough** | `OpenAIClientStrategy` | `OpenAILLMBackend` (from Phase 3) | Simplest chain, validates the executor end-to-end |
| 4b | **Request buffering** | `RequestBufferStrategy` | `RequestProcessor` | Trivial — stores request in context, passes through |
| 4c | **Trace logging** | `StreamingDataLoggingStrategy` | `ResponseProcessor` | Core feature for OpenCode; exercises `ResponseStream.tap()` |
| 4d | **Anthropic inbound** | `AnthropicToOpenAIStrategy` + endpoint translation | `RequestProcessor` using `ChatRequestTranslationEngine` | Replaces scattered endpoint translation with centralized engine |
| 4e | **Responses API inbound** | endpoint translation in `openai_responses_endpoint.py` | `RequestProcessor` using `ChatRequestTranslationEngine` | Same pattern as 4d, completes the inbound translation story |
| 4f | **RouteLLM routing** | `RouteLLMStrategy` | `RequestProcessor` (routing decision) + `OpenAILLMBackend` | Splits routing from LLM call — the key architectural win |
| 4g | **Stats** | `StatsStrategy` | `ResponseProcessor` | Token counting from response |
| 4h | **Plugin router** | `PluginRouterStrategy` | `RequestProcessor` | Same pattern as RouteLLM — routing decision only |
| 4i | **Model comparison** | `ModelComparisonStrategy` | `RequestProcessor` | A/B model selection |
| 4j | **Orchestrator** | `OrchestratorStrategy` | `LLMBackend` | Cannot split — the agent loop is the backend |
| 4k | **Latency routing** | `LatencyServiceRoutingStrategy` | `LLMBackend` | Cannot split — must measure the call |

**After each step**, the corresponding CLI subcommand and recipe can
optionally switch to V2. For example, after 4a + 4b + 4c, the
`opencode` subcommand can use V2 (`OpenAILLMBackend` +
`RequestBufferProcessor` + `StreamingDataLoggingProcessor` +
`DefaultResponseTranslator`).

### Phase 5: Thin Endpoints and V1 Removal

Once all features are on V2:

1. Replace endpoint-level translation with `ChatRequest` construction +
   `switchyard.call(request)` — endpoints become paper-thin
2. Remove V1 `NemoSwitchyard`, `NemoSwitchyardStrategy` base class,
   and V1 strategy implementations
3. Rename `SwitchyardV2` → `Switchyard`
