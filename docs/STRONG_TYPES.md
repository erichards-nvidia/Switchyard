# Strong Types: Phased Implementation Plan

**Origin:** [V2_REFACTOR.md](V2_REFACTOR.md) (Sections 1, 2, 8, 9)

Five building blocks, implemented incrementally across 14 phases:

1. **ChatRequest** — abstract base with SDK-typed native-format subclasses
2. **ChatResponse** — abstract base with completion and streaming subclasses
3. **Strategy Roles** — the four ABCs that every strategy transforms into
4. **ChatRequestTranslationEngine** — on-demand conversion between request formats
5. **ChatResponseTranslationEngine** — outbound response format conversion

V1 (`NemoSwitchyard`) and V2 (`SwitchyardV2`) coexist until all features
are ported. Each phase produces working, testable code. No big-bang rewrite.

### Phase overview

| Phase | What | Builds on | Deliverable |
|-------|------|-----------|-------------|
| 1 | ChatRequest types | — | `core/chat_request.py` |
| 2 | ChatRequestTranslationEngine | Phase 1 | `translation/request_engine.py` |
| 3 | ChatResponse + ResponseStream | — | `core/chat_response.py` |
| 4 | ChatResponseTranslationEngine | Phases 1, 3 | `translation/response_engine.py` |
| 5 | Role ABCs + ChainContext | Phases 1, 3 | `core/roles.py`, `core/chain_context.py` |
| 6 | V2 executor + backend + translator | Phases 2, 4, 5 | First working V2 chain |
| 7 | Request buffering processor | Phase 6 | `RequestBufferProcessor` |
| 8 | Trace logging processor | Phase 6 | `StreamingDataLoggingProcessor` |
| 9 | Anthropic inbound processor | Phase 6 | `AnthropicTranslationProcessor` |
| 10 | Responses API inbound processor | Phase 6 | `ResponsesTranslationProcessor` |
| 11 | RouteLLM routing processor | Phase 6 | `RouteLLMProcessor` |
| 12 | Stats + Plugin router + Model comparison | Phase 6 | Three simple processors |
| 13 | Orchestrator + Latency routing backends | Phase 6 | Two `LLMBackend` implementations |
| 14 | Thin endpoints + V1 removal | All above | Clean codebase, no V1 |

### CLI switchover milestones

- **After Phase 8:** `opencode` subcommand can use V2
- **After Phase 10:** `passthrough --inbound both` can use V2
- **After Phase 11:** `routellm` subcommand can use V2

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
cost. The base class is minimal — just `request_type` for introspection.
All field access goes through the SDK-typed `body` property on each
subclass, which IS the source of truth.

---

## Phase 1: ChatRequest Types

**Goal:** Define the typed request hierarchy — the data contracts that
every subsequent phase depends on.

**File:** `nemo_switchyard/core/chat_request.py`

**Depends on:** nothing

```python
class ChatRequestType(Enum):
    OPENAI_CHAT = "openai_chat"
    OPENAI_RESPONSES = "openai_responses"
    ANTHROPIC = "anthropic"
```

```python
class ChatRequest(ABC):
    """Abstract base for all request formats flowing through the chain.

    Intentionally minimal — no format-specific fields, no common field
    interface. Each subclass wraps its SDK's native TypedDict and
    exposes a strongly typed body property with full autocomplete.

    Switchyard-internal state (routing decisions, retry counts, timing)
    belongs on ProxyContext/ChainContext, not here.
    """

    @property
    @abstractmethod
    def request_type(self) -> ChatRequestType: ...
```

Three concrete subclasses, each wrapping an SDK `TypedDict`:

**`OpenAIChatRequest`** — wraps `CompletionCreateParamsBase`

```python
from openai.types.chat.completion_create_params import CompletionCreateParamsBase

class OpenAIChatRequest(ChatRequest):
    def __init__(self, body: CompletionCreateParamsBase):
        self._body = body

    @property
    def request_type(self) -> ChatRequestType:
        return ChatRequestType.OPENAI_CHAT

    @property
    def body(self) -> CompletionCreateParamsBase:
        return self._body
```

Field access: `request.body["model"]` → `str | ChatModel`,
`request.body["messages"]` → `Iterable[ChatCompletionMessageParam]`,
`**request.body` unpacks into `client.chat.completions.create()`.

**`ResponsesChatRequest`** — wraps `ResponseCreateParamsBase`

```python
from openai.types.responses.response_create_params import ResponseCreateParamsBase

class ResponsesChatRequest(ChatRequest):
    def __init__(self, body: ResponseCreateParamsBase):
        self._body = body

    @property
    def request_type(self) -> ChatRequestType:
        return ChatRequestType.OPENAI_RESPONSES

    @property
    def body(self) -> ResponseCreateParamsBase:
        return self._body
```

Field access: `request.body["input"]` → `str | ResponseInputParam`,
`request.body["previous_response_id"]` → `str | None`,
`**request.body` unpacks into `client.responses.create()`.

**`AnthropicChatRequest`** — wraps `MessageCreateParamsBase`

```python
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anthropic.types.message_create_params import MessageCreateParamsBase

class AnthropicChatRequest(ChatRequest):
    def __init__(self, body: MessageCreateParamsBase):
        self._body = body

    @property
    def request_type(self) -> ChatRequestType:
        return ChatRequestType.ANTHROPIC

    @property
    def body(self) -> MessageCreateParamsBase:
        return self._body
```

The `TYPE_CHECKING` guard means the Anthropic SDK is only needed for
static analysis, not at runtime.

**Why no common interface on the base class:**
1. SDK types already provide typed field access via `body`.
2. `body` has different `TypedDict` types per subclass — a common
   `dict[str, Any]` would throw away all typing benefits.
3. `stream` has different semantics per format.
4. Strategies that need field access should be explicit about which
   format they handle via `isinstance` or the translation engine.

**Tests:** Construction, `isinstance` dispatch, `request_type` enums.

---

## Phase 2: ChatRequestTranslationEngine

**Goal:** Centralize inbound request translation behind a single
dispatch interface. Wraps existing pure functions — no new translation
logic needed.

**File:** `nemo_switchyard/translation/request_engine.py`

**Depends on:** Phase 1 (ChatRequest types)

The backend is always an OpenAI Chat Completions endpoint. Every
inbound request — regardless of wire format — must be converted to
Chat Completions before the `LLMBackend` can call the upstream LLM.
This phase implements only `to_openai_chat()`. `to_anthropic()` and
`to_responses()` return passthrough or raise `NotImplementedError` —
no strategy today converts a request *into* those formats.

```python
class ChatRequestTranslationEngine:
    """Converts any ChatRequest to OpenAI Chat Completions format.

    The backend always speaks Chat Completions, so every inbound
    request must be converted before the LLM call. Strategies call
    to_openai_chat() and the engine dispatches on the request subclass.
    """

    def to_openai_chat(self, request: ChatRequest) -> OpenAIChatRequest:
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
        if isinstance(request, AnthropicChatRequest):
            return request
        raise NotImplementedError(
            f"Request translation to Anthropic not implemented for {type(request).__name__}. "
            "Add when an Anthropic-native backend is introduced."
        )

    def to_responses(self, request: ChatRequest) -> ResponsesChatRequest:
        if isinstance(request, ResponsesChatRequest):
            return request
        raise NotImplementedError(
            f"Request translation to Responses API not implemented for {type(request).__name__}. "
            "Add when a Responses-native backend is introduced."
        )
```

**Request format matrix** (only the `to_openai_chat()` column is implemented):

| From \ To | OpenAI Chat | Anthropic | Responses |
|---|---|---|---|
| **OpenAI Chat** | passthrough | `NotImplementedError` | `NotImplementedError` |
| **Anthropic** | `convert_anthropic_request_to_openai` (exists) | passthrough | `NotImplementedError` |
| **Responses** | `convert_responses_request_to_chat_completions` (exists) | `NotImplementedError` | passthrough |

**Tests:** Unit tests against existing fixtures in
`test_responses_openai_translation.py` and
`test_anthropic_openai_translation.py`. Test no-op passthrough for
each same-format call.

---

## Phase 3: ChatResponse + ResponseStream

**Goal:** Define the typed response hierarchy and the composable
stream wrapper.

**File:** `nemo_switchyard/core/chat_response.py`

**Depends on:** nothing (can be done in parallel with Phases 1-2)

```python
class ChatResponseType(Enum):
    COMPLETION = "completion"
    STREAM = "stream"

class ChatResponse(ABC):
    @property
    @abstractmethod
    def response_type(self) -> ChatResponseType: ...
```

**`CompletionChatResponse`** — wraps `ChatCompletion`:

```python
class CompletionChatResponse(ChatResponse):
    def __init__(self, body: ChatCompletion):
        self._body = body

    @property
    def response_type(self) -> ChatResponseType:
        return ChatResponseType.COMPLETION

    @property
    def body(self) -> ChatCompletion:
        return self._body
```

Field access: `response.body.choices` → `list[Choice]`,
`response.body.usage` → `CompletionUsage | None`,
`response.body.model` → `str`.

**`StreamingChatResponse`** — wraps `ResponseStream`:

```python
class StreamingChatResponse(ChatResponse):
    def __init__(self, stream: ResponseStream):
        self._stream = stream

    @property
    def response_type(self) -> ChatResponseType:
        return ChatResponseType.STREAM

    @property
    def stream(self) -> ResponseStream:
        return self._stream
```

**`ResponseStream`** — composable `AsyncIterator[ChatCompletionChunk]` wrapper:

```python
class ResponseStream:
    """Supports tap (observe) and map (transform) operations that execute
    lazily as chunks flow through. Single-consume — iterating a second
    time raises RuntimeError.
    """

    def __init__(self, stream: AsyncIterator[ChatCompletionChunk]): ...
    def tap(self, fn: Callable[[ChatCompletionChunk], Awaitable[None]]) -> ResponseStream: ...
    def map(self, fn: Callable[[ChatCompletionChunk], Awaitable[ChatCompletionChunk]]) -> ResponseStream: ...
    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]: ...
```

**Tests:** Construction, `isinstance` dispatch, `response_type` enums,
`ResponseStream` tap/map composition, single-consume guard.

---

## Phase 4: ChatResponseTranslationEngine

**Goal:** Centralize outbound response translation. Today each endpoint
owns its own conversion — this engine gives us one place to add, test,
and audit format translations.

**File:** `nemo_switchyard/translation/response_engine.py`

**Depends on:** Phase 1 (ChatRequest types), Phase 3 (ChatResponse types)

The backend always returns Chat Completions format. The engine
translates **from** Chat Completions **to** the client's format.
Same-mode only — non-streaming in, non-streaming out; streaming in,
streaming out. Cross-mode conversion is out of scope.

```python
class ChatResponseTranslationEngine:
    """Converts ChatResponse from Chat Completions format to the client's expected format.

    Dispatches on the ChatRequest subclass type to determine the target format.
    """

    def translate(
        self, request: ChatRequest, response: CompletionChatResponse,
    ) -> dict[str, Any] | ChatCompletion:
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

**Response format matrix:**

| ChatRequest type | Non-streaming | Streaming |
|---|---|---|
| `OpenAIChatRequest` | passthrough | passthrough |
| `ResponsesChatRequest` | `convert_chat_response_to_responses` | `_stream_chat_completions_to_responses` (extract from endpoint) |
| `AnthropicChatRequest` | `convert_openai_response_to_anthropic` | `stream_openai_to_anthropic` (exists) |

**Action items:**
- Extract `_stream_responses_sse` from `openai_responses_endpoint.py`
  into a reusable pure function
- Unit tests for non-streaming and streaming paths, all three formats

---

## Phase 5: Role ABCs + ChainContext

**Goal:** Define the four strategy roles that replace the single
`NemoSwitchyardStrategy` ABC, plus the shared chain context.

**Files:** `nemo_switchyard/core/roles.py`, `nemo_switchyard/core/chain_context.py`

**Depends on:** Phase 1 (ChatRequest), Phase 3 (ChatResponse)

The refactored pipeline has four distinct roles:

```
[RequestProcessor*] → LLMBackend → [ResponseProcessor*] → ResponseTranslator
```

```python
class RequestProcessor(ABC):
    """Pre-processes requests before the LLM call.
    Receives and returns ChatRequest (any subclass).
    """
    @abstractmethod
    async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest: ...

class LLMBackend(ABC):
    """Makes the actual LLM call. Exactly one per chain.
    Receives ChatRequest, returns ChatResponse.
    """
    @abstractmethod
    async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse: ...

class ResponseProcessor(ABC):
    """Post-processes responses after the LLM call.
    Dispatches via isinstance to CompletionChatResponse or StreamingChatResponse.
    """
    @abstractmethod
    async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse: ...

class ResponseTranslator(ABC):
    """Translates ChatResponse to the format the client expects.
    Uses the original ChatRequest to determine the target format.
    """
    @abstractmethod
    async def translate(
        self, ctx: ChainContext, request: ChatRequest, response: ChatResponse,
    ) -> Any: ...
```

**`ChainContext`** replaces `ProxyContext` (or extends it for backward
compatibility). Shared dataclass with `metadata: dict` for
cross-strategy state.

**Tests:** Verify ABCs cannot be instantiated directly, verify
`ChainContext` metadata storage.

---

## Phase 6: V2 Executor + OpenAILLMBackend + DefaultResponseTranslator

**Goal:** Wire everything together into the first working V2 chain.
This is the "hello world" — passthrough OpenAI Chat Completions with
no pre/post-processors.

**Files:**
- `nemo_switchyard/core/switchyard_v2.py`
- `nemo_switchyard/strategy/openai_llm_backend.py`
- `nemo_switchyard/strategy/default_response_translator.py`

**Depends on:** Phases 2, 4, 5

### `SwitchyardV2`

- Constructor validates chain shape (processors, exactly one backend,
  exactly one translator)
- `async call(request: ChatRequest) -> Any` — runs the chain
- Injects `ChatRequestTranslationEngine` into strategies that need it
- Injects `LLMClientPool` into backends (same as V1)

### `OpenAILLMBackend`

Wraps `OpenAILLMClient` / `LLMClientPool`, returns `ChatResponse`:

```python
class OpenAILLMBackend(LLMBackend):
    async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse:
        openai_req = self._req_engine.to_openai_chat(request)
        result = await self._client.chat.completions.create(**openai_req.body)
        if isinstance(result, AsyncStream):
            return StreamingChatResponse(ResponseStream(result))
        return CompletionChatResponse(result)
```

### `DefaultResponseTranslator`

Delegates to `ChatResponseTranslationEngine`:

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

**Tests:**
- Unit: executor validates chain shape (rejects missing backend, etc.)
- Integration: spin up V2 with `OpenAILLMBackend → DefaultResponseTranslator`,
  hit `/v1/chat/completions`

---

## Phase 7: Request Buffering Processor

**Goal:** Port `RequestBufferStrategy` to V2. Trivial first processor
that validates the `RequestProcessor` → `LLMBackend` contract.

**File:** `nemo_switchyard/strategy/request_buffer_processor.py`

**Depends on:** Phase 6

**V1:** `RequestBufferStrategy` → **V2:** `RequestProcessor`

Stores the original request in context, passes through unchanged:

```python
class RequestBufferProcessor(RequestProcessor):
    async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
        ctx.metadata["original_request"] = request
        return request
```

**Tests:** Verify request stored in context, verify passthrough.

---

## Phase 8: Trace Logging Processor

**Goal:** Port `StreamingDataLoggingStrategy` to V2. Core feature for
OpenCode — exercises `ResponseStream.tap()`.

**File:** `nemo_switchyard/strategy/streaming_data_logging_processor.py`

**Depends on:** Phase 6

**V1:** `StreamingDataLoggingStrategy` → **V2:** `ResponseProcessor`

Dispatches on response type:

```python
class StreamingDataLoggingProcessor(ResponseProcessor):
    async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse:
        match response:
            case CompletionChatResponse():
                self._log_completion(response.body)
                return response
            case StreamingChatResponse():
                response.stream.tap(self._log_chunk)
                return response
```

**Tests:** Verify logging for both streaming and non-streaming responses.

### Milestone: `opencode` on V2

After this phase, the `opencode` subcommand can optionally switch to V2:
`RequestBufferProcessor → OpenAILLMBackend → StreamingDataLoggingProcessor → DefaultResponseTranslator`

---

## Phase 9: Anthropic Inbound Processor

**Goal:** Port `AnthropicToOpenAIStrategy` + scattered endpoint
translation to a V2 `RequestProcessor` using the centralized
`ChatRequestTranslationEngine`.

**File:** `nemo_switchyard/strategy/anthropic_translation_processor.py`

**Depends on:** Phase 6

**V1:** `AnthropicToOpenAIStrategy` + endpoint translation → **V2:** `RequestProcessor`

```python
class AnthropicTranslationProcessor(RequestProcessor):
    def __init__(self, req_engine: ChatRequestTranslationEngine):
        self._req_engine = req_engine

    async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
        return self._req_engine.to_openai_chat(request)
```

**Tests:** Verify Anthropic → OpenAI Chat translation via the engine,
verify OpenAI Chat passthrough (no-op).

---

## Phase 10: Responses API Inbound Processor

**Goal:** Port Responses API endpoint translation to a V2
`RequestProcessor`. Same pattern as Phase 9, completes the inbound
translation story.

**File:** `nemo_switchyard/strategy/responses_translation_processor.py`

**Depends on:** Phase 6

**V1:** endpoint translation in `openai_responses_endpoint.py` → **V2:** `RequestProcessor`

Same implementation as Phase 9 — both just delegate to
`ChatRequestTranslationEngine.to_openai_chat()`. These are separate
processors because they may diverge (e.g., Responses-specific
preprocessing like handling `previous_response_id` before translation).

**Tests:** Verify Responses → OpenAI Chat translation via the engine,
verify OpenAI Chat passthrough (no-op).

### Milestone: `passthrough --inbound both` on V2

After this phase, both Anthropic and Responses API inbound paths are
on V2.

---

## Phase 11: RouteLLM Routing Processor

**Goal:** Port `RouteLLMStrategy` to V2. This is the key architectural
win — splitting the routing decision from the LLM call.

**File:** `nemo_switchyard/strategy/routellm_processor.py`

**Depends on:** Phase 6

**V1:** `RouteLLMStrategy` (routing + LLM call combined) → **V2:**
`RequestProcessor` (routing decision only) + `OpenAILLMBackend`
(LLM call)

The processor only makes the routing decision — which model to use —
then mutates the model field on the request body. The actual LLM call
stays in `OpenAILLMBackend`:

```python
class RouteLLMProcessor(RequestProcessor):
    async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
        openai_req = self._req_engine.to_openai_chat(request)
        original_model = openai_req.body["model"]
        routed_model = self._pick_model(original_model)
        openai_req.body["model"] = routed_model
        ctx.metadata["routed_from"] = original_model
        ctx.metadata["routed_to"] = routed_model
        return openai_req
```

**Tests:** Verify routing decision, verify model field mutation,
verify context metadata.

### Milestone: `routellm` on V2

After this phase, the `routellm` subcommand can use V2:
`RouteLLMProcessor → OpenAILLMBackend → DefaultResponseTranslator`

---

## Phase 12: Stats + Plugin Router + Model Comparison Processors

**Goal:** Port the remaining simple processors. All three follow the
same pattern — they're `RequestProcessor` or `ResponseProcessor`
implementations with straightforward logic.

**Depends on:** Phase 6

### StatsProcessor

**V1:** `StatsStrategy` → **V2:** `ResponseProcessor`

Token counting from response. Dispatches via `isinstance` —
`CompletionChatResponse` reads `response.body.usage`,
`StreamingChatResponse` uses `response.stream.tap()` to count tokens
from chunks.

```python
class StatsProcessor(ResponseProcessor):
    async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse:
        match response:
            case CompletionChatResponse():
                self._record(response.body.usage)
                return response
            case StreamingChatResponse():
                response.stream.tap(self._count_tokens)
                return response
```

### PluginRouterProcessor

**V1:** `PluginRouterStrategy` → **V2:** `RequestProcessor`

Same pattern as RouteLLM — routing decision only. The plugin picks
the model/endpoint, the processor sets it on the request body.

### ModelComparisonProcessor

**V1:** `ModelComparisonStrategy` → **V2:** `RequestProcessor`

A/B model selection. Picks which model variant to use and sets it on
the request body.

**Tests:** Unit tests for each processor independently.

---

## Phase 13: Orchestrator + Latency Routing Backends

**Goal:** Port the two strategies that **cannot split** into routing +
backend — they must own the LLM call.

**Depends on:** Phase 6

### OrchestratorBackend

**V1:** `OrchestratorStrategy` → **V2:** `LLMBackend`

Cannot split — the Agents SDK `Runner` makes multiple LLM calls in a
loop (tool use, delegation). The entire agent loop is the backend call.

### LatencyRoutingBackend

**V1:** `LatencyServiceRoutingStrategy` → **V2:** `LLMBackend`

Cannot split — the select-call-record cycle is atomic. The routing
decision depends on measuring the backend call's latency, so it must
own the LLM call to produce accurate measurements.

**Tests:** Unit tests with mocked LLM clients.

---

## Phase 14: Thin Endpoints + V1 Removal

**Goal:** Slim down endpoints and remove all V1 code.

**Depends on:** all above

### Thin endpoints

Replace endpoint-level translation with `ChatRequest` construction +
`switchyard.call(request)` — endpoints become paper-thin:

```python
@router.post("/v1/messages")
async def anthropic_messages(body: dict[str, Any]):
    request = AnthropicChatRequest(body)
    return await switchyard.call(request)

@router.post("/v1/chat/completions")
async def chat_completions(body: dict[str, Any]):
    request = OpenAIChatRequest(body)
    return await switchyard.call(request)

@router.post("/v1/responses")
async def responses(body: dict[str, Any]):
    request = ResponsesChatRequest(body)
    return await switchyard.call(request)
```

### V1 removal

- Remove `NemoSwitchyard`, `NemoSwitchyardStrategy` base class, and
  all V1 strategy implementations
- Rename `SwitchyardV2` → `Switchyard`

**Tests:** Full regression — all existing tests pass against V2.

---

## Reference

### Strategy → Role mapping (complete)

| Current Strategy                    | Becomes                  | Phase | Reason                                                     |
|-------------------------------------|--------------------------|---------|------------------------------------------------------------|
| `OpenAIClientStrategy`              | `LLMBackend`            | 6 | Makes the LLM call — the universal backend                 |
| `RequestBufferStrategy`             | `RequestProcessor`      | 7 | Stores original request, passes through                    |
| `StreamingDataLoggingStrategy`      | `ResponseProcessor`     | 8 | Logs response data                                         |
| `AnthropicToOpenAIStrategy`         | `RequestProcessor`      | 9 | Translates request format before backend                   |
| `OpenAIToAnthropicStrategy`         | `ResponseTranslator`    | 9 | Translates response to client format (now at end of chain) |
| `RouteLLMStrategy`                  | `RequestProcessor`      | 11 | Routing decision only — picks model, sets model on body    |
| `StatsStrategy`                     | `ResponseProcessor`     | 12 | Counts tokens from response                                |
| `PluginRouterStrategy`              | `RequestProcessor`      | 12 | Routing decision only — plugin picks model/endpoint        |
| `ModelComparisonStrategy`           | `RequestProcessor`      | 12 | A/B assignment only — picks which model to use             |
| `OrchestratorStrategy`              | `LLMBackend`            | 13 | **Cannot split** — multi-turn agent loop is the call       |
| `LatencyRoutingStrategy`            | `LLMBackend`            | 13 | **Cannot split** — must measure the call to track latency  |

### End-to-end flows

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
        ctx.metadata["original_request"] = request
        return request
```

**Pattern 3: Backend with passthrough.** Backend checks if the request
is already its native format — no-op passthrough if so:

```python
class OpenAILLMBackend(LLMBackend):
    async def call(self, ctx, request: ChatRequest):
        openai_req = self._engine.to_openai_chat(request)
        return await self._client.chat.completions.create(**openai_req.body)
```

### Why two engines, not one?

Different consumers, different lifecycles:
- `ChatRequestTranslationEngine` is injected into **strategies**
  (backends, routers) — used during request processing
- `ChatResponseTranslationEngine` is injected into the
  **ResponseTranslator** — used at the end of the chain for outbound
  format conversion

### Adding a new format

One new `ChatRequest` subclass + direct translation functions to/from
OpenAI Chat (the hub format) + one row in each matrix. No processor
or backend changes.
