# Strong Types: ChatRequest, ChatResponse, and Translation

**Extracted from:** [V2_REFACTOR.md](V2_REFACTOR.md) (Sections 2, 8, 9)

This document defines the typed data contracts for Nemo Switchyard's
refactored chain architecture. Three tightly coupled pieces:

1. **ChatRequest** — universal request container (always Chat Completions)
2. **ChatResponse** — universal response container (non-streaming and streaming)
3. **TranslationEngine** — centralized format conversion at the edges

These are Phases 1 and 4 in the [execution order](V2_REFACTOR.md#execution-order)
— the foundation that every other phase depends on.

---

## Design Principle: Canonical Format

All inbound request formats (Anthropic Messages, OpenAI Responses API,
OpenAI Chat Completions) are translated to Chat Completions at the
endpoint layer before entering the chain. The chain only ever sees one
format. Translation back to the client's format happens at the endpoint
layer on the response path.

```
Anthropic /v1/messages ──→ anthropic_to_openai() ──┐
                                                    │
Responses /v1/responses ─→ responses_to_completions() ──→ ChatRequest ──→ [chain] ──→ ChatResponse
                                                    │
Completions /v1/chat/completions ─→ passthrough ───┘
                                                        ↓
                                          ResponseTranslator normalizes for
                                          downstream ResponseProcessors,
                                          then endpoint translates back
                                          using request.translated_from
```

Why canonical format instead of format-aware dispatch? Format-aware
dispatch creates N code paths per processor, where N is the number of
supported formats. With canonical format, every processor has exactly
one code path. Adding a new inbound format (e.g., Google Gemini)
requires one translation function — zero changes to any processor or
backend.

---

## 1. ChatRequest

### Definition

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

### Why `CompletionCreateParamsBase` instead of `dict[str, Any]`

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

### Why `translated_from` instead of a `format` field

The old design carried `format` so the LLMBackend could dispatch to
different SDK methods. With canonical format, the body is always Chat
Completions — the backend always calls `chat.completions.create()`.
The `translated_from` field exists for two reasons:
1. The endpoint layer needs it to translate the *response* back to
   whatever format the client expects (Anthropic, Responses, etc.)
2. Logging processors can record which API the client used

It does NOT affect how request processors or the LLM backend handle
the request — they always see Chat Completions.

### Why `original_body` lives on ChatRequest, not ProxyContext

`original_body` is a property of the client's request — "what did the
client actually send?" It's not chain execution state. A logging
response processor that writes RL training data wants the raw Anthropic
request alongside the response. Putting it on `ChatRequest` keeps
request data together; `ProxyContext.metadata` is for cross-processor
coordination (routing decisions, timing, retry state).

### Fields lost in translation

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

### How each chain stage sees ChatRequest

1. **At the inbound endpoint:** Each endpoint translates its format to
   Chat Completions using the `TranslationEngine` (see Part 3). The
   Chat Completions endpoint passes through. The raw original body is
   stored in `request.original_body` for logging.

2. **In RequestProcessor:** Every request processor sees the same
   format — `CompletionCreateParamsBase`. No format checks needed.
   `request.body["messages"]` always exists. `request.body["tools"]`
   is always OpenAI format. A routing processor just sets
   `request.body["model"]` and moves on.

3. **In LLMBackend:** The backend unpacks the body directly:
   ```python
   class OpenAILLMBackend(LLMBackend):
       async def call(self, ctx: ProxyContext, request: ChatRequest):
           return await self._client.chat.completions.create(**request.body)
   ```
   Backends stay thin — they call their SDK and return whatever it
   gives them.

---

## 2. ChatResponse

### Definition

```python
ChatResponse = ChatCompletion | ResponseStream
```

In the common case (non-streaming), the response IS a `ChatCompletion`
— no wrapper, no `.body` indirection, full access to the OpenAI SDK's
typed fields (`response.choices`, `response.usage`, `response.model`).

For streaming, `ResponseStream` wraps `AsyncIterator[ChatCompletionChunk]`
with composable taps and maps. Response processors `isinstance` check
to handle both variants.

### ResponseStream

Streaming LLM responses are `AsyncIterator[ChatCompletionChunk]` from
the SDK. `ResponseStream` wraps this iterator to enable:
- **Tap:** observe each chunk without consuming the stream (logging,
  stats, token counting)
- **Map:** transform chunks (format translation, field injection)
- **Composition:** chain multiple taps/maps before the stream reaches
  the HTTP response layer

```python
class ResponseStream:
    """Composable wrapper around AsyncIterator[ChatCompletionChunk].

    Supports tap (observe) and map (transform) operations that execute
    lazily as chunks flow through. Multiple processors can attach their
    taps without buffering the entire stream.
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

This lets response processors work with streaming without buffering:

```python
class StatsProcessor(ResponseProcessor):
    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        if isinstance(response, ResponseStream):
            return response.tap(self._count_tokens)  # lazy — no buffering
        # Non-streaming: count directly from ChatCompletion.usage
        self._record(response.usage)
        return response
```

### ResponseTranslator

The `LLMBackend.call()` returns `Any` — whatever the underlying SDK
produces (`ChatCompletion`, `AsyncStream[ChatCompletionChunk]`,
Anthropic `Message`, etc.). The `ResponseTranslator` narrows this to
`ChatResponse` for downstream response processors.

**Why a separate translator instead of having backends normalize their
own output:**

1. **Backends stay thin.** `OpenAILLMBackend.call()` is a one-liner
   that returns whatever the SDK gives it. No wrapping logic.
2. **Translation is pluggable.** An `AnthropicLLMBackend` that returns
   Anthropic `Message` objects pairs with an
   `AnthropicResponseTranslator` that converts them to `ChatResponse`.
   A custom backend with a proprietary response format gets its own
   translator.

```python
class ResponseTranslator(ABC):
    """Translates raw backend output for downstream consumption.

    Bridges the LLMBackend return with the ResponseProcessor chain.
    Swap translators when swapping backends.
    """
    @abstractmethod
    async def translate(self, ctx: ProxyContext, raw: Any) -> Any: ...
```

The default `OpenAIResponseTranslator` handles the common case:

```python
class OpenAIResponseTranslator(ResponseTranslator):
    async def translate(self, ctx: ProxyContext, raw: Any) -> ChatResponse:
        if isinstance(raw, ChatCompletion):
            return raw                          # already a valid ChatResponse
        if isinstance(raw, AsyncStream):
            return ResponseStream(raw)          # wrap for tap/map composition
        raise TypeError(f"Expected ChatCompletion or AsyncStream, got {type(raw).__name__}")
```

### How each chain stage sees ChatResponse

1. **In LLMBackend:** Returns `Any` — whatever the SDK produces. Does
   not assume Chat Completions output.

2. **In ResponseTranslator:** Narrows `Any` → `ChatResponse`. The
   builder defaults to `OpenAIResponseTranslator` for OpenAI-compatible
   backends. Users swap it for non-OpenAI backends.

3. **In ResponseProcessor:** Every response processor sees
   `ChatResponse` (`ChatCompletion` or `ResponseStream`). No
   format-conditional parsing. Logging, stats, translation — all work
   with one response type.

4. **At the outbound endpoint:** The endpoint checks
   `request.translated_from` and translates the response back:
   ```python
   chat_response = await switchyard.call(chat_request)
   if isinstance(chat_response, ChatCompletion):
       anthropic_response = convert_openai_response_to_anthropic(chat_response)
       return JSONResponse(anthropic_response)
   # streaming: TranslationEngine.translate_stream() wraps the ResponseStream
   ```

---

## 3. TranslationEngine

### Existing

The canonical format decision means every inbound endpoint must
translate requests to Chat Completions, and every outbound path must
translate responses back. Today, the translation functions are
standalone functions spread across two modules:

```
translation/
├── anthropic_openai.py    # 4 functions: request/response × 2 directions
└── responses_openai.py    # 2 functions: request in, response out
```

Each endpoint imports and calls these functions directly. This means:
- Adding a new format requires touching every endpoint that needs it
- The mapping from `InboundFormat` enum to translation function is
  implicit — spread across endpoint handler code
- There's no single place to add cross-cutting concerns like logging
  the original body, validating the translated result, or measuring
  translation latency
- `ChatRequest` construction (extracting `model`, `stream`, storing
  `original_body`) is duplicated in every endpoint

### Next

Centralize all format conversion behind a `TranslationEngine` class
that owns the complete translate-in / translate-out lifecycle.

```python
class TranslationEngine:
    """Centralizes all format translation to/from ChatRequest.

    Endpoints call translate_request() on the way in and
    translate_response() on the way out. The engine handles format
    dispatch, ChatRequest construction, and original body preservation.
    """

    def translate_request(
        self, body: dict[str, Any], inbound_format: InboundFormat,
    ) -> ChatRequest:
        """Translate any inbound format to a ChatRequest (Chat Completions).

        1. Stores the raw body as original_body
        2. Dispatches to the right translation function
        3. Extracts model/stream into top-level fields
        4. Returns a fully constructed ChatRequest
        """
        original_body = body.copy()

        match inbound_format:
            case InboundFormat.CHAT_COMPLETIONS:
                translated = body
            case InboundFormat.ANTHROPIC:
                translated = convert_anthropic_request_to_openai(**body)
            case InboundFormat.RESPONSES:
                translated = convert_responses_request_to_chat_completions(body)

        return ChatRequest(
            translated_from=inbound_format,
            body=translated,
            model=translated.get("model", ""),
            stream=bool(translated.get("stream", False)),
            original_body=original_body,
        )

    def translate_response(
        self,
        request: ChatRequest,
        response: ChatCompletion,
    ) -> dict[str, Any] | ChatCompletion:
        """Translate a non-streaming response back to the client's original format.

        Uses request.translated_from to pick the right conversion.
        For Chat Completions inbound, returns the ChatCompletion as-is.
        """
        match request.translated_from:
            case InboundFormat.CHAT_COMPLETIONS:
                return response
            case InboundFormat.ANTHROPIC:
                return convert_openai_response_to_anthropic(response)
            case InboundFormat.RESPONSES:
                return convert_chat_response_to_responses(
                    response, request.original_body or {},
                )

    def translate_stream(
        self,
        request: ChatRequest,
        response: ResponseStream,
    ) -> AsyncIterator[str]:
        """Translate a streaming response back to the client's format.

        For Chat Completions: yields SSE chunks as-is.
        For Anthropic: wraps chunks in Anthropic streaming event format.
        For Responses: wraps chunks in Responses API event format.
        """
        ...
```

### Why a class, not just functions?

A class gives a single dispatch point with room to grow:
- Add a new format (e.g., Google Gemini) by adding one `case` to each
  method — no endpoint changes needed
- Add translation metrics (latency, error counts) in one place
- Add request validation after translation in one place
- The engine can be injected into the server, making it testable
  without spinning up HTTP

### Thin endpoints

Endpoints become three lines:

```python
# Before: endpoint does translation + ChatRequest construction
@router.post("/v1/messages")
async def anthropic_messages(body: dict[str, Any]):
    openai_body = convert_anthropic_request_to_openai(**body)
    request = ChatRequest(
        translated_from=InboundFormat.ANTHROPIC,
        body=openai_body,
        model=openai_body.get("model", ""),
        stream=bool(openai_body.get("stream")),
        original_body=body,
    )
    response = await switchyard.call(request)
    return convert_openai_response_to_anthropic(response)

# After: endpoint delegates to TranslationEngine
@router.post("/v1/messages")
async def anthropic_messages(body: dict[str, Any]):
    request = engine.translate_request(body, InboundFormat.ANTHROPIC)
    response = await switchyard.call(request)
    return engine.translate_response(request, response)
```

### Where this lives

`nemo_switchyard/translation/engine.py`. The existing pure functions
in `anthropic_openai.py` and `responses_openai.py` stay as-is — the
engine calls them. It's a facade, not a rewrite.

### Supported format matrix

| Inbound format | Request translation | Response translation | Streaming translation |
|---|---|---|---|
| Chat Completions | passthrough | passthrough | passthrough |
| Anthropic Messages | `convert_anthropic_request_to_openai` | `convert_openai_response_to_anthropic` | `convert_openai_stream_to_anthropic` (exists) |
| Responses API | `convert_responses_request_to_chat_completions` | `convert_chat_response_to_responses` | needs implementation |

Adding a new row to this table is the only work needed for a new
inbound format. No processor, backend, or endpoint changes.
