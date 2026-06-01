# Switchyard Architecture

Switchyard is built around a composable chain that processes every request and response. This document explains the design, how to extend it, and how the pieces fit together.

## The Chain

Every request flows through this shape:

```
RequestProcessor* → LLMBackend → ResponseProcessor* → TranslationEngine
    (0+)           (exactly 1)      (0+)             (exactly 1)
```

Each role has a single async method. Asterisks mean "zero or more" — you can chain multiple processors.

## Roles

### 1. RequestProcessor

**Method:** `async process(ctx: ProxyContext, request: ChatRequest) -> ChatRequest`

Runs *before* the LLM call. Examples:

- **Model rewriting** — change `request.model` based on routing decisions
- **Rate limiting** — enforce quotas per user
- **Routing decisions** — pick which backend to use (stored in `ctx.metadata`)
- **Authentication** — validate tokens, enrich context
- **Request validation** — ensure required fields are present

Multiple processors chain: output of one becomes input to the next.

```python
from switchyard import ChatRequest
from switchyard.lib.roles import RequestProcessor
from switchyard.lib.proxy_context import ProxyContext

class CustomRequestProcessor(RequestProcessor):
    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        # Store original request for logging
        ctx.metadata["original_model"] = request.body.get("model")

        # Rewrite the model
        body = request.body
        body["model"] = "my-preferred-model"
        request.replace_body(body)
        return request
```

### 2. LLMBackend

**Method:** `async call(ctx: ProxyContext, request: ChatRequest) -> ChatResponse`

Runs the actual LLM API call. Always exactly one per chain. Examples:

- **OpenAI backend** — calls `/v1/chat/completions`
- **Anthropic backend** — calls Claude API
- **Multi-backend** — picks a backend based on `ctx.metadata` from a preceding RequestProcessor
- **Custom backend** — calls your own LLM service

The backend receives a Rust-backed `ChatRequest` tagged with a `ChatRequestType` and returns a Rust-backed `ChatResponse` tagged with a `ChatResponseType`.

```python
from switchyard import ChatRequest, ChatResponse
from switchyard.lib.roles import LLMBackend

class CustomLLMBackend(LLMBackend):
    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        # Your logic here — hit an API, call a local model, etc.
        # Return a ChatResponse with the correct provider/delivery tag.
        pass
```

### 3. ResponseProcessor

**Method:** `async process(ctx: ProxyContext, response: ChatResponse) -> ChatResponse`

Runs *after* the LLM call. Examples:

- **Statistics collection** — count tokens, measure latency
- **Logging** — export request/response to telemetry backend
- **Response filtering** — redact sensitive content
- **Usage tracking** — accumulate cost estimates

Multiple processors chain: output of one becomes input to the next.

```python
class CustomResponseProcessor(ResponseProcessor):
    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        # Log to your system
        print(f"Response took {ctx.metadata.get('latency_ms')} ms")
        return response
```

### 4. TranslationEngine

**Method:** `async translate(ctx: ProxyContext, request: ChatRequest, response: ChatResponse) -> TranslatedResponse`

Converts the backend `ChatResponse` to the client's original request format. The Python object is a thin wrapper over the Rust translation engine from `crates/switchyard-translation`.

**Key:** `TranslationEngine` receives both the original request and the backend response, so it can return OpenAI Chat, Anthropic Messages, or OpenAI Responses output without a separate terminal adapter.

Examples:

- **Passthrough** — client sent OpenAI, backend returned OpenAI, return as-is
- **OpenAI → Anthropic** — client sent OpenAI, backend returned Anthropic, translate back
- **Responses streaming** — return preframed Responses API SSE events

```python
from switchyard_rust.translation import TranslationEngine

engine = TranslationEngine()
result = await engine.translate(ctx, request, response)
```

## Request and Response Types

### Strongly Typed Requests

`ChatRequest` is a Rust-owned value exposed to Python through PyO3. The request type tag records the provider wire format:

| Factory | Type tag | Client sends |
|---------|----------|--------------|
| `ChatRequest.openai_chat(...)` | `ChatRequestType.OPENAI_CHAT` | POST `/v1/chat/completions` |
| `ChatRequest.anthropic(...)` | `ChatRequestType.ANTHROPIC` | POST `/v1/messages` |
| `ChatRequest.openai_responses(...)` | `ChatRequestType.OPENAI_RESPONSES` | POST `/v1/responses` |

The body is stored as JSON-compatible data owned by Rust. To mutate a body, export it, edit the copy, and call `request.replace_body(...)`.

### Strongly Typed Responses

`ChatResponse` is also Rust-owned. Buffered responses hold JSON-compatible bodies; streaming responses hold the Python stream adapter until streams move fully into Rust.

| Factory | Streaming? | Type tag |
|---------|------------|----------|
| `ChatResponse.openai_completion(...)` | No | `ChatResponseType.OPENAI_COMPLETION` |
| `ChatResponse.openai_stream(...)` | Yes | `ChatResponseType.OPENAI_STREAM` |
| `ChatResponse.anthropic_completion(...)` | No | `ChatResponseType.ANTHROPIC_COMPLETION` |
| `ChatResponse.anthropic_stream(...)` | Yes | `ChatResponseType.ANTHROPIC_STREAM` |
| `ChatResponse.openai_responses_completion(...)` | No | `ChatResponseType.OPENAI_RESPONSES_COMPLETION` |
| `ChatResponse.openai_responses_stream(...)` | Yes | `ChatResponseType.OPENAI_RESPONSES_STREAM` |

The translation engine picks the client output format from the original request type and the backend response type.

## Translation Engine

Switchyard uses one Python-facing `TranslationEngine` for request, response, and streaming conversion. Format-specific logic lives in Rust codecs under `crates/switchyard-translation`; Python keeps only the adapter code needed to bridge SDK objects, stream adapters, and Rust-owned JSON-like bodies.

```python
from switchyard_rust.translation import TranslationEngine

engine = TranslationEngine()
openai_request = engine.request_to(ChatRequestType.OPENAI_CHAT, request)
client_response = engine.response_for_request(original_request, backend_response)
```

## The Switchyard Executor

`Switchyard` is the chain executor. It wires up processors, one backend, and the terminal translation engine:

```python
from switchyard import Switchyard
from switchyard_rust.translation import TranslationEngine

switchyard = Switchyard(
    request_processors=[processor1, processor2],
    backend=backend,
    response_processors=[processor3],
    translator=TranslationEngine(),
)

# Call with a ChatRequest — returns the translation engine's output
response = await switchyard.call(request)
```

## Building Custom Components

### Custom RequestProcessor

```python
from switchyard.lib.roles import RequestProcessor

class RateLimitProcessor(RequestProcessor):
    def __init__(self, tokens_per_minute: int):
        self.tokens_per_minute = tokens_per_minute
    
    async def process(self, ctx, request):
        # Enforce rate limit
        user_id = ctx.metadata.get("user_id")
        if user_id in self.rate_limiter and self.rate_limiter[user_id].exceeded():
            raise ValueError(f"Rate limit exceeded for {user_id}")
        return request
```

### Custom LLMBackend

```python
from switchyard import ChatResponse
from switchyard.lib.roles import LLMBackend

class MyCustomBackend(LLMBackend):
    async def call(self, ctx, request):
        # Convert request to your API format
        # Call your backend
        # Convert response back to ChatResponse
        response_dict = await self.my_api_call(request)
        return ChatResponse.openai_completion(response_dict)
```

## Recipes

Instead of wiring components manually, use pre-built **recipes**:

```python
from switchyard import SwitchyardRecipes

# Passthrough: single OpenAI-compatible backend
switchyard = SwitchyardRecipes.passthrough_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)

# Random routing: weighted strong/weak coin
switchyard = SwitchyardRecipes.random_routing_recipe(random_config)        # RandomRoutingConfig

# Cascade: signal-driven weak/strong escalation per request
switchyard = SwitchyardRecipes.cascade_recipe(cascade_config)              # CascadeConfig

# LLM-as-classifier: a classifier LLM picks the tier per request
switchyard = SwitchyardRecipes.deterministic_routing_recipe(routing_config)  # DeterministicRoutingConfig
```

See `switchyard/lib/recipes.py` for all available recipes.

## Metadata Context

Each request carries a `ProxyContext` with a `metadata` dict. Use it to pass data between chain stages:

```python
class RoutingProcessor(RequestProcessor):
    async def process(self, ctx, request):
        # Store routing decision
        ctx.metadata["chosen_backend"] = "anthropic"
        return request

class MultiBackend(LLMBackend):
    async def call(self, ctx, request):
        chosen = ctx.metadata["chosen_backend"]
        backend = self.backends[chosen]
        return await backend.call(ctx, request)
```

## Streaming

Switchyard supports streaming responses. Request the streaming format, and the response will be a `ChatResponse` tagged as a streaming response:

```python
from switchyard import ChatRequest, ChatResponseType

request = ChatRequest.openai_chat({
    "model": "gpt-4o",
    "messages": [...],
    "stream": True,  # Enable streaming
})

response = await switchyard.call(request)
if response.response_type == ChatResponseType.OPENAI_STREAM:
    async for chunk in response.stream:
        print(chunk)
```

## HTTP Endpoints

Switchyard provides three HTTP endpoints (one per inbound format). Each endpoint:

1. Parses the inbound request into a `ChatRequest`
2. Wraps it in a `ProxyContext`
3. Calls `switchyard.call(request)`
4. Returns the translation engine's output as JSON or SSE

See `switchyard/lib/endpoints/` for the implementations.

## Next Steps

- **[GETTING_STARTED.md](GETTING_STARTED.md)** — try it out
- **[README.md](https://github.com/NVIDIA-dev/switchyard/blob/main/README.md)** — use cases and recipes
- **[CONTRIBUTING.md](https://github.com/NVIDIA-dev/switchyard/blob/main/CONTRIBUTING.md)** — add your own component
