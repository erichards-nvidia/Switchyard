# Switchyard Architecture

Switchyard is built around a **four-role composable chain** that processes every request and response. This document explains the design, how to extend it, and how the pieces fit together.

## The Four-Role Chain

Every request flows through this shape:

```
RequestProcessor* → LLMBackend → ResponseProcessor* → ResponseTranslator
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
from nemo_switchyard.foundation.infra.roles import RequestProcessor
from nemo_switchyard.foundation.chat_request.base import ChatRequest
from nemo_switchyard.core.proxy_context import ProxyContext

class CustomRequestProcessor(RequestProcessor):
    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        # Store original request for logging
        ctx.metadata["original_model"] = request.body.get("model")
        
        # Rewrite the model
        request.body["model"] = "my-preferred-model"
        return request
```

### 2. LLMBackend

**Method:** `async call(ctx: ProxyContext, request: ChatRequest) -> ChatResponse`

Runs the actual LLM API call. Always exactly one per chain. Examples:

- **OpenAI backend** — calls `/v1/chat/completions`
- **Anthropic backend** — calls Claude API
- **Multi-backend** — picks a backend based on `ctx.metadata` from a preceding RequestProcessor
- **Custom backend** — calls your own LLM service

The backend receives a strongly-typed `ChatRequest` (one of `OpenAIChatRequest`, `AnthropicChatRequest`, `ResponsesChatRequest`) and returns a `ChatResponse`.

```python
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.chat_response.base import ChatResponse

class CustomLLMBackend(LLMBackend):
    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        # Your logic here — hit an API, call a local model, etc.
        # Return a ChatResponse subclass matching the request format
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

### 4. ResponseTranslator

**Method:** `async translate(ctx: ProxyContext, request: ChatRequest, response: ChatResponse) -> Any`

Converts the internal `ChatResponse` to the client's original request format. Always exactly one per chain.

**Key:** ResponseTranslator receives *both* the original request and the response, so it knows which format the client sent and which to return.

Examples:

- **Passthrough** — client sent OpenAI, backend returned OpenAI, return as-is
- **OpenAI → Anthropic** — client sent OpenAI, backend returned Anthropic, translate back
- **Format converter** — normalize all responses to a custom schema

```python
from nemo_switchyard.foundation.translation.response_engine import ChatResponseTranslationEngine

class DefaultResponseTranslator(ResponseTranslator):
    async def translate(
        self,
        ctx: ProxyContext,
        request: ChatRequest,
        response: ChatResponse,
    ) -> Any:
        # Determine the client's original format from 'request'
        # Translate 'response' to match that format
        # Return a dict or OpenAI/Anthropic SDK type
        pass
```

## Request and Response Types

### Strongly Typed Requests

`ChatRequest` is the base class. Subclasses wrap provider-specific payloads:

| Class | Wraps | Client sends |
|-------|-------|--------------|
| `OpenAIChatRequest` | OpenAI's `ChatCompletionCreateParamsBase` | POST `/v1/chat/completions` (OpenAI format) |
| `AnthropicChatRequest` | Anthropic's message dict | POST `/v1/messages` (Anthropic format) |
| `ResponsesChatRequest` | OpenAI Responses API dict | POST `/v1/responses` (Responses format) |

All request types are built from Pydantic `TypedDict` for validation and IDE autocompletion.

### Strongly Typed Responses

`ChatResponse` is the base class. Subclasses handle streaming and non-streaming:

| Class | Streaming? | Use when |
|-------|-----------|----------|
| `CompletionChatResponse` | No | OpenAI non-streaming (standard completion) |
| `StreamingChatResponse` | Yes | OpenAI streaming (SSE) |
| `AnthropicChatResponse` | No | Anthropic non-streaming |
| `AnthropicStreamingChatResponse` | Yes | Anthropic streaming (SSE) |
| `ResponsesApiChatResponse` | No | Responses API non-streaming |
| `ResponsesApiStreamingChatResponse` | Yes | Responses API streaming (SSE) |

The response types are opaque to custom code — you work with the base `ChatResponse` interface. The translator picks the right subclass based on the request format and streaming mode.

## Translation Engines

Switchyard includes engines to convert between formats:

### ChatRequestTranslationEngine

Converts any `ChatRequest` format to OpenAI Chat Completions (the internal lingua franca):

```python
from nemo_switchyard.foundation.translation.request_engine import ChatRequestTranslationEngine

if isinstance(request, OpenAIChatRequest):
    openai_request = request  # Already OpenAI
else:
    # Convert Anthropic or Responses to OpenAI
    openai_request = ChatRequestTranslationEngine.to_openai_chat(request)
```

### ChatResponseTranslationEngine

Converts OpenAI responses back to the client's original format:

```python
from nemo_switchyard.foundation.translation.response_engine import ChatResponseTranslationEngine

if isinstance(original_request, OpenAIChatRequest):
    result = response.body  # Return as-is
else:
    # Convert OpenAI response back to Anthropic/Responses format
    result = ChatResponseTranslationEngine.to_anthropic(response.body, ...)
```

## The SwitchyardV2 Executor

`SwitchyardV2` is the chain executor. It wires up the four roles and runs every request through the chain:

```python
from nemo_switchyard import SwitchyardV2
from nemo_switchyard.foundation.infra.roles import (
    RequestProcessor, LLMBackend, ResponseProcessor, ResponseTranslator
)

switchyard = SwitchyardV2(
    request_processors=[processor1, processor2],
    llm_backend=backend,
    response_processors=[processor3],
    response_translator=translator,
)

# Call with a ChatRequest — returns the translator's output
response = await switchyard.call(request)
```

## Building Custom Components

### Custom RequestProcessor

```python
from nemo_switchyard.foundation.infra.roles import RequestProcessor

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
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.chat_response.openai_chat import CompletionChatResponse

class MyCustomBackend(LLMBackend):
    async def call(self, ctx, request):
        # Convert request to your API format
        # Call your backend
        # Convert response back to ChatResponse
        response_dict = await self.my_api_call(request)
        return CompletionChatResponse(response_dict)
```

## Recipes

Instead of wiring components manually, use pre-built **recipes**:

```python
from nemo_switchyard import SwitchyardV2Recipes

# Passthrough: single OpenAI-compatible backend
switchyard = SwitchyardV2Recipes.passthrough_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)

# Random routing: 50/50 between two models
switchyard = SwitchyardV2Recipes.random_routing_recipe(
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
    strong_model="gpt-4o",
    weak_model="gpt-4o-mini",
    strong_probability=0.5,
)
```

See `foundation/infra/recipes.py` for all available recipes.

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

Switchyard supports streaming responses. Request the streaming format, and the response will be a `StreamingChatResponse` with an async iterator:

```python
request = OpenAIChatRequest({
    "model": "gpt-4o",
    "messages": [...],
    "stream": True,  # Enable streaming
})

response = await switchyard.call(request)
if isinstance(response, StreamingChatResponse):
    async for chunk in response.stream():
        print(chunk)
```

## HTTP Endpoints

Switchyard provides three HTTP endpoints (one per inbound format). Each endpoint:

1. Parses the inbound request into a `ChatRequest`
2. Wraps it in a `ProxyContext`
3. Calls `switchyard.call(request)`
4. Returns the translator's output as JSON or SSE

See `foundation/infra/endpoints/` for the implementations.

## Next Steps

- **[GETTING_STARTED.md](GETTING_STARTED.md)** — try it out
- **[README.md](../README.md)** — use cases and recipes
- **[CONTRIBUTING.md](../CONTRIBUTING.md)** — add your own component
