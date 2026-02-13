"""OpenAI-compatible endpoint for /v1/chat/completions.

Provides the OpenAIChatEndpoint composable endpoint module.

Error handling strategy:
    * Non-streaming requests let exceptions propagate to the global
      exception handler registered in NemoSwitchyardServer, which maps
      upstream errors (auth, rate-limit, timeout, etc.) to correct HTTP
      status codes.
    * For streaming requests the ``proxy.acompletion()`` call is made
      *before* the StreamingResponse is created.  If it fails, the
      exception propagates normally (HTTP error with correct status).
      Only errors that occur *during* chunk iteration are sent as SSE
      error events (mid-stream errors cannot change the HTTP status).
"""

import json
import logging
import time
import uuid
from typing import Any, AsyncGenerator, AsyncIterator, Optional, TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

# Internal APIRouter -- implementation detail, not part of public API.
_api_routes = APIRouter()


class ChatMessage(BaseModel):
    """OpenAI chat message format."""
    role: str
    content: str | list[Any] | None = None
    name: Optional[str] = None
    tool_calls: Optional[list[Any]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    """OpenAI ChatCompletion request format."""
    model: str
    messages: list[ChatMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: Optional[int] = None
    stream: Optional[bool] = False
    stop: Optional[str | list[str]] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Optional[dict[str, float]] = None
    user: Optional[str] = None
    tools: Optional[list[Any]] = None
    tool_choice: Optional[str | dict[str, Any]] = None
    response_format: Optional[dict[str, Any]] = None
    seed: Optional[int] = None
    
    class Config:
        extra = "allow"  # Allow additional fields for forward compatibility


async def _stream_chunks(
    response: AsyncIterator[Any],
) -> AsyncGenerator[str, None]:
    """Iterate chunks from an already-established stream and yield SSE events.

    The ``proxy.acompletion()`` call that creates *response* is made by the
    endpoint handler **before** the StreamingResponse is created.  This means
    initial failures (auth, connection, etc.) are raised as normal exceptions
    and handled by the global exception handler with correct HTTP status codes.

    Only errors that occur **during** chunk iteration land here.  Because the
    HTTP 200 status has already been sent at that point, the best we can do is
    emit an SSE error event so the client can react.
    """
    try:
        async for chunk in response:
            # Serialize the chunk directly - preserves all fields including tool_calls
            if hasattr(chunk, "model_dump"):
                chunk_dict = chunk.model_dump(exclude_none=True)
            elif hasattr(chunk, "to_dict"):
                chunk_dict = chunk.to_dict()
            else:
                # Fallback for dict-like objects
                chunk_dict = dict(chunk) if hasattr(chunk, "__iter__") else {"data": str(chunk)}

            yield f"data: {json.dumps(chunk_dict)}\n\n"

        # Send the final [DONE] message
        yield "data: [DONE]\n\n"

    except Exception as e:
        logger.error(f"Error during streaming: {type(e).__name__}: {e}")
        # Mid-stream error: HTTP 200 is already sent, so emit an SSE error event.
        error_data = {
            "error": {
                "message": str(e),
                "type": type(e).__name__,
            }
        }
        yield f"data: {json.dumps(error_data)}\n\n"


class CompletionRequest(BaseModel):
    """OpenAI legacy Completion request format."""
    model: str
    prompt: str | list[str]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: Optional[int] = None
    stream: Optional[bool] = False
    stop: Optional[str | list[str]] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Optional[dict[str, float]] = None
    user: Optional[str] = None
    suffix: Optional[str] = None
    echo: Optional[bool] = None
    
    class Config:
        extra = "allow"


def _create_completion_response(
    text: str,
    model: str,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """Create a standard OpenAI Completion response."""
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:24]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


@_api_routes.post("/v1/completions", response_model=None)
async def completions(
    request: Request,
    body: CompletionRequest,
):
    """
    OpenAI-compatible legacy completions endpoint.
    
    Converts completion requests to chat format internally, then routes
    through the NemoSwitchyard strategy chain.
    """
    proxy = request.app.state.proxy
    
    # Convert prompt to chat messages format
    # Handle both string and list prompts
    prompt = body.prompt
    if isinstance(prompt, list):
        prompt = prompt[0] if prompt else ""
    
    # Build chat completion request from completion request
    request_dict = {
        "model": body.model,
        "messages": [{"role": "user", "content": prompt}],
    }
    
    # Copy over compatible parameters
    if body.max_tokens is not None:
        request_dict["max_tokens"] = body.max_tokens
    if body.temperature is not None:
        request_dict["temperature"] = body.temperature
    if body.top_p is not None:
        request_dict["top_p"] = body.top_p
    if body.stop is not None:
        request_dict["stop"] = body.stop
    if body.presence_penalty is not None:
        request_dict["presence_penalty"] = body.presence_penalty
    if body.frequency_penalty is not None:
        request_dict["frequency_penalty"] = body.frequency_penalty
    
    # Exceptions (auth, rate-limit, timeout, etc.) propagate to the global
    # exception handler which maps them to correct HTTP status codes.
    response = await proxy.acompletion(**request_dict)

    # Extract the generated text from chat response
    if hasattr(response, "choices") and response.choices:
        choice = response.choices[0]
        if hasattr(choice, "message") and choice.message:
            text = choice.message.content or ""
        else:
            text = ""
        finish_reason = getattr(choice, "finish_reason", "stop") or "stop"
    else:
        text = ""
        finish_reason = "stop"

    # Return in completion format
    return JSONResponse(content=_create_completion_response(
        text=text,
        model=body.model,
        finish_reason=finish_reason,
    ))


@_api_routes.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
):
    """
    OpenAI-compatible chat completions endpoint.
    
    Accepts standard OpenAI ChatCompletion requests and routes them
    through the NemoSwitchyard strategy chain.
    """
    # DEBUG: Log all incoming headers to find session-related info
    logger.info("=" * 60)
    logger.info("INCOMING REQUEST HEADERS:")
    for header_name, header_value in request.headers.items():
        # Mask authorization header value for security
        if header_name.lower() == "authorization":
            logger.info(f"  {header_name}: [MASKED]")
        else:
            logger.info(f"  {header_name}: {header_value}")
    logger.info("=" * 60)
    
    # Get the proxy instance from app state
    proxy = request.app.state.proxy
    
    # Convert Pydantic model to dict for the proxy
    request_dict = body.model_dump(exclude_none=True)
    
    # Convert messages to the format expected by the proxy
    request_dict["messages"] = [
        msg.model_dump(exclude_none=True) for msg in body.messages
    ]
    
    # Extract proxy_x_session_id from headers if present
    # This allows clients to specify session ID via custom header
    # Stored in request_dict with _proxy_ prefix - will be:
    # 1. Saved by RequestBufferStrategy to ctx.metadata["original_request"]
    # 2. Stripped by OpenAIClientStrategy before sending to backend
    # 3. Read by PairProcessor for trace logging
    proxy_session_id = request.headers.get("proxy_x_session_id") or request.headers.get("proxy-x-session-id")
    if proxy_session_id:
        request_dict["_proxy_session_id"] = proxy_session_id
        logger.info(f"Using session ID from header: {proxy_session_id}")
    
    stream = body.stream or False
    model = body.model
    
    if stream:
        # Call the proxy BEFORE creating StreamingResponse so that initial
        # failures (auth, connection, rate-limit, etc.) raise exceptions that
        # the global handler converts to proper HTTP errors.  Only mid-stream
        # errors are sent as SSE events (HTTP 200 is already committed).
        request_dict["stream"] = True
        response = await proxy.acompletion(**request_dict)
        return StreamingResponse(
            _stream_chunks(response),
            media_type="text/event-stream",
        )

    # Non-streaming: exceptions propagate to the global exception handler.
    response = await proxy.acompletion(**request_dict)

    # If the response is already a dict-like object, convert it
    if hasattr(response, "model_dump"):
        return JSONResponse(content=response.model_dump())
    elif hasattr(response, "__dict__"):
        # Handle response objects with to_dict method
        return JSONResponse(content=response.to_dict() if hasattr(response, "to_dict") else dict(response))
    else:
        # Assume it's already serializable
        return JSONResponse(content=response)


class OpenAIChatEndpoint(NemoSwitchyardEndpoint):
    """
    Composable endpoint module for OpenAI-compatible chat API surface.

    Registers the following routes:
    - POST /v1/chat/completions
    - POST /v1/completions (legacy)
    """

    def register(self, app: "FastAPI") -> None:
        """Register OpenAI-compatible routes onto the FastAPI app."""
        app.include_router(_api_routes, tags=["OpenAI Compatible"])
