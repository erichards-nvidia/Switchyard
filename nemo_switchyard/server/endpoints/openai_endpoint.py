"""OpenAI-compatible endpoint for /v1/chat/completions.

Provides the OpenAIChatEndpoint composable endpoint module.

This is a **proxy** endpoint: the incoming JSON body is forwarded to
the downstream LLM provider as-is (after model routing).  We
intentionally avoid strict Pydantic parsing so that any
provider-specific fields the client includes (``extra_body``,
``thinking``, ``cache_control``, etc.) pass through transparently.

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
from typing import TYPE_CHECKING, Any, AsyncGenerator, AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

_SENSITIVE_HEADERS = frozenset({
    "authorization", "cookie", "set-cookie", "x-api-key", "proxy-authorization",
})


def _redact_headers(headers: Any) -> dict[str, str]:
    """Convert request headers to a dict, redacting sensitive values."""
    redacted: dict[str, str] = {}
    for name, value in headers.items():
        lower = name.lower()
        if lower in _SENSITIVE_HEADERS or "token" in lower or "secret" in lower:
            redacted[name] = "[REDACTED]"
        else:
            redacted[name] = value
    return redacted

# Internal APIRouter -- implementation detail, not part of public API.
_api_routes = APIRouter()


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
        logger.error("Error during streaming: %s: %s", type(e).__name__, e)
        # Mid-stream error: HTTP 200 is already sent, so emit an SSE error event.
        error_data = {
            "error": {
                "message": str(e),
                "type": type(e).__name__,
            }
        }
        yield f"data: {json.dumps(error_data)}\n\n"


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
async def completions(request: Request):
    """OpenAI-compatible legacy completions endpoint.

    Converts completion requests to chat format internally, then routes
    through the NemoSwitchyard strategy chain.
    """
    proxy = request.app.state.proxy
    body = await request.json()

    # Convert prompt to chat messages format
    prompt = body.get("prompt", "")
    if isinstance(prompt, list):
        prompt = prompt[0] if prompt else ""

    # Build a chat completion request; carry over all original fields
    # so provider-specific extras pass through.
    request_dict: dict[str, Any] = {
        **body,
        "messages": [{"role": "user", "content": prompt}],
    }
    request_dict.pop("prompt", None)
    request_dict.pop("suffix", None)
    request_dict.pop("echo", None)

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

    return JSONResponse(content=_create_completion_response(
        text=text,
        model=body.get("model", ""),
        finish_reason=finish_reason,
    ))


@_api_routes.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request):
    """OpenAI-compatible chat completions endpoint.

    Reads the raw JSON body and forwards it through the strategy chain
    as-is.  This ensures any provider-specific fields (``extra_body``,
    ``thinking``, ``cache_control``, etc.) are preserved transparently.
    """
    proxy = request.app.state.proxy

    # Read the raw JSON — no Pydantic parsing, nothing dropped.
    # We intentionally avoid strict Pydantic models so provider-specific
    # fields pass through, but we validate the minimum required structure.
    request_dict: dict[str, Any] = await request.json()

    if not isinstance(request_dict, dict):
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error"}},
        )
    if "model" not in request_dict:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "'model' is a required field", "type": "invalid_request_error"}},
        )
    if "messages" not in request_dict:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "'messages' is a required field", "type": "invalid_request_error"}},
        )
    if not isinstance(request_dict["messages"], list):
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "'messages' must be an array", "type": "invalid_request_error"}},
        )

    logger.info(
        "Chat completions request: model=%s, stream=%s",
        request_dict.get("model"),
        request_dict.get("stream", False),
    )

    # Resolve session ID for trace grouping, stripping it from the request
    # so it is never forwarded upstream (OpenAI rejects unknown parameters).
    # Priority:
    #   1. explicit HTTP header (proxy_x_session_id / proxy-x-session-id)
    #   2. top-level session_id — injected by Harbor via --ak "session_id=..."
    #   3. extra_body.session_id — fallback for other LiteLLM callers
    proxy_session_id = (
        request.headers.get("proxy_x_session_id")
        or request.headers.get("proxy-x-session-id")
    )
    if not proxy_session_id:
        proxy_session_id = request_dict.pop("session_id", None)
    if not proxy_session_id:
        extra_body = request_dict.get("extra_body")
        if isinstance(extra_body, dict):
            proxy_session_id = extra_body.pop("session_id", None)
    if proxy_session_id:
        request_dict["_proxy_session_id"] = proxy_session_id
        logger.info(f"Using session ID: {proxy_session_id}")

    # Capture HTTP headers (with sensitive values redacted) for trace logging.
    request_dict["_proxy_headers"] = _redact_headers(request.headers)

    stream = request_dict.get("stream", False)

    if stream:
        request_dict["stream"] = True
        response = await proxy.acompletion(**request_dict)
        return StreamingResponse(
            _stream_chunks(response),
            media_type="text/event-stream",
        )

    response = await proxy.acompletion(**request_dict)

    if hasattr(response, "model_dump"):
        return JSONResponse(content=response.model_dump())
    elif hasattr(response, "to_dict"):
        return JSONResponse(content=response.to_dict())
    elif hasattr(response, "__dict__"):
        return JSONResponse(content=dict(response))
    else:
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
