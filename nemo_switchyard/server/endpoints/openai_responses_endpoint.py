"""OpenAI Responses API endpoint (/v1/responses).

Converts Responses API requests to Chat Completions format, calls
``proxy.acompletion()``, and converts the streaming Chat Completions
response back to Responses API SSE events.

This follows the same proven pattern as ``anthropic_endpoint.py``:
translate at the edge, use the standard Chat Completions pipeline
internally.
"""

import logging
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint
from nemo_switchyard.translation.responses_openai import (
    convert_chat_response_to_responses,
    convert_responses_request_to_chat_completions,
    stream_chat_to_responses_sse,
    synthesize_responses_sse,
)

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

_api_routes = APIRouter()


@_api_routes.post("/v1/responses", response_model=None)
@_api_routes.post("/responses", response_model=None, include_in_schema=False)
async def responses(request: Request):
    """OpenAI Responses API endpoint.

    Converts the Responses API request to Chat Completions format,
    calls ``proxy.acompletion()``, and converts the response back.
    Follows the same pattern as the Anthropic endpoint.
    """
    proxy = request.app.state.proxy
    body: dict[str, Any] = await request.json()

    logger.info(
        "Responses API request: model=%s, stream=%s",
        body.get("model"),
        body.get("stream", False),
    )

    # Convert Responses API -> Chat Completions
    chat_request = convert_responses_request_to_chat_completions(body)

    # Extract proxy_x_session_id from headers if present (same as chat endpoint)
    proxy_session_id = request.headers.get("proxy_x_session_id") or request.headers.get("proxy-x-session-id")
    if proxy_session_id:
        chat_request["_proxy_session_id"] = proxy_session_id

    # Responses API clients (e.g. Codex) send tool results in a separate
    # follow-up request, so the logging strategy must defer writing the trace
    # until that follow-up arrives.  Chat completions clients already include
    # tool results in the message history, so they don't need this.
    chat_request["_proxy_defer_tool_results"] = True

    stream = body.get("stream", False)
    # When the backend doesn't support streaming tool call parsing
    # (e.g. vLLM with llama_nemotron_json), make a non-streaming request
    # and synthesize SSE events from the complete response.
    disable_backend_streaming = getattr(
        request.app.state, "disable_backend_streaming", False
    )

    if stream:
        if disable_backend_streaming:
            # Non-streaming to backend, synthesize SSE to client
            chat_request.pop("stream", None)
            response = await proxy.acompletion(**chat_request)
            return StreamingResponse(
                synthesize_responses_sse(response, body),
                media_type="text/event-stream",
            )

        chat_request["stream"] = True
        response = await proxy.acompletion(**chat_request)
        return StreamingResponse(
            stream_chat_to_responses_sse(response, body),
            media_type="text/event-stream",
        )

    # Non-streaming
    response = await proxy.acompletion(**chat_request)
    responses_result = convert_chat_response_to_responses(response, body)
    return JSONResponse(content=responses_result)


class OpenAIResponsesEndpoint(NemoSwitchyardEndpoint):
    """Composable endpoint module for the OpenAI Responses API.

    Registers: POST /v1/responses, POST /responses

    Args:
        disable_backend_streaming: If ``True``, always make non-streaming
            requests to the backend and synthesize SSE events. Required
            when the backend's tool call parser doesn't support streaming
            (e.g. vLLM with ``llama_nemotron_json``).
    """

    def __init__(self, disable_backend_streaming: bool = False) -> None:
        self._disable_backend_streaming = disable_backend_streaming

    def register(self, app: "FastAPI") -> None:
        if self._disable_backend_streaming:
            app.state.disable_backend_streaming = True
        app.include_router(_api_routes, tags=["OpenAI Responses API"])
