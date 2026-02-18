"""OpenAI Responses API endpoint (/v1/responses).

Thin proxy that forwards Responses API requests through the
NemoSwitchyard strategy chain using ``litellm.aresponses()`` for all
format handling.  No manual translation — LiteLLM handles the
Responses API natively including the bridge to Chat Completions for
providers that don't support it directly.
"""

import json
import logging
from typing import Any, AsyncGenerator, TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

_api_routes = APIRouter()


async def _stream_responses_sse(
    response: Any,
) -> AsyncGenerator[str, None]:
    """Iterate a LiteLLM Responses API streaming iterator and yield SSE.

    LiteLLM returns a ``ResponsesAPIStreamingIterator`` when
    ``stream=True``.  Each event already has ``.type`` and ``.model_dump()``
    that match the OpenAI Responses API SSE spec.
    """
    try:
        async for event in response:
            if hasattr(event, "model_dump"):
                data = event.model_dump(exclude_none=True)
            elif hasattr(event, "to_dict"):
                data = event.to_dict()
            else:
                data = {"data": str(event)}

            event_type = getattr(event, "type", "response.output_text.delta")
            yield f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
    except Exception as e:
        logger.error("Error during Responses API streaming: %s: %s", type(e).__name__, e)
        error_data = {"type": "error", "message": str(e)}
        yield f"event: error\ndata: {json.dumps(error_data)}\n\n"


@_api_routes.post("/v1/responses", response_model=None)
async def responses(request: Request):
    """OpenAI Responses API endpoint.

    Forwards the raw request body through the strategy chain via
    ``proxy.aresponses()``.  The terminal strategy (RouteLLM) calls
    ``litellm.aresponses()`` which handles all Responses API semantics.
    """
    proxy = request.app.state.proxy
    body: dict[str, Any] = await request.json()

    logger.info(
        "Responses API request: model=%s, stream=%s",
        body.get("model"),
        body.get("stream", False),
    )

    stream = body.get("stream", False)

    response = await proxy.aresponses(**body)

    if stream:
        return StreamingResponse(
            _stream_responses_sse(response),
            media_type="text/event-stream",
        )

    if hasattr(response, "model_dump"):
        return JSONResponse(content=response.model_dump(exclude_none=True))
    elif hasattr(response, "to_dict"):
        return JSONResponse(content=response.to_dict())
    else:
        return JSONResponse(content=response)


class OpenAIResponsesEndpoint(NemoSwitchyardEndpoint):
    """Composable endpoint module for the OpenAI Responses API.

    Registers: POST /v1/responses
    """

    def register(self, app: "FastAPI") -> None:
        app.include_router(_api_routes, tags=["OpenAI Responses API"])
