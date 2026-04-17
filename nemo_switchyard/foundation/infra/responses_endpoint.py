"""HTTP endpoint serving a ``SwitchyardV2`` as ``POST /v1/responses`` (OpenAI Responses API).

Paper-thin by design: wrap the raw JSON body in ``ResponsesChatRequest``,
run the V2 chain, serialize the result.  All Responses ↔ Chat Completions
format conversion lives inside the chain (``ChatRequestTranslationEngine``
and ``ChatResponseTranslationEngine``), so the endpoint itself contains
zero translation logic.

Contrast with V1's ``OpenAIResponsesEndpoint`` which does inbound
translation inline — several hundred lines collapse to ~20 here because
the chain owns the heavy lifting.

Streaming is not wired yet; callers that send ``"stream": true`` will
still receive a non-streaming response if the backend is called in
non-streaming mode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from nemo_switchyard.foundation.chat_request.openai_responses import ResponsesChatRequest
from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI


class SwitchyardV2ResponsesEndpoint(NemoSwitchyardEndpoint):
    """Composable endpoint that exposes ``POST /v1/responses`` for V2."""

    def register(self, app: FastAPI) -> None:
        """Attach ``POST /v1/responses`` onto *app*."""
        router = APIRouter()

        @router.post("/v1/responses", response_model=None)
        async def responses(request: Request) -> JSONResponse:
            switchyard = request.app.state.switchyard_v2
            body: dict[str, Any] = await request.json()
            chat_request = ResponsesChatRequest(body)  # type: ignore[arg-type]
            result = await switchyard.call(chat_request)
            if hasattr(result, "model_dump"):
                return JSONResponse(content=result.model_dump())
            return JSONResponse(content=result)

        app.include_router(router, tags=["OpenAI Responses (V2)"])
