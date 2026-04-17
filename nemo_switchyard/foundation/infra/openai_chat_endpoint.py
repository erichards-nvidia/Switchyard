"""HTTP endpoint serving a ``SwitchyardV2`` as ``POST /v1/chat/completions``.

Mirrors the composable pattern used by V1 endpoints in
``nemo_switchyard.server.endpoints``.  The class is stateless — at
request time it reads the switchyard from ``request.app.state.switchyard_v2``,
parallel to how V1 endpoints read ``request.app.state.proxy``.  Wire-up
is performed by ``SwitchyardV2Server.create_app()`` (or the
``build_switchyard_v2_app()`` convenience factory).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI


class SwitchyardV2OpenAIChatEndpoint(NemoSwitchyardEndpoint):
    """Composable endpoint that exposes ``POST /v1/chat/completions`` for V2.

    Reads the raw JSON body, wraps it in ``OpenAIChatRequest`` (no
    validation or field-stripping, so provider-specific fields pass
    through transparently), runs the V2 chain, and JSON-serializes the
    result via ``model_dump()``.

    Streaming is not supported in this minimal endpoint — callers that
    need SSE should register their own route or extend this class.
    """

    def register(self, app: FastAPI) -> None:
        """Attach ``POST /v1/chat/completions`` onto *app*."""
        router = APIRouter()

        @router.post("/v1/chat/completions", response_model=None)
        async def chat_completions(request: Request) -> JSONResponse:
            switchyard = request.app.state.switchyard_v2
            body: dict[str, Any] = await request.json()
            chat_request = OpenAIChatRequest(body)  # type: ignore[arg-type]
            result = await switchyard.call(chat_request)
            if hasattr(result, "model_dump"):
                return JSONResponse(content=result.model_dump())
            return JSONResponse(content=result)

        app.include_router(router, tags=["OpenAI Compatible (V2)"])
