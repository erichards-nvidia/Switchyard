"""HTTP endpoint serving a ``SwitchyardV2`` as ``POST /v1/messages`` (Anthropic Messages API).

Paper-thin by design: wrap the raw JSON body in ``AnthropicChatRequest``,
run the V2 chain, serialize the result.  All Anthropic ↔ OpenAI format
conversion lives inside the chain (``ChatRequestTranslationEngine`` and
``ChatResponseTranslationEngine``), so the endpoint itself contains zero
translation logic.

Contrast with V1's ``AnthropicMessagesEndpoint`` which does the
conversion inline (message format, tool_use/tool_result extraction,
streaming SSE) — several hundred lines collapse to ~20 here because the
chain owns the heavy lifting.

Streaming is not supported yet on this endpoint.  An OpenAI-native
backend produces a ``StreamingChatResponse`` that
``ChatResponseTranslationEngine.to_anthropic(...)`` currently refuses
to translate (``NotImplementedError``), so clients sending
``"stream": true`` will see a 500-level error from the translation
engine until cross-format streaming translation is wired in.  V2
parity with V1's Anthropic SSE path is tracked separately from this
file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from nemo_switchyard.foundation.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI


class SwitchyardV2AnthropicMessagesEndpoint(NemoSwitchyardEndpoint):
    """Composable endpoint that exposes ``POST /v1/messages`` for V2."""

    def register(self, app: FastAPI) -> None:
        """Attach ``POST /v1/messages`` onto *app*."""
        router = APIRouter()

        @router.post("/v1/messages", response_model=None)
        async def anthropic_messages(request: Request) -> JSONResponse:
            switchyard = request.app.state.switchyard_v2
            body: dict[str, Any] = await request.json()
            chat_request = AnthropicChatRequest(body)  # type: ignore[arg-type]
            result = await switchyard.call(chat_request)
            if hasattr(result, "model_dump"):
                return JSONResponse(content=result.model_dump())
            return JSONResponse(content=result)

        app.include_router(router, tags=["Anthropic Compatible (V2)"])
