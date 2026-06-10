# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP endpoint serving a ``Switchyard`` as ``POST /v1/messages`` (Anthropic Messages API).

Paper-thin by design: wrap the raw JSON body in a Rust-backed Anthropic request,
run the chain, serialize the result.  All Anthropic ↔ OpenAI format
conversion lives inside the chain (``TranslationEngine`` and
``TranslationEngine``), so the endpoint itself contains zero
translation logic.

Streaming contract:

- When the request body carries ``"stream": true``, the chain's
  translation engine surfaces an async iterator of Anthropic event dicts; the
  endpoint frames them into Anthropic-style named-event SSE
  (``event: message_start\\ndata: {...}\\n\\n``, …) via
  :func:`iter_anthropic_sse`.
- Non-streaming requests return the Anthropic ``Message`` body as JSON.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from switchyard.lib.endpoints.base import Endpoint as NemoSwitchyardEndpoint
from switchyard.lib.endpoints.dispatch import dispatch_chat_request
from switchyard.lib.endpoints.sse_helpers import iter_anthropic_sse
from switchyard.lib.endpoints.upstream_error import (
    context_exhausted_response,
    runtime_error_response,
    upstream_response_from_ctx,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.request_metadata import (
    RequestMetadata,
    attach_request_metadata,
)
from switchyard_rust.core import ChatRequest, SwitchyardContextPoolExhaustedError

if TYPE_CHECKING:
    from fastapi import FastAPI

log = logging.getLogger(__name__)


def _strip_unsupported_output_config(body: dict[str, Any]) -> None:
    """Drop ``output_config.format`` from an inbound Anthropic body in place.

    Claude Code 2.1.1x sends ``output_config.format`` (a structured-output
    schema) that upstream Anthropic model groups reject with HTTP 400.
    ``output_config.effort`` is accepted, so only the ``format`` key is
    removed; if that leaves ``output_config`` empty it is dropped entirely.
    """
    oc = body.get("output_config")
    if isinstance(oc, dict) and "format" in oc:
        oc.pop("format", None)
        if not oc:
            body.pop("output_config", None)


class AnthropicMessagesEndpoint(NemoSwitchyardEndpoint):
    """Composable endpoint that exposes ``POST /v1/messages``."""

    def register(self, app: FastAPI) -> None:
        """Attach ``POST /v1/messages`` onto *app*."""
        router = APIRouter()

        @router.post("/v1/messages", response_model=None)
        async def anthropic_messages(
            request: Request,
            body: Annotated[dict[str, Any], Body(...)],
        ) -> Response:
            obj = request.app.state.switchyard
            _strip_unsupported_output_config(body)
            model = str(body.get("model", "<none>"))
            stream = bool(body.get("stream"))
            log.debug(
                "POST /v1/messages model=%s stream=%s keys=%s",
                model, stream, list(body.keys()),
            )
            ctx = ProxyContext()
            attach_request_metadata(ctx, RequestMetadata.from_headers(request.headers))

            chat_request = ChatRequest.anthropic(body)
            # Reject semantically invalid input (e.g. empty messages) at the
            # inbound boundary; raises SwitchyardInvalidRequestError -> 400.
            chat_request.validate()

            try:
                result: Any = await dispatch_chat_request(obj, chat_request, ctx)
            except SwitchyardContextPoolExhaustedError as exc:
                return context_exhausted_response(exc, inbound="anthropic")
            except Exception as exc:
                upstream = upstream_response_from_ctx(ctx, inbound="anthropic", exc=exc)
                if upstream is not None:
                    return upstream
                log.exception("POST /v1/messages chain raised model=%s", model)
                return runtime_error_response(exc, inbound="anthropic")

            if isinstance(result, Response):
                return result

            log.debug(
                "POST /v1/messages chain returned model=%s stream=%s result=%s",
                model, stream, type(result).__name__,
            )

            if stream and hasattr(result, "__aiter__"):
                return StreamingResponse(
                    iter_anthropic_sse(result),
                    media_type="text/event-stream",
                )

            if hasattr(result, "model_dump"):
                return JSONResponse(content=result.model_dump())
            return JSONResponse(content=result)

        app.include_router(router, tags=["Anthropic Compatible"])
