# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP endpoint serving a ``Switchyard`` as ``POST /v1/chat/completions``.

The class is stateless — at request time it reads the switchyard from
``request.app.state.switchyard``.  Wire-up is performed by the
``build_switchyard_app()`` convenience factory.

Streaming contract:

- When the request body carries ``"stream": true``, the chain's
  translation engine surfaces an async iterator of ``ChatCompletionChunk``; the
  endpoint wraps it in a ``StreamingResponse`` emitting OpenAI-style
  SSE frames (``data: {...}\\n\\n`` + ``data: [DONE]\\n\\n``).
- Upstream failures (auth, rate-limit, connection) surface before the
  ``StreamingResponse`` is constructed — they propagate as exceptions
  to the global handler and map to proper HTTP error responses.  Only
  mid-stream iteration errors land in the SSE error branch of
  :func:`iter_chat_completion_sse`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from openai.types.chat.completion_create_params import CompletionCreateParamsBase

from switchyard.lib.endpoints.base import Endpoint as NemoSwitchyardEndpoint
from switchyard.lib.endpoints.sse_helpers import iter_chat_completion_sse
from switchyard.lib.endpoints.upstream_error import upstream_response_from_ctx
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.proxy_context import CTX_CALLER_API_KEY, ProxyContext
from switchyard.lib.request_metadata import (
    RequestMetadata,
    attach_request_metadata,
    extract_caller_api_key,
)
from switchyard_rust.core import ChatRequest

if TYPE_CHECKING:
    from fastapi import FastAPI


class OpenAIChatEndpoint(NemoSwitchyardEndpoint):
    """Composable endpoint that exposes ``POST /v1/chat/completions``.

    Reads the raw JSON body, wraps it in a Rust-backed OpenAI chat request (no
    validation or field-stripping, so provider-specific fields pass
    through transparently), runs the chain, and either JSON-serializes
    the result (non-streaming) or wraps the async chunk iterator in an
    SSE ``StreamingResponse`` (streaming).

    Streaming support is limited to same-format passthrough today —
    i.e. OpenAI Chat Completions inbound against an OpenAI-native
    backend.  Cross-format streaming (Anthropic / Responses inbound)
    raises ``NotImplementedError`` from ``TranslationEngine``
    until streaming translation lands for those formats.
    """

    def register(self, app: FastAPI) -> None:
        """Attach ``POST /v1/chat/completions`` onto *app*."""
        router = APIRouter()

        @router.post("/v1/chat/completions", response_model=None)
        async def chat_completions(request: Request) -> Response:
            obj = request.app.state.switchyard
            body: CompletionCreateParamsBase = await request.json()
            switchyard: Any
            if isinstance(obj, MiddlewareRegistry):
                model = str(body.get("model", ""))
                try:
                    switchyard = obj.lookup_switchyard(model)
                except KeyError:
                    return JSONResponse(
                        status_code=404,
                        content={"error": {
                            "message": f"No chain registered for model {model!r}",
                            "type": "model_not_found",
                            "code": "model_not_found",
                        }},
                    )
            else:
                switchyard = obj
            chat_request = ChatRequest.openai_chat(body)
            ctx = ProxyContext()
            attach_request_metadata(ctx, RequestMetadata.from_headers(request.headers))
            caller_key = extract_caller_api_key(request.headers)
            if caller_key is not None:
                ctx.metadata[CTX_CALLER_API_KEY] = caller_key
            try:
                result = await switchyard.call(chat_request, ctx=ctx)
            except Exception:
                upstream = upstream_response_from_ctx(ctx)
                if upstream is not None:
                    return upstream
                raise

            if body.get("stream"):
                return StreamingResponse(
                    iter_chat_completion_sse(result),
                    media_type="text/event-stream",
                )

            if hasattr(result, "model_dump"):
                return JSONResponse(content=result.model_dump())
            return JSONResponse(content=result)

        app.include_router(router, tags=["OpenAI Compatible"])
