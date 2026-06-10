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

import logging
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from switchyard.lib.endpoints.base import Endpoint as NemoSwitchyardEndpoint
from switchyard.lib.endpoints.dispatch import dispatch_chat_request
from switchyard.lib.endpoints.sse_helpers import iter_chat_completion_sse
from switchyard.lib.endpoints.upstream_error import (
    context_exhausted_response,
    runtime_error_response,
    upstream_response_from_ctx,
)
from switchyard.lib.proxy_context import CTX_CALLER_API_KEY, ProxyContext
from switchyard.lib.request_metadata import (
    RequestMetadata,
    attach_request_metadata,
    extract_caller_api_key,
)
from switchyard_rust.core import ChatRequest, SwitchyardContextPoolExhaustedError

if TYPE_CHECKING:
    from fastapi import FastAPI


log = logging.getLogger(__name__)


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
        async def chat_completions(
            request: Request,
            body: Annotated[dict[str, Any], Body(...)],
        ) -> Response:
            obj = request.app.state.switchyard
            chat_request = ChatRequest.openai_chat(body)
            # Reject semantically invalid input (e.g. empty messages) at the
            # inbound boundary; raises SwitchyardInvalidRequestError -> 400.
            chat_request.validate()
            ctx = ProxyContext()
            attach_request_metadata(ctx, RequestMetadata.from_headers(request.headers))
            caller_key = extract_caller_api_key(request.headers)
            if caller_key is not None:
                ctx.metadata[CTX_CALLER_API_KEY] = caller_key
            try:
                result: Any = await dispatch_chat_request(obj, chat_request, ctx)
            except SwitchyardContextPoolExhaustedError as exc:
                return context_exhausted_response(exc, inbound="openai")
            except Exception as exc:
                upstream = upstream_response_from_ctx(ctx, inbound="openai", exc=exc)
                if upstream is not None:
                    return upstream
                log.exception("POST /v1/chat/completions chain raised")
                return runtime_error_response(exc, inbound="openai")

            if isinstance(result, Response):
                return result

            if body.get("stream"):
                return StreamingResponse(
                    iter_chat_completion_sse(result),
                    media_type="text/event-stream",
                )

            if hasattr(result, "model_dump"):
                return JSONResponse(content=result.model_dump())
            return JSONResponse(content=result)

        app.include_router(router, tags=["OpenAI Compatible"])
