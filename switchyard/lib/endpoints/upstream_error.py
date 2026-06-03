# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Endpoint-side helper: convert chain exceptions into upstream-status responses.

Python LLM backends (e.g. :class:`LatencyServiceLLMBackend`) stash the
upstream HTTP status / body into ``ctx.metadata`` before raising the
upstream provider's exception. The Rust executor lossy-converts that
exception to a generic ``RuntimeError`` (it serializes the ``PyErr`` to
a string via ``SwitchyardError::Backend(error.to_string())``), so by the
time the endpoint sees it the structured 401-vs-500 distinction is gone
from the exception itself. ``ctx.metadata`` survives the Rust round-trip
on the error path because the executor calls ``lease.restore()`` before
propagating the error (``crates/switchyard-py/src/core_bindings/executor.rs``).

Note: this currently only covers Python backends. Rust backends
(e.g. ``OpenAiPassthroughBackend``) raise
``SwitchyardError::Upstream(format!("…HTTP {status}: {body}"))`` —
the status code is embedded in a string and not yet plumbed through
``ctx.metadata``. That's tracked as a follow-up.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from fastapi.responses import JSONResponse

from switchyard.lib.proxy_context import (
    CTX_UPSTREAM_HTTP_BODY,
    CTX_UPSTREAM_HTTP_STATUS,
)

if TYPE_CHECKING:
    from switchyard.lib.proxy_context import ProxyContext

Inbound = Literal["anthropic", "openai", "openai-responses"]


def upstream_response_from_ctx(ctx: ProxyContext) -> JSONResponse | None:
    """Return a passthrough ``JSONResponse`` if ``ctx`` carries an upstream status.

    Returns ``None`` when no upstream status was recorded — caller should
    then re-raise the original exception so FastAPI maps it to 500.
    """
    status = ctx.metadata.get(CTX_UPSTREAM_HTTP_STATUS)
    if not isinstance(status, int):
        return None
    body = ctx.metadata.get(CTX_UPSTREAM_HTTP_BODY)
    content: object
    if isinstance(body, (dict, list)):
        content = body
    elif isinstance(body, str):
        content = {"error": {"message": body, "type": "upstream_error"}}
    else:
        content = {
            "error": {
                "message": f"upstream returned HTTP {status}",
                "type": "upstream_error",
            },
        }
    return JSONResponse(status_code=status, content=content)


def context_exhausted_response(exc: BaseException, inbound: Inbound) -> JSONResponse:
    """Translate :class:`SwitchyardContextPoolExhaustedError` into a 400 in the
    client's wire format.

    Raised by the chain executor when every routing target has been evicted
    after consecutive context-window overflows; FastAPI endpoints catch it
    and call this helper to produce the correct envelope shape.
    """
    error: dict[str, object] = {
        "type": "invalid_request_error",
        "message": str(exc),
    }
    if inbound == "anthropic":
        body: dict[str, object] = {"type": "error", "error": error}
    else:
        # OpenAI Chat Completions and Responses share the same envelope but
        # surface an explicit ``code`` so clients can branch on it.
        error["code"] = "context_length_exceeded"
        body = {"error": error}
    return JSONResponse(status_code=400, content=body)
