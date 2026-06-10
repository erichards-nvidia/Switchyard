# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Endpoint-side helper: convert chain exceptions into upstream-status responses.

Python LLM backends (e.g. :class:`LatencyServiceLLMBackend`) stash the
upstream HTTP status / body into ``ctx.metadata`` before raising the
upstream provider's exception. Rust backends attach typed
``status_code`` and ``body`` attributes to ``SwitchyardUpstreamError`` so
endpoints can preserve provider failures without parsing exception text.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

from fastapi.responses import JSONResponse

from switchyard.lib.proxy_context import (
    CTX_UPSTREAM_HTTP_BODY,
    CTX_UPSTREAM_HTTP_STATUS,
)
from switchyard_rust.core import SwitchyardUpstreamError

if TYPE_CHECKING:
    from switchyard.lib.proxy_context import ProxyContext

Inbound = Literal["anthropic", "openai", "openai-responses"]


def upstream_response_from_ctx(
    ctx: ProxyContext,
    *,
    inbound: Inbound = "openai",
    exc: BaseException | None = None,
) -> JSONResponse | None:
    """Return a structured upstream-status response when one can be recovered.

    Python backends store status/body in ``ctx.metadata``. Rust backends attach
    typed upstream status/body attributes to ``SwitchyardUpstreamError``. Returns
    ``None`` when neither source carries an upstream status and the endpoint
    should re-raise.
    """
    status = ctx.metadata.get(CTX_UPSTREAM_HTTP_STATUS)
    if isinstance(status, int):
        return JSONResponse(
            status_code=status,
            content=_content_for_body(status, ctx.metadata.get(CTX_UPSTREAM_HTTP_BODY), inbound),
        )
    return upstream_response_from_error(exc, inbound=inbound)


def upstream_response_from_error(
    exc: BaseException | None,
    *,
    inbound: Inbound = "openai",
) -> JSONResponse | None:
    """Return a structured response for typed Rust upstream HTTP failures."""
    if not isinstance(exc, SwitchyardUpstreamError):
        return None
    status = getattr(exc, "status_code", None)
    raw_body = getattr(exc, "body", None)
    if not isinstance(status, int) or not isinstance(raw_body, str):
        return None
    body = _parse_body(raw_body)
    return JSONResponse(
        status_code=status,
        content=_content_for_body(status, body, inbound),
    )


def _parse_body(raw: str) -> object:
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _content_for_body(status: int, body: object, inbound: Inbound) -> object:
    if inbound == "anthropic":
        return _anthropic_error_content(status, body)
    return _openai_error_content(status, body)


def _openai_error_content(status: int, body: object) -> object:
    if isinstance(body, (dict, list)):
        return body
    if isinstance(body, str):
        return {"error": {"message": body, "type": "upstream_error"}}
    return {
        "error": {
            "message": f"upstream returned HTTP {status}",
            "type": "upstream_error",
        },
    }


def _anthropic_error_content(status: int, body: object) -> dict[str, object]:
    message = f"upstream returned HTTP {status}"
    error_type = "upstream_error"
    if isinstance(body, str):
        message = body
    elif isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            raw_message = error.get("message")
            raw_type = error.get("type")
            if isinstance(raw_message, str):
                message = raw_message
            if isinstance(raw_type, str) and raw_type:
                error_type = raw_type
    return {
        "type": "error",
        "error": {"type": error_type, "message": message},
    }


def runtime_error_response(exc: BaseException, inbound: Inbound) -> JSONResponse:
    """Translate an unhandled chain/runtime failure into the client error envelope.

    Upstream non-HTTP failures (for example SDK/network ``RuntimeError``s)
    do not carry a provider status/body to pass through, but LLM clients still
    expect a JSON error object rather than FastAPI's plain-text 500.
    """
    message = str(exc) or type(exc).__name__
    if inbound == "anthropic":
        return JSONResponse(
            status_code=500,
            content={
                "type": "error",
                "error": {"type": "upstream_error", "message": message},
            },
        )
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": message,
                "type": "upstream_error",
                "code": "upstream_runtime_error",
            }
        },
    )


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
