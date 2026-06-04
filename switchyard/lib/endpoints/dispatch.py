# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared endpoint dispatch for legacy chains, registries, and route tables."""

from __future__ import annotations

from typing import Any, cast

from fastapi.responses import JSONResponse, Response

from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import TranslatedResponse
from switchyard_rust.core import (
    ChatRequest,
    SwitchyardConfigError,
    SwitchyardInvalidIdError,
    SwitchyardModelNotFoundError,
    SwitchyardTable,
)
from switchyard_rust.translation import TranslationEngine

_TABLE_TRANSLATOR: TranslationEngine | None = None
_MISSING_MODEL_LABEL = "<missing>"


def _translation_engine() -> TranslationEngine:
    """Return the process-local translator used after table execution."""
    global _TABLE_TRANSLATOR
    if _TABLE_TRANSLATOR is None:
        _TABLE_TRANSLATOR = TranslationEngine()
    return _TABLE_TRANSLATOR


def model_not_found_response(model: str) -> JSONResponse:
    """Build the OpenAI-compatible error payload for unknown model IDs."""
    return JSONResponse(
        status_code=404,
        content={
            "error": {
                "message": f"No route registered for model {model}",
                "type": "model_not_found",
                "code": "model_not_found",
            }
        },
    )


def _model_label(model: object | None) -> str:
    """Return a stable human label for model-not-found errors."""
    return str(model) if model else _MISSING_MODEL_LABEL


def invalid_request_response(message: str, *, code: str = "invalid_request_error") -> JSONResponse:
    """Build the OpenAI-compatible error payload for invalid requests."""
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": code,
            }
        },
    )


async def dispatch_chat_request(
    app_state: object,
    chat_request: ChatRequest,
    ctx: ProxyContext,
) -> TranslatedResponse | Response:
    """Dispatch one request through the configured app state.

    Legacy single-chain apps return already-translated Python payloads because
    ``Switchyard`` still owns its terminal translator. Rust table apps return a
    Rust ``ChatResponse`` from the route table, so this helper applies the
    endpoint-owned translator before handing the result back to HTTP handlers.
    """
    if isinstance(app_state, MiddlewareRegistry):
        model = _model_label(chat_request.model)
        try:
            registry_chain = app_state.lookup_switchyard(model)
        except KeyError:
            return model_not_found_response(model)
        return cast(TranslatedResponse, await registry_chain.call(chat_request, ctx=ctx))

    if isinstance(app_state, SwitchyardTable):
        try:
            response = await app_state.call(chat_request, ctx=ctx)
        except SwitchyardModelNotFoundError:
            return model_not_found_response(_model_label(chat_request.model))
        except (SwitchyardConfigError, SwitchyardInvalidIdError) as exc:
            return invalid_request_response(str(exc))
        return await _translation_engine().translate(ctx, chat_request, response)

    chain: Any = app_state
    return cast(TranslatedResponse, await chain.call(chat_request, ctx=ctx))


def model_entries(app_state: object) -> list[dict[str, Any]]:
    """Return OpenAI-compatible model entries for registry or table app state."""
    if isinstance(app_state, MiddlewareRegistry):
        # TODO(SWITCH-464): Remove the legacy registry path after downstream
        # docs and Freetona-style consumers move to profile config tables.
        return app_state.registered_model_entries()
    if isinstance(app_state, SwitchyardTable):
        return [
            {
                "id": model_id,
                "object": "model",
                "type": "model",
                "display_name": display_name,
            }
            for model_id, display_name in app_state.model_entries()
        ]
    return []
