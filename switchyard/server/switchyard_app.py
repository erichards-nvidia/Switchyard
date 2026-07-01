# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convenience factory for serving a ``Switchyard`` or model table.

The default setup registers all three inbound endpoints so the app
can serve OpenAI Chat Completions, Anthropic Messages, and OpenAI
Responses API clients simultaneously — the chain handles format
translation internally.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

from fastapi import Body, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response

from switchyard.lib.endpoints import outcome_metrics
from switchyard.lib.endpoints.anthropic_messages_endpoint import (
    AnthropicMessagesEndpoint,
)
from switchyard.lib.endpoints.base import Endpoint
from switchyard.lib.endpoints.dispatch import invalid_request_response
from switchyard.lib.endpoints.models_endpoint import ModelsEndpoint
from switchyard.lib.endpoints.openai_chat_endpoint import (
    OpenAIChatEndpoint,
)
from switchyard.lib.endpoints.responses_endpoint import (
    ResponsesEndpoint,
)
from switchyard.lib.processors.llm_classifier.signals import (
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
)
from switchyard.lib.processors.llm_classifier.tier_selector_request_processor import (
    CTX_DETERMINISTIC_TIER_DECISION,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.request_metadata import (
    RequestMetadata,
    attach_caller_api_key,
    attach_request_metadata,
)
from switchyard.lib.route_table import RouteTable
from switchyard_rust.core import ChatRequest, SwitchyardInvalidRequestError

#: Inbound LLM-serving paths whose response status codes feed the
#: client-side outcome counter. Other routes (/v1/models, /v1/stats,
#: /metrics, /health) are excluded — they don't represent router-served
#: LLM traffic and would distort the error-rate ratio.
_LLM_ROUTES: frozenset[str] = frozenset({
    "/v1/chat/completions",
    "/v1/messages",
    "/v1/responses",
})

if TYPE_CHECKING:
    from switchyard.lib.route_table import SwitchyardApp


async def _run_lifecycle_method(component: object, method_name: str) -> None:
    method = getattr(component, method_name, None)
    if not callable(method):
        return
    result = method()
    if inspect.isawaitable(result):
        await result


async def _shutdown_components(components: Iterable[object]) -> None:
    for component in components:
        await _run_lifecycle_method(component, "shutdown")


def build_switchyard_app(switchyard: SwitchyardApp) -> FastAPI:
    """Create a FastAPI app serving *switchyard* over all inbound formats.

    Registers three LLM endpoints plus a liveness probe:

    - ``POST /v1/chat/completions`` (OpenAI Chat Completions)
    - ``POST /v1/messages``         (Anthropic Messages)
    - ``POST /v1/responses``        (OpenAI Responses API)
    - ``GET  /v1/models``           (local model discovery)
    - ``GET  /health``              (liveness — always 200 when the process is up)

    All three LLM routes go through the same chain — translation
    between wire formats is handled by ``TranslationEngine``
    inside the backend and ``TranslationEngine`` inside the
    translator.

    Example::

        from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
        from switchyard.lib.backends import OpenAiNativeBackend
        from switchyard_rust.translation import TranslationEngine
        from switchyard.lib.switchyard import Switchyard
        from switchyard import build_switchyard_app
        import uvicorn

        switchyard = Switchyard(
            backend=OpenAiNativeBackend(LlmTarget(model="gpt-4o", format=BackendFormat.OPENAI)),
            translator=TranslationEngine(),
        )
        uvicorn.run(build_switchyard_app(switchyard), port=4000)
    """
    components = _switchyard_components(switchyard)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        started: list[object] = []
        startup_complete = False
        try:
            for component in components:
                await _run_lifecycle_method(component, "startup")
                started.append(component)
            startup_complete = True
            yield
        finally:
            shutdown_targets = components if startup_complete else started
            await _shutdown_components(reversed(shutdown_targets))

    app = FastAPI(title="Switchyard", lifespan=_lifespan)

    @app.exception_handler(RequestValidationError)
    async def _request_validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> Response:
        """Map body validation failures on LLM routes to the Switchyard 400 envelope.

        FastAPI raises RequestValidationError for both malformed JSON and wrong
        body types (e.g. array instead of object) when a route declares a typed
        body parameter. Non-LLM routes and non-body errors fall through to
        FastAPI's default 422 handler.
        """
        if request.url.path in _LLM_ROUTES:
            body_errors = [e for e in exc.errors() if e.get("loc", (None,))[0] == "body"]
            if body_errors:
                is_json_parse = any(e["type"] == "json_invalid" for e in body_errors)
                message = (
                    "Request body is not valid JSON"
                    if is_json_parse
                    else "Request body must be a JSON object"
                )
                return invalid_request_response(message, code="invalid_body")
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(SwitchyardInvalidRequestError)
    async def _invalid_request_handler(
        _request: Request, exc: SwitchyardInvalidRequestError
    ) -> Response:
        """Map Rust-side request validation failures to the 400 envelope.

        ``ChatRequest.validate()`` (called by the inbound endpoints) raises
        this from the Rust core when a body is structurally valid but
        semantically invalid. The only such check today is a present-but-empty
        ``messages`` array, so the envelope uses ``code="empty_messages"``;
        revisit if more validations start sharing this error.
        """
        return invalid_request_response(str(exc), code="empty_messages")

    app.state.switchyard = switchyard

    @app.post("/v1/routing/preview", response_model=None)
    async def _routing_preview(
        request: Request,
        body: dict[str, Any] = Body(...),
    ) -> dict[str, Any] | Response:
        obj = request.app.state.switchyard
        chat_request = ChatRequest.openai_chat(body)
        chat_request.validate()
        ctx = ProxyContext()
        attach_request_metadata(
            ctx,
            RequestMetadata.from_headers(request.headers),
            request.headers,
        )
        attach_caller_api_key(ctx, request.headers)
        previewer = _previewer_for_model(obj, str(body.get("model") or ""))
        if previewer is None:
            return invalid_request_response(
                "Selected route does not support routing preview",
                code="routing_preview_unavailable",
            )
        context = await previewer.preview(chat_request, ctx=ctx)
        return {
            "object": "switchyard.routing_preview",
            "model": body.get("model"),
            "selected_target": context.selected_target,
            "selected_model": context.selected_model,
            "routing_tier": context.metadata.get("_deterministic_routing_tier"),
            "tier_decision": _preview_json_value(
                context.metadata.get(CTX_DETERMINISTIC_TIER_DECISION)
            ),
            "signals": _preview_json_value(
                context.metadata.get(CTX_DETERMINISTIC_ROUTE_SIGNALS)
            ),
        }

    @app.middleware("http")
    async def _record_client_outcome(request, call_next):  # type: ignore[no-untyped-def]
        """Tally every LLM-route response into the outcome counters.

        Runs after the endpoint produces its response, so it sees the
        final status code regardless of how it was generated (success,
        upstream-error passthrough, internal exception, model-not-found).
        """
        response = await call_next(request)
        if request.url.path in _LLM_ROUTES:
            outcome_metrics.record_client_response(response.status_code)
        return response

    for endpoint in [
        OpenAIChatEndpoint(),
        AnthropicMessagesEndpoint(),
        ResponsesEndpoint(),
        ModelsEndpoint(),
    ]:
        endpoint.register(app)

    for component in components:
        get_endpoint = getattr(component, "get_endpoint", None)
        if not callable(get_endpoint):
            continue
        contributed = cast(Endpoint | None, get_endpoint())
        if contributed is not None:
            contributed.register(app)

    @app.get("/health", include_in_schema=False)
    async def _health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def _previewer_for_model(app_state: object, model: str) -> object | None:
    if isinstance(app_state, RouteTable):
        try:
            return app_state.lookup_switchyard(model)
        except KeyError:
            return None
    return app_state if hasattr(app_state, "preview") else None


def _preview_json_value(value: object) -> Any:
    if value is None:
        return None
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _preview_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_preview_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _switchyard_components(
    switchyard: SwitchyardApp,
) -> list[object]:
    iter_components = getattr(switchyard, "iter_components", None)
    if not callable(iter_components):
        if callable(getattr(switchyard, "startup", None)) or callable(
            getattr(switchyard, "shutdown", None)
        ):
            return [switchyard]
        return []
    component_iter = cast(Callable[[], Iterable[object]], iter_components)
    return list(component_iter())
