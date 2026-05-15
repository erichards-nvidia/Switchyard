# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convenience factory — one-liner FastAPI app for a ``Switchyard``.

The default setup registers all three inbound endpoints so the app
can serve OpenAI Chat Completions, Anthropic Messages, and OpenAI
Responses API clients simultaneously — the chain handles format
translation internally.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, cast

from fastapi import FastAPI

from switchyard.lib.endpoints.anthropic_messages_endpoint import (
    AnthropicMessagesEndpoint,
)
from switchyard.lib.endpoints.base import Endpoint
from switchyard.lib.endpoints.models_endpoint import ModelsEndpoint
from switchyard.lib.endpoints.openai_chat_endpoint import (
    OpenAIChatEndpoint,
)
from switchyard.lib.endpoints.responses_endpoint import (
    ResponsesEndpoint,
)

if TYPE_CHECKING:
    from switchyard.lib.middleware_registry import MiddlewareRegistry
    from switchyard.lib.switchyard import Switchyard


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


def build_switchyard_app(switchyard: Switchyard | MiddlewareRegistry) -> FastAPI:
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

    app.state.switchyard = switchyard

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


def _switchyard_components(switchyard: Switchyard | MiddlewareRegistry) -> list[object]:
    iter_components = getattr(switchyard, "iter_components", None)
    if not callable(iter_components):
        return []
    component_iter = cast(Callable[[], Iterable[object]], iter_components)
    return list(component_iter())
