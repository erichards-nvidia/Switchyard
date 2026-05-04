# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""Convenience factory — one-liner FastAPI app for a ``SwitchyardV2``.

The default setup registers all three V2 inbound endpoints so the app
can serve OpenAI Chat Completions, Anthropic Messages, and OpenAI
Responses API clients simultaneously — the chain handles format
translation internally.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import FastAPI

from switchyard.lib.endpoints.anthropic_messages_endpoint import (
    SwitchyardV2AnthropicMessagesEndpoint,
)
from switchyard.lib.endpoints.openai_chat_endpoint import (
    SwitchyardV2OpenAIChatEndpoint,
)
from switchyard.lib.endpoints.responses_endpoint import (
    SwitchyardV2ResponsesEndpoint,
)

if TYPE_CHECKING:
    from switchyard.lib.middleware_registry import MiddlewareRegistry
    from switchyard.lib.switchyard import SwitchyardV2


def build_switchyard_v2_app(switchyard: SwitchyardV2 | MiddlewareRegistry) -> FastAPI:
    """Create a FastAPI app serving *switchyard* over all V2 inbound formats.

    Registers three LLM endpoints plus a liveness probe:

    - ``POST /v1/chat/completions`` (OpenAI Chat Completions)
    - ``POST /v1/messages``         (Anthropic Messages)
    - ``POST /v1/responses``        (OpenAI Responses API)
    - ``GET  /health``              (liveness — always 200 when the process is up)

    All three LLM routes go through the same V2 chain — translation
    between wire formats is handled by ``ChatRequestTranslationEngine``
    inside the backend and ``ChatResponseTranslationEngine`` inside the
    translator.

    Example::

        from switchyard.lib.llm_client import OpenAILLMClient
        from switchyard.lib.backends import OpenAILLMBackend
        from switchyard.lib.translators import DefaultResponseTranslator
        from switchyard.lib.switchyard import SwitchyardV2
        from switchyard import build_switchyard_v2_app
        import uvicorn

        switchyard = SwitchyardV2(
            backend=OpenAILLMBackend(OpenAILLMClient(api_key="...")),
            translator=DefaultResponseTranslator(),
        )
        uvicorn.run(build_switchyard_v2_app(switchyard), port=4000)
    """
    app = FastAPI(title="SwitchyardV2")

    app.state.switchyard_v2 = switchyard

    # Register V2 endpoints
    for endpoint in [
        SwitchyardV2OpenAIChatEndpoint(),
        SwitchyardV2AnthropicMessagesEndpoint(),
        SwitchyardV2ResponsesEndpoint(),
    ]:
        endpoint.register(app)

    @app.get("/health", include_in_schema=False)
    async def _health() -> dict[str, str]:
        return {"status": "ok"}

    return app
