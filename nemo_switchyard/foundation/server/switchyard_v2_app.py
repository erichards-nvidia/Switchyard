"""Convenience factory — one-liner FastAPI app for a ``SwitchyardV2``.

Delegates to V1's ``NemoSwitchyardServer``, which is now switchyard-
agnostic (dispatches via ``switchyard.state_key`` +
``switchyard.iter_components()``).  The default setup registers all
three V2 inbound endpoints so the app can serve OpenAI Chat Completions,
Anthropic Messages, and OpenAI Responses API clients simultaneously —
the chain handles format translation internally.

For richer setups (custom endpoints, server config, multi-worker) use
``NemoSwitchyardServer`` directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import FastAPI

from nemo_switchyard.foundation.infra.endpoints.anthropic_messages_endpoint import (
    SwitchyardV2AnthropicMessagesEndpoint,
)
from nemo_switchyard.foundation.infra.endpoints.openai_chat_endpoint import (
    SwitchyardV2OpenAIChatEndpoint,
)
from nemo_switchyard.foundation.infra.endpoints.responses_endpoint import (
    SwitchyardV2ResponsesEndpoint,
)
from nemo_switchyard.server.server import NemoSwitchyardServer

if TYPE_CHECKING:
    from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2


def build_switchyard_v2_app(switchyard: SwitchyardV2) -> FastAPI:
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

    Equivalent to::

        NemoSwitchyardServer(
            switchyard=switchyard,
            endpoints=[
                SwitchyardV2OpenAIChatEndpoint(),
                SwitchyardV2AnthropicMessagesEndpoint(),
                SwitchyardV2ResponsesEndpoint(),
            ],
        ).create_app()

    Example::

        from nemo_switchyard.core.llm_client import OpenAILLMClient
        from nemo_switchyard.foundation.infra import (
            DefaultResponseTranslator,
            OpenAILLMBackend,
            SwitchyardV2,
            build_switchyard_v2_app,
        )
        import uvicorn

        switchyard = SwitchyardV2(
            backend=OpenAILLMBackend(OpenAILLMClient(api_key="...")),
            translator=DefaultResponseTranslator(),
        )
        uvicorn.run(build_switchyard_v2_app(switchyard), port=4000)
    """
    app = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=[
            SwitchyardV2OpenAIChatEndpoint(),
            SwitchyardV2AnthropicMessagesEndpoint(),
            SwitchyardV2ResponsesEndpoint(),
        ],
    ).create_app()

    @app.get("/health", include_in_schema=False)
    async def _health() -> dict[str, str]:
        return {"status": "ok"}

    return app
