"""Default response translator — delegates to ChatResponseTranslationEngine."""

from __future__ import annotations

from typing import Any

from nemo_switchyard.chat_request.base import ChatRequest
from nemo_switchyard.chat_response.base import ChatResponse
from nemo_switchyard.chat_response.openai_chat import (
    CompletionChatResponse,
    StreamingChatResponse,
)
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.infra.roles import ResponseTranslator
from nemo_switchyard.translation.response_engine import ChatResponseTranslationEngine


class DefaultResponseTranslator(ResponseTranslator):
    """Translates ``ChatResponse`` to the format the client expects.

    Dispatches on response type (completion vs streaming), then
    delegates format conversion to ``ChatResponseTranslationEngine``
    which uses the original ``ChatRequest`` subclass to determine
    the target wire format.
    """

    def __init__(
        self,
        *,
        response_engine: ChatResponseTranslationEngine | None = None,
    ) -> None:
        self._response_engine = response_engine or ChatResponseTranslationEngine()

    async def translate(
        self, ctx: ProxyContext, request: ChatRequest, response: ChatResponse,
    ) -> Any:
        if isinstance(response, CompletionChatResponse):
            return self._response_engine.translate(request, response)

        if isinstance(response, StreamingChatResponse):
            return self._response_engine.translate_stream(request, response)

        raise NotImplementedError(
            f"Response translation not implemented for "
            f"{type(response).__name__}. Expected CompletionChatResponse "
            "or StreamingChatResponse."
        )
