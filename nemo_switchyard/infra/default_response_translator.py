"""Default response translator — passthrough for matching formats."""

from __future__ import annotations

from typing import Any

from nemo_switchyard.chat_request.base import ChatRequest
from nemo_switchyard.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.chat_response.base import ChatResponse
from nemo_switchyard.chat_response.openai_chat import (
    CompletionChatResponse,
    StreamingChatResponse,
)
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.infra.roles import ResponseTranslator


class DefaultResponseTranslator(ResponseTranslator):
    """Translates ``ChatResponse`` to the format the client expects.

    For now, handles the OpenAI Chat Completions passthrough case.
    Translation engine integration (Anthropic, Responses API outbound
    conversion) comes in a later phase.
    """

    async def translate(
        self, ctx: ProxyContext, request: ChatRequest, response: ChatResponse,
    ) -> Any:
        if isinstance(request, OpenAIChatRequest):
            if isinstance(response, CompletionChatResponse):
                return response.body
            if isinstance(response, StreamingChatResponse):
                return response.stream
        raise NotImplementedError(
            f"Response translation not yet implemented for "
            f"{type(request).__name__} + {type(response).__name__}. "
            "Translation engine integration is a later phase."
        )
