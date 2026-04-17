"""Default end-of-chain response translator.

Delegates to ``ChatResponseTranslationEngine``, dispatching on the
original ``ChatRequest`` subtype to pick the target format:

- ``OpenAIChatRequest``     → Chat Completions format
- ``AnthropicChatRequest``  → Anthropic Messages format
- ``ResponsesChatRequest``  → OpenAI Responses API format

Returns the underlying SDK body (non-streaming) or the composable
stream wrapper (streaming). Endpoints are responsible for turning the
body into JSON or the stream into SSE events.
"""

from __future__ import annotations

from typing import Any

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.foundation.chat_request.base import ChatRequest
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_request.openai_responses import ResponsesChatRequest
from nemo_switchyard.foundation.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicStreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.base import ChatResponse
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    StreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.openai_responses import (
    ResponsesApiChatResponse,
    ResponsesApiStreamingChatResponse,
)
from nemo_switchyard.foundation.infra.roles import ResponseTranslator
from nemo_switchyard.foundation.translation.response_engine import (
    ChatResponseTranslationEngine,
)


class DefaultResponseTranslator(ResponseTranslator):
    """Dispatches to the right ``ChatResponseTranslationEngine`` method by request type.

    This is the standard translator used in most V2 chains — every format
    flows through the same centralized translation engine, so new formats
    or new conversions don't require changes to individual chains.
    """

    async def translate(
        self,
        ctx: ProxyContext,
        request: ChatRequest,
        response: ChatResponse,
    ) -> Any:
        translated = self._dispatch(request, response)

        if isinstance(
            translated,
            (CompletionChatResponse, AnthropicChatResponse, ResponsesApiChatResponse),
        ):
            return translated.body
        if isinstance(
            translated,
            (
                StreamingChatResponse,
                AnthropicStreamingChatResponse,
                ResponsesApiStreamingChatResponse,
            ),
        ):
            return translated.stream
        return translated

    @staticmethod
    def _dispatch(request: ChatRequest, response: ChatResponse) -> ChatResponse:
        if isinstance(request, OpenAIChatRequest):
            return ChatResponseTranslationEngine.to_openai_chat(response)
        if isinstance(request, AnthropicChatRequest):
            return ChatResponseTranslationEngine.to_anthropic(response)
        if isinstance(request, ResponsesChatRequest):
            return ChatResponseTranslationEngine.to_responses(
                response, original_body=dict(request.body),
            )
        raise NotImplementedError(
            f"DefaultResponseTranslator has no dispatch for request type "
            f"{type(request).__name__}"
        )
