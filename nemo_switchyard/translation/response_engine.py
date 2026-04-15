"""ChatResponse translation engine — on-demand response format conversion.

Dispatches on the *original request type* to determine the target format:
if the client sent an ``AnthropicChatRequest``, translate the
OpenAI-format response to Anthropic format, etc.

Stateless — safe to share across chains and threads.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from openai.types.chat import ChatCompletion

from nemo_switchyard.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.chat_request.base import ChatRequest
from nemo_switchyard.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.chat_request.openai_responses import ResponsesChatRequest
from nemo_switchyard.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from nemo_switchyard.translation.anthropic_openai import (
    convert_openai_response_to_anthropic,
    stream_openai_to_anthropic,
)
from nemo_switchyard.translation.responses_openai import (
    convert_chat_response_to_responses,
    stream_chat_to_responses_sse,
)

log = logging.getLogger(__name__)


class ChatResponseTranslationEngine:
    """Converts ``ChatResponse`` objects to the format the client expects.

    The backend always produces Chat Completions format, so this engine
    only translates *from* Chat Completions.  Dispatches on the
    ``ChatRequest`` subclass type to decide the target format.

    Phase 1 supports:

    - ``OpenAIChatRequest``    → passthrough (both streaming and non-streaming)
    - ``AnthropicChatRequest`` → Chat Completions → Anthropic Messages
    - ``ResponsesChatRequest`` → Chat Completions → Responses API
    """

    # ------------------------------------------------------------------
    # Non-streaming
    # ------------------------------------------------------------------

    @staticmethod
    def translate(
        request: ChatRequest,
        response: CompletionChatResponse,
    ) -> dict[str, Any] | ChatCompletion:
        """Translate a non-streaming response to the client's expected format.

        Returns:
            ``ChatCompletion`` (passthrough) for OpenAI Chat clients,
            ``dict`` (Anthropic Messages format) for Anthropic clients,
            ``dict`` (Responses API format) for Responses API clients.
        """
        if isinstance(request, OpenAIChatRequest):
            return response.body

        if isinstance(request, AnthropicChatRequest):
            model = request.body.get("model")
            return convert_openai_response_to_anthropic(
                response.body, model=model,
            )

        if isinstance(request, ResponsesChatRequest):
            return convert_chat_response_to_responses(
                response.body, original_body=dict(request.body),
            )

        raise NotImplementedError(
            f"Non-streaming response translation not implemented "
            f"for {type(request).__name__}"
        )

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    @staticmethod
    def translate_stream(
        request: ChatRequest,
        response: StreamingChatResponse,
    ) -> ResponseStream | AsyncIterator[dict[str, Any]] | AsyncIterator[str]:
        """Translate a streaming response to the client's expected format.

        Returns:
            ``ResponseStream`` (passthrough) for OpenAI Chat clients,
            ``AsyncIterator[dict]`` (Anthropic SSE events) for Anthropic
            clients, ``AsyncIterator[str]`` (Responses API SSE strings)
            for Responses API clients.
        """
        if isinstance(request, OpenAIChatRequest):
            return response.stream

        if isinstance(request, AnthropicChatRequest):
            model = request.body.get("model", "unknown")
            return stream_openai_to_anthropic(
                response.stream, model=model,
            )

        if isinstance(request, ResponsesChatRequest):
            return stream_chat_to_responses_sse(
                response.stream, original_body=dict(request.body),
            )

        raise NotImplementedError(
            f"Streaming response translation not implemented "
            f"for {type(request).__name__}"
        )
