"""ChatResponse translation engine — on-demand format conversion.

Wraps existing pure functions in ``anthropic_openai`` and
``responses_openai`` to convert between ``ChatResponse`` subclasses.
Every ``to_*`` method checks ``isinstance`` first (passthrough if
already the target type), then delegates to the matching pure function.

Stateless — safe to share across chains and threads.
"""

from __future__ import annotations

import logging
from typing import Any

from anthropic.types import Message as AnthropicMessage
from openai.types.chat import ChatCompletion
from openai.types.responses import Response as OpenAIResponse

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
from nemo_switchyard.foundation.translation.anthropic_openai import (
    convert_anthropic_response_to_openai,
    convert_openai_response_to_anthropic,
)
from nemo_switchyard.foundation.translation.responses_openai import (
    convert_chat_response_to_responses,
)

log = logging.getLogger(__name__)


class ChatResponseTranslationEngine:
    """Converts between ``ChatResponse`` subclasses on demand.

    The backend typically produces Chat Completions format, so
    ``to_anthropic`` and ``to_responses`` are the primary conversion
    paths.  Other directions are implemented as needed — passthrough
    is always a no-op.

    Supported conversions (non-streaming):

    - ``CompletionChatResponse``  → ``AnthropicChatResponse``  (direct)
    - ``CompletionChatResponse``  → ``ResponsesApiChatResponse`` (direct)
    - ``AnthropicChatResponse``   → ``CompletionChatResponse``  (direct)

    All other combinations raise ``NotImplementedError``.
    """

    # ------------------------------------------------------------------
    # to_openai_chat
    # ------------------------------------------------------------------

    @staticmethod
    def to_openai_chat(
        response: ChatResponse,
    ) -> CompletionChatResponse | StreamingChatResponse:
        """Convert any ``ChatResponse`` to OpenAI Chat Completions format.

        No-op if the response is already OpenAI Chat format.
        """
        if isinstance(response, (CompletionChatResponse, StreamingChatResponse)):
            return response

        if isinstance(response, AnthropicChatResponse):
            body = response.body
            openai_dict = convert_anthropic_response_to_openai(
                body.model_dump(), model=body.model,
            )
            return CompletionChatResponse(ChatCompletion.model_validate(openai_dict))

        raise NotImplementedError(
            f"Response translation to OpenAI Chat not implemented "
            f"for {type(response).__name__}"
        )

    # ------------------------------------------------------------------
    # to_anthropic
    # ------------------------------------------------------------------

    @staticmethod
    def to_anthropic(
        response: ChatResponse,
    ) -> AnthropicChatResponse | AnthropicStreamingChatResponse:
        """Convert any ``ChatResponse`` to Anthropic Messages format.

        No-op if the response is already Anthropic format.
        """
        if isinstance(response, (AnthropicChatResponse, AnthropicStreamingChatResponse)):
            return response

        if isinstance(response, CompletionChatResponse):
            anthropic_dict = convert_openai_response_to_anthropic(
                response.body, model=response.body.model,
            )
            return AnthropicChatResponse(AnthropicMessage.model_validate(anthropic_dict))

        raise NotImplementedError(
            f"Response translation to Anthropic not implemented "
            f"for {type(response).__name__}"
        )

    # ------------------------------------------------------------------
    # to_responses
    # ------------------------------------------------------------------

    @staticmethod
    def to_responses(
        response: ChatResponse,
        *,
        original_body: dict[str, Any],
    ) -> ResponsesApiChatResponse | ResponsesApiStreamingChatResponse:
        """Convert any ``ChatResponse`` to OpenAI Responses API format.

        No-op if the response is already Responses API format.
        ``original_body`` is the original Responses API request body,
        used to populate the model name in the output.
        """
        if isinstance(response, (ResponsesApiChatResponse, ResponsesApiStreamingChatResponse)):
            return response

        if isinstance(response, CompletionChatResponse):
            responses_dict = convert_chat_response_to_responses(
                response.body, original_body=original_body,
            )
            return ResponsesApiChatResponse(
                OpenAIResponse.model_construct(**responses_dict),
            )

        raise NotImplementedError(
            f"Response translation to Responses API not implemented "
            f"for {type(response).__name__}"
        )
