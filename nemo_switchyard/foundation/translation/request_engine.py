"""ChatRequest translation engine — on-demand format conversion.

Wraps existing pure functions in ``anthropic_openai`` and
``responses_openai`` to convert between ``ChatRequest`` subclasses.
Every ``to_*`` method checks ``isinstance`` first (passthrough if
already the target type), then delegates to the matching pure function.

Stateless — safe to share across chains and threads.
"""

from __future__ import annotations

import logging

from nemo_switchyard.foundation.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.foundation.chat_request.base import ChatRequest
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_request.openai_responses import ResponsesChatRequest
from nemo_switchyard.foundation.translation.anthropic_openai import (
    convert_anthropic_request_to_openai,
    convert_openai_request_to_anthropic,
)
from nemo_switchyard.foundation.translation.responses_openai import (
    convert_responses_request_to_chat_completions,
)

log = logging.getLogger(__name__)


class ChatRequestTranslationEngine:
    """Converts between ``ChatRequest`` subclasses on demand.

    The backend always speaks Chat Completions, so ``to_openai_chat``
    is the primary conversion path.  Other directions are implemented
    as needed — passthrough is always a no-op.

    Phase 1 supports:

    - ``OpenAIChatRequest``  → passthrough
    - ``AnthropicChatRequest`` → ``OpenAIChatRequest`` (direct)
    - ``ResponsesChatRequest`` → ``OpenAIChatRequest`` (direct)
    - ``OpenAIChatRequest`` → ``AnthropicChatRequest`` (direct)

    All other combinations raise ``NotImplementedError``.
    """

    # ------------------------------------------------------------------
    # to_openai_chat
    # ------------------------------------------------------------------

    @staticmethod
    def to_openai_chat(request: ChatRequest) -> OpenAIChatRequest:
        """Convert any ``ChatRequest`` to OpenAI Chat Completions format.

        No-op if the request is already an ``OpenAIChatRequest``.
        """
        if isinstance(request, OpenAIChatRequest):
            return request

        if isinstance(request, AnthropicChatRequest):
            body = dict(request.body)  # shallow copy — don't mutate original
            openai_body = convert_anthropic_request_to_openai(**body)
            return OpenAIChatRequest(openai_body)

        if isinstance(request, ResponsesChatRequest):
            body = dict(request.body)
            openai_body = convert_responses_request_to_chat_completions(body)
            return OpenAIChatRequest(openai_body)

        raise NotImplementedError(
            f"Request translation to OpenAI Chat not implemented "
            f"for {type(request).__name__}"
        )

    # ------------------------------------------------------------------
    # to_anthropic
    # ------------------------------------------------------------------

    @staticmethod
    def to_anthropic(request: ChatRequest) -> AnthropicChatRequest:
        """Convert any ``ChatRequest`` to Anthropic Messages format.

        No-op if the request is already an ``AnthropicChatRequest``.
        """
        if isinstance(request, AnthropicChatRequest):
            return request

        if isinstance(request, OpenAIChatRequest):
            body = dict(request.body)
            anthropic_body = convert_openai_request_to_anthropic(**body)
            return AnthropicChatRequest(anthropic_body)

        raise NotImplementedError(
            f"Request translation to Anthropic not implemented "
            f"for {type(request).__name__}. "
            "Add when an Anthropic-native backend is introduced."
        )

    # ------------------------------------------------------------------
    # to_responses
    # ------------------------------------------------------------------

    @staticmethod
    def to_responses(request: ChatRequest) -> ResponsesChatRequest:
        """Convert any ``ChatRequest`` to OpenAI Responses API format.

        No-op if the request is already a ``ResponsesChatRequest``.
        """
        if isinstance(request, ResponsesChatRequest):
            return request

        raise NotImplementedError(
            f"Request translation to Responses API not implemented "
            f"for {type(request).__name__}. "
            "Add when a Responses-native backend is introduced."
        )
