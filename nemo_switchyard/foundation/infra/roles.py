"""Role ABCs for the V2 strategy chain.

Four roles enforce the chain shape::

    [RequestProcessor*] → LLMBackend → [ResponseProcessor*] → ResponseTranslator

All methods are async-only. If you need sync, use ``asyncio.run()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.base import ChatRequest
from nemo_switchyard.foundation.chat_response.base import ChatResponse


class RequestProcessor(ABC):
    """Pre-processes requests before the LLM call.

    Receives and returns ``ChatRequest`` (any subclass).
    Format-agnostic processors work with the abstract base;
    format-specific ones use ``isinstance`` or the translation engine.
    """

    @abstractmethod
    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest: ...


class LLMBackend(ABC):
    """Makes the actual LLM call.  Exactly one per chain.

    Receives ``ChatRequest``, returns ``ChatResponse``.  The backend
    wraps its SDK output into ``CompletionChatResponse`` or
    ``StreamingChatResponse`` (or Anthropic/Responses API variants).
    Uses the translation engine to convert the request to its native
    format if needed.
    """

    @abstractmethod
    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse: ...


class ResponseProcessor(ABC):
    """Post-processes responses after the LLM call.

    Receives and returns ``ChatResponse``.  Dispatches via
    ``isinstance`` to handle completion vs streaming variants, and
    OpenAI vs Anthropic vs Responses API formats.
    """

    @abstractmethod
    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse: ...


class ResponseTranslator(ABC):
    """Translates ``ChatResponse`` to the format the client expects.

    Sits at the end of the chain.  Uses the original ``ChatRequest``
    to determine the target format — if the request was an
    ``AnthropicChatRequest``, translate the response to Anthropic
    format.  If ``OpenAIChatRequest``, pass through.
    """

    @abstractmethod
    async def translate(
        self, ctx: ProxyContext, request: ChatRequest, response: ChatResponse,
    ) -> Any: ...
