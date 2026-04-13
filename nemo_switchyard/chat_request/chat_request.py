"""ChatRequest ABC and concrete subclasses for each wire format.

The base class is intentionally minimal — it carries no format-specific
fields and does not enforce a common field interface (no ``model``,
``stream``, or ``body``).  Each subclass wraps its SDK's native
``TypedDict`` and exposes a strongly typed ``body`` property with full
autocomplete.

Strategies interact with requests in one of two ways:

1. Accept a specific subclass (``isinstance`` narrowing) when they need
   format-specific field access.
2. Call ``ChatRequestTranslationEngine`` to convert to the format they need.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, Any

from openai.types.chat.completion_create_params import CompletionCreateParamsBase
from openai.types.responses.response_create_params import ResponseCreateParamsBase

if TYPE_CHECKING:
    from anthropic.types.message_create_params import MessageCreateParamsBase


class ChatRequestType(Enum):
    """Identifies the wire format of a ChatRequest subclass."""

    OPENAI_CHAT = "openai_chat"
    OPENAI_RESPONSES = "openai_responses"
    ANTHROPIC = "anthropic"


class ChatRequest(ABC):
    """Abstract base for all request formats flowing through the chain.

    Switchyard-internal state (routing decisions, retry counts, timing)
    belongs on ProxyContext / ChainContext, not here.  ``ChatRequest`` is
    the *client's request*; the context is the *chain's state*.
    """

    @property
    @abstractmethod
    def request_type(self) -> ChatRequestType:
        """Identifies this request's wire format.

        Useful for logging, serialization, ``match`` statements, and
        metrics labels.  For dispatch logic in strategies and translation
        engines, prefer ``isinstance`` checks — they're what the type
        system understands.
        """
        ...


class OpenAIChatRequest(ChatRequest):
    """OpenAI Chat Completions format request.

    ``body`` is ``CompletionCreateParamsBase`` — the OpenAI SDK's
    ``TypedDict``.  At runtime it's a plain dict, so
    ``**request.body`` unpacks directly into
    ``client.chat.completions.create()``.
    """

    def __init__(self, body: CompletionCreateParamsBase) -> None:
        self._body = body

    @property
    def request_type(self) -> ChatRequestType:
        return ChatRequestType.OPENAI_CHAT

    @property
    def body(self) -> CompletionCreateParamsBase:
        return self._body


class ResponsesChatRequest(ChatRequest):
    """OpenAI Responses API format request.

    ``body`` is ``ResponseCreateParamsBase`` — the OpenAI SDK's
    ``TypedDict`` for the Responses API.  All Responses-specific fields
    (``previous_response_id``, ``conversation``, ``truncation``,
    ``reasoning``, etc.) are first-class typed fields on the body.
    """

    def __init__(self, body: ResponseCreateParamsBase) -> None:
        self._body = body

    @property
    def request_type(self) -> ChatRequestType:
        return ChatRequestType.OPENAI_RESPONSES

    @property
    def body(self) -> ResponseCreateParamsBase:
        return self._body


class AnthropicChatRequest(ChatRequest):
    """Anthropic Messages API format request.

    ``body`` is ``MessageCreateParamsBase`` — the Anthropic SDK's
    ``TypedDict``.  Imported under ``TYPE_CHECKING`` since ``anthropic``
    is not a runtime dependency (the project uses
    ``AnthropicHTTPClient``, not the SDK client).  At runtime the body
    is a plain ``dict``.
    """

    def __init__(self, body: MessageCreateParamsBase | dict[str, Any]) -> None:
        self._body = body

    @property
    def request_type(self) -> ChatRequestType:
        return ChatRequestType.ANTHROPIC

    @property
    def body(self) -> MessageCreateParamsBase | dict[str, Any]:
        return self._body
