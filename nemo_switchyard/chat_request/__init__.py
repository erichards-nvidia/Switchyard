"""Typed request hierarchy for the V2 strategy chain.

Each subclass wraps its provider SDK's native ``TypedDict``, giving full
IDE autocomplete and type-checked field access while remaining a plain
``dict`` at runtime (zero serialization cost, direct ``**unpack`` into
SDK ``create()`` calls).
"""

from nemo_switchyard.chat_request.chat_request import (
    AnthropicChatRequest,
    ChatRequest,
    ChatRequestType,
    OpenAIChatRequest,
    ResponsesChatRequest,
)

__all__ = [
    "AnthropicChatRequest",
    "ChatRequest",
    "ChatRequestType",
    "OpenAIChatRequest",
    "ResponsesChatRequest",
]
