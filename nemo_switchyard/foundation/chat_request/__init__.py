"""Typed request hierarchy for the V2 strategy chain.

Each subclass wraps its provider SDK's native ``TypedDict``, giving full
IDE autocomplete and type-checked field access while remaining a plain
``dict`` at runtime (zero serialization cost, direct ``**unpack`` into
SDK ``create()`` calls).
"""

from nemo_switchyard.foundation.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.foundation.chat_request.base import ChatRequest, ChatRequestType
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_request.openai_responses import ResponsesChatRequest

__all__ = [
    "AnthropicChatRequest",
    "ChatRequest",
    "ChatRequestType",
    "OpenAIChatRequest",
    "ResponsesChatRequest",
]
