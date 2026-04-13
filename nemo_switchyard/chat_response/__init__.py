"""Typed response hierarchy for the V2 strategy chain.

Two concrete subclasses model the fundamentally different consumption
patterns: ``CompletionChatResponse`` for non-streaming (random access)
and ``StreamingChatResponse`` for streaming (single-pass iteration via
``ResponseStream``).
"""

from nemo_switchyard.chat_response.chat_response import (
    ChatResponse,
    ChatResponseType,
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)

__all__ = [
    "ChatResponse",
    "ChatResponseType",
    "CompletionChatResponse",
    "ResponseStream",
    "StreamingChatResponse",
]
