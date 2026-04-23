"""Typed response hierarchy for the V2 strategy chain.

Six concrete subclasses cover the wire-format x delivery-mode matrix:
OpenAI Chat Completions, OpenAI Responses API, and Anthropic Messages,
each with non-streaming and streaming variants.
"""

from typing import Union

from nemo_switchyard.foundation.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicResponseStream,
    AnthropicStreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.base import ChatResponse, ChatResponseType
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.openai_responses import (
    ResponsesApiChatResponse,
    ResponsesApiStream,
    ResponsesApiStreamingChatResponse,
)

AnyResponseStream = Union[ResponseStream, ResponsesApiStream, AnthropicResponseStream]

__all__ = [
    "AnyResponseStream",
    "AnthropicChatResponse",
    "AnthropicResponseStream",
    "AnthropicStreamingChatResponse",
    "ChatResponse",
    "ChatResponseType",
    "CompletionChatResponse",
    "ResponsesApiChatResponse",
    "ResponsesApiStream",
    "ResponsesApiStreamingChatResponse",
    "ResponseStream",
    "StreamingChatResponse",
]
