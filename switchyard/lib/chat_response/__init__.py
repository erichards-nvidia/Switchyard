# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rust-backed response values and stream adapters."""

from switchyard.lib.chat_response.anthropic import AnthropicResponseStream
from switchyard.lib.chat_response.openai_chat import ResponseStream
from switchyard.lib.chat_response.openai_responses import ResponsesApiStream
from switchyard_rust.core import ChatResponse, ChatResponseStream, ChatResponseType

AnyResponseStream = ChatResponseStream

__all__ = [
    "AnyResponseStream",
    "AnthropicResponseStream",
    "ChatResponse",
    "ChatResponseStream",
    "ChatResponseType",
    "ResponsesApiStream",
    "ResponseStream",
]
