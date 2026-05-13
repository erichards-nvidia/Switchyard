# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rust-owned role classes for the strategy chain.

The executable chain shape stays fixed::

    [RequestProcessor*] → LLMBackend → [ResponseProcessor*] → TranslationEngine

The role objects themselves are PyO3 classes backed by ``switchyard-core``. Python
subclasses remain possible during the migration, but the public role surface now
comes from Rust instead of Python ``ABC`` definitions.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, Mapping
from typing import TypeAlias

from anthropic.types import Message as AnthropicMessage
from anthropic.types import RawMessageStreamEvent
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import Response as OpenAIResponse
from openai.types.responses import ResponseStreamEvent

from switchyard_rust.core import LLMBackend, RequestProcessor, ResponseProcessor

# The final translated response surfaced by TranslationEngine.translate().
# Union covers all three formats x (non-streaming | streaming) plus the
# dict-returning converters.
TranslatedStream: TypeAlias = (
    AsyncIterable[ChatCompletionChunk]
    | AsyncIterable[RawMessageStreamEvent]
    | AsyncIterable[ResponseStreamEvent]
    | AsyncIterable[Mapping[str, object]]
    | AsyncIterable[str]
)

TranslatedResponse: TypeAlias = (
    ChatCompletion
    | OpenAIResponse
    | AnthropicMessage
    | Mapping[str, object]
    | TranslatedStream
)

__all__ = [
    "LLMBackend",
    "RequestProcessor",
    "ResponseProcessor",
    "TranslatedResponse",
    "TranslatedStream",
]
