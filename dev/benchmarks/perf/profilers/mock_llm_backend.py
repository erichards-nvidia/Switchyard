# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mock V2 ``LLMBackend`` for offline performance profiling.

Eliminates upstream API latency by synthesising fully-typed
:class:`ChatResponse` subclasses directly.  Because the mock returns
**real SDK objects** (``ChatCompletion``, ``Message``,
``Response``, and their streaming event counterparts) the V2
translation engine and response translator can run against the
realistic shapes — exercising the same code paths as a production
call except for the network hop.

The mock accepts any of the three V2 request formats
(:class:`OpenAIChatRequest`, :class:`AnthropicChatRequest`,
:class:`ResponsesChatRequest`) and dispatches to the matching response
builder.  Streaming vs non-streaming is chosen by reading
``body.get("stream")`` — the same contract the concrete backends use.

This replaces the V1-era ``MockLLMStrategy`` (deleted as part of the
V2 port).  No production code imports this module; it lives entirely
in the ``benchmark/perf/`` package.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from anthropic.types import Message as AnthropicMessage
from anthropic.types import RawContentBlockDeltaEvent, RawMessageStreamEvent
from anthropic.types import Usage as AnthropicUsage
from anthropic.types.text_delta import TextDelta
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage
from openai.types.responses import Response as OpenAIResponse
from openai.types.responses import ResponseStreamEvent, ResponseTextDeltaEvent

from switchyard.lib.chat_request.anthropic import AnthropicChatRequest
from switchyard.lib.chat_request.base import ChatRequest, ChatRequestType
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.chat_request.openai_responses import ResponsesChatRequest
from switchyard.lib.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicResponseStream,
    AnthropicStreamingChatResponse,
)
from switchyard.lib.chat_response.base import ChatResponse
from switchyard.lib.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from switchyard.lib.chat_response.openai_responses import (
    ResponsesApiChatResponse,
    ResponsesApiStream,
    ResponsesApiStreamingChatResponse,
)
from switchyard.lib.roles import LLMBackend

if TYPE_CHECKING:
    from switchyard.lib.proxy_context import ProxyContext


class MockLLMBackend(LLMBackend):
    """Deterministic mock backend used by the offline perf harness.

    Supports all three V2 inbound formats (OpenAI Chat, Anthropic
    Messages, OpenAI Responses) in both streaming and non-streaming
    modes.  Response content is synthesised from a fixed template
    sized by ``response_tokens`` — the goal is shape fidelity, not
    linguistic realism.

    Args:
        response_tokens: Approximate number of output tokens emitted in
            the completion.  Larger values exercise per-token response
            translation / serialization overhead more aggressively.
        chunk_count: Number of content-delta chunks/events emitted in
            the streaming responses.  Does not apply to non-streaming
            modes.
        tool_call: When ``True``, OpenAI Chat completions include a
            single mock tool call so that tool-call translation paths
            run during profiling.
    """

    def __init__(
        self,
        *,
        response_tokens: int = 100,
        chunk_count: int = 10,
        tool_call: bool = False,
    ) -> None:
        self._response_tokens = response_tokens
        self._chunk_count = max(1, chunk_count)
        self._tool_call = tool_call

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        """Accept every inbound format — we synthesise each one directly."""
        return list(ChatRequestType)

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        # Mirror the production convention of stamping the actual
        # model on the context — response translators read from the
        # request body, so we only need ``ctx.metadata`` for parity.
        body_model = self._request_model(request)
        ctx.metadata["_proxy_actual_model"] = body_model

        streaming = self._is_streaming(request)

        if isinstance(request, OpenAIChatRequest):
            if streaming:
                return self._build_openai_chat_stream(body_model)
            return self._build_openai_chat_completion(body_model)

        if isinstance(request, AnthropicChatRequest):
            if streaming:
                return self._build_anthropic_stream(body_model)
            return self._build_anthropic_message(body_model)

        if isinstance(request, ResponsesChatRequest):
            if streaming:
                return self._build_responses_stream(body_model)
            return self._build_responses_response(body_model)

        raise TypeError(
            f"MockLLMBackend does not handle request type "
            f"{type(request).__name__!r}"
        )

    # ------------------------------------------------------------------
    # Request inspection helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _request_model(request: ChatRequest) -> str:
        # ``ChatRequest.body`` is typed per-subclass but always a dict
        # at runtime with a ``model`` key.  Fall back to a placeholder
        # so we never crash profiling on a malformed scenario.
        body = getattr(request, "body", None)
        if isinstance(body, dict):
            model = body.get("model")
            if isinstance(model, str):
                return model
        return "mock-model"

    @staticmethod
    def _is_streaming(request: ChatRequest) -> bool:
        body = getattr(request, "body", None)
        if isinstance(body, dict):
            return bool(body.get("stream"))
        return False

    # ------------------------------------------------------------------
    # Content generation (deterministic, sized by ``response_tokens``)
    # ------------------------------------------------------------------

    def _generate_content(self) -> str:
        """Build deterministic output text approximating a token count.

        Rough approximation: 1 token ~= 4 characters, so emit
        ``response_tokens * 4 / 5`` whitespace-separated words.
        Deterministic content avoids timing noise from branch
        prediction differences on varying strings.
        """
        words_needed = max(1, (self._response_tokens * 4) // 5)
        return " ".join(f"word{i}" for i in range(words_needed))

    # ------------------------------------------------------------------
    # OpenAI Chat Completions
    # ------------------------------------------------------------------

    def _build_openai_chat_completion(self, model: str) -> CompletionChatResponse:
        content = self._generate_content()
        message = ChatCompletionMessage(role="assistant", content=content)
        if self._tool_call:
            message = ChatCompletionMessage(
                role="assistant",
                content=content,
                tool_calls=[
                    {
                        "id": "call_mock",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location":"SF"}',
                        },
                    }
                ],
            )
        completion = ChatCompletion(
            id="chatcmpl-mock",
            object="chat.completion",
            created=1700000000,
            model=model,
            choices=[
                Choice(
                    index=0,
                    message=message,
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=50,
                completion_tokens=self._response_tokens,
                total_tokens=50 + self._response_tokens,
            ),
        )
        return CompletionChatResponse(completion)

    def _build_openai_chat_stream(self, model: str) -> StreamingChatResponse:
        chunks_per_event = max(1, self._response_tokens // self._chunk_count)

        async def chunks() -> AsyncIterator[ChatCompletionChunk]:
            yield ChatCompletionChunk(
                id="chatcmpl-mock",
                object="chat.completion.chunk",
                created=1700000000,
                model=model,
                choices=[
                    ChunkChoice(
                        index=0,
                        delta=ChoiceDelta(role="assistant", content=""),
                        finish_reason=None,
                    )
                ],
            )
            for i in range(self._chunk_count):
                yield ChatCompletionChunk(
                    id="chatcmpl-mock",
                    object="chat.completion.chunk",
                    created=1700000000,
                    model=model,
                    choices=[
                        ChunkChoice(
                            index=0,
                            delta=ChoiceDelta(
                                content=" ".join(
                                    f"w{i}_{j}" for j in range(chunks_per_event)
                                )
                            ),
                            finish_reason=None,
                        )
                    ],
                )
            yield ChatCompletionChunk(
                id="chatcmpl-mock",
                object="chat.completion.chunk",
                created=1700000000,
                model=model,
                choices=[
                    ChunkChoice(
                        index=0,
                        delta=ChoiceDelta(),
                        finish_reason="stop",
                    )
                ],
            )

        return StreamingChatResponse(ResponseStream(chunks()))

    # ------------------------------------------------------------------
    # Anthropic Messages
    # ------------------------------------------------------------------

    def _build_anthropic_message(self, model: str) -> AnthropicChatResponse:
        message = AnthropicMessage(
            id="msg_mock",
            type="message",
            role="assistant",
            model=model,
            content=[{"type": "text", "text": self._generate_content()}],
            stop_reason="end_turn",
            usage=AnthropicUsage(
                input_tokens=50,
                output_tokens=self._response_tokens,
            ),
        )
        return AnthropicChatResponse(message)

    def _build_anthropic_stream(self, model: str) -> AnthropicStreamingChatResponse:
        chars_per_delta = max(1, len(self._generate_content()) // self._chunk_count)
        content = self._generate_content()

        async def events() -> AsyncIterator[RawMessageStreamEvent]:
            for i in range(self._chunk_count):
                start = i * chars_per_delta
                slice_text = content[start : start + chars_per_delta] or f"d{i}"
                yield RawContentBlockDeltaEvent(
                    type="content_block_delta",
                    index=0,
                    delta=TextDelta(type="text_delta", text=slice_text),
                )

        return AnthropicStreamingChatResponse(AnthropicResponseStream(events()))

    # ------------------------------------------------------------------
    # OpenAI Responses API
    # ------------------------------------------------------------------

    def _build_responses_response(self, model: str) -> ResponsesApiChatResponse:
        response = OpenAIResponse(
            id="resp_mock",
            created_at=1700000000,
            model=model,
            object="response",
            output=[
                {
                    "type": "message",
                    "id": "msg_mock",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": self._generate_content(),
                            "annotations": [],
                        }
                    ],
                }
            ],
            tool_choice="auto",
            tools=[],
            status="completed",
            parallel_tool_calls=True,
            text={"format": {"type": "text"}},
        )
        return ResponsesApiChatResponse(response)

    def _build_responses_stream(self, model: str) -> ResponsesApiStreamingChatResponse:
        del model  # the SDK event doesn't need it; keep the signature uniform.
        content = self._generate_content()
        chars_per_delta = max(1, len(content) // self._chunk_count)

        async def events() -> AsyncIterator[ResponseStreamEvent]:
            for i in range(self._chunk_count):
                start = i * chars_per_delta
                yield ResponseTextDeltaEvent(
                    type="response.output_text.delta",
                    item_id="item_mock",
                    output_index=0,
                    content_index=0,
                    delta=content[start : start + chars_per_delta] or f"d{i}",
                    logprobs=[],
                    sequence_number=i,
                )

        return ResponsesApiStreamingChatResponse(ResponsesApiStream(events()))
