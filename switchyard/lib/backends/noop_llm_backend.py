# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""No-Op LLM backend for proxy benchmarking.

Returns a fixed minimal response without making any real LLM call.
Use this backend to measure the proxy's own overhead (latency, throughput)
in isolation from backend variability.

Typical usage::

    switchyard = SwitchyardRecipes.noop_recipe()
    uvicorn.run(build_switchyard_app(switchyard), port=4000)

Or via a routing-profiles YAML with a ``type: noop`` route, served by
``switchyard serve``::

    # bench.yaml
    routes:
      bench:
        type: noop

    switchyard serve --routing-profiles bench.yaml --port 4000
    aiperf profile --model bench --url http://localhost:4000 --endpoint-type chat ...
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator

from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from switchyard.lib.chat_response.openai_chat import ResponseStream
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import LLMBackend
from switchyard_rust.core import ChatRequest, ChatRequestType, ChatResponse
from switchyard_rust.translation import TranslationEngine

_NOOP_CONTENT = "pong"
_NOOP_MODEL = "noop"


def _make_completion(*, request_id: str, created: int) -> ChatCompletion:
    return ChatCompletion(
        id=f"chatcmpl-{request_id}",
        object="chat.completion",
        created=created,
        model=_NOOP_MODEL,
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content=_NOOP_CONTENT),
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


async def _noop_stream(
    *,
    request_id: str,
    created: int,
) -> AsyncIterator[ChatCompletionChunk]:
    yield ChatCompletionChunk(
        id=f"chatcmpl-{request_id}",
        object="chat.completion.chunk",
        created=created,
        model=_NOOP_MODEL,
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(role="assistant", content=_NOOP_CONTENT),
                finish_reason=None,
            )
        ],
    )
    yield ChatCompletionChunk(
        id=f"chatcmpl-{request_id}",
        object="chat.completion.chunk",
        created=created,
        model=_NOOP_MODEL,
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(),
                finish_reason="stop",
            )
        ],
    )


class NoOpLLMBackend(LLMBackend):
    """LLM backend that immediately returns a fixed minimal response.

    No network call is made. The response is always ``"pong"`` for both
    streaming and non-streaming requests. All inbound formats are
    accepted — non-OpenAI requests are translated to OpenAI Chat format
    first so the streaming flag can be read.

    Intended use: proxy overhead benchmarking. Wire it up with a
    ``type: noop`` route in a routing-profiles YAML served via
    ``switchyard serve --routing-profiles bench.yaml``.
    """

    def __init__(self) -> None:
        self._translation = TranslationEngine()

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.OPENAI_CHAT]

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        openai_request = self._translation.request_to_any_of(
            request,
            self.supported_request_types,
        )
        body: dict[str, object] = dict(openai_request.body)
        is_streaming = bool(body.get("stream", False))

        request_id = uuid.uuid4().hex[:16]
        created = int(time.time())

        if is_streaming:
            stream = ResponseStream(_noop_stream(request_id=request_id, created=created))
            return ChatResponse.openai_stream(stream)

        return ChatResponse.openai_completion(
            _make_completion(request_id=request_id, created=created)
        )
