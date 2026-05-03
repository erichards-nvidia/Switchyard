# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""End-to-end inference tests using a mock LLM backend.

Exercises the full HTTP stack — FastAPI endpoints → SwitchyardV2 chain →
mock backend → response translation — without touching any live LLM provider.

All tests run offline: no API keys, no network access, no running model.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from switchyard.lib.chat_request.base import ChatRequest, ChatRequestType
from switchyard.lib.chat_response.base import ChatResponse
from switchyard.lib.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import LLMBackend
from switchyard.lib.switchyard import SwitchyardV2
from switchyard.lib.translators.default_response_translator import DefaultResponseTranslator
from switchyard.server.switchyard_v2_app import build_switchyard_v2_app

# ---------------------------------------------------------------------------
# Mock LLM backends
# ---------------------------------------------------------------------------

_REPLY = "hello back"


class _MockLLMBackend(LLMBackend):
    """Returns a canned CompletionChatResponse for every call."""

    def __init__(self, completion: ChatCompletion) -> None:
        self._completion = completion

    def supported_request_types(self) -> list[ChatRequestType]:
        return list(ChatRequestType)

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        return CompletionChatResponse(self._completion)


class _StreamingMockLLMBackend(LLMBackend):
    """Returns a fixed StreamingChatResponse for every call."""

    def __init__(self, chunks: list[ChatCompletionChunk]) -> None:
        self._chunks = list(chunks)

    def supported_request_types(self) -> list[ChatRequestType]:
        return list(ChatRequestType)

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        chunks = self._chunks

        async def _iter() -> AsyncIterator[ChatCompletionChunk]:
            for chunk in chunks:
                yield chunk

        return StreamingChatResponse(ResponseStream(_iter()))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_completion(*, model: str = "mock-model", content: str = _REPLY) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=1700000000,
        model=model,
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
    )


def _make_chunks(*, model: str = "mock-model", content: str = _REPLY) -> list[ChatCompletionChunk]:
    return [
        ChatCompletionChunk(
            id="chatcmpl-stream",
            object="chat.completion.chunk",
            created=1700000000,
            model=model,
            choices=[
                ChunkChoice(
                    index=0,
                    delta=ChoiceDelta(role="assistant", content=content),
                    finish_reason=None,
                )
            ],
        ),
        ChatCompletionChunk(
            id="chatcmpl-stream",
            object="chat.completion.chunk",
            created=1700000000,
            model=model,
            choices=[ChunkChoice(index=0, delta=ChoiceDelta(), finish_reason="stop")],
            usage=CompletionUsage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
        ),
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def app() -> object:
    switchyard = SwitchyardV2(
        backend=_MockLLMBackend(_make_completion()),
        translator=DefaultResponseTranslator(),
    )
    return build_switchyard_v2_app(switchyard)


@pytest.fixture
def streaming_app() -> object:
    switchyard = SwitchyardV2(
        backend=_StreamingMockLLMBackend(_make_chunks()),
        translator=DefaultResponseTranslator(),
    )
    return build_switchyard_v2_app(switchyard)


@pytest.fixture
async def client(app: object) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
        base_url="http://test",
    ) as c:
        yield c


@pytest.fixture
async def streaming_client(streaming_app: object) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=streaming_app),  # type: ignore[arg-type]
        base_url="http://test",
    ) as c:
        yield c


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestInferenceE2E:

    async def test_health_liveness(self, client: httpx.AsyncClient) -> None:
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    async def test_openai_chat_completions(self, client: httpx.AsyncClient) -> None:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "any-model",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        choice = data["choices"][0]
        assert choice["message"]["role"] == "assistant"
        assert choice["message"]["content"] == _REPLY
        assert choice["finish_reason"] == "stop"

    async def test_openai_chat_completions_streaming(
        self, streaming_client: httpx.AsyncClient
    ) -> None:
        resp = await streaming_client.post(
            "/v1/chat/completions",
            json={
                "model": "any-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        data_lines = [
            line[6:]  # strip leading "data: "
            for line in resp.text.split("\n")
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert data_lines, "expected at least one data frame before [DONE]"

        chunks = [json.loads(line) for line in data_lines]
        content = "".join(
            c["choices"][0]["delta"].get("content", "")
            for c in chunks
            if c.get("choices")
        )
        assert content == _REPLY

    async def test_anthropic_messages(self, client: httpx.AsyncClient) -> None:
        resp = await client.post(
            "/v1/messages",
            json={
                "model": "any-model",
                "max_tokens": 100,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "message"
        assert data["role"] == "assistant"
        assert data["content"][0]["type"] == "text"
        assert data["content"][0]["text"] == _REPLY
        assert data["stop_reason"] == "end_turn"

    async def test_openai_responses_api(self, client: httpx.AsyncClient) -> None:
        resp = await client.post(
            "/v1/responses",
            json={
                "model": "any-model",
                "input": "hello",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "output" in data
        msg = data["output"][0]
        assert msg["type"] == "message"
        assert msg["role"] == "assistant"
        assert msg["content"][0]["type"] == "output_text"
        assert msg["content"][0]["text"] == _REPLY
