# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for NoOpLLMBackend."""

import pytest

from switchyard.lib.backends.noop_llm_backend import NoOpLLMBackend
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.recipes import SwitchyardRecipes
from switchyard_rust.core import ChatRequest, ChatResponseType, response_type_matches


@pytest.fixture()
def backend() -> NoOpLLMBackend:
    return NoOpLLMBackend()


@pytest.fixture()
def ctx() -> ProxyContext:
    return ProxyContext()


def _openai_request(*, stream: bool = False) -> ChatRequest:
    return ChatRequest.openai_chat(
        {"model": "noop", "messages": [{"role": "user", "content": "ping"}], "stream": stream}
    )


def _anthropic_request() -> ChatRequest:
    return ChatRequest.anthropic(
        {"model": "claude-3", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 10}
    )


class TestNoOpLLMBackendNonStreaming:
    async def test_returns_completion_response(
        self,
        backend: NoOpLLMBackend,
        ctx: ProxyContext,
    ) -> None:
        resp = await backend.call(ctx, _openai_request(stream=False))
        assert response_type_matches(resp, ChatResponseType.OPENAI_COMPLETION)

    async def test_completion_has_pong_content(
        self,
        backend: NoOpLLMBackend,
        ctx: ProxyContext,
    ) -> None:
        resp = await backend.call(ctx, _openai_request(stream=False))
        assert response_type_matches(resp, ChatResponseType.OPENAI_COMPLETION)
        assert resp.body["choices"][0]["message"]["content"] == "pong"

    async def test_completion_is_valid_chat_completion(
        self,
        backend: NoOpLLMBackend,
        ctx: ProxyContext,
    ) -> None:
        resp = await backend.call(ctx, _openai_request(stream=False))
        assert response_type_matches(resp, ChatResponseType.OPENAI_COMPLETION)
        assert resp.body["object"] == "chat.completion"
        assert resp.body["choices"][0]["finish_reason"] == "stop"

    async def test_accepts_anthropic_request(
        self,
        backend: NoOpLLMBackend,
        ctx: ProxyContext,
    ) -> None:
        """Translates non-OpenAI request formats before generating the response."""
        resp = await backend.call(ctx, _anthropic_request())
        assert response_type_matches(resp, ChatResponseType.OPENAI_COMPLETION)
        assert resp.body["choices"][0]["message"]["content"] == "pong"


class TestNoOpLLMBackendStreaming:
    async def test_returns_streaming_response(
        self,
        backend: NoOpLLMBackend,
        ctx: ProxyContext,
    ) -> None:
        resp = await backend.call(ctx, _openai_request(stream=True))
        assert response_type_matches(resp, ChatResponseType.OPENAI_STREAM)

    async def test_stream_yields_chunks(
        self,
        backend: NoOpLLMBackend,
        ctx: ProxyContext,
    ) -> None:
        resp = await backend.call(ctx, _openai_request(stream=True))
        chunks = [chunk async for chunk in resp.stream]
        assert len(chunks) >= 1

    async def test_stream_contains_pong(
        self,
        backend: NoOpLLMBackend,
        ctx: ProxyContext,
    ) -> None:
        resp = await backend.call(ctx, _openai_request(stream=True))
        contents: list[str] = []
        async for chunk in resp.stream:
            for choice in chunk.choices:
                if choice.delta.content:
                    contents.append(choice.delta.content)
        assert "".join(contents) == "pong"


class TestNoOpRecipe:
    def test_noop_recipe_returns_switchyard(self) -> None:
        from switchyard.lib.switchyard import Switchyard

        sy = SwitchyardRecipes.noop_recipe()
        assert isinstance(sy, Switchyard)

    async def test_noop_recipe_end_to_end(self) -> None:
        from switchyard.lib.switchyard import Switchyard

        sy = SwitchyardRecipes.noop_recipe()
        assert isinstance(sy, Switchyard)
        # sy.call() runs the full chain including the Rust-backed translation engine.
        resp = await sy.call(_openai_request(stream=False))
        assert resp["choices"][0]["message"]["content"] == "pong"
