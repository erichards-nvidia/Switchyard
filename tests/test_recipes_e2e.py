# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end recipe tests with mocked upstream model providers.

This file is the highest-leverage entry in the mocked-test suite added after
the post-PR-#12 wiring regressions. Where ``test_inference_e2e.py`` swaps in
a fake ``LLMBackend`` subclass — bypassing the entire ``OpenAILLMBackend`` +
openai-SDK + httpx code path — these tests exercise that path end-to-end:

    inbound HTTP request
       → SwitchyardV2 chain (real RequestProcessors / ResponseProcessors)
       → OpenAILLMBackend (real openai SDK call)
       → respx-intercepted upstream
       → response back through the chain
       → outbound HTTP response

A regression anywhere in that pipeline (renamed module, missing kwarg, wrong
base_url forwarding, stale processor wiring, broken stats accumulator)
fails one of these tests instead of slipping to top-of-tree.

All tests run offline: respx intercepts all outbound HTTPS, ASGITransport
intercepts inbound HTTP, and no real network is touched.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from switchyard import SwitchyardV2Recipes
from switchyard.server.switchyard_v2_app import build_switchyard_v2_app

_UPSTREAM_BASE = "https://upstream-openai.test/v1"
_UPSTREAM_CHAT_URL = f"{_UPSTREAM_BASE}/chat/completions"


# ---------------------------------------------------------------------------
# Upstream payloads
# ---------------------------------------------------------------------------


def _completion_payload(*, content: str = "hello back") -> dict[str, object]:
    """An OpenAI Chat Completion JSON body (non-streaming)."""
    return {
        "id": "chatcmpl-upstream",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "upstream-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def _completion_chunk(*, content: str = "", finish: str | None = None) -> dict[str, object]:
    delta: dict[str, object] = {}
    if content:
        delta["content"] = content
    return {
        "id": "chatcmpl-upstream-stream",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "upstream-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _sse_stream_body(chunks: list[dict[str, object]]) -> bytes:
    """Encode chunks as the upstream SSE wire format the OpenAI SDK reads."""
    out = []
    for c in chunks:
        out.append(f"data: {json.dumps(c)}\n\n")
    out.append("data: [DONE]\n\n")
    return "".join(out).encode("utf-8")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def passthrough_client() -> AsyncIterator[httpx.AsyncClient]:
    """A FastAPI client wired through the real passthrough recipe.

    The recipe builds a real ``OpenAILLMBackend`` pointed at
    ``_UPSTREAM_BASE`` — tests stack a respx route on
    ``_UPSTREAM_CHAT_URL`` to control the upstream response.
    """
    switchyard = SwitchyardV2Recipes.passthrough_recipe(
        api_key="test-key-not-used",
        base_url=_UPSTREAM_BASE,
        enable_stats=False,
    )
    app = build_switchyard_v2_app(switchyard)
    # ``raise_app_exceptions=False`` mirrors what uvicorn does in
    # production: an unhandled exception inside a route is mapped to a
    # 500 response, not propagated up the call stack.  Without this the
    # error-path tests would see the openai SDK exception escape the
    # transport entirely.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        yield client


# ---------------------------------------------------------------------------
# Passthrough recipe — OpenAI inbound, OpenAI upstream
# ---------------------------------------------------------------------------


class TestPassthroughRecipeOpenAI:
    """Inbound OpenAI Chat Completions through the real passthrough recipe."""

    @respx.mock
    async def test_non_streaming_round_trip(
        self, passthrough_client: httpx.AsyncClient
    ) -> None:
        route = respx.post(_UPSTREAM_CHAT_URL).mock(
            return_value=httpx.Response(200, json=_completion_payload(content="pong"))
        )

        resp = await passthrough_client.post(
            "/v1/chat/completions",
            json={
                "model": "any-model",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["choices"][0]["message"]["content"] == "pong"
        assert route.called, "passthrough never invoked the upstream"

    @respx.mock
    async def test_streaming_round_trip(
        self, passthrough_client: httpx.AsyncClient
    ) -> None:
        chunks = [
            _completion_chunk(content="foo"),
            _completion_chunk(content="bar"),
            _completion_chunk(finish="stop"),
        ]
        route = respx.post(_UPSTREAM_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                content=_sse_stream_body(chunks),
                headers={"content-type": "text/event-stream"},
            )
        )

        resp = await passthrough_client.post(
            "/v1/chat/completions",
            json={
                "model": "any-model",
                "messages": [{"role": "user", "content": "ping"}],
                "stream": True,
            },
        )

        assert resp.status_code == 200, resp.text
        assert "text/event-stream" in resp.headers["content-type"]
        assert route.called

        data_lines = [
            line[6:]
            for line in resp.text.split("\n")
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert data_lines, "expected at least one outbound data frame"
        decoded = [json.loads(line) for line in data_lines]
        joined = "".join(
            c["choices"][0]["delta"].get("content", "")
            for c in decoded
            if c.get("choices")
        )
        assert joined == "foobar"


# ---------------------------------------------------------------------------
# Passthrough recipe — Anthropic inbound, OpenAI upstream
# ---------------------------------------------------------------------------


class TestPassthroughRecipeAnthropic:
    """Inbound Anthropic Messages, translated to OpenAI for the upstream call."""

    @respx.mock
    async def test_non_streaming_translates_both_directions(
        self, passthrough_client: httpx.AsyncClient
    ) -> None:
        route = respx.post(_UPSTREAM_CHAT_URL).mock(
            return_value=httpx.Response(200, json=_completion_payload(content="hi"))
        )

        resp = await passthrough_client.post(
            "/v1/messages",
            json={
                "model": "any-model",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["type"] == "message"
        assert body["role"] == "assistant"
        assert body["content"][0]["type"] == "text"
        assert body["content"][0]["text"] == "hi"
        assert body["stop_reason"] == "end_turn"
        assert route.called, "Anthropic inbound did not reach the OpenAI upstream"

        # Verify the request the upstream SAW was already in OpenAI Chat
        # Completions shape — i.e. the request translator ran.
        upstream_body = json.loads(route.calls.last.request.content)
        assert "messages" in upstream_body
        assert upstream_body["messages"][-1]["content"] == "ping"


# ---------------------------------------------------------------------------
# Passthrough recipe — Responses API inbound, OpenAI Chat upstream
# ---------------------------------------------------------------------------


class TestPassthroughRecipeResponsesApi:
    """Inbound OpenAI Responses API, translated to Chat Completions upstream."""

    @respx.mock
    async def test_non_streaming_translates_both_directions(
        self, passthrough_client: httpx.AsyncClient
    ) -> None:
        route = respx.post(_UPSTREAM_CHAT_URL).mock(
            return_value=httpx.Response(200, json=_completion_payload(content="resp-ok"))
        )

        resp = await passthrough_client.post(
            "/v1/responses",
            json={"model": "any-model", "input": "ping"},
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        msg = body["output"][0]
        assert msg["type"] == "message"
        assert msg["role"] == "assistant"
        assert msg["content"][0]["type"] == "output_text"
        assert msg["content"][0]["text"] == "resp-ok"
        assert route.called


# ---------------------------------------------------------------------------
# Backend errors propagate as HTTP errors, not 200 with garbage
# ---------------------------------------------------------------------------


class TestPassthroughRecipeBackendErrors:
    """Upstream HTTP errors must surface as HTTP errors to the client.

    A regression where the chain swallows an upstream 4xx/5xx and still
    returns 200 with malformed JSON is exactly the kind of silent failure
    we want CI to catch.
    """

    @respx.mock
    async def test_upstream_500_does_not_return_200(
        self, passthrough_client: httpx.AsyncClient
    ) -> None:
        respx.post(_UPSTREAM_CHAT_URL).mock(
            return_value=httpx.Response(500, json={"error": {"message": "boom"}})
        )

        resp = await passthrough_client.post(
            "/v1/chat/completions",
            json={
                "model": "any-model",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

        # Whatever the exact mapping is, returning 200 on an upstream 500 is wrong.
        assert resp.status_code != 200, (
            f"Upstream 500 leaked through as a successful response: body={resp.text!r}"
        )
        assert resp.status_code >= 400

    @respx.mock
    async def test_upstream_401_does_not_return_200(
        self, passthrough_client: httpx.AsyncClient
    ) -> None:
        respx.post(_UPSTREAM_CHAT_URL).mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": "bad key", "type": "invalid_api_key"}},
            )
        )

        resp = await passthrough_client.post(
            "/v1/chat/completions",
            json={
                "model": "any-model",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

        assert resp.status_code != 200
        assert resp.status_code >= 400
