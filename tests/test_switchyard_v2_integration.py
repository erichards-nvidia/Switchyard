"""Phase 6 integration test — SwitchyardV2 end-to-end over HTTP.

Exercises the public setup path a customer would use:

    switchyard = SwitchyardV2(backend=..., translator=...)
    app = build_switchyard_v2_app(switchyard)

The OpenAI client is mocked (no network, no API key), then we poke the
standard ``POST /v1/chat/completions`` surface via ``TestClient`` and
confirm the "say hi, get hi back" round-trip works end-to-end.

Also validates that V2 reuses V1's ``NemoSwitchyardServer`` unchanged —
the server dispatches via ``switchyard.state_key`` /
``switchyard.iter_components()`` for version-agnostic hosting.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import openai
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from nemo_switchyard.foundation.infra import (
    DefaultResponseTranslator,
    OpenAILLMBackend,
    RequestPipeline,
    RequestProcessor,
    ResponsePipeline,
    ResponseProcessor,
    SwitchyardV2,
    SwitchyardV2OpenAIChatEndpoint,
    build_switchyard_v2_app,
)
from nemo_switchyard.foundation.infra.backends.stats_llm_backend import StatsLLMBackend
from nemo_switchyard.foundation.infra.processors.stats_request_processor import (
    StatsRequestProcessor,
)
from nemo_switchyard.foundation.infra.processors.stats_response_processor import (
    StatsResponseProcessor,
)
from nemo_switchyard.foundation.infra.stats_accumulator import StatsAccumulator
from nemo_switchyard.server.server import NemoSwitchyardServer

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _canned_completion(content: str, *, model: str = "gpt-4o") -> ChatCompletion:
    """Build a minimal valid ``ChatCompletion`` returning ``content``."""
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
            ),
        ],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


def _build_switchyard_with_canned_reply(reply: str) -> tuple[SwitchyardV2, MagicMock]:
    """Build a ``SwitchyardV2`` whose backend replies with ``reply``."""
    mock_client = MagicMock()
    mock_client.acompletion = AsyncMock(return_value=_canned_completion(reply))
    switchyard = SwitchyardV2(
        backend=OpenAILLMBackend(mock_client),
        translator=DefaultResponseTranslator(),
    )
    return switchyard, mock_client


def _build_app_with_canned_reply(reply: str) -> tuple[FastAPI, MagicMock]:
    """Wire the standard V2 setup with a mocked OpenAI client returning ``reply``."""
    switchyard, mock_client = _build_switchyard_with_canned_reply(reply)
    app = build_switchyard_v2_app(switchyard)
    return app, mock_client


def _build_stats_pipeline_app(reply: str) -> tuple[FastAPI, MagicMock]:
    """Build a V2 app with stats wired through request/response pipelines."""
    accumulator = StatsAccumulator()
    mock_client = MagicMock()
    mock_client.acompletion = AsyncMock(return_value=_canned_completion(reply))

    request_pipeline = RequestPipeline().then(StatsRequestProcessor())
    response_pipeline = ResponsePipeline().then(StatsResponseProcessor(accumulator))
    switchyard = SwitchyardV2(
        request_processors=[request_pipeline],
        backend=StatsLLMBackend(OpenAILLMBackend(mock_client), accumulator),
        response_processors=[response_pipeline],
        translator=DefaultResponseTranslator(),
    )
    return build_switchyard_v2_app(switchyard), mock_client


class _ModelRewriteRequestProcessor(RequestProcessor):
    def __init__(self, model: str) -> None:
        self._model = model

    async def process(self, ctx, request):
        request.body["model"] = self._model
        return request


class _UppercaseResponseProcessor(ResponseProcessor):
    async def process(self, ctx, response):
        from nemo_switchyard.foundation.chat_response import CompletionChatResponse

        if isinstance(response, CompletionChatResponse):
            choice = response.body.choices[0]
            choice.message.content = (choice.message.content or "").upper()
        return response


def _build_request_response_pipeline_app() -> tuple[FastAPI, MagicMock]:
    """Build a V2 app whose request and response processors are pipelines."""
    mock_client = MagicMock()

    async def _acompletion(**kwargs):
        return _canned_completion(str(kwargs["model"]))

    mock_client.acompletion = AsyncMock(side_effect=_acompletion)

    switchyard = SwitchyardV2(
        request_processors=RequestPipeline().then(
            _ModelRewriteRequestProcessor("rewritten-model"),
        ),
        backend=OpenAILLMBackend(mock_client),
        response_processors=ResponsePipeline().then(_UppercaseResponseProcessor()),
        translator=DefaultResponseTranslator(),
    )
    return build_switchyard_v2_app(switchyard), mock_client


class _FakeAsyncStream(openai.AsyncStream):
    """Async-iterable stand-in that passes ``isinstance(_, openai.AsyncStream)``.

    We can't instantiate the real ``AsyncStream`` without an httpx
    response + client, so we subclass and override ``__init__`` /
    ``__aiter__`` to yield canned chunks.  The backend's isinstance
    check in ``OpenAILLMBackend.call()`` still treats this as a stream
    and wraps it in ``StreamingChatResponse``.
    """

    def __init__(self, chunks: list[ChatCompletionChunk]) -> None:
        self._chunks = chunks

    def __aiter__(self):
        async def _gen():
            for c in self._chunks:
                yield c
        return _gen()


def _canned_chunk(content: str, *, model: str = "gpt-4o") -> ChatCompletionChunk:
    """Minimal valid ``ChatCompletionChunk`` carrying a delta content."""
    return ChatCompletionChunk(
        id="chatcmpl-test",
        object="chat.completion.chunk",
        created=1700000000,
        model=model,
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(content=content),
                finish_reason=None,
            ),
        ],
    )


def _build_streaming_app(
    chunk_contents: list[str],
) -> tuple[FastAPI, MagicMock]:
    """Wire a V2 app whose backend returns an ``AsyncStream``-like.

    Each string in ``chunk_contents`` becomes one ``ChatCompletionChunk``
    emitted by the fake stream, in order.
    """
    chunks = [_canned_chunk(c) for c in chunk_contents]
    mock_client = MagicMock()
    mock_client.acompletion = AsyncMock(return_value=_FakeAsyncStream(chunks))
    switchyard = SwitchyardV2(
        backend=OpenAILLMBackend(mock_client),
        translator=DefaultResponseTranslator(),
    )
    return build_switchyard_v2_app(switchyard), mock_client


def _parse_sse_data_frames(body: str) -> list[str]:
    """Extract the raw ``data:`` payloads from an SSE body, in order.

    Returns the string after ``data: `` for each frame, preserving the
    terminal ``[DONE]`` marker so callers can assert it's present.
    """
    frames: list[str] = []
    for line in body.split("\n\n"):
        line = line.strip()
        if line.startswith("data: "):
            frames.append(line[len("data: "):])
    return frames


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestSwitchyardV2ChatCompletionsEndpoint:
    """Bare-minimum integration test — say ``hi``, get ``hi`` back."""

    def test_say_hi_get_hi_back(self):
        app, _ = _build_app_with_canned_reply("hi")

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["choices"][0]["message"]["content"] == "hi"
        assert body["choices"][0]["message"]["role"] == "assistant"

    def test_request_and_response_pipelines_run_over_http(self):
        app, mock_client = _build_request_response_pipeline_app()

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "client-model",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )

        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "REWRITTEN-MODEL"
        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert call_kwargs["model"] == "rewritten-model"

    def test_stats_endpoint_registered_from_response_pipeline(self):
        """StatsResponseProcessor contributes /v1/stats through a pipeline.

        This guards the composite-pipeline path: the server discovers
        component endpoints through ``SwitchyardV2.iter_components()``, so
        response pipelines must expose their leaf processors there.
        """
        app, _ = _build_stats_pipeline_app("hi")

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            stats_response = client.get("/v1/stats")
            routing_stats_response = client.get("/v1/routing/stats")

        assert response.status_code == 200, response.text
        assert stats_response.status_code == 200, stats_response.text
        assert routing_stats_response.status_code == 200, routing_stats_response.text

        stats = stats_response.json()
        assert routing_stats_response.json() == stats
        assert stats["total_requests"] == 1
        assert stats["total_errors"] == 0
        assert stats["total_tokens"] == {
            "prompt": 1,
            "completion": 1,
            "cached": 0,
            "cache_creation": 0,
            "reasoning": 0,
            "total": 2,
        }

        model_stats = stats["models"]["gpt-4o"]
        assert model_stats["calls"] == 1
        assert model_stats["prompt_tokens"] == 1
        assert model_stats["completion_tokens"] == 1
        assert model_stats["model_call_latency"]["count"] == 1
        assert model_stats["total_latency"]["count"] == 1
        assert stats["routing_overhead"]["count"] == 1

    def test_request_reaches_backend_with_original_fields(self):
        """The OpenAI body unpacks verbatim into ``acompletion`` — nothing dropped."""
        app, mock_client = _build_app_with_canned_reply("hi")

        with TestClient(app) as client:
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.2,
                },
            )

        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert call_kwargs["model"] == "gpt-4o-mini"
        assert call_kwargs["messages"] == [{"role": "user", "content": "hi"}]
        assert call_kwargs["temperature"] == 0.2

    def test_app_exposes_switchyard_on_state(self):
        """The server stashes the V2 switchyard at ``app.state.switchyard_v2``.

        State attributes land during lifespan startup, so the check happens
        inside a ``TestClient`` context manager.
        """
        switchyard, _ = _build_switchyard_with_canned_reply("hi")
        app = build_switchyard_v2_app(switchyard)

        with TestClient(app):
            assert app.state.switchyard_v2 is switchyard
            assert isinstance(app.state.server, NemoSwitchyardServer)

    def test_unified_server_path_composes_equivalently(self):
        """``NemoSwitchyardServer`` hosts a V2 switchyard directly — no V2-specific server class."""
        switchyard, _ = _build_switchyard_with_canned_reply("hi")
        server = NemoSwitchyardServer(
            switchyard=switchyard,
            endpoints=[SwitchyardV2OpenAIChatEndpoint()],
        )
        app = server.create_app()

        with TestClient(app) as client:
            # State attributes set via lifespan
            assert app.state.switchyard_v2 is switchyard
            assert app.state.server is server

            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )

        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "hi"


class TestSwitchyardV2AnthropicMessagesEndpoint:
    """Anthropic client → OpenAI-native V2 chain → Anthropic response.

    The endpoint wraps the body in ``AnthropicChatRequest``; the chain's
    ``OpenAILLMBackend`` translates to Chat Completions via
    ``ChatRequestTranslationEngine``; the ``DefaultResponseTranslator``
    converts the OpenAI response back to Anthropic format.
    """

    def test_say_hi_get_hi_back_in_anthropic_format(self):
        app, mock_client = _build_app_with_canned_reply("hi")

        with TestClient(app) as client:
            response = client.post(
                "/v1/messages",
                json={
                    "model": "claude-sonnet-4-20250514",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1024,
                },
            )

        assert response.status_code == 200, response.text
        body = response.json()
        # Anthropic wire format
        assert body["type"] == "message"
        assert body["role"] == "assistant"
        # Content is a list of blocks, the first is a text block
        assert body["content"][0]["type"] == "text"
        assert body["content"][0]["text"] == "hi"

        # Backend saw OpenAI-format kwargs (translation happened inside the chain)
        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert "messages" in call_kwargs
        assert call_kwargs["messages"][0]["role"] == "user"


class TestSwitchyardV2ResponsesEndpoint:
    """Responses API client → OpenAI-native V2 chain → Responses API response."""

    def test_say_hi_get_hi_back_in_responses_format(self):
        app, mock_client = _build_app_with_canned_reply("hi")

        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-4o",
                    "input": "hi",
                },
            )

        assert response.status_code == 200, response.text
        body = response.json()
        # Responses API wire format: output is a list of items, first is a message
        assert "output" in body
        output_items = body["output"]
        assert len(output_items) >= 1
        message_item = output_items[0]
        assert message_item["type"] == "message"
        assert message_item["role"] == "assistant"
        # Message content uses "output_text" block type (Responses API idiom)
        assert message_item["content"][0]["type"] == "output_text"
        assert message_item["content"][0]["text"] == "hi"

        # Backend saw translated Chat Completions kwargs
        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert "messages" in call_kwargs  # input → messages after translation


class TestSwitchyardV2AppRegistersAllThreeEndpoints:
    """``build_switchyard_v2_app`` gives customers all three V2 inbound formats."""

    def test_all_three_routes_registered(self):
        switchyard, _ = _build_switchyard_with_canned_reply("hi")
        app = build_switchyard_v2_app(switchyard)

        registered_paths = {route.path for route in app.routes if hasattr(route, "path")}
        assert "/v1/chat/completions" in registered_paths
        assert "/v1/messages" in registered_paths
        assert "/v1/responses" in registered_paths


class TestSwitchyardV2ChatCompletionsStreaming:
    """Streaming path: ``stream: true`` -> SSE frames + ``[DONE]`` terminator.

    Covers the same-format OpenAI-inbound / OpenAI-backend case.  The
    chain produces a ``StreamingChatResponse`` wrapping the backend's
    async chunk iterator; ``DefaultResponseTranslator`` unwraps it; the
    endpoint serializes each chunk as an SSE ``data:`` frame.
    """

    def test_stream_true_returns_sse_with_done_terminator(self):
        app, mock_client = _build_streaming_app(["hel", "lo"])

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )

        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")

        frames = _parse_sse_data_frames(response.text)
        # Two chunk frames plus the final [DONE] sentinel
        assert len(frames) == 3, f"expected 3 frames, got {frames}"
        assert frames[-1] == "[DONE]"

        # Each data frame parses as JSON with the canned delta content
        first = json.loads(frames[0])
        second = json.loads(frames[1])
        assert first["choices"][0]["delta"]["content"] == "hel"
        assert second["choices"][0]["delta"]["content"] == "lo"

    def test_stream_true_forwards_stream_flag_to_backend(self):
        """The backend sees ``stream=True`` verbatim — no extra handling at the edge."""
        app, mock_client = _build_streaming_app(["hi"])

        with TestClient(app) as client:
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )

        call_kwargs = mock_client.acompletion.call_args.kwargs
        assert call_kwargs.get("stream") is True

    def test_stream_false_still_returns_json(self):
        """Non-streaming path is unchanged — JSON body, no SSE framing."""
        app, _ = _build_app_with_canned_reply("hi")

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/json")
        assert response.json()["choices"][0]["message"]["content"] == "hi"
