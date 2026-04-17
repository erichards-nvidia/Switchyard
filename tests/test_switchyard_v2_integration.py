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

from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from nemo_switchyard.foundation.infra import (
    DefaultResponseTranslator,
    OpenAILLMBackend,
    SwitchyardV2,
    SwitchyardV2OpenAIChatEndpoint,
    build_switchyard_v2_app,
)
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
