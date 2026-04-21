"""Tests for :class:`AnthropicNativeLLMBackend`.

The backend is a thin wrapper around ``AsyncAnthropic.messages.create``
— tests mock the SDK client and assert the wrapping / dispatch logic.
Streaming-vs-non-streaming dispatch hinges on whether the SDK returns
``AsyncStream`` or ``Message``, so the mocks return objects of the
right type.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.foundation.chat_request.base import ChatRequestType
from nemo_switchyard.foundation.chat_request.openai_responses import ResponsesChatRequest
from nemo_switchyard.foundation.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicStreamingChatResponse,
)
from nemo_switchyard.foundation.infra.anthropic_native_llm_backend import (
    AnthropicNativeLLMBackend,
)


def _make_request(*, stream: bool = False) -> AnthropicChatRequest:
    return AnthropicChatRequest({
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 100,
        "stream": stream,
    })


class TestAnthropicNativeLLMBackend:
    async def test_non_streaming_returns_anthropic_chat_response(self):
        fake_msg = MagicMock()  # mimics anthropic.types.Message
        client = MagicMock()
        client.messages.create = AsyncMock(return_value=fake_msg)

        backend = AnthropicNativeLLMBackend(client)
        result = await backend.call(ProxyContext(), _make_request(stream=False))

        assert isinstance(result, AnthropicChatResponse)
        assert result.body is fake_msg
        client.messages.create.assert_awaited_once()

    async def test_streaming_returns_anthropic_streaming_chat_response(self):
        # Backend dispatches on the request's ``stream`` flag (not the
        # SDK's return type), so a plain MagicMock is enough — no need
        # to fake an AsyncStream instance.
        client = MagicMock()
        client.messages.create = AsyncMock(return_value=MagicMock())

        backend = AnthropicNativeLLMBackend(client)
        result = await backend.call(ProxyContext(), _make_request(stream=True))

        assert isinstance(result, AnthropicStreamingChatResponse)

    async def test_supported_request_types_is_anthropic_only(self):
        """The backend speaks Anthropic natively; expose that in the ABC.

        Translation of OpenAI Chat → Anthropic already exists in the
        engine, so multi-format inbound works transparently through
        ``to_any_of``. Responses API currently has no translation path
        to Anthropic and raises ``NotImplementedError`` at normalize
        time — document that explicitly.
        """
        backend = AnthropicNativeLLMBackend(MagicMock())
        assert backend.supported_request_types == [ChatRequestType.ANTHROPIC]

    async def test_responses_inbound_raises_not_implemented(self):
        backend = AnthropicNativeLLMBackend(MagicMock())
        responses_req = ResponsesChatRequest({"model": "x", "input": "hi"})
        with pytest.raises(NotImplementedError):
            await backend.call(ProxyContext(), responses_req)

    async def test_records_actual_model_in_ctx(self):
        client = MagicMock()
        client.messages.create = AsyncMock(return_value=MagicMock())

        backend = AnthropicNativeLLMBackend(client)
        ctx = ProxyContext()
        await backend.call(ctx, _make_request())

        assert ctx.metadata["_proxy_actual_model"] == "claude-sonnet-4-5"
