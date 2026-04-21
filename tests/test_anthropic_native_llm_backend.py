"""Tests for :class:`AnthropicNativeLLMBackend`.

The backend is a thin wrapper around ``AsyncAnthropic.messages.create``
— tests mock the SDK client and assert the wrapping / dispatch logic.
Streaming-vs-non-streaming dispatch hinges on whether the SDK returns
``AsyncStream`` or ``Message``, so the mocks return objects of the
right type.
"""

from __future__ import annotations

import functools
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


async def _fake_sdk_create(
    *,
    max_tokens,
    messages,
    model,
    stream=None,
    system=None,
    temperature=None,
    tools=None,
    tool_choice=None,
    extra_body=None,
):
    """Stand-in for ``AsyncMessages.create`` with a realistic signature.

    The backend inspects ``create``'s parameters at init time to decide
    which body keys to forward as kwargs vs bundle into ``extra_body``.
    ``inspect.signature`` on a bare ``AsyncMock`` returns ``(*args, **kwargs)``,
    which would make every field look "known" and defeat the split.
    Wrapping with ``functools.wraps(_fake_sdk_create)`` gives the mock
    the real signature while still recording calls.
    """


def _make_client(return_value=None):
    """Build a client mock whose ``messages.create`` has a realistic signature.

    Uses ``functools.wraps`` to preserve the signature of
    :func:`_fake_sdk_create` so ``inspect.signature`` inside the backend
    sees realistic SDK kwargs. The underlying ``AsyncMock`` records
    calls for later assertions via ``call_args``.
    """
    spy = AsyncMock(
        return_value=return_value if return_value is not None else MagicMock(),
    )

    @functools.wraps(_fake_sdk_create)
    async def wrapped(**kwargs):
        return await spy(**kwargs)

    client = MagicMock()
    client.messages.create = wrapped
    client.messages.create.spy = spy  # expose for .call_args
    return client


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
        client = _make_client(return_value=fake_msg)

        backend = AnthropicNativeLLMBackend(client)
        result = await backend.call(ProxyContext(), _make_request(stream=False))

        assert isinstance(result, AnthropicChatResponse)
        assert result.body is fake_msg
        client.messages.create.spy.assert_awaited_once()

    async def test_streaming_returns_anthropic_streaming_chat_response(self):
        # Backend dispatches on the request's ``stream`` flag (not the
        # SDK's return type), so a plain MagicMock is enough — no need
        # to fake an AsyncStream instance.
        client = _make_client()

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
        backend = AnthropicNativeLLMBackend(_make_client())
        assert backend.supported_request_types == [ChatRequestType.ANTHROPIC]

    async def test_responses_inbound_raises_not_implemented(self):
        backend = AnthropicNativeLLMBackend(_make_client())
        responses_req = ResponsesChatRequest({"model": "x", "input": "hi"})
        with pytest.raises(NotImplementedError):
            await backend.call(ProxyContext(), responses_req)

    async def test_records_actual_model_in_ctx(self):
        client = _make_client()

        backend = AnthropicNativeLLMBackend(client)
        ctx = ProxyContext()
        await backend.call(ctx, _make_request())

        assert ctx.metadata["_proxy_actual_model"] == "claude-sonnet-4-5"

    async def test_unknown_body_fields_routed_through_extra_body(self):
        """Fields Claude Code sends that aren't in the installed SDK's
        ``messages.create`` signature (``context_management``, new beta
        fields, etc.) must land in ``extra_body`` — the SDK raises
        ``TypeError`` on unknown kwargs at runtime.
        """
        client = _make_client()
        backend = AnthropicNativeLLMBackend(client)

        req = AnthropicChatRequest({
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            # Known to the fake SDK signature — should stay as kwargs:
            "temperature": 0.7,
            # Unknown — should be bundled into extra_body:
            "context_management": {"strategy": "auto"},
            "future_beta_field": "x",
        })
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        # Known fields came through directly.
        assert call_kwargs["model"] == "claude-sonnet-4-5"
        assert call_kwargs["temperature"] == 0.7
        # Unknown fields bundled into extra_body.
        assert call_kwargs["extra_body"] == {
            "context_management": {"strategy": "auto"},
            "future_beta_field": "x",
        }
        # Unknown fields must NOT also appear as top-level kwargs
        # (that's what triggers the TypeError in real usage).
        assert "context_management" not in call_kwargs
        assert "future_beta_field" not in call_kwargs

    async def test_caller_supplied_extra_body_is_preserved(self):
        """If the request body already carries ``extra_body`` (e.g. a
        sophisticated caller pre-bundled some fields), merge rather than
        overwrite.
        """
        client = _make_client()
        backend = AnthropicNativeLLMBackend(client)

        req = AnthropicChatRequest({
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "extra_body": {"caller_field": "caller_value"},
            "context_management": {"strategy": "auto"},
        })
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        assert call_kwargs["extra_body"] == {
            "caller_field": "caller_value",
            "context_management": {"strategy": "auto"},
        }
