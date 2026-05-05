# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :class:`AnthropicNativeLLMBackend`.

The backend is a thin wrapper around ``AsyncAnthropic.messages.create``
— tests mock the SDK client and assert the wrapping / dispatch logic.
Streaming-vs-non-streaming dispatch hinges on whether the SDK returns
``AsyncStream`` or ``Message``, so the mocks return objects of the
right type.
"""

from __future__ import annotations

import functools
import inspect
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from anthropic import BadRequestError

from switchyard.lib.backends.anthropic_native_llm_backend import (
    AnthropicNativeLLMBackend,
)
from switchyard.lib.chat_request.anthropic import AnthropicChatRequest
from switchyard.lib.chat_request.base import ChatRequestType
from switchyard.lib.chat_request.openai_responses import ResponsesChatRequest
from switchyard.lib.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicStreamingChatResponse,
)
from switchyard.lib.proxy_context import ProxyContext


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


def _make_bad_request_error(message: str, body: object | None = None) -> BadRequestError:
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://example.test/v1/messages"),
    )
    return BadRequestError(message, response=response, body=body)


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
        ``messages.create`` signature (new beta fields, etc.) must
        land in ``extra_body`` — the SDK raises ``TypeError`` on
        unknown kwargs at runtime.

        ``context_management`` would historically be the canonical
        example here, but it's now stripped unconditionally for
        Bedrock compatibility (see
        :attr:`AnthropicNativeLLMBackend._STRIPPED_REQUEST_FIELDS`),
        so we use a generic future-beta-field for the extra_body
        routing test.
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
            "future_beta_field": "x",
        })
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        # Known fields came through directly.
        assert call_kwargs["model"] == "claude-sonnet-4-5"
        assert call_kwargs["temperature"] == 0.7
        # Unknown fields bundled into extra_body.
        assert call_kwargs["extra_body"] == {"future_beta_field": "x"}
        # Unknown fields must NOT also appear as top-level kwargs
        # (that's what triggers the TypeError in real usage).
        assert "future_beta_field" not in call_kwargs

    async def test_context_management_is_stripped_for_bedrock_compat(self):
        """``context_management`` is unconditionally stripped before
        the SDK call.

        Bedrock's Opus deployment rejects this Anthropic-native field
        with ``"context_management: Extra inputs are not permitted"``
        — observed during a Claude Code 2.1.119 smoke test against
        ``aws/anthropic/bedrock-claude-opus-4-7``.  We don't know at
        backend-construction time whether the upstream is Bedrock or
        native, so we strip on every call.
        """
        client = _make_client()
        backend = AnthropicNativeLLMBackend(client)

        req = AnthropicChatRequest({
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "context_management": {"strategy": "auto"},
        })
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        # Stripped from direct kwargs.
        assert "context_management" not in call_kwargs
        # And not silently shuttled through extra_body either —
        # ``extra_body`` should be absent (no other unknowns).
        assert "extra_body" not in call_kwargs

    async def test_invalid_tool_use_ids_are_sanitized_before_native_call(self):
        """OpenAI-compatible tool IDs can contain characters Anthropic rejects.

        Claude Code replays prior ``tool_use`` blocks in request history; if a
        previous OpenAI-format backend emitted an invalid ID, the Anthropic
        native route must normalize it and the matching tool result together.
        """
        client = _make_client()
        backend = AnthropicNativeLLMBackend(client)
        invalid_id = "call.bad:id/with space"
        messages = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": invalid_id,
                        "name": "search",
                        "input": {"q": "x"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": invalid_id,
                        "content": "ok",
                    },
                ],
            },
        ]
        req = AnthropicChatRequest({
            "model": "claude-sonnet-4-5",
            "messages": messages,
            "max_tokens": 100,
        })

        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        sent_messages = call_kwargs["messages"]
        sanitized_id = "call_bad_id_with_space"
        assert sent_messages[0]["content"][0]["id"] == sanitized_id
        assert sent_messages[1]["content"][0]["tool_use_id"] == sanitized_id
        assert messages[0]["content"][0]["id"] == invalid_id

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
            "future_beta_field": "x",
        })
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        assert call_kwargs["extra_body"] == {
            "caller_field": "caller_value",
            "future_beta_field": "x",
        }


# ---------------------------------------------------------------------------
# AnthropicNativeLLMBackend tuning (LLMBackendTuning application)
# ---------------------------------------------------------------------------


def _request_with(**body_overrides) -> AnthropicChatRequest:
    body: dict = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10000,
    }
    body.update(body_overrides)
    return AnthropicChatRequest(body)  # type: ignore[arg-type]


class TestAnthropicNativeLLMBackendTuning:
    """Exercises ``_apply_tuning`` on the Anthropic-native backend path.

    Each test patches the SDK client so the backend returns without
    actually POSTing.  Then we read back the kwargs the backend
    forwarded to ``messages.create`` via the recording spy.
    """

    async def test_reasoning_effort_always_stripped_regardless_of_tuning(self):
        """``reasoning_effort`` is OpenAI-only and must never reach
        the Anthropic SDK, even with a passthrough tuning."""
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        client = _make_client()
        backend = AnthropicNativeLLMBackend(client, tuning=LLMBackendTuning())

        req = _request_with(reasoning_effort="high")  # OpenAI-only key
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        # Should not appear as a top-level kwarg nor inside extra_body.
        assert "reasoning_effort" not in call_kwargs
        assert "reasoning_effort" not in call_kwargs.get("extra_body", {})

    async def test_passthrough_leaves_client_thinking_untouched(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        client = _make_client()
        backend = AnthropicNativeLLMBackend(
            client,
            tuning=LLMBackendTuning(reasoning_effort=None),
        )

        req = _request_with(
            thinking={"type": "enabled", "budget_tokens": 500},
        )
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        # ``thinking`` is not in _sdk_known_kwargs for the fake
        # signature, so it travels via extra_body — but the value
        # must be what the client sent.
        thinking_value = call_kwargs.get("thinking") or call_kwargs.get(
            "extra_body", {},
        ).get("thinking")
        assert thinking_value == {"type": "enabled", "budget_tokens": 500}

    async def test_disabled_sets_thinking_type_disabled(self):
        """DISABLED is the explicit opt-out; maps to Anthropic's native
        ``thinking.type = "disabled"``."""
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = _make_client()
        backend = AnthropicNativeLLMBackend(
            client,
            tuning=LLMBackendTuning(
                reasoning_effort=ReasoningEffort.DISABLED,
            ),
        )
        # Client body happened to specify a thinking block — we must
        # overwrite with the disabled sentinel, not silently merge.
        req = _request_with(
            thinking={"type": "enabled", "budget_tokens": 8000},
        )
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        thinking_value = call_kwargs.get("thinking") or call_kwargs.get(
            "extra_body", {},
        ).get("thinking")
        assert thinking_value == {"type": "disabled"}

    @pytest.mark.parametrize(
        "effort,expected_effort_value",
        [
            ("LOW", "low"),
            ("MEDIUM", "medium"),
            ("HIGH", "high"),
            ("XHIGH", "xhigh"),
            ("MAX", "max"),
        ],
    )
    async def test_force_levels_emit_adaptive_plus_output_config_effort(
        self, effort: str, expected_effort_value: str,
    ):
        """All five non-DISABLED levels must emit the modern Anthropic
        wire shape: ``thinking: {type: adaptive}`` +
        ``output_config: {effort: <value>}``."""
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = _make_client()
        backend = AnthropicNativeLLMBackend(
            client,
            tuning=LLMBackendTuning(
                reasoning_effort=ReasoningEffort[effort],
            ),
        )

        req = _request_with()  # no thinking on the client body
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs

        thinking_value = call_kwargs.get("thinking") or call_kwargs.get(
            "extra_body", {},
        ).get("thinking")
        assert thinking_value == {"type": "adaptive"}

        output_config = call_kwargs.get("output_config") or call_kwargs.get(
            "extra_body", {},
        ).get("output_config")
        assert output_config == {"effort": expected_effort_value}

    async def test_preserves_caller_output_config_siblings(self):
        """If the caller pre-filled ``output_config`` with other keys,
        we merge ``effort`` in rather than clobbering the dict."""
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = _make_client()
        backend = AnthropicNativeLLMBackend(
            client,
            tuning=LLMBackendTuning(
                reasoning_effort=ReasoningEffort.MEDIUM,
            ),
        )

        req = _request_with(
            output_config={"some_other_knob": "value", "effort": "low"},
        )
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        output_config = call_kwargs.get("output_config") or call_kwargs.get(
            "extra_body", {},
        ).get("output_config")
        # Sibling key preserved; effort overridden by the tuning.
        assert output_config == {
            "some_other_knob": "value",
            "effort": "medium",
        }

    async def test_adaptive_thinking_rejection_recommends_reconfiguration(self):
        """Older Claude models can reject adaptive thinking. The backend
        should surface the configuration fix instead of silently changing
        the request."""
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = _make_client()
        client.messages.create.spy.side_effect = _make_bad_request_error(
            "Bad request",
            body={
                "error": {
                    "message": "adaptive thinking is not supported on this model",
                },
            },
        )
        backend = AnthropicNativeLLMBackend(
            client,
            tuning=LLMBackendTuning(reasoning_effort=ReasoningEffort.HIGH),
        )

        with pytest.raises(ValueError) as exc_info:
            await backend.call(
                ProxyContext(),
                _request_with(
                    output_config={"some_other_knob": "value"},
                ),
            )

        assert client.messages.create.spy.call_count == 1
        first_kwargs = client.messages.create.spy.call_args_list[0].kwargs
        assert (
            first_kwargs.get("thinking")
            or first_kwargs.get("extra_body", {}).get("thinking")
        ) == {"type": "adaptive"}
        message = str(exc_info.value)
        assert "reconfigure this llm" in message.lower()
        assert "--claude-reasoning-effort none" in message
        assert "--weak-reasoning-effort none" in message

    async def test_unrelated_bad_request_is_preserved(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        client = _make_client()
        client.messages.create.spy.side_effect = _make_bad_request_error(
            "Bad request",
            body={"error": {"message": "model does not exist"}},
        )
        backend = AnthropicNativeLLMBackend(
            client,
            tuning=LLMBackendTuning(reasoning_effort=ReasoningEffort.HIGH),
        )

        with pytest.raises(BadRequestError):
            await backend.call(ProxyContext(), _request_with())

        assert client.messages.create.spy.call_count == 1

    async def test_max_output_tokens_injected_when_client_omits(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        client = _make_client()
        backend = AnthropicNativeLLMBackend(
            client,
            tuning=LLMBackendTuning(max_output_tokens=32000),
        )

        # Client omits max_tokens (would be a 400 from Anthropic
        # without the safety net).
        req = AnthropicChatRequest({
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "hi"}],
        })  # type: ignore[typeddict-item]
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        assert call_kwargs["max_tokens"] == 32000

    async def test_client_max_tokens_wins_over_tuning(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        client = _make_client()
        backend = AnthropicNativeLLMBackend(
            client,
            tuning=LLMBackendTuning(max_output_tokens=32000),
        )

        req = _request_with(max_tokens=500)
        await backend.call(ProxyContext(), req)

        call_kwargs = client.messages.create.spy.call_args.kwargs
        assert call_kwargs["max_tokens"] == 500


# ---------------------------------------------------------------------------
# inspect.signature robustness
# ---------------------------------------------------------------------------


class _RequiredKwargMessages:
    """messages.create fake that enforces Anthropic's required kwargs."""

    def __init__(self) -> None:
        self.call_kwargs: dict[str, object] | None = None

    async def create(
        self,
        *,
        max_tokens: int,
        messages: list[dict[str, object]],
        model: str,
        stream: bool | None = None,
        system: object | None = None,
        temperature: float | None = None,
        tools: object | None = None,
        tool_choice: object | None = None,
        extra_body: dict[str, object] | None = None,
        extra_headers: object | None = None,
        extra_query: object | None = None,
        timeout: float | None = None,
    ) -> MagicMock:
        self.call_kwargs = {
            "max_tokens": max_tokens,
            "messages": messages,
            "model": model,
            "stream": stream,
            "system": system,
            "temperature": temperature,
            "tools": tools,
            "tool_choice": tool_choice,
            "extra_body": extra_body,
            "extra_headers": extra_headers,
            "extra_query": extra_query,
            "timeout": timeout,
        }
        return MagicMock()


class TestAnthropicNativeLLMBackendInitRobustness:
    def test_init_does_not_crash_when_signature_raises_type_error(self) -> None:
        """inspect.signature also raises TypeError for some built-in wrappers."""
        client = MagicMock()
        with patch.object(
            inspect, "signature", side_effect=TypeError("unsupported callable"),
        ):
            backend = AnthropicNativeLLMBackend(client)

        assert "model" in backend._sdk_known_kwargs
        assert "messages" in backend._sdk_known_kwargs
        assert "max_tokens" in backend._sdk_known_kwargs

    async def test_signature_failure_fallback_preserves_required_call_kwargs(self) -> None:
        """Fallback must keep SDK-required kwargs out of ``extra_body``.

        If the fallback allowlist is empty, ``_split_kwargs`` routes
        ``model``, ``messages``, and ``max_tokens`` into ``extra_body`` and
        this fake ``messages.create`` raises TypeError before any request can
        be constructed.
        """
        messages = _RequiredKwargMessages()
        client = MagicMock()
        client.messages.create = messages.create
        with patch.object(
            inspect, "signature", side_effect=ValueError("callable not supported"),
        ):
            backend = AnthropicNativeLLMBackend(client)

        await backend.call(
            ProxyContext(),
            _request_with(
                model="claude-opus-4-7",
                max_tokens=123,
                stream=False,
                future_beta_field={"enabled": True},
                extra_body={"caller_extra": "kept"},
            ),
        )

        assert messages.call_kwargs is not None
        assert messages.call_kwargs["model"] == "claude-opus-4-7"
        assert messages.call_kwargs["max_tokens"] == 123
        assert messages.call_kwargs["messages"] == [{"role": "user", "content": "hi"}]
        assert messages.call_kwargs["timeout"] == 3600.0
        assert messages.call_kwargs["extra_body"] == {
            "caller_extra": "kept",
            "future_beta_field": {"enabled": True},
        }
