# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the ``app.state`` wiring between
``build_switchyard_v2_app`` and the three V2 inbound endpoint handlers.

The bug fixed in PR #28 was that the factory wrote ``app.state.switchyard``
while every endpoint read ``app.state.switchyard_v2`` — the server started
cleanly and unit tests stayed green, but every request hit
``AttributeError`` at runtime.

These tests pin both sides of the contract against ``SwitchyardV2.state_key``
so a future rename either updates everything together or fails CI.
"""

from __future__ import annotations

import inspect

import pytest
from fastapi import FastAPI
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from switchyard.lib.chat_request.base import ChatRequest, ChatRequestType
from switchyard.lib.chat_response.base import ChatResponse
from switchyard.lib.chat_response.openai_chat import CompletionChatResponse
from switchyard.lib.endpoints.anthropic_messages_endpoint import (
    SwitchyardV2AnthropicMessagesEndpoint,
)
from switchyard.lib.endpoints.openai_chat_endpoint import (
    SwitchyardV2OpenAIChatEndpoint,
)
from switchyard.lib.endpoints.responses_endpoint import (
    SwitchyardV2ResponsesEndpoint,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import LLMBackend
from switchyard.lib.switchyard import SwitchyardV2
from switchyard.lib.translators.default_response_translator import DefaultResponseTranslator
from switchyard.server.switchyard_v2_app import build_switchyard_v2_app

_ENDPOINT_CLASSES = (
    SwitchyardV2OpenAIChatEndpoint,
    SwitchyardV2AnthropicMessagesEndpoint,
    SwitchyardV2ResponsesEndpoint,
)


class _StubBackend(LLMBackend):
    def supported_request_types(self) -> list[ChatRequestType]:
        return list(ChatRequestType)

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        completion = ChatCompletion(
            id="chatcmpl-stub",
            object="chat.completion",
            created=1700000000,
            model="stub",
            choices=[
                Choice(
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content="ok"),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
        return CompletionChatResponse(completion)


def _build_app() -> tuple[FastAPI, SwitchyardV2]:
    switchyard = SwitchyardV2(backend=_StubBackend(), translator=DefaultResponseTranslator())
    app = build_switchyard_v2_app(switchyard)
    return app, switchyard


def test_state_key_constant_is_switchyard_v2() -> None:
    """Pin the expected key. If this changes, every reader must change too."""
    assert SwitchyardV2.state_key == "switchyard_v2"


def test_factory_writes_switchyard_to_state_key_constant() -> None:
    """``build_switchyard_v2_app`` must store the instance under ``SwitchyardV2.state_key``.

    Direct regression guard for PR #28: the factory previously wrote to
    ``app.state.switchyard`` (wrong) instead of ``app.state.switchyard_v2``.
    """
    app, switchyard = _build_app()
    stored = getattr(app.state, SwitchyardV2.state_key)
    assert stored is switchyard


@pytest.mark.parametrize(
    "endpoint_cls",
    _ENDPOINT_CLASSES,
    ids=lambda c: c.__name__,
)
def test_endpoint_module_reads_state_key_constant(endpoint_cls: type) -> None:
    """Each V2 endpoint module must read from the same key the factory writes.

    Source-level check rather than a runtime assertion because the contract
    is "the literal attribute name agrees" — a runtime test still passes if
    both sides are wrong-and-matching, but the source check fails the moment
    either side drifts from ``SwitchyardV2.state_key``.
    """
    module = inspect.getmodule(endpoint_cls)
    assert module is not None
    expected = f"request.app.state.{SwitchyardV2.state_key}"
    source = inspect.getsource(module)
    assert expected in source, (
        f"{endpoint_cls.__name__} does not read from {expected!r}; "
        f"the factory and the endpoint disagree on app.state."
    )
