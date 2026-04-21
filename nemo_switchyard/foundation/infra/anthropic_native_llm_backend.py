"""V2 backend that calls `/v1/messages` directly, no format translation.

Counterpart to :class:`OpenAILLMBackend`, but for backends that speak
the Anthropic Messages API natively (e.g. `aws/anthropic/*` and
`azure/anthropic/*` models on NVIDIA Inference Hub). When the backend
accepts Anthropic-shaped requests and returns Anthropic-shaped
responses, we can skip the Anthropic↔OpenAI-Chat round-trip that
:class:`OpenAILLMBackend` applies.

Declares Anthropic as its only supported request type. Non-Anthropic
inbound (OpenAI Chat) is normalized via
``ChatRequestTranslationEngine.to_any_of`` — which already knows how
to translate OpenAI Chat → Anthropic. Responses API inbound raises
``NotImplementedError`` until someone wires that translation.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from anthropic import AsyncAnthropic

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.foundation.chat_request.base import ChatRequest, ChatRequestType
from nemo_switchyard.foundation.chat_response.anthropic import (
    AnthropicChatResponse,
    AnthropicResponseStream,
    AnthropicStreamingChatResponse,
)
from nemo_switchyard.foundation.chat_response.base import ChatResponse
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.translation.request_engine import (
    ChatRequestTranslationEngine,
)

log = logging.getLogger(__name__)


class AnthropicNativeLLMBackend(LLMBackend):
    """Backend that POSTs to an Anthropic-compatible ``/v1/messages`` endpoint.

    Normalizes inbound requests to :class:`AnthropicChatRequest` and
    calls ``AsyncAnthropic.messages.create``. Returns
    :class:`AnthropicChatResponse` (non-stream) or
    :class:`AnthropicStreamingChatResponse` (stream).
    """

    def __init__(self, client: AsyncAnthropic) -> None:
        self._client = client
        # Discover the installed SDK's accepted ``messages.create``
        # kwargs once. ``AsyncMessages.create`` does runtime kwarg
        # validation and raises ``TypeError`` for unknown fields —
        # Claude Code sends newer Anthropic fields like
        # ``context_management`` that may not yet be in the installed
        # SDK's TypedDict. Anything the SDK doesn't name we shuttle
        # through ``extra_body``, which the SDK merges into the wire
        # payload without validation.
        self._sdk_known_kwargs: frozenset[str] = frozenset(
            inspect.signature(client.messages.create).parameters.keys(),
        )

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.ANTHROPIC]

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        normalized = ChatRequestTranslationEngine.to_any_of(
            request, self.supported_request_types,
        )
        assert isinstance(normalized, AnthropicChatRequest)  # noqa: S101
        anthropic_request = normalized

        body = dict(anthropic_request.body)
        model = body.get("model", "<unknown>")
        is_stream = bool(body.get("stream"))
        ctx.metadata["_proxy_actual_model"] = model
        log.debug(
            "AnthropicNativeLLMBackend: model=%s, stream=%s", model, is_stream,
        )

        kwargs = self._split_kwargs(body)

        # ``**kwargs`` dispatch can't prove which create() overload it hits;
        # runtime shape matches and the SDK validates server-side.
        result = await self._client.messages.create(**kwargs)  # type: ignore[call-overload]

        if is_stream:
            return AnthropicStreamingChatResponse(AnthropicResponseStream(result))
        return AnthropicChatResponse(result)

    def _split_kwargs(self, body: dict[str, Any]) -> dict[str, Any]:
        """Route unknown-to-SDK fields through ``extra_body``.

        Keeps every field the SDK recognizes as a direct kwarg (so the
        SDK can validate, URL-construct, etc.). Everything else (newer
        Anthropic fields like ``context_management``, future beta
        fields, anything the installed SDK version is behind on) lands
        in ``extra_body``, which the SDK forwards to the server
        verbatim.
        """
        kwargs: dict[str, Any] = {}
        extras: dict[str, Any] = {}
        for key, value in body.items():
            if key in self._sdk_known_kwargs:
                kwargs[key] = value
            else:
                extras[key] = value
        if extras:
            # Preserve any user-supplied extra_body (unlikely from
            # Claude Code, but don't overwrite if it appears).
            existing = kwargs.get("extra_body")
            if isinstance(existing, dict):
                kwargs["extra_body"] = {**existing, **extras}
            else:
                kwargs["extra_body"] = extras
        return kwargs
