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

import logging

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

        # ``**body`` dispatch can't prove which create() overload it hits;
        # runtime shape matches and the SDK validates server-side.
        result = await self._client.messages.create(**body)  # type: ignore[call-overload]

        if is_stream:
            return AnthropicStreamingChatResponse(AnthropicResponseStream(result))
        return AnthropicChatResponse(result)
