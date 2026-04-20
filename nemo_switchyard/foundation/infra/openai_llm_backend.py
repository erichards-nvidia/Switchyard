"""OpenAI Chat Completions LLM backend."""

from __future__ import annotations

import logging

from openai import AsyncStream

from nemo_switchyard.core.llm_client import OpenAILLMClient
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.base import ChatRequest, ChatRequestType
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_response.base import ChatResponse
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from nemo_switchyard.foundation.infra.roles import LLMBackend
from nemo_switchyard.foundation.translation.request_engine import ChatRequestTranslationEngine

log = logging.getLogger(__name__)


class OpenAILLMBackend(LLMBackend):
    """Backend that calls an OpenAI-compatible Chat Completions API.

    Wraps the existing ``OpenAILLMClient`` and returns strongly typed
    ``ChatResponse`` subclasses.  Automatically translates non-OpenAI
    requests to Chat Completions format via ``ChatRequestTranslationEngine``.
    """

    def __init__(self, client: OpenAILLMClient) -> None:
        self._client = client

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.OPENAI_CHAT]

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        normalized = ChatRequestTranslationEngine.to_any_of(
            request, self.supported_request_types,
        )
        assert isinstance(normalized, OpenAIChatRequest)  # noqa: S101
        openai_request = normalized

        model = openai_request.body.get("model", "<unknown>")
        ctx.metadata["_proxy_actual_model"] = model
        log.debug(
            "OpenAILLMBackend: model=%s, stream=%s",
            model, openai_request.body.get("stream"),
        )

        result = await self._client.acompletion(**openai_request.body)

        if isinstance(result, AsyncStream):
            return StreamingChatResponse(ResponseStream(result))
        return CompletionChatResponse(result)
