"""OpenAI Chat Completions LLM backend."""

from __future__ import annotations

import logging

from openai import AsyncStream

from nemo_switchyard.chat_request.base import ChatRequest
from nemo_switchyard.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.chat_response.base import ChatResponse
from nemo_switchyard.chat_response.openai_chat import (
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)
from nemo_switchyard.core.llm_client import OpenAILLMClient
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.infra.roles import LLMBackend

log = logging.getLogger(__name__)


class OpenAILLMBackend(LLMBackend):
    """Backend that calls an OpenAI-compatible Chat Completions API.

    Wraps the existing ``OpenAILLMClient`` and returns strongly typed
    ``ChatResponse`` subclasses.  For now, expects the request to
    already be an ``OpenAIChatRequest`` — translation engine integration
    comes in a later phase.
    """

    def __init__(self, client: OpenAILLMClient) -> None:
        self._client = client

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        if not isinstance(request, OpenAIChatRequest):
            raise TypeError(
                f"OpenAILLMBackend expects OpenAIChatRequest, got {type(request).__name__}. "
                "Translation engine integration is not yet implemented."
            )

        model = request.body.get("model", "<unknown>")
        ctx.metadata["_proxy_actual_model"] = model
        log.debug("OpenAILLMBackend: model=%s, stream=%s", model, request.body.get("stream"))

        result = await self._client.acompletion(**request.body)

        if isinstance(result, AsyncStream):
            return StreamingChatResponse(ResponseStream(result))
        return CompletionChatResponse(result)
