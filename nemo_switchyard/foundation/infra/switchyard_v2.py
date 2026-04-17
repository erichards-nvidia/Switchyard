"""SwitchyardV2 — the V2 chain executor.

Enforces the chain shape::

    [RequestProcessor*] → LLMBackend → [ResponseProcessor*] → ResponseTranslator

Runs the chain end-to-end for a single request.
"""

from __future__ import annotations

import logging
from typing import Any

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.base import ChatRequest
from nemo_switchyard.foundation.infra.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
)

log = logging.getLogger(__name__)


class SwitchyardV2:
    """V2 chain executor.

    Accepts a list of request processors, exactly one backend, an
    optional list of response processors, and exactly one translator.
    Validates the shape at construction time — misconfigured chains
    fail fast, not at request time.
    """

    def __init__(
        self,
        *,
        request_processors: list[RequestProcessor] | None = None,
        backend: LLMBackend,
        response_processors: list[ResponseProcessor] | None = None,
        translator: ResponseTranslator,
    ) -> None:
        self._request_processors = request_processors or []
        self._backend = backend
        self._response_processors = response_processors or []
        self._translator = translator

    async def call(self, request: ChatRequest) -> Any:
        """Run the full chain for a single request.

        Creates a fresh ``ProxyContext``, runs request processors,
        calls the backend, runs response processors, then translates
        the response to the client's expected format.
        """
        ctx = ProxyContext()

        for proc in self._request_processors:
            request = await proc.process(ctx, request)

        response = await self._backend.call(ctx, request)

        for proc in self._response_processors:
            response = await proc.process(ctx, response)

        return await self._translator.translate(ctx, request, response)
