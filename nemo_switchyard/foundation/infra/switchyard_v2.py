"""SwitchyardV2 — the V2 chain executor.

Enforces the chain shape::

    [RequestProcessor*] → LLMBackend → [ResponseProcessor*] → ResponseTranslator

Runs the chain end-to-end for a single request.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import ClassVar

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.base import ChatRequest
from nemo_switchyard.foundation.infra.request_pipeline import RequestPipeline
from nemo_switchyard.foundation.infra.response_pipeline import ResponsePipeline
from nemo_switchyard.foundation.infra.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
    TranslatedResponse,
)

log = logging.getLogger(__name__)


class SwitchyardV2:
    """V2 chain executor.

    Accepts a list of request processors, exactly one backend, an
    optional list of response processors, and exactly one translator.
    Validates the shape at construction time — misconfigured chains
    fail fast, not at request time.
    """

    #: Name of the attribute ``NemoSwitchyardServer`` stashes this instance
    #: onto via ``app.state``.  V2 endpoint handlers read it back as
    #: ``request.app.state.switchyard_v2``.
    state_key: ClassVar[str] = "switchyard_v2"

    def __init__(
        self,
        *,
        request_processors: Iterable[RequestProcessor] | None = None,
        backend: LLMBackend,
        response_processors: Iterable[ResponseProcessor] | None = None,
        translator: ResponseTranslator,
    ) -> None:
        self._request_pipeline = RequestPipeline(request_processors)
        self._backend = backend
        self._response_pipeline = ResponsePipeline(response_processors)
        self._translator = translator

    def iter_components(
        self,
    ) -> list[RequestProcessor | LLMBackend | ResponseProcessor | ResponseTranslator]:
        """Return all chain components in execution order.

        ``NemoSwitchyardServer`` iterates this list to:

        - call ``component.shutdown()`` during app teardown (if defined)
        - collect ``component.get_endpoint()`` contributions during setup
          (if defined)

        V2's components are heterogeneous: request processors, the single
        backend, response processors, and the terminal translator.
        """
        return [
            *self._request_pipeline.iter_processors(),
            self._backend,
            *self._response_pipeline.iter_processors(),
            self._translator,
        ]

    async def call(self, request: ChatRequest) -> TranslatedResponse:
        """Run the full chain for a single request.

        Creates a fresh ``ProxyContext``, runs request processors,
        calls the backend, runs response processors, then translates
        the response to the client's expected format.
        """
        ctx = ProxyContext()

        request = await self._request_pipeline.process(ctx, request)

        response = await self._backend.call(ctx, request)

        response = await self._response_pipeline.process(ctx, response)

        return await self._translator.translate(ctx, request, response)
