"""Response processor that records per-model token usage + total latency.

Paired with :class:`StatsRequestProcessor` (chain-start stamp) and
:class:`StatsLLMBackend` (backend-call latency + success / error). All
three share a single :class:`StatsAccumulator`.

This processor is the one that exposes the shared accumulator over HTTP
via :meth:`get_endpoint`.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from nemo_switchyard.core.proxy_context import CTX_PROXY_ACTUAL_MODEL, ProxyContext
from nemo_switchyard.foundation.chat_response.base import ChatResponse
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
    StreamingChatResponse,
)
from nemo_switchyard.foundation.infra.backends.stats_llm_backend import STATS_BACKEND_LATENCY_MS_KEY
from nemo_switchyard.foundation.infra.endpoints.stats_endpoint import StatsEndpoint
from nemo_switchyard.foundation.infra.processors.stats_request_processor import STATS_STARTED_AT_KEY
from nemo_switchyard.foundation.infra.roles import ResponseProcessor
from nemo_switchyard.foundation.infra.stats_accumulator import StatsAccumulator

log = logging.getLogger(__name__)


class StatsResponseProcessor(ResponseProcessor):
    """Record token usage + end-to-end latency + routing overhead.

    Works with both :class:`CompletionChatResponse` (records immediately)
    and :class:`StreamingChatResponse` (attaches a lazy tap that fires on
    the final chunk with usage).

    Latency math::

        total_latency_ms   = now - _stats_started_at (stamped by StatsRequestProcessor)
        backend_latency_ms = (stamped by StatsLLMBackend)
        routing_overhead_ms = total_latency_ms - backend_latency_ms

    Backend-call success / error counters are owned by
    :class:`StatsLLMBackend`; this processor only adds token + timing data.
    """

    def __init__(self, accumulator: StatsAccumulator) -> None:
        self._accumulator = accumulator

    def get_endpoint(self) -> StatsEndpoint:
        """Contribute the ``/v1/stats`` endpoint to the server.

        ``NemoSwitchyardServer`` auto-registers this via ``iter_components``.
        """
        return StatsEndpoint(self._accumulator)

    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        started_at = ctx.metadata.get(STATS_STARTED_AT_KEY)
        backend_latency_ms = ctx.metadata.get(STATS_BACKEND_LATENCY_MS_KEY)
        model = ctx.metadata.get(CTX_PROXY_ACTUAL_MODEL, "<unknown>")
        tier = ctx.metadata.get("_random_routing_tier")

        if isinstance(response, CompletionChatResponse):
            await _record(
                self._accumulator,
                model=model,
                usage=getattr(response.body, "usage", None),
                started_at=started_at,
                backend_latency_ms=backend_latency_ms,
                tier=tier,
            )
            return response

        if isinstance(response, StreamingChatResponse):
            # Streaming: usage only arrives on the final chunk (requires the
            # client to set stream_options.include_usage=True). Record via a
            # tap so we don't buffer the stream ourselves.
            acc = self._accumulator

            async def _tap(chunk: Any) -> None:
                usage = getattr(chunk, "usage", None)
                if usage is None:
                    return
                await _record(
                    acc, model=model, usage=usage,
                    started_at=started_at,
                    backend_latency_ms=backend_latency_ms,
                    tier=tier,
                )

            response.stream.tap(_tap)
            return response

        # Unrecognized response type — no-op on token side (backend still
        # recorded call success / latency via StatsLLMBackend).
        return response


async def _record(
    acc: StatsAccumulator,
    *,
    model: str,
    usage: Any,
    started_at: float | None,
    backend_latency_ms: float | None,
    tier: str | None = None,
) -> None:
    """Pull token fields off an OpenAI-shaped ``usage`` and record everything."""
    prompt = getattr(usage, "prompt_tokens", 0) or 0 if usage is not None else 0
    completion = getattr(usage, "completion_tokens", 0) or 0 if usage is not None else 0
    cached = 0
    cache_creation = 0
    reasoning = 0
    if usage is not None:
        ptd = getattr(usage, "prompt_tokens_details", None)
        if ptd is not None:
            cached = getattr(ptd, "cached_tokens", 0) or 0
            cache_creation = getattr(ptd, "cache_creation_tokens", 0) or 0
        ctd = getattr(usage, "completion_tokens_details", None)
        if ctd is not None:
            reasoning = getattr(ctd, "reasoning_tokens", 0) or 0

    total_latency_ms = (
        (time.perf_counter() - started_at) * 1000 if started_at is not None else None
    )
    overhead_ms = None
    if total_latency_ms is not None and backend_latency_ms is not None:
        # Clamp to zero — overhead can round slightly negative due to perf_counter()
        # resolution when the backend dominates the total.
        overhead_ms = max(0.0, total_latency_ms - backend_latency_ms)

    await acc.record_usage(
        model=model,
        prompt_tokens=prompt,
        completion_tokens=completion,
        cached_tokens=cached,
        cache_creation_tokens=cache_creation,
        reasoning_tokens=reasoning,
        total_latency_ms=total_latency_ms,
        routing_overhead_ms=overhead_ms,
        tier=tier,
    )
