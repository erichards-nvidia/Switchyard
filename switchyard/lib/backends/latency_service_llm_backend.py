# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``LLMBackend`` that routes across many endpoints by Latency Service verdicts.

This is the usage case for Inference Hub deployments where a central
Latency Service owns heartbeat probing and statistical profiling.  The
backend holds a pool of ``OpenAILLMClient`` instances keyed by model ID,
reads health verdicts from a locally-cached map maintained by a
:class:`HealthPoller` daemon thread, and picks a healthy endpoint on
every request.

Chain integration::

    [RequestProcessor*] → LatencyServiceLLMBackend → [ResponseProcessor*] → TranslationEngine

Request-format translation (Anthropic / Responses → OpenAI Chat) is
delegated to :class:`switchyard_rust.translation.TranslationEngine`, mirroring
:class:`OpenAiNativeBackend`.  Non-OpenAI inbound formats therefore flow
through transparently.
"""

from __future__ import annotations

import logging
import random
import threading
from typing import TYPE_CHECKING

from openai import AsyncStream

from switchyard.lib.backends.health_poller import (
    EndpointHealth,
    EndpointHealthStatus,
    HealthPoller,
)
from switchyard.lib.chat_response.openai_chat import ResponseStream
from switchyard.lib.config.latency_service_backend_config import (
    LatencyServiceBackendConfig,
)
from switchyard.lib.llm_client import OpenAILLMClient
from switchyard.lib.proxy_context import CTX_CALLER_API_KEY
from switchyard.lib.roles import LLMBackend
from switchyard_rust.core import ChatRequestType, ChatResponse, request_type_matches
from switchyard_rust.translation import TranslationEngine

if TYPE_CHECKING:
    from switchyard.lib.proxy_context import ProxyContext
    from switchyard_rust.core import ChatRequest

log = logging.getLogger(__name__)


class LatencyServiceLLMBackend(LLMBackend):
    """Routes to healthy endpoints based on Latency Service health verdicts.

    On construction, builds a pool of ``OpenAILLMClient`` instances
    (one per configured endpoint, keyed by ``model``) and starts a
    :class:`HealthPoller` daemon thread that refreshes the in-memory
    health cache every ``poll_interval_s`` seconds.

    On each ``call()``:

    1. Convert the request to OpenAI Chat format via
       :class:`switchyard_rust.translation.TranslationEngine`.
    2. Pick an endpoint from the health cache — ``HEALTHY`` preferred,
       then ``UNKNOWN``, then ``DEGRADED``.  Within the chosen tier,
       selection is weighted by inverse ``last_latency_ms`` when every
       candidate has a known sample; otherwise it falls back to uniform
       random.
    3. Override the body's ``model`` with the selected endpoint ID.
    4. Call ``OpenAILLMClient.acompletion``.  On error, retry with a
       different endpoint (dedup prevents re-selecting the same one
       within a single request).
    5. Wrap the response into a Rust-owned ``ChatResponse``.
    """

    def __init__(self, config: LatencyServiceBackendConfig) -> None:
        if not config.endpoints:
            raise ValueError("At least one endpoint must be configured")

        self._config = config
        self._translation = TranslationEngine()
        self._clients: dict[str, OpenAILLMClient] = {}
        self._upstream_models: dict[str, str] = {}
        self._health_cache: dict[str, EndpointHealth] = {}
        self._cache_lock = threading.Lock()

        for ep_cfg in config.endpoints:
            model_id = ep_cfg.model
            if not model_id:
                raise ValueError(
                    "Every endpoint must have a 'model' field — "
                    "this is the key used by the Latency Service"
                )
            if model_id in self._clients:
                raise ValueError(f"Duplicate model ID: {model_id}")

            self._clients[model_id] = OpenAILLMClient(
                api_key=ep_cfg.api_key,
                base_url=ep_cfg.base_url,
                timeout=ep_cfg.timeout,
            )
            self._upstream_models[model_id] = ep_cfg.upstream_model or model_id
            self._health_cache[model_id] = EndpointHealth(
                status=EndpointHealthStatus.UNKNOWN,
            )
            log.info(
                "LatencyServiceLLMBackend endpoint: model=%s upstream_model=%s base_url=%s",
                model_id, self._upstream_models[model_id], ep_cfg.base_url,
            )

        self._poller = HealthPoller(
            latency_service_url=config.latency_service_url,
            model_ids=list(self._clients.keys()),
            health_cache=self._health_cache,
            cache_lock=self._cache_lock,
            poll_interval_s=config.poll_interval_s,
            poll_timeout_s=config.poll_timeout_s,
        )
        self._poller.start()

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        """All inner clients speak OpenAI Chat Completions today."""
        return [ChatRequestType.OPENAI_CHAT]

    # -- Endpoint selection (reads from cache, never blocks on network) -----

    def _select_endpoint(self) -> str:
        """Pick a model ID.

        Tier priority is HEALTHY > UNKNOWN > DEGRADED.  Within the chosen
        tier, selection is **inverse-latency weighted** when every candidate
        has a known ``last_latency_ms`` — endpoints that the Latency Service
        most recently saw as faster receive proportionally more traffic.
        If any candidate's latency is unknown, the picker falls back to
        uniform random for that tier; this keeps behaviour predictable while
        the poller is warming up or when the upstream reports nulls.
        """
        with self._cache_lock:
            snapshot = dict(self._health_cache)

        by_health: dict[EndpointHealthStatus, list[str]] = {
            h: [] for h in EndpointHealthStatus
        }
        for mid, hp in snapshot.items():
            by_health[hp.status].append(mid)

        for tier in (
            EndpointHealthStatus.HEALTHY,
            EndpointHealthStatus.UNKNOWN,
            EndpointHealthStatus.DEGRADED,
        ):
            if by_health[tier]:
                return self._pick_by_latency(by_health[tier], snapshot)

        return random.choice(list(self._clients.keys()))

    @staticmethod
    def _pick_by_latency(
        candidates: list[str],
        snapshot: dict[str, EndpointHealth],
    ) -> str:
        """Inverse-latency weighted random pick across ``candidates``.

        Returns a uniform random pick when only one candidate exists, when
        any candidate's ``last_latency_ms`` is unknown, or when any sample
        is non-positive (treated as bogus — the Latency Service should
        never report 0 or negative, but be defensive).
        """
        if len(candidates) == 1:
            return candidates[0]
        latencies = [snapshot[c].last_latency_ms for c in candidates]
        if any(lat is None or lat <= 0 for lat in latencies):
            return random.choice(candidates)
        weights = [1.0 / lat for lat in latencies]  # type: ignore[operator]
        return random.choices(candidates, weights=weights, k=1)[0]

    # -- Request processing (hot path — no Latency Service call) ------------

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        normalized = self._translation.request_to_any_of(
            request, self.supported_request_types,
        )
        if not request_type_matches(normalized, ChatRequestType.OPENAI_CHAT):
            raise TypeError(
                "LatencyServiceLLMBackend expected an OpenAI Chat request after translation"
            )
        body = dict(normalized.body)

        last_exc: Exception | None = None
        tried: set[str] = set()
        caller_api_key = ctx.metadata.get(CTX_CALLER_API_KEY)

        for attempt in range(1 + self._config.max_retries):
            model_id = self._select_endpoint()
            if model_id in tried and len(tried) < len(self._clients):
                remaining = [m for m in self._clients if m not in tried]
                model_id = random.choice(remaining)
            tried.add(model_id)

            upstream_model = self._upstream_models[model_id]
            body["model"] = upstream_model
            log.debug(
                "LatencyServiceLLMBackend: attempt=%d model=%s upstream=%s stream=%s",
                attempt + 1, model_id, upstream_model, body.get("stream"),
            )

            try:
                result = await self._clients[model_id].acompletion(
                    api_key=caller_api_key, **body,
                )
            except Exception as exc:
                log.warning(
                    "Model %s failed (attempt %d): %s",
                    model_id, attempt + 1, exc,
                )
                last_exc = exc
                continue

            ctx.metadata["_latency_service_model"] = model_id
            ctx.metadata["_proxy_actual_model"] = model_id

            if isinstance(result, AsyncStream):
                return ChatResponse.openai_stream(ResponseStream(result))
            return ChatResponse.openai_completion(result)

        raise last_exc  # type: ignore[misc]

    # -- Lifecycle ----------------------------------------------------------

    def shutdown(self) -> None:
        """Stop the background :class:`HealthPoller` daemon.

        Picked up automatically by ``NemoSwitchyardServer``'s component
        teardown hook (see ``server.py``'s lifespan context manager).
        Safe to call multiple times.
        """
        self._poller.stop()

    def is_ready(self) -> bool:
        """True once the background poller has completed at least one successful poll."""
        return self._poller.has_polled
