# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration models for the Latency Service usage case.

``LatencyServiceEndpoint`` describes one LLM backend monitored by the
Latency Service.  ``LatencyServiceBackendConfig`` bundles the full
backend configuration — URL of the Latency Service, the endpoint list,
and polling/retry parameters.

The ``model`` field on each endpoint doubles as the endpoint ID used by
the Latency Service's health API — mirroring the routing-by-model-name
convention the rest of the library already follows.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class LatencyServiceEndpoint(BaseModel):
    """One LLM backend registered with the Latency Service.

    The ``model`` field is the endpoint ID used by the Latency Service —
    it must be unique across the endpoint list and it is the value the
    Latency Service returns health verdicts under.  By default it is also
    the value written into ``body["model"]`` when calling the upstream;
    set ``upstream_model`` when the upstream expects a different name
    (e.g. routing the latency-service key ``"openai/gpt-5.5"`` through an
    IH gateway that expects ``"openai/openai/gpt-5.5"``).

    Attributes:
        model: Latency-service lookup key.  Must be unique across the
            endpoint list.  Also used as ``body["model"]`` unless
            ``upstream_model`` is set.
        upstream_model: Optional override for ``body["model"]`` sent to
            the upstream LLM.  Defaults to ``model`` when ``None``.
        api_key: API key for the backing LLM API.
        base_url: Base URL for the backing LLM API (include ``/v1``).
        timeout: Request timeout in seconds, forwarded to the underlying
            ``OpenAILLMClient``.  ``None`` uses the client default.
    """

    model_config = ConfigDict(frozen=True)

    model: str
    upstream_model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    timeout: float | None = None


class LatencyServiceBackendConfig(BaseModel):
    """Configuration for :class:`LatencyServiceLLMBackend`.

    Attributes:
        latency_service_url: Base URL of the Latency Service
            (e.g. ``"http://latency-service.inference-hub.svc:8080"``).
        endpoints: LLM backends to route across.  Each must have a
            unique ``model`` — this is the routing + health-lookup key.
        poll_interval_s: How often the background poller refreshes
            health from the Latency Service.  Health is cached between
            polls; the request hot path never blocks on a network call.
        poll_timeout_s: Timeout for the health API call.
        max_retries: On error, retry on a different endpoint up to this
            many times.  Dedup prevents re-selecting an endpoint that
            already failed for the same request.
        session_affinity: When ``True``, route only the first turn of a
            conversation with the latency-aware picker, then pin that
            conversation to the endpoint that served it so every later turn
            reuses it (the upstream prompt/KV cache stays warm).  A pin is
            broken only when its endpoint becomes ``DEGRADED`` or the call
            fails — locality yields to health.  Pins are per process and held
            in a bounded in-memory map; multi-worker deployments may pin the
            same conversation differently per worker.  Defaults to ``False``
            (unchanged per-turn latency routing).
        affinity_max_sessions: Maximum number of pinned conversations kept in
            the in-memory affinity map.  Least-recently-used pins are evicted
            past this cap so a long-running server's memory stays bounded.
            Ignored when ``session_affinity`` is ``False``.
        enable_stats: When ``True`` (default), the factory wires a
            :class:`StatsRequestProcessor` + :class:`StatsResponseProcessor`
            pair sharing one :class:`StatsAccumulator` and wraps the
            backend in :class:`StatsLlmBackend`, so the chain contributes
            ``GET /metrics``, ``GET /v1/stats``, and the legacy
            ``GET /v1/routing/stats`` aliases via the standard
            ``get_endpoint()`` mechanism in :func:`build_switchyard_app`.
    """

    latency_service_url: str = ""
    endpoints: list[LatencyServiceEndpoint] = Field(default_factory=list)
    poll_interval_s: float = 10.0
    poll_timeout_s: float = 5.0
    max_retries: int = 2
    session_affinity: bool = False
    # ``ge=0`` rejects negative caps at construction — a negative cap would make
    # the LRU eviction loop in ``_affinity_put`` pop past an empty map (KeyError).
    affinity_max_sessions: int = Field(default=10_000, ge=0)
    enable_stats: bool = True
