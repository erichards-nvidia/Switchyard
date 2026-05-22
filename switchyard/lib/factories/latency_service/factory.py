# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Latency Service routing :class:`MiddlewareFactory` and its config.

Production-grade routing for Inference Hub deployments where a central
Latency Service owns heartbeat probing and statistical profiling.
Rather than a monolithic strategy, the routing is implemented as a
custom :class:`LLMBackend` that owns:

- a pool of ``OpenAILLMClient`` instances keyed by model ID
- a thread-safe in-memory health cache
- a background daemon poller that refreshes the cache from the Latency Service
- endpoint-selection + retry logic on the request hot path

Request-format translation (Anthropic / Responses API → OpenAI Chat) is
delegated to :class:`TranslationEngine`, so the backend
transparently accepts any inbound format.

See ``docs/latency_service_routing_design.md`` for the full design rationale.

Importing this module registers ``LatencyServiceFactory`` under the name
``"latency_service"`` in the process-wide registry.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel

from switchyard.lib.config import (
    LatencyServiceBackendConfig,
)
from switchyard.lib.processors.stats_request_processor import (
    StatsRequestProcessor,
)
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.registry import BaseMiddlewareFactory, register
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import LLMBackend, RequestProcessor, ResponseProcessor
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard_rust.translation import TranslationEngine


class LatencyServiceFactory(BaseMiddlewareFactory[LatencyServiceBackendConfig]):
    """Builds a complete latency-service routing chain.

    Mirrors :class:`PassthroughFactory` and :class:`RandomRoutingFactory`
    with part-builders. When :attr:`LatencyServiceBackendConfig.enable_stats`
    is ``True`` (default), the factory wires a
    :class:`StatsRequestProcessor` + :class:`StatsResponseProcessor` pair
    sharing one :class:`StatsAccumulator` and wraps the health-aware
    backend in :class:`StatsLlmBackend`, so the chain contributes the
    Prometheus ``GET /metrics`` exposition and the JSON ``GET /v1/stats``
    snapshot via the standard ``get_endpoint()`` hook.
    """

    name: ClassVar[str] = "latency_service"
    config_class: ClassVar[type[BaseModel]] = LatencyServiceBackendConfig

    def __init__(
        self,
        *,
        stats_accumulator: StatsAccumulator | None = None,
    ) -> None:
        self._shared_stats_accumulator = stats_accumulator

    def validate(self, raw: Any) -> LatencyServiceBackendConfig:
        """Coerce a dict (or pre-built model) into ``LatencyServiceBackendConfig``."""
        if isinstance(raw, LatencyServiceBackendConfig):
            return raw
        if isinstance(raw, BaseModel):
            return LatencyServiceBackendConfig(**raw.model_dump())
        if isinstance(raw, dict):
            return LatencyServiceBackendConfig(**raw)
        raise TypeError(
            f"LatencyServiceFactory.validate() expected dict or "
            f"LatencyServiceBackendConfig, got {type(raw).__name__}"
        )

    def _stats_accumulator(
        self, config: LatencyServiceBackendConfig
    ) -> StatsAccumulator:
        """Return the accumulator shared by this build pass.

        The request/response processors and ``StatsLlmBackend`` must all
        point at the same accumulator so token counts, latency, and
        backend-call counters land in one bucket. Mirrors the cache
        pattern in :class:`RandomRoutingFactory` and
        :class:`PassthroughFactory`: keyed by ``id(config)`` so a
        single build pass through ``MiddlewareBundle.from_factory``
        returns the same instance to every part-builder.
        """
        if self._shared_stats_accumulator is not None:
            return self._shared_stats_accumulator
        cache: dict[int, StatsAccumulator] = self.__dict__.setdefault(
            "_accumulator_cache", {},
        )
        return cache.setdefault(id(config), StatsAccumulator())

    def build_request_pipeline(
        self, config: LatencyServiceBackendConfig
    ) -> RequestPipeline:
        """Request pipeline: start-time stamping when stats are enabled."""
        processors: list[RequestProcessor] = []
        if config.enable_stats:
            processors.append(StatsRequestProcessor())
        return RequestPipeline(processors)

    def build_response_pipeline(
        self, config: LatencyServiceBackendConfig
    ) -> ResponsePipeline:
        """Response pipeline: record per-model usage so ``/metrics`` is populated."""
        processors: list[ResponseProcessor] = []
        if config.enable_stats:
            processors.append(StatsResponseProcessor(self._stats_accumulator(config)))
        return ResponsePipeline(processors)

    def build_backend(self, config: LatencyServiceBackendConfig) -> LLMBackend:
        """Build the latency-service-aware backend.

        :class:`LatencyServiceLLMBackend` is a Python-only backend, so it
        can't be wrapped by the Rust-native :class:`StatsLlmBackend`.
        Instead, the backend records success / error / call latency
        in-place when an accumulator is provided — same accumulator the
        :class:`StatsResponseProcessor` records token usage into.
        """
        from switchyard.lib.backends import LatencyServiceLLMBackend

        accumulator = self._stats_accumulator(config) if config.enable_stats else None
        return LatencyServiceLLMBackend(config, stats_accumulator=accumulator)

    def build_translator(
        self, config: LatencyServiceBackendConfig
    ) -> TranslationEngine:
        """Use the translation engine."""
        return TranslationEngine()


register(LatencyServiceFactory())
