"""Latency-aware routing strategy for redundant LLM backends."""

from __future__ import annotations

import enum
import logging
import random
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nemo_switchyard.config.nemo_switchyard_latency_routing_strategy_config import (
    NemoSwitchyardLatencyRoutingStrategyConfig,
)
from nemo_switchyard.core.llm_client import OpenAILLMClient
from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from nemo_switchyard.core.proxy_context import ProxyContext

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Endpoint health tracking
# ---------------------------------------------------------------------------


class EndpointHealth(enum.Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNKNOWN = "unknown"


@dataclass
class EndpointState:
    last_latency_s: float = 0.0
    last_measured_at: float = 0.0
    health: EndpointHealth = field(default=EndpointHealth.UNKNOWN)
    degraded_at: float = 0.0
    request_count: int = 0


# ---------------------------------------------------------------------------
# Streaming wrapper — records TTFB on first chunk
# ---------------------------------------------------------------------------


class LatencyMeasuringStream:
    """Wraps an async iterator to record time-to-first-byte."""

    def __init__(
        self,
        inner: AsyncIterator[Any],
        callback: Any,
        start_time: float,
    ) -> None:
        self._inner = inner
        self._callback = callback
        self._start = start_time
        self._recorded = False

    def __aiter__(self) -> LatencyMeasuringStream:
        return self

    async def __anext__(self) -> Any:
        chunk = await self._inner.__anext__()
        if not self._recorded:
            self._callback(time.perf_counter() - self._start)
            self._recorded = True
        return chunk


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


class NemoSwitchyardLatencyRoutingStrategy(NemoSwitchyardStrategy):
    """Routes requests across 1-to-N equivalent endpoints based on latency.

    Tracks per-endpoint latency, marks slow/erroring endpoints as degraded,
    and retries failed requests on a different endpoint transparently.
    """

    def __init__(self, config: NemoSwitchyardLatencyRoutingStrategyConfig) -> None:
        if not config.endpoints:
            raise ValueError("At least one endpoint must be configured")

        self._config = config
        self._clients: dict[str, OpenAILLMClient] = {}
        self._state: dict[str, EndpointState] = {}
        self._lock = threading.Lock()
        self._warmup_index = 0

        for ep_cfg in config.endpoints:
            key = ep_cfg.base_url or ""
            if key in self._clients:
                raise ValueError(f"Duplicate endpoint base_url: {key}")
            model = ep_cfg.model or config.model
            self._clients[key] = OpenAILLMClient(
                api_key=ep_cfg.api_key,
                base_url=ep_cfg.base_url,
                timeout=ep_cfg.timeout,
            )
            self._state[key] = EndpointState()
            logger.info(
                "Latency routing endpoint registered: base_url=%s model=%s",
                key, model or "<from request>",
            )

    # -- Health resolution --------------------------------------------------

    def _effective_health(self, eid: str, now: float) -> EndpointHealth:
        """Resolve the effective health of an endpoint at time *now*."""
        s = self._state[eid]
        if s.request_count < self._config.warmup_requests:
            return EndpointHealth.UNKNOWN
        if s.health == EndpointHealth.DEGRADED:
            return EndpointHealth.DEGRADED
        if (now - s.last_measured_at) > self._config.staleness_threshold_s:
            return EndpointHealth.UNKNOWN
        return s.health

    # -- Endpoint selection -------------------------------------------------

    def _select_endpoint(self) -> str:
        with self._lock:
            now = time.monotonic()

            healthy: list[str] = []
            unknown: list[str] = []
            degraded: list[str] = []

            for eid in self._state:
                h = self._effective_health(eid, now)
                if h == EndpointHealth.HEALTHY:
                    healthy.append(eid)
                elif h == EndpointHealth.UNKNOWN:
                    unknown.append(eid)
                else:
                    degraded.append(eid)

            if healthy:
                return random.choice(healthy)

            if unknown:
                never_measured = [
                    eid for eid in unknown if self._state[eid].request_count == 0
                ]
                if never_measured:
                    pick = never_measured[self._warmup_index % len(never_measured)]
                    self._warmup_index += 1
                    return pick
                return random.choice(unknown)

            for eid in degraded:
                if (now - self._state[eid].degraded_at) >= self._config.probe_interval_s:
                    return eid

            return min(degraded, key=lambda eid: self._state[eid].last_latency_s)

    # -- Latency recording --------------------------------------------------

    def _record(self, endpoint_id: str, latency_s: float) -> None:
        with self._lock:
            now = time.monotonic()
            s = self._state[endpoint_id]
            s.last_latency_s = latency_s
            s.last_measured_at = now
            s.request_count += 1

            measured = [
                st.last_latency_s
                for st in self._state.values()
                if st.request_count > 0
            ]
            best = min(measured) if measured else latency_s

            abs_bad = latency_s > self._config.degradation_threshold_s
            rel_bad = (
                latency_s > self._config.relative_factor * best if best > 0 else False
            )

            if abs_bad or rel_bad:
                s.health = EndpointHealth.DEGRADED
                s.degraded_at = now
                logger.info(
                    "Endpoint degraded: %s (latency=%.2fs, best=%.2fs)",
                    endpoint_id, latency_s, best,
                )
            else:
                s.health = EndpointHealth.HEALTHY

    def _record_error(self, endpoint_id: str) -> None:
        with self._lock:
            now = time.monotonic()
            s = self._state[endpoint_id]
            s.health = EndpointHealth.DEGRADED
            s.degraded_at = now
            logger.warning("Endpoint degraded (error): %s", endpoint_id)

    # -- Request preparation ------------------------------------------------

    def _prepare_request(self, data: dict[str, Any]) -> dict[str, Any]:
        request_data = {k: v for k, v in data.items() if not k.startswith("_proxy_")}

        if self._config.model:
            request_data["model"] = self._config.model

        if not request_data.get("model"):
            raise ValueError(
                "No model specified. Either configure a model in the strategy config "
                "or ensure the incoming request includes a 'model' field."
            )

        return request_data

    # -- Main processing (async) --------------------------------------------

    async def aprocess(self, ctx: ProxyContext, data: Any) -> Any:
        request_data = self._prepare_request(data)
        is_streaming = request_data.get("stream", False)
        last_exc: Exception | None = None

        for _attempt in range(1 + self._config.max_retries):
            endpoint_id = self._select_endpoint()
            client = self._clients[endpoint_id]

            start = time.perf_counter()
            try:
                response = await client.acompletion(**request_data)
            except Exception as exc:
                logger.warning(
                    "Endpoint %s failed (attempt %d): %s: %s",
                    endpoint_id, _attempt + 1, type(exc).__name__, exc,
                )
                self._record_error(endpoint_id)
                last_exc = exc
                continue

            if is_streaming:
                return LatencyMeasuringStream(
                    response,
                    lambda latency, eid=endpoint_id: self._record(eid, latency),
                    start,
                )
            else:
                self._record(endpoint_id, time.perf_counter() - start)
                return response

        raise last_exc  # type: ignore[misc]

    # -- Main processing (sync) ---------------------------------------------

    def process(self, ctx: ProxyContext, data: Any) -> Any:
        request_data = self._prepare_request(data)
        is_streaming = request_data.get("stream", False)
        last_exc: Exception | None = None

        for _attempt in range(1 + self._config.max_retries):
            endpoint_id = self._select_endpoint()
            client = self._clients[endpoint_id]

            start = time.perf_counter()
            try:
                response = client.completion(**request_data)
            except Exception as exc:
                logger.warning(
                    "Endpoint %s failed (attempt %d): %s: %s",
                    endpoint_id, _attempt + 1, type(exc).__name__, exc,
                )
                self._record_error(endpoint_id)
                last_exc = exc
                continue

            if is_streaming:
                return LatencyMeasuringStream(
                    response,
                    lambda latency, eid=endpoint_id: self._record(eid, latency),
                    start,
                )
            else:
                self._record(endpoint_id, time.perf_counter() - start)
                return response

        raise last_exc  # type: ignore[misc]

    # -- Model listing (delegates to first client) --------------------------

    def list_models(self) -> Any:
        first_client = next(iter(self._clients.values()))
        return first_client.list_models()

    async def alist_models(self) -> Any:
        first_client = next(iter(self._clients.values()))
        return await first_client.alist_models()
