"""Latency Service routing strategy for Inference Hub deployments.

Routes requests to healthy endpoints based on health verdicts from an
external Latency Service.  A background daemon thread polls the service
and updates an in-memory health cache — the request hot path never blocks
on a network call.

Endpoints are identified by their **model ID** (the ``model`` field on
each endpoint config), mirroring how RouteLLM uses model names as the
primary routing key.
"""

from __future__ import annotations

import enum
import logging
import random
import threading
from typing import TYPE_CHECKING, Any

import httpx

from nemo_switchyard.config.nemo_switchyard_latency_service_routing_strategy_config import (
    NemoSwitchyardLatencyServiceRoutingStrategyConfig,
)
from nemo_switchyard.core.llm_client import OpenAILLMClient
from nemo_switchyard.strategy.base import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared health enum (contract with the Latency Service)
# ---------------------------------------------------------------------------


class EndpointHealthStatus(enum.Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Background health poller
# ---------------------------------------------------------------------------


class _HealthPoller(threading.Thread):
    """Background daemon thread that periodically polls the Latency Service
    and updates the strategy's in-memory health cache.

    Runs independently of the request path — requests never wait on a poll.
    """

    def __init__(
        self,
        latency_service_url: str,
        model_ids: list[str],
        health_cache: dict[str, EndpointHealthStatus],
        cache_lock: threading.Lock,
        poll_interval_s: float,
        poll_timeout_s: float,
    ) -> None:
        super().__init__(daemon=True, name="latency-health-poller")
        self._url = latency_service_url.rstrip("/") + "/v1/endpoints/health"
        self._model_ids = model_ids
        self._health_cache = health_cache
        self._cache_lock = cache_lock
        self._poll_interval_s = poll_interval_s
        self._http_client = httpx.Client(timeout=poll_timeout_s)
        self._stop_event = threading.Event()
        self._poll_count = 0

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                resp = self._http_client.get(
                    self._url,
                    params=[("endpoint_ids", mid) for mid in self._model_ids],
                )
                resp.raise_for_status()
                data = resp.json()
                with self._cache_lock:
                    for mid, info in data["endpoint_health"].items():
                        if mid in self._health_cache:
                            self._health_cache[mid] = EndpointHealthStatus(
                                info["status"]
                            )
                self._poll_count += 1
            except Exception:
                logger.warning(
                    "Health poller: failed to reach Latency Service, "
                    "resetting all endpoints to UNKNOWN (random routing)"
                )
                with self._cache_lock:
                    for mid in self._health_cache:
                        self._health_cache[mid] = EndpointHealthStatus.UNKNOWN
            self._stop_event.wait(timeout=self._poll_interval_s)

    @property
    def has_polled(self) -> bool:
        return self._poll_count > 0

    def stop(self) -> None:
        self._stop_event.set()


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


class NemoSwitchyardLatencyServiceRoutingStrategy(NemoSwitchyardStrategy):
    """Routes requests to healthy endpoints based on Latency Service health verdicts.

    On construction, starts a background daemon thread that polls the Latency
    Service every ``poll_interval_s`` seconds and updates an in-memory health
    map.  The request path (``aprocess`` / ``process``) only reads this map —
    it never waits on a network call.

    Endpoints are keyed by **model ID** — the ``model`` field on each
    endpoint config.  This is the same identifier the Latency Service uses.
    """

    def __init__(
        self,
        config: NemoSwitchyardLatencyServiceRoutingStrategyConfig,
    ) -> None:
        if not config.endpoints:
            raise ValueError("At least one endpoint must be configured")

        self._config = config
        self._clients: dict[str, OpenAILLMClient] = {}
        self._health_cache: dict[str, EndpointHealthStatus] = {}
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
            self._health_cache[model_id] = EndpointHealthStatus.UNKNOWN
            logger.info(
                "Latency service routing endpoint: model=%s base_url=%s",
                model_id, ep_cfg.base_url,
            )

        self._poller = _HealthPoller(
            latency_service_url=config.latency_service_url,
            model_ids=list(self._clients.keys()),
            health_cache=self._health_cache,
            cache_lock=self._cache_lock,
            poll_interval_s=config.poll_interval_s,
            poll_timeout_s=config.poll_timeout_s,
        )
        self._poller.start()

    # -- Endpoint selection (reads from cache, never blocks on network) -----

    def _select_endpoint(self) -> str:
        """Pick a model ID.  Priority: HEALTHY > UNKNOWN > DEGRADED.  Random within tier."""
        with self._cache_lock:
            by_health: dict[EndpointHealthStatus, list[str]] = {
                h: [] for h in EndpointHealthStatus
            }
            for mid, health in self._health_cache.items():
                by_health[health].append(mid)

        for tier in [
            EndpointHealthStatus.HEALTHY,
            EndpointHealthStatus.UNKNOWN,
            EndpointHealthStatus.DEGRADED,
        ]:
            if by_health[tier]:
                return random.choice(by_health[tier])

        # Fallback — should be unreachable, but be defensive
        return random.choice(list(self._clients.keys()))

    # -- Request preparation ------------------------------------------------

    def _prepare_request(self, data: dict[str, Any], model_id: str) -> dict[str, Any]:
        request_data = {k: v for k, v in data.items() if not k.startswith("_proxy_")}
        request_data["model"] = model_id
        return request_data

    # -- Request processing (hot path — no Latency Service call) ------------

    async def aprocess(self, ctx: ProxyContext, data: Any) -> Any:
        last_exc: Exception | None = None
        tried: set[str] = set()

        for _attempt in range(1 + self._config.max_retries):
            model_id = self._select_endpoint()
            if model_id in tried and len(tried) < len(self._clients):
                remaining = [m for m in self._clients if m not in tried]
                model_id = random.choice(remaining)
            tried.add(model_id)

            request_data = self._prepare_request(data, model_id)
            try:
                response = await self._clients[model_id].acompletion(**request_data)
                ctx.metadata["_latency_service_model"] = model_id
                return response
            except Exception as exc:
                logger.warning(
                    "Model %s failed (attempt %d): %s",
                    model_id, _attempt + 1, exc,
                )
                last_exc = exc

        raise last_exc  # type: ignore[misc]

    def process(self, ctx: ProxyContext, data: Any) -> Any:
        last_exc: Exception | None = None
        tried: set[str] = set()

        for _attempt in range(1 + self._config.max_retries):
            model_id = self._select_endpoint()
            if model_id in tried and len(tried) < len(self._clients):
                remaining = [m for m in self._clients if m not in tried]
                model_id = random.choice(remaining)
            tried.add(model_id)

            request_data = self._prepare_request(data, model_id)
            try:
                response = self._clients[model_id].completion(**request_data)
                ctx.metadata["_latency_service_model"] = model_id
                return response
            except Exception as exc:
                logger.warning(
                    "Model %s failed (attempt %d): %s",
                    model_id, _attempt + 1, exc,
                )
                last_exc = exc

        raise last_exc  # type: ignore[misc]

    # -- Readiness ---------------------------------------------------------

    def is_ready(self) -> bool:
        """Ready once the background poller has completed at least one successful poll."""
        return self._poller.has_polled

    # -- Model listing (delegates to first client) -------------------------

    def list_models(self) -> Any:
        first_client = next(iter(self._clients.values()))
        return first_client.list_models()

    async def alist_models(self) -> Any:
        first_client = next(iter(self._clients.values()))
        return await first_client.alist_models()
