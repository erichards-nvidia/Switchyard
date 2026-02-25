"""Routing statistics endpoint module for NemoSwitchyard server.

Exposes real-time routing statistics collected by any strategy that
implements ``get_routing_stats()`` and ``reset_routing_stats()``.

Works with both the original RouteLLM strategy and the new
plugin-based router strategy.

This endpoint is contributed automatically by the strategy via
``get_endpoint()`` -- no manual wiring required.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from fastapi import APIRouter

from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI


@runtime_checkable
class RoutingStatsProvider(Protocol):
    """Any strategy that can provide routing stats."""

    def get_routing_stats(self) -> dict[str, Any]: ...
    def reset_routing_stats(self) -> None: ...


class RoutingStatsEndpoint(NemoSwitchyardEndpoint):
    """
    Composable endpoint module for routing statistics.

    Works with any strategy implementing ``get_routing_stats()`` and
    ``reset_routing_stats()`` — both the RouteLLM strategy and the
    plugin router strategy.

    Routes:
        - ``GET  /v1/routing/stats``       -- current stats snapshot
        - ``POST /v1/routing/stats/reset``  -- reset all counters to zero
    """

    def __init__(self, strategy: RoutingStatsProvider) -> None:
        self._strategy = strategy

    def register(self, app: "FastAPI") -> None:
        """Register routing stats routes onto the FastAPI app."""
        _api_routes = APIRouter()
        strategy = self._strategy

        @_api_routes.get("/v1/routing/stats")
        async def routing_stats() -> dict[str, Any]:
            """Return a snapshot of routing statistics."""
            stats = strategy.get_routing_stats()
            # Inject model names for RouteLLM strategy (backward compat)
            if hasattr(strategy, "config"):
                config = strategy.config
                if hasattr(config, "strong_model") and "strong" in stats:
                    stats["strong"]["model"] = config.strong_model
                if hasattr(config, "weak_model") and "weak" in stats:
                    stats["weak"]["model"] = config.weak_model
            return stats

        @_api_routes.post("/v1/routing/stats/reset")
        async def reset_routing_stats() -> dict[str, str]:
            """Reset all routing statistics counters to zero."""
            strategy.reset_routing_stats()
            return {"status": "reset"}

        app.include_router(_api_routes, tags=["Routing Stats"])
