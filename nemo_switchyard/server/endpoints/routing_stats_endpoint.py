"""Routing statistics endpoint module for NemoSwitchyard server.

Exposes real-time routing statistics (strong vs weak traffic split,
token counts) collected by NemoSwitchyardRouteLLMStrategy.

This endpoint is contributed automatically by the strategy via
``get_endpoint()`` -- no manual wiring required.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter

from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI
    from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
        NemoSwitchyardRouteLLMStrategy,
    )


class RoutingStatsEndpoint(NemoSwitchyardEndpoint):
    """
    Composable endpoint module for RouteLLM routing statistics.

    Registered automatically when the RouteLLM strategy is active.

    Routes:
        - ``GET  /v1/routing/stats``       -- current stats snapshot
        - ``POST /v1/routing/stats/reset``  -- reset all counters to zero
    """

    def __init__(self, strategy: NemoSwitchyardRouteLLMStrategy) -> None:
        self._strategy = strategy

    def register(self, app: "FastAPI") -> None:
        """Register routing stats routes onto the FastAPI app."""
        _api_routes = APIRouter()
        strategy = self._strategy

        @_api_routes.get("/v1/routing/stats")
        async def routing_stats() -> dict[str, Any]:
            """Return a snapshot of routing statistics.

            Response shape::

                {
                    "total_requests": int,
                    "total_tokens": {"prompt": int, "completion": int, "total": int},
                    "strong": {
                        "model": str,
                        "request_count": int,
                        "request_pct": float,
                        "prompt_tokens": int,
                        "completion_tokens": int,
                        "total_tokens": int,
                        "token_pct": float,
                    },
                    "weak": { ... same shape ... },
                }
            """
            stats = strategy.get_routing_stats()
            # Inject model names for clarity in the response
            stats["strong"]["model"] = strategy.config.strong_model
            stats["weak"]["model"] = strategy.config.weak_model
            return stats

        @_api_routes.post("/v1/routing/stats/reset")
        async def reset_routing_stats() -> dict[str, str]:
            """Reset all routing statistics counters to zero."""
            strategy.reset_routing_stats()
            return {"status": "reset"}

        app.include_router(_api_routes, tags=["Routing Stats"])
