"""Health and info endpoint module for NemoSwitchyard server.

Provides the HealthEndpoint composable endpoint module.
"""

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI


class HealthEndpoint(NemoSwitchyardEndpoint):
    """
    Composable endpoint module for health check and server info.

    Registers the following routes:
    - GET /health  -- liveness check (always 200 if process is up)
    - GET /ready   -- readiness check (200 only when all strategies are ready)
    - GET /        -- server info (strategies, endpoints)
    """

    def register(self, app: "FastAPI") -> None:
        """Register health and info routes onto the FastAPI app."""
        _api_routes = APIRouter()

        @_api_routes.get("/health")
        async def health_check() -> dict[str, str]:
            """Liveness check — returns 200 if the process is running."""
            return {"status": "healthy"}

        @_api_routes.get("/ready", response_model=None)
        async def readiness_check(request: Request) -> JSONResponse:
            """Readiness check — returns 200 only when all strategies are ready.

            Each strategy in the chain is asked whether it is ready via
            ``is_ready()``.  If any strategy is not ready, returns 503 with
            a list of the unready strategy names so operators know what to
            look at.
            """
            switchyard = request.app.state.proxy
            if not switchyard.strategies:
                return JSONResponse(
                    status_code=503,
                    content={"status": "unavailable", "reason": "no strategies configured"},
                )

            unready: list[dict[str, Any]] = [
                {"strategy": type(s).__name__}
                for s in switchyard.strategies
                if not s.is_ready()
            ]

            if unready:
                return JSONResponse(
                    status_code=503,
                    content={"status": "unavailable", "unready_strategies": unready},
                )

            return JSONResponse(
                status_code=200,
                content={"status": "ready", "strategies": len(switchyard.strategies)},
            )

        @_api_routes.get("/")
        async def info(request: Request) -> dict[str, str | list[str]]:
            """Server information endpoint."""
            server = request.app.state.server
            return {
                "name": "NemoSwitchyard Server",
                "version": "0.1.0",
                "strategies": [type(s).__name__ for s in server.switchyard.strategies],
                "endpoints": [ep.name for ep in server.endpoints],
            }

        app.include_router(_api_routes, tags=["Health"])
