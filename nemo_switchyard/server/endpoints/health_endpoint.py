"""Health and info endpoint module for NemoSwitchyard server.

Provides the HealthEndpoint composable endpoint module.
"""

from typing import TYPE_CHECKING

from fastapi import APIRouter, Request

from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI


class HealthEndpoint(NemoSwitchyardEndpoint):
    """
    Composable endpoint module for health check and server info.

    Registers the following routes:
    - GET /health  -- health check
    - GET /        -- server info (strategies, endpoints)
    """

    def register(self, app: "FastAPI") -> None:
        """Register health and info routes onto the FastAPI app."""
        _api_routes = APIRouter()

        @_api_routes.get("/health")
        async def health_check() -> dict[str, str]:
            """Health check endpoint."""
            return {"status": "healthy"}

        @_api_routes.get("/")
        async def info(request: Request) -> dict[str, str | list[str]]:
            """Server information endpoint."""
            proxy = request.app.state.proxy
            config = request.app.state.config
            return {
                "name": "NemoSwitchyard Server",
                "version": "0.1.0",
                "strategies": [type(s).__name__ for s in proxy.strategies],
                "endpoints": [ep.name for ep in config.endpoints],
            }

        app.include_router(_api_routes, tags=["Health"])
