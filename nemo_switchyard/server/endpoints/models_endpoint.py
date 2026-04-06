"""Models / clients introspection endpoint.

Provides ``GET /v1/models`` which lists the LLM clients configured
across all strategies in the chain.  Each strategy that overrides
``get_client_info()`` contributes its entries.

This replaces the previous proxy-to-upstream approach with a local
inventory of configured backends, giving operators visibility into
exactly which clients the server will use.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)


class ModelsEndpoint(NemoSwitchyardEndpoint):
    """Always-available endpoint that lists configured LLM clients.

    Routes:
        - ``GET /v1/models`` — list all configured clients across strategies
    """

    def register(self, app: "FastAPI") -> None:
        _api_routes = APIRouter()

        @_api_routes.get("/v1/models")
        async def list_models(request: Request) -> JSONResponse:
            """List all configured LLM clients across the strategy chain."""
            proxy = request.app.state.proxy
            all_clients: list[dict[str, Any]] = []

            for strategy in proxy.strategies:
                client_info = strategy.get_client_info()
                if client_info is None:
                    continue
                for ci in client_info:
                    ci.setdefault("id", ci.get("model", "unknown"))
                    ci.setdefault("object", "model")
                    ci["strategy"] = type(strategy).__name__
                    all_clients.append(ci)

            return JSONResponse(content={
                "object": "list",
                "data": all_clients,
            })

        app.include_router(_api_routes, tags=["Models"])
