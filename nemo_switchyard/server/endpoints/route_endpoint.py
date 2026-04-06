"""Routing introspection endpoint.

Provides ``POST /v1/route/`` which runs the routing classifier on a
request and returns the routing decision (chosen model, score, etc.)
**without** calling the LLM backend.

This lets callers preview which model a request would be routed to.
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


class RouteEndpoint(NemoSwitchyardEndpoint):
    """Endpoint that previews routing decisions without calling backends.

    Routes:
        - ``POST /v1/route/`` — returns the routing decision for a request
    """

    def register(self, app: "FastAPI") -> None:
        _api_routes = APIRouter()

        @_api_routes.post("/v1/route/")
        async def route_preview(request: Request) -> JSONResponse:
            """Return the routing decision for a request without calling the backend."""
            proxy = request.app.state.proxy
            body: dict[str, Any] = await request.json()

            result = await proxy.aroute(**body)

            if result is None:
                return JSONResponse(
                    status_code=404,
                    content={"error": "No routing strategy is configured."},
                )

            return JSONResponse(content=result)

        app.include_router(_api_routes, tags=["Route"])
