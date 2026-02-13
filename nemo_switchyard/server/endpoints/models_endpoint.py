"""OpenAI-compatible models list endpoint.

Provides the ModelsEndpoint composable endpoint module.

This endpoint delegates to the strategy chain via proxy.alist_models().
Strategies that talk to a backend (e.g., OpenAI client) override alist_models()
to pass through to the backend's model listing. Strategies that don't (e.g.,
routing, logging) return None by default and are skipped.

For the router server, simply don't include ModelsEndpoint in the endpoints list.
"""

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)


class ModelsEndpoint(NemoSwitchyardEndpoint):
    """
    Composable endpoint module for OpenAI-compatible model listing.

    Registers the following route:
    - GET /v1/models

    Delegates to the first strategy in the chain that can list models
    (i.e., returns non-None from alist_models()).
    """

    def register(self, app: "FastAPI") -> None:
        """Register the models list route onto the FastAPI app."""
        _api_routes = APIRouter()

        @_api_routes.get("/v1/models")
        async def list_models(request: Request):
            """
            OpenAI-compatible models list endpoint.

            Passes through to the backend's model listing via the strategy chain.
            """
            proxy = request.app.state.proxy
            result = await proxy.alist_models()

            if result is None:
                raise HTTPException(
                    status_code=501,
                    detail="Model listing not supported by this server configuration",
                )

            # Serialize the response -- OpenAI SDK returns objects with model_dump()
            if hasattr(result, "model_dump"):
                return JSONResponse(content=result.model_dump())
            else:
                return JSONResponse(content=result)

        app.include_router(_api_routes, tags=["Models"])
