"""OpenAI-compatible models list endpoint.

Provides the ModelsEndpoint composable endpoint module.
"""

import os
from typing import TYPE_CHECKING

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI


class ModelsEndpoint(NemoSwitchyardEndpoint):
    """
    Composable endpoint module for OpenAI-compatible model listing.

    Registers the following route:
    - GET /v1/models
    """

    def register(self, app: "FastAPI") -> None:
        """Register the models list route onto the FastAPI app."""
        _api_routes = APIRouter()

        @_api_routes.get("/v1/models")
        async def list_models():
            """
            OpenAI-compatible models list endpoint.

            Returns available models. The proxy routes all requests to TARGET_MODEL,
            but we return a generic model list to satisfy client SDK checks.
            """
            target_model = os.environ.get("TARGET_MODEL", "proxy-model")

            return JSONResponse(content={
                "object": "list",
                "data": [
                    {
                        "id": target_model,
                        "object": "model",
                        "created": 1700000000,
                        "owned_by": "proxy",
                    },
                    {
                        # Also include a generic entry that matches common OSS model patterns
                        "id": "meta-llama/Llama-3.1-8B-Instruct",
                        "object": "model",
                        "created": 1700000000,
                        "owned_by": "proxy",
                    },
                ],
            })

        app.include_router(_api_routes, tags=["Models"])
