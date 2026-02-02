"""API endpoints for NemoSwitchyard server."""

from nemo_switchyard.server.endpoints.openai_endpoint import router as openai_router
from nemo_switchyard.server.endpoints.anthropic_endpoint import router as anthropic_router

__all__ = [
    "openai_router",
    "anthropic_router",
]
