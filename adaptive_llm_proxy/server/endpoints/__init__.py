"""API endpoints for AdaptiveLLMProxy server."""

from adaptive_llm_proxy.server.endpoints.openai_endpoint import router as openai_router
from adaptive_llm_proxy.server.endpoints.anthropic_endpoint import router as anthropic_router

__all__ = [
    "openai_router",
    "anthropic_router",
]
