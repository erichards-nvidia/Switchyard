"""API endpoints for NemoSwitchyard server.

The anthropic_router requires sse-starlette which is an optional dependency.
Install with: pip install nemo-switchyard[anthropic]
"""

from nemo_switchyard.server.endpoints.openai_endpoint import router as openai_router


def __getattr__(name: str):
    """Lazy import for endpoints with optional dependencies."""
    if name == "anthropic_router":
        try:
            from nemo_switchyard.server.endpoints.anthropic_endpoint import (
                router as anthropic_router,
            )
            return anthropic_router
        except ImportError as e:
            raise ImportError(
                f"anthropic_router requires sse-starlette. "
                f"Install with: pip install nemo-switchyard[anthropic]"
            ) from e
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "openai_router",
    "anthropic_router",
]
