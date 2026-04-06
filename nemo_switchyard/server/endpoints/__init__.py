"""Composable endpoint modules for NemoSwitchyard server.

Each endpoint module is a self-contained "lego block" that registers its
routes onto a FastAPI application. Compose them into a list:

    endpoints = [
        HealthEndpoint(),
        OpenAIChatEndpoint(),
        AnthropicMessagesEndpoint(),  # requires sse-starlette
    ]

The AnthropicMessagesEndpoint requires sse-starlette which is an optional dependency.
Install with: pip install nemo-switchyard[anthropic]
"""

from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint
from nemo_switchyard.server.endpoints.health_endpoint import HealthEndpoint
from nemo_switchyard.server.endpoints.models_endpoint import ModelsEndpoint
from nemo_switchyard.server.endpoints.openai_endpoint import OpenAIChatEndpoint
from nemo_switchyard.server.endpoints.openai_responses_endpoint import OpenAIResponsesEndpoint
from nemo_switchyard.server.endpoints.route_endpoint import RouteEndpoint
from nemo_switchyard.server.endpoints.routing_stats_endpoint import RoutingStatsEndpoint


def __getattr__(name: str):
    """Lazy import for endpoint modules with optional dependencies."""
    if name == "AnthropicMessagesEndpoint":
        try:
            from nemo_switchyard.server.endpoints.anthropic_endpoint import (
                AnthropicMessagesEndpoint,
            )
            return AnthropicMessagesEndpoint
        except ImportError as e:
            raise ImportError(
                "AnthropicMessagesEndpoint requires sse-starlette. "
                "Install with: pip install nemo-switchyard[anthropic]"
            ) from e
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "NemoSwitchyardEndpoint",
    "OpenAIChatEndpoint",
    "OpenAIResponsesEndpoint",
    "AnthropicMessagesEndpoint",
    "HealthEndpoint",
    "ModelsEndpoint",
    "RouteEndpoint",
    "RoutingStatsEndpoint",
]
