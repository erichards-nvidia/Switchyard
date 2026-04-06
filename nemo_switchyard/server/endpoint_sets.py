"""Endpoint selection factory for NemoSwitchyard server.

Maps an inbound API format to the correct set of endpoint modules,
so server CLIs don't manually wire endpoint lists.
"""

from enum import Enum

from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint
from nemo_switchyard.server.endpoints.health_endpoint import HealthEndpoint
from nemo_switchyard.server.endpoints.models_endpoint import ModelsEndpoint
from nemo_switchyard.server.endpoints.openai_endpoint import OpenAIChatEndpoint
from nemo_switchyard.server.endpoints.openai_responses_endpoint import OpenAIResponsesEndpoint
from nemo_switchyard.server.endpoints.route_endpoint import RouteEndpoint


class InboundFormat(str, Enum):
    """Inbound API format that determines which HTTP endpoints are registered."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    BOTH = "both"


def build_endpoints(
    inbound: InboundFormat,
    *,
    disable_backend_streaming: bool = False,
) -> list[NemoSwitchyardEndpoint]:
    """Build the endpoint list for a given inbound format.

    ``GET /v1/models`` and ``GET /v1/route/`` are always included so that
    operators can introspect configured clients and routing state.

    Args:
        inbound: Which API format(s) to expose.
        disable_backend_streaming: Passed to ``OpenAIResponsesEndpoint`` when
            the backend doesn't support streaming tool-call parsing.

    Returns:
        Ordered list of endpoint modules ready for ``NemoSwitchyardServer``.
    """
    endpoints: list[NemoSwitchyardEndpoint] = [HealthEndpoint()]

    endpoints.append(ModelsEndpoint())
    endpoints.append(RouteEndpoint())

    if inbound in (InboundFormat.OPENAI, InboundFormat.BOTH):
        endpoints.append(OpenAIChatEndpoint())
        endpoints.append(
            OpenAIResponsesEndpoint(
                disable_backend_streaming=disable_backend_streaming,
            )
        )

    if inbound in (InboundFormat.ANTHROPIC, InboundFormat.BOTH):
        from nemo_switchyard.server.endpoints.anthropic_endpoint import (
            AnthropicMessagesEndpoint,
        )

        endpoints.append(AnthropicMessagesEndpoint())

    return endpoints
