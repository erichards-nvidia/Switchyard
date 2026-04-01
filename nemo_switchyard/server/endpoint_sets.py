"""Endpoint selection factory for NemoSwitchyard server.

Maps an inbound API format to the correct set of endpoint modules,
so server CLIs don't manually wire endpoint lists.
"""

from enum import Enum

from nemo_switchyard.server.endpoints.health_endpoint import HealthEndpoint
from nemo_switchyard.server.endpoints.models_endpoint import ModelsEndpoint
from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint
from nemo_switchyard.server.endpoints.openai_endpoint import OpenAIChatEndpoint
from nemo_switchyard.server.endpoints.openai_responses_endpoint import OpenAIResponsesEndpoint


class InboundFormat(str, Enum):
    """Inbound API format that determines which HTTP endpoints are registered."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    BOTH = "both"


def build_endpoints(
    inbound: InboundFormat,
    *,
    include_models: bool = True,
    disable_backend_streaming: bool = False,
) -> list[NemoSwitchyardEndpoint]:
    """Build the endpoint list for a given inbound format.

    Args:
        inbound: Which API format(s) to expose.
        include_models: Whether to include the ``GET /v1/models`` endpoint.
        disable_backend_streaming: Passed to ``OpenAIResponsesEndpoint`` when
            the backend doesn't support streaming tool-call parsing.

    Returns:
        Ordered list of endpoint modules ready for ``NemoSwitchyardServer``.
    """
    endpoints: list[NemoSwitchyardEndpoint] = [HealthEndpoint()]

    if include_models:
        endpoints.append(ModelsEndpoint())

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
