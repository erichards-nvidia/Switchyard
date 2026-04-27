"""Endpoint selection factory for NemoSwitchyard server.

Maps an inbound API format to the correct set of endpoint modules, so
server CLIs don't manually wire endpoint lists.

Supports both V1 ``NemoSwitchyard`` and V2 ``SwitchyardV2`` by
dispatching on ``switchyard.state_key`` (the marker attribute defined
on each switchyard class):

- V1 (``state_key == "proxy"``) → endpoints under
  ``nemo_switchyard.server.endpoints`` (health, models, OpenAI Chat,
  OpenAI Responses, Anthropic Messages).
- V2 (``state_key == "switchyard_v2"``) → endpoints under
  ``nemo_switchyard.foundation.infra`` (the three V2 inbound handlers),
  plus ``HealthEndpoint`` from the shared ``server.endpoints`` package.
  ``ModelsEndpoint`` is omitted until it becomes version-agnostic.

Callers that don't pass a ``switchyard`` get V1 behavior for backward
compatibility.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint
from nemo_switchyard.server.endpoints.health_endpoint import HealthEndpoint
from nemo_switchyard.server.endpoints.models_endpoint import ModelsEndpoint
from nemo_switchyard.server.endpoints.openai_endpoint import OpenAIChatEndpoint
from nemo_switchyard.server.endpoints.openai_responses_endpoint import OpenAIResponsesEndpoint

if TYPE_CHECKING:
    from nemo_switchyard.server.server import ServableSwitchyard


# State-key constants — the markers each switchyard class advertises via
# its ``state_key`` ClassVar.  Centralizing them here keeps the dispatch
# logic independent of importing the switchyard classes themselves.
_V2_STATE_KEY = "switchyard_v2"


class InboundFormat(str, Enum):
    """Inbound API format that determines which HTTP endpoints are registered."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    BOTH = "both"


def build_endpoints(
    inbound: InboundFormat,
    *,
    switchyard: ServableSwitchyard | None = None,
    disable_backend_streaming: bool = False,
) -> list[NemoSwitchyardEndpoint]:
    """Build the endpoint list for *inbound* and the given switchyard kind.

    Dispatches on ``switchyard.state_key`` to choose V1 or V2 endpoint
    classes.  When ``switchyard`` is ``None``, defaults to V1 endpoints
    for backward compatibility with existing callers.

    ``GET /v1/models`` + ``GET /health`` are always included for V1.
    V2 includes ``GET /health`` but omits ``ModelsEndpoint`` for now
    (it reaches into V1-specific attributes like ``get_client_info``).

    Args:
        inbound: Which API format(s) to expose.
        switchyard: The switchyard about to be served.  ``None`` is
            treated as V1 for backward compatibility.
        disable_backend_streaming: V1 only — passed to
            ``OpenAIResponsesEndpoint`` when the backend doesn't support
            streaming tool-call parsing.  Ignored for V2 (not yet wired).

    Returns:
        Ordered list of endpoint modules ready for ``NemoSwitchyardServer``.
    """
    if _is_v2(switchyard):
        return _build_v2_endpoints(inbound)
    return _build_v1_endpoints(
        inbound, disable_backend_streaming=disable_backend_streaming,
    )


def _is_v2(switchyard: ServableSwitchyard | None) -> bool:
    """Return whether *switchyard* is a V2 chain executor.

    Uses duck-typing on ``state_key`` rather than ``isinstance`` to
    avoid a hard import of :class:`SwitchyardV2` from the server layer.
    """
    if switchyard is None:
        return False
    return getattr(switchyard, "state_key", None) == _V2_STATE_KEY


def _build_v1_endpoints(
    inbound: InboundFormat,
    *,
    disable_backend_streaming: bool = False,
) -> list[NemoSwitchyardEndpoint]:
    """Build the V1 (strategy-based) endpoint list."""
    endpoints: list[NemoSwitchyardEndpoint] = [HealthEndpoint(), ModelsEndpoint()]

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


def _build_v2_endpoints(
    inbound: InboundFormat,
) -> list[NemoSwitchyardEndpoint]:
    """Build the V2 (chain-based) endpoint list.

    Imports V2 endpoint classes lazily so that the ``foundation.infra``
    dependency only loads when a V2 switchyard is actually served.
    """
    from nemo_switchyard.foundation.infra.endpoints.anthropic_messages_endpoint import (
        SwitchyardV2AnthropicMessagesEndpoint,
    )
    from nemo_switchyard.foundation.infra.endpoints.openai_chat_endpoint import (
        SwitchyardV2OpenAIChatEndpoint,
    )
    from nemo_switchyard.foundation.infra.endpoints.responses_endpoint import (
        SwitchyardV2ResponsesEndpoint,
    )

    endpoints: list[NemoSwitchyardEndpoint] = [HealthEndpoint()]

    if inbound in (InboundFormat.OPENAI, InboundFormat.BOTH):
        endpoints.append(SwitchyardV2OpenAIChatEndpoint())
        endpoints.append(SwitchyardV2ResponsesEndpoint())

    if inbound in (InboundFormat.ANTHROPIC, InboundFormat.BOTH):
        endpoints.append(SwitchyardV2AnthropicMessagesEndpoint())

    return endpoints
