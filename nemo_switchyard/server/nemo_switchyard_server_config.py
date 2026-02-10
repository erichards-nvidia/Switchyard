"""Server configuration for NemoSwitchyard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint


@dataclass
class NemoSwitchyardServerConfig:
    """
    Server configuration for NemoSwitchyard.

    Attributes:
        host: Host address to bind to (default: "0.0.0.0").
        port: Port number to bind to (default: 4000).
        endpoints: List of composable endpoint modules to register on the server.
    """

    host: str = "0.0.0.0"
    port: int = 4000
    endpoints: list[NemoSwitchyardEndpoint] = field(default_factory=list)
