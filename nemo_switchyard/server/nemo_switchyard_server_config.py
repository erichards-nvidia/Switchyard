"""Server transport configuration for NemoSwitchyard."""

from dataclasses import dataclass


@dataclass
class NemoSwitchyardServerConfig:
    """
    Transport configuration for NemoSwitchyardServer.

    Holds only transport concerns (where to listen).
    Endpoint modules and strategies live elsewhere.

    Attributes:
        host: Host address to bind to (default: "0.0.0.0").
        port: Port number to bind to (default: 4000).
    """

    host: str = "0.0.0.0"
    port: int = 4000
