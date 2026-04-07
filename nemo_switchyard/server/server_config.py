"""Server transport configuration for NemoSwitchyard."""

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PORT = 4000

_SECRETS_FILE = Path(__file__).parent.parent.parent / "secrets" / "secrets.json"


def resolve_port(secrets_file: Path | None = None) -> int:
    """Read ``server.port`` from *secrets_file*, falling back to :data:`DEFAULT_PORT`.

    Intended as a lightweight helper so that every CLI entry point can
    resolve the port from ``secrets.json`` without duplicating the logic.
    """
    path = secrets_file or _SECRETS_FILE
    try:
        with open(path) as f:
            secrets = json.load(f)
        server_section = secrets.get("server", {})
        if isinstance(server_section, dict) and "port" in server_section:
            return int(server_section["port"])
    except (FileNotFoundError, json.JSONDecodeError, ValueError, TypeError):
        pass
    return DEFAULT_PORT


@dataclass
class NemoSwitchyardServerConfig:
    """
    Transport configuration for NemoSwitchyardServer.

    Holds only transport concerns (where to listen, how many workers).
    Endpoint modules and strategies live elsewhere.

    Attributes:
        host: Host address to bind to (default: "0.0.0.0").
        port: Port number to bind to (default: 4000).
        workers: Number of uvicorn worker processes (default: 1).
            Values > 1 use uvicorn's multiprocess mode for higher throughput.
    """

    host: str = "0.0.0.0"
    port: int = DEFAULT_PORT
    workers: int = 1
