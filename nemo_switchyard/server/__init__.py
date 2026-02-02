"""Server mode for NemoSwitchyard - host as HTTP server."""

from nemo_switchyard.server.nemo_switchyard_server import create_app, run_server
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig, ApiFormat
from nemo_switchyard.server.run_openai_server import main as run_openai_main
from nemo_switchyard.server.run_anthropic_server import main as run_anthropic_main


__all__ = [
    "create_app",
    "run_server",
    "NemoSwitchyardServerConfig",
    "ApiFormat",
    "run_openai_main",
    "run_anthropic_main",
]
