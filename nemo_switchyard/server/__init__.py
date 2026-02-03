"""Server mode for NemoSwitchyard - host as HTTP server.

The run_openai_main and run_anthropic_main entry points use lazy imports
to avoid loading optional dependencies (litellm) until actually needed.
"""

from nemo_switchyard.server.nemo_switchyard_server import create_app, run_server
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig, ApiFormat


def __getattr__(name: str):
    """Lazy import for entry points with optional dependencies."""
    if name == "run_openai_main":
        from nemo_switchyard.server.run_openai_server import main as run_openai_main
        return run_openai_main
    if name == "run_anthropic_main":
        from nemo_switchyard.server.run_anthropic_server import main as run_anthropic_main
        return run_anthropic_main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "create_app",
    "run_server",
    "NemoSwitchyardServerConfig",
    "ApiFormat",
    "run_openai_main",
    "run_anthropic_main",
]
