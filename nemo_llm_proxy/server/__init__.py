"""Server mode for NemoLLMProxy - host as HTTP server."""

from .nemo_llm_proxy_server import create_app, run_server
from .nemo_llm_proxy_server_config import NemoLLMProxyServerConfig


def main() -> None:
    """CLI entry point for running the server."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="NemoLLMProxy Server - Intelligent LLM routing proxy"
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        required=True,
        help="Path to the configuration YAML file"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host to bind to (overrides config, default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=None,
        help="Port to bind to (overrides config, default: 4000)"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development"
    )
    
    args = parser.parse_args()
    
    # Load config and apply CLI overrides
    config = NemoLLMProxyServerConfig.from_yaml(args.config)
    
    if args.host is not None:
        config.host = args.host
    if args.port is not None:
        config.port = args.port
    
    run_server(config, reload=args.reload)


__all__ = [
    "create_app",
    "run_server",
    "NemoLLMProxyServerConfig",
    "main",
]
