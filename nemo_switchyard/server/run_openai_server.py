#!/usr/bin/env python3
"""CLI entry point for running the NemoSwitchyard server with OpenAI format.

This server requires litellm. Install with: pip install nemo-switchyard[litellm]
"""

import argparse
import logging

from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.server.nemo_switchyard_server import run_server
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig, ApiFormat


def main() -> None:
    """Run the NemoSwitchyard server with OpenAI-compatible API format."""
    parser = argparse.ArgumentParser(
        description="NemoSwitchyard Server (OpenAI format) - /v1/chat/completions endpoint"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", "-p", type=int, default=4000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    # Import LiteLLM strategy lazily - requires litellm optional dependency
    from nemo_switchyard.strategy import NemoSwitchyardLiteLLMStrategy

    config = NemoSwitchyardServerConfig(host=args.host, port=args.port, api_format=ApiFormat.OPENAI)
    strategies = [NemoSwitchyardLiteLLMStrategy()]
    proxy = NemoSwitchyard(strategies)

    run_server(proxy, config, reload=args.reload)


if __name__ == "__main__":
    main()
