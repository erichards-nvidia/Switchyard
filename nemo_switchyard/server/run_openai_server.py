#!/usr/bin/env python3
"""CLI entry point for running the NemoSwitchyard server with OpenAI format.

Uses the OpenAI Client strategy for direct SDK usage with custom endpoint support.
"""

import argparse
import logging
import os

from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.nemo_switchyard_streaming_data_logging_strategy_config import (
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)
from nemo_switchyard.strategy import (
    NemoSwitchyardOpenAIClientStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
)
from nemo_switchyard.server.nemo_switchyard_server import NemoSwitchyardServer
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig
from nemo_switchyard.server.endpoints import HealthEndpoint, ModelsEndpoint, OpenAIChatEndpoint, OpenAIResponsesEndpoint


def main() -> None:
    """Run the NemoSwitchyard server with OpenAI-compatible API format."""
    parser = argparse.ArgumentParser(
        description="NemoSwitchyard Server (OpenAI format) - /v1/chat/completions endpoint"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument(
        "--port", "-p", type=int, default=None,
        help="Port to bind to (default: 4000, or server.port from secrets.json)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the backend LLM (falls back to OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Base URL for the backend LLM API (falls back to OPENAI_BASE_URL env var)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to use (overrides model from incoming requests)",
    )
    parser.add_argument(
        "--enable-rl-logging",
        action="store_true",
        help="Enable RL data logging for training data collection",
    )
    parser.add_argument(
        "--rl-log-dir",
        type=str,
        default="./rl_data",
        help="Directory for RL data logs (default: ./rl_data)",
    )
    parser.add_argument(
        "--disable-backend-streaming",
        action="store_true",
        help=(
            "Always make non-streaming requests to the backend and synthesize "
            "SSE events in the proxy. Required when the backend's tool call "
            "parser doesn't support streaming (e.g. vLLM with llama_nemotron_json)."
        ),
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Resolve port: CLI > secrets.json > default
    from nemo_switchyard.server.nemo_switchyard_server_config import resolve_port
    port = args.port or resolve_port()

    # Resolve API key and base URL from args or environment
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL")

    if not api_key:
        logger.warning(
            "No API key provided. Set --api-key or OPENAI_API_KEY environment variable."
        )

    # Configure OpenAI client
    openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=api_key,
        base_url=base_url,
        model=args.model,
    )

    # Build strategy chain
    strategies = []

    # Add request buffer if RL logging is enabled
    if args.enable_rl_logging:
        strategies.append(NemoSwitchyardRequestBufferStrategy())

    # Add OpenAI client strategy
    strategies.append(NemoSwitchyardOpenAIClientStrategy(openai_config))

    # Add RL logging if enabled
    if args.enable_rl_logging:
        streaming_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=args.rl_log_dir,
        )
        strategies.append(NemoSwitchyardStreamingDataLoggingStrategy(streaming_config))

    switchyard = NemoSwitchyard(strategies)
    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=[
            HealthEndpoint(),
            ModelsEndpoint(),
            OpenAIChatEndpoint(),
            OpenAIResponsesEndpoint(
                disable_backend_streaming=args.disable_backend_streaming,
            ),
        ],
        config=NemoSwitchyardServerConfig(host=args.host, port=port),
    )

    logger.info(f"Starting server on {args.host}:{port}")
    if base_url:
        logger.info(f"Backend URL: {base_url}")
    if args.model:
        logger.info(f"Model override: {args.model}")

    server.serve(reload=args.reload)


if __name__ == "__main__":
    main()
