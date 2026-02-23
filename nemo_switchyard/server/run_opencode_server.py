#!/usr/bin/env python3
"""CLI entry point for running the NemoSwitchyard server for OpenCode trace collection."""

import argparse
import logging
import os

from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.nemo_switchyard_streaming_data_logging_strategy_config import NemoSwitchyardStreamingDataLoggingStrategyConfig
from nemo_switchyard.nemo_switchyard_debug_strategy_config import NemoSwitchyardDebugStrategyConfig
from nemo_switchyard.nemo_switchyard_openai_client_strategy_config import NemoSwitchyardOpenAIClientStrategyConfig
from nemo_switchyard.strategy import (
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardOpenAIClientStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
    NemoSwitchyardDebugStrategy,
)
from nemo_switchyard.server.nemo_switchyard_server import NemoSwitchyardServer
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig
from nemo_switchyard.server.endpoints import HealthEndpoint, ModelsEndpoint, OpenAIChatEndpoint


def main() -> None:
    """Run the NemoSwitchyard server for OpenCode with RL logging enabled by default."""
    parser = argparse.ArgumentParser(
        description="NemoSwitchyard Server (OpenCode) - /v1/chat/completions endpoint with RL logging"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument(
        "--port", "-p", type=int, default=None,
        help="Port to bind to (default: 4000, or server.port from secrets.json)",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--debug", action="store_true", help="Enable debug printing of request/response")
    parser.add_argument(
        "--rl-log-dir",
        type=str,
        default="./rl_data",
        help="Directory for RL data logs (default: ./rl_data)"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the backend LLM provider (falls back to OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Base URL for the backend LLM API (falls back to OPENAI_BASE_URL or OPENAI_API_BASE env var)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to use for backend requests (overrides model from incoming requests)"
    )
    parser.add_argument(
        "--debug-truncate",
        type=int,
        default=0,
        help="Max characters to show in debug output before truncating (0 = no truncation, default: 0)"
    )
    parser.add_argument(
        "--processor-type",
        type=str,
        default="pair",
        choices=["message_history", "pair"],
        help="Log processor type: pair (default, OpenCode trace format) or message_history",
    )
    parser.add_argument(
        "--provider-id",
        type=str,
        default="openai",
        help="Provider ID for pair processor (default: openai)",
    )
    parser.add_argument(
        "--agent",
        type=str,
        default="assistant",
        help="Agent name for pair processor (default: assistant)",
    )
    args = parser.parse_args()

    # Set log level based on debug flag
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    endpoints = [HealthEndpoint(), ModelsEndpoint(), OpenAIChatEndpoint()]

    # Resolve port: CLI > secrets.json > default
    from nemo_switchyard.server.nemo_switchyard_server_config import resolve_port
    port = args.port or resolve_port()

    # Resolve API key and base URL: CLI args take precedence, then env vars
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")

    # Configure OpenAI client
    openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=api_key,
        base_url=base_url,
        model=args.model,
    )

    # Configure streaming data logging (enabled by default for OpenCode trace collection)
    # This strategy wraps streaming responses to capture the full assistant response
    # Each request/response pair is written to its own JSON file immediately
    # Note: session_id is now extracted per-request from the proxy_x_session_id header
    streaming_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
        log_dir=args.rl_log_dir,
        processor_type=args.processor_type,
        provider_id=args.provider_id,
        agent=args.agent,
    )

    # Configure debug strategy
    # truncate_content: None means no truncation, 0 from CLI also means no truncation
    truncate_limit = None if args.debug_truncate == 0 else args.debug_truncate
    debug_config = NemoSwitchyardDebugStrategyConfig(
        enabled=args.debug,
        truncate_content=truncate_limit,
    )

    # Build strategy chain:
    # 1. Debug: prints incoming request
    # 2. RequestBuffer: stores original request in ctx.metadata["original_request"]
    # 3. OpenAIClient: makes API call, returns response (may be AsyncStream)
    # 4. StreamingDataLogging: wraps AsyncStream to capture response while forwarding chunks
    # 5. Debug: prints response at the end
    strategies = [
        NemoSwitchyardDebugStrategy(debug_config),  # print request first
        NemoSwitchyardRequestBufferStrategy(),  # buffer request
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardStreamingDataLoggingStrategy(streaming_config),
        NemoSwitchyardDebugStrategy(debug_config),  # print response at end
    ]

    switchyard = NemoSwitchyard(strategies)
    server = NemoSwitchyardServer(
        switchyard=switchyard,
        endpoints=endpoints,
        config=NemoSwitchyardServerConfig(host=args.host, port=port),
    )

    logging.getLogger(__name__).info(f"OpenCode proxy starting with session-based logging to: {args.rl_log_dir}")
    if args.debug:
        logging.getLogger(__name__).info("Debug mode enabled - request/response will be printed to terminal")
    server.serve(reload=args.reload)


if __name__ == "__main__":
    main()
