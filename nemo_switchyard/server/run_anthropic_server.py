#!/usr/bin/env python3
"""CLI entry point for running the NemoSwitchyard server with Anthropic format.

This server requires litellm. Install with: pip install nemo-switchyard[litellm]
"""

import argparse
import logging

from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.nemo_switchyard_rl_data_logging_strategy_config import NemoSwitchyardRLDataLoggingStrategyConfig
from nemo_switchyard.nemo_switchyard_streaming_data_logging_strategy_config import NemoSwitchyardStreamingDataLoggingStrategyConfig
from nemo_switchyard.strategy import (
    NemoSwitchyardRLDataLoggingStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
)
from nemo_switchyard.server.nemo_switchyard_server import run_server
from nemo_switchyard.server.nemo_switchyard_server_config import NemoSwitchyardServerConfig, ApiFormat


def main() -> None:
    """Run the NemoSwitchyard server with Anthropic-compatible API format."""
    parser = argparse.ArgumentParser(
        description="NemoSwitchyard Server (Anthropic format) - /v1/messages endpoint"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", "-p", type=int, default=4000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument(
        "--enable-rl-logging",
        action="store_true",
        help="Enable RL data logging for training data collection"
    )
    parser.add_argument(
        "--rl-log-dir",
        type=str,
        default="./rl_data",
        help="Directory for RL data logs (default: ./rl_data)"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    config = NemoSwitchyardServerConfig(host=args.host, port=args.port, api_format=ApiFormat.ANTHROPIC)

    # Build strategy chain
    strategies = []
    
    # Add request buffer if RL logging is enabled (to capture original request)
    if args.enable_rl_logging:
        strategies.append(NemoSwitchyardRequestBufferStrategy())
    
    # Import LiteLLM strategy lazily - requires litellm optional dependency
    from nemo_switchyard.strategy import NemoSwitchyardLiteLLMStrategy
    strategies.append(NemoSwitchyardLiteLLMStrategy())

    # Add RL logging if enabled (must be after LiteLLM to capture responses)
    if args.enable_rl_logging:
        # Use streaming strategy to capture streaming responses (Claude Code uses streaming by default)
        # Note: For non-streaming requests, a fallback could be added, but Claude Code always streams
        streaming_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=args.rl_log_dir,
            sync_mode=True,  # Flush immediately for testing
        )
        strategies.append(NemoSwitchyardStreamingDataLoggingStrategy(streaming_config))

    proxy = NemoSwitchyard(strategies)

    run_server(proxy, config, reload=args.reload)


if __name__ == "__main__":
    main()
