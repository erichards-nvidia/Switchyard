#!/usr/bin/env python3
"""CLI entry point for running the AdaptiveLLMProxy server with Anthropic format."""

import argparse
import logging

from adaptive_llm_proxy.adaptive_llm_proxy import AdaptiveLLMProxy
from adaptive_llm_proxy.adaptive_llm_proxy_rl_data_logging_strategy_config import AdaptiveLLMProxyRLDataLoggingStrategyConfig
from adaptive_llm_proxy.strategy import (
    AdaptiveLLMProxyLiteLLMStrategy,
    AdaptiveLLMProxyRLDataLoggingStrategy,
    AdaptiveLLMProxyRequestBufferStrategy,
)
from adaptive_llm_proxy.server.adaptive_llm_proxy_server import run_server
from adaptive_llm_proxy.server.adaptive_llm_proxy_server_config import AdaptiveLLMProxyServerConfig, ApiFormat


def main() -> None:
    """Run the AdaptiveLLMProxy server with Anthropic-compatible API format."""
    parser = argparse.ArgumentParser(
        description="AdaptiveLLMProxy Server (Anthropic format) - /v1/messages endpoint"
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

    config = AdaptiveLLMProxyServerConfig(host=args.host, port=args.port, api_format=ApiFormat.ANTHROPIC)

    # Build strategy chain
    strategies = []
    
    # Add request buffer if RL logging is enabled (to capture original request)
    if args.enable_rl_logging:
        strategies.append(AdaptiveLLMProxyRequestBufferStrategy())
    
    strategies.append(AdaptiveLLMProxyLiteLLMStrategy())

    # Add RL logging if enabled (must be after LiteLLM to capture responses)
    if args.enable_rl_logging:
        rl_config = AdaptiveLLMProxyRLDataLoggingStrategyConfig(
            log_dir=args.rl_log_dir,
            buffer_size=1,  # Flush immediately for testing
        )
        strategies.append(AdaptiveLLMProxyRLDataLoggingStrategy(rl_config))

    proxy = AdaptiveLLMProxy(strategies)

    run_server(proxy, config, reload=args.reload)


if __name__ == "__main__":
    main()
