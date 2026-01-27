#!/usr/bin/env python3
"""CLI entry point for running the AdaptiveLLMProxy server for OpenCode trace collection."""

import argparse
import logging

from adaptive_llm_proxy.adaptive_llm_proxy import AdaptiveLLMProxy
from adaptive_llm_proxy.adaptive_llm_proxy_rl_data_logging_strategy_config import AdaptiveLLMProxyRLDataLoggingStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_debug_strategy_config import AdaptiveLLMProxyDebugStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_openai_client_strategy_config import AdaptiveLLMProxyOpenAIClientStrategyConfig
from adaptive_llm_proxy.strategy import (
    AdaptiveLLMProxyRequestBufferStrategy,
    AdaptiveLLMProxyOpenAIClientStrategy,
    AdaptiveLLMProxyRLDataLoggingStrategy,
    AdaptiveLLMProxyDebugStrategy,
)
from adaptive_llm_proxy.server.adaptive_llm_proxy_server import run_server
from adaptive_llm_proxy.server.adaptive_llm_proxy_server_config import AdaptiveLLMProxyServerConfig, ApiFormat


def main() -> None:
    """Run the AdaptiveLLMProxy server for OpenCode with RL logging enabled by default."""
    parser = argparse.ArgumentParser(
        description="AdaptiveLLMProxy Server (OpenCode) - /v1/chat/completions endpoint with RL logging"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", "-p", type=int, default=4000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--debug", action="store_true", help="Enable debug printing of request/response")
    parser.add_argument(
        "--rl-log-dir",
        type=str,
        default="./rl_data",
        help="Directory for RL data logs (default: ./rl_data)"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    config = AdaptiveLLMProxyServerConfig(host=args.host, port=args.port, api_format=ApiFormat.OPENAI)

    # Configure OpenAI client (uses OPENAI_API_KEY and OPENAI_BASE_URL env vars)
    openai_config = AdaptiveLLMProxyOpenAIClientStrategyConfig()

    # Configure RL logging (enabled by default for OpenCode trace collection)
    rl_config = AdaptiveLLMProxyRLDataLoggingStrategyConfig(
        log_dir=args.rl_log_dir,
        buffer_size=1,  # Flush immediately for testing
    )

    # Configure debug strategy
    debug_config = AdaptiveLLMProxyDebugStrategyConfig(enabled=args.debug)

    # Build strategy chain:
    # 1. Debug: prints incoming request
    # 2. RequestBuffer: stores original request in ctx.metadata["original_request"]
    # 3. OpenAIClient: makes API call, returns response
    # 4. RLDataLogging: reads ctx.metadata["original_request"] and response, logs data
    # 5. Debug: prints response at the end
    strategies = [
        AdaptiveLLMProxyDebugStrategy(debug_config),  # print request first
        AdaptiveLLMProxyRequestBufferStrategy(),  # buffer request
        AdaptiveLLMProxyOpenAIClientStrategy(openai_config),
        AdaptiveLLMProxyRLDataLoggingStrategy(rl_config),
        AdaptiveLLMProxyDebugStrategy(debug_config),  # print response at end
    ]

    proxy = AdaptiveLLMProxy(strategies)

    logging.getLogger(__name__).info(f"OpenCode proxy starting with RL logging to: {args.rl_log_dir}")
    if args.debug:
        logging.getLogger(__name__).info("Debug mode enabled - request/response will be printed to terminal")
    run_server(proxy, config, reload=args.reload)


if __name__ == "__main__":
    main()
