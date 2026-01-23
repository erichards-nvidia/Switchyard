#!/usr/bin/env python3
"""CLI entry point for running the AdaptiveLLMProxy server with Anthropic format."""

import argparse
import logging

from adaptive_llm_proxy.adaptive_llm_proxy import AdaptiveLLMProxy
from adaptive_llm_proxy.adaptive_llm_proxy_routellm_strategy_config import AdaptiveLLMProxyRouteLLMStrategyConfig
from adaptive_llm_proxy.strategy import (
    AdaptiveLLMProxyRouteLLMStrategy,
    AdaptiveLLMProxyLiteLLMStrategy,
)
from adaptive_llm_proxy.server.adaptive_llm_proxy_server import run_server
from adaptive_llm_proxy.server.adaptive_llm_proxy_server_config import AdaptiveLLMProxyServerConfig, ApiFormat


def main() -> None:
    """Run the AdaptiveLLMProxy server with Anthropic-compatible API format."""
    parser = argparse.ArgumentParser(
        description="AdaptiveLLMProxy Server (Anthropic format) - /v1/messages endpoint"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=4000,
        help="Port to bind to (default: 4000)"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development"
    )
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    # Server config from CLI args
    config = AdaptiveLLMProxyServerConfig(
        host=args.host,
        port=args.port,
        api_format=ApiFormat.ANTHROPIC,
    )
    
    # Hardcoded strategy chain with default configs
    routellm_config = AdaptiveLLMProxyRouteLLMStrategyConfig()
    strategies = [
        AdaptiveLLMProxyRouteLLMStrategy(routellm_config),
        AdaptiveLLMProxyLiteLLMStrategy(),
    ]
    
    # Create the proxy with strategies
    proxy = AdaptiveLLMProxy(strategies)
    
    run_server(proxy, config, reload=args.reload)


if __name__ == "__main__":
    main()
