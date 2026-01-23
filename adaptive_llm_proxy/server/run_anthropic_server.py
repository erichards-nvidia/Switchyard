#!/usr/bin/env python3
"""CLI entry point for running the AdaptiveLLMProxy server with Anthropic format."""

import argparse
import logging

from adaptive_llm_proxy.adaptive_llm_proxy import AdaptiveLLMProxy
from adaptive_llm_proxy.adaptive_llm_proxy_strategy_enum import AdaptiveLLMProxyStrategyEnum
from adaptive_llm_proxy.strategy import (
    AdaptiveLLMProxyStrategy,
    AdaptiveLLMProxyRouteLLMStrategy,
    AdaptiveLLMProxyLiteLLMStrategy,
    AdaptiveLLMProxyStatsStrategy,
    AdaptiveLLMProxyAnthropicToOpenAIStrategy,
    AdaptiveLLMProxyOpenAIToAnthropicStrategy,
)
from adaptive_llm_proxy.server.adaptive_llm_proxy_server import run_server
from adaptive_llm_proxy.server.adaptive_llm_proxy_server_config import AdaptiveLLMProxyServerConfig, ApiFormat


# Mapping from strategy enum to strategy class
STRATEGY_CLASSES: dict[AdaptiveLLMProxyStrategyEnum, type[AdaptiveLLMProxyStrategy]] = {
    AdaptiveLLMProxyStrategyEnum.ROUTELLM: AdaptiveLLMProxyRouteLLMStrategy,
    AdaptiveLLMProxyStrategyEnum.LITELLM: AdaptiveLLMProxyLiteLLMStrategy,
    AdaptiveLLMProxyStrategyEnum.STATS: AdaptiveLLMProxyStatsStrategy,
    AdaptiveLLMProxyStrategyEnum.ANTHROPIC_TO_OPENAI: AdaptiveLLMProxyAnthropicToOpenAIStrategy,
    AdaptiveLLMProxyStrategyEnum.OPENAI_TO_ANTHROPIC: AdaptiveLLMProxyOpenAIToAnthropicStrategy,
}


def main() -> None:
    """Run the AdaptiveLLMProxy server with Anthropic-compatible API format."""
    parser = argparse.ArgumentParser(
        description="AdaptiveLLMProxy Server (Anthropic format) - /v1/messages endpoint"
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
    config = AdaptiveLLMProxyServerConfig.from_yaml(args.config)
    
    # Force Anthropic format
    config.api_format = ApiFormat.ANTHROPIC
    
    if args.host is not None:
        config.host = args.host
    if args.port is not None:
        config.port = args.port
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    # Create strategy instances from config
    strategies: list[AdaptiveLLMProxyStrategy] = []
    for strategy_enum in config.strategies:
        strategy_class = STRATEGY_CLASSES[strategy_enum]
        strategy_config = config.strategy_configs.get(strategy_enum)
        
        if strategy_config is not None:
            strategy = strategy_class(strategy_config)
        else:
            strategy = strategy_class()
        
        strategies.append(strategy)
    
    # Create the proxy with strategies
    proxy = AdaptiveLLMProxy(strategies)
    
    run_server(proxy, config, reload=args.reload)


if __name__ == "__main__":
    main()
