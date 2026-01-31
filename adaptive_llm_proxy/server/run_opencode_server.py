#!/usr/bin/env python3
"""CLI entry point for running the AdaptiveLLMProxy server for OpenCode trace collection."""

import argparse
import logging
import os

from adaptive_llm_proxy.adaptive_llm_proxy import AdaptiveLLMProxy
from adaptive_llm_proxy.adaptive_llm_proxy_streaming_data_logging_strategy_config import AdaptiveLLMProxyStreamingDataLoggingStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_debug_strategy_config import AdaptiveLLMProxyDebugStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_openai_client_strategy_config import AdaptiveLLMProxyOpenAIClientStrategyConfig
from adaptive_llm_proxy.strategy import (
    AdaptiveLLMProxyRequestBufferStrategy,
    AdaptiveLLMProxyOpenAIClientStrategy,
    AdaptiveLLMProxyStreamingDataLoggingStrategy,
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
        "--no-session-logging",
        action="store_true",
        help="Disable session-based logging (default: enabled). When disabled, all entries go to a single JSONL file."
    )
    args = parser.parse_args()

    # Set log level based on debug flag
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    config = AdaptiveLLMProxyServerConfig(host=args.host, port=args.port, api_format=ApiFormat.OPENAI)

    # Resolve API key and base URL: CLI args take precedence, then env vars
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")

    # Configure OpenAI client
    openai_config = AdaptiveLLMProxyOpenAIClientStrategyConfig(
        api_key=api_key,
        base_url=base_url,
        model=args.model,
    )

    # Configure streaming data logging (enabled by default for OpenCode trace collection)
    # This strategy wraps streaming responses to capture the full assistant response
    # Session-based logging is ON by default (one file per session)
    streaming_config = AdaptiveLLMProxyStreamingDataLoggingStrategyConfig(
        log_dir=args.rl_log_dir,
        buffer_size=1,  # Flush immediately for testing
        session_based_logging=not args.no_session_logging,
    )

    # Configure debug strategy
    # truncate_content: None means no truncation, 0 from CLI also means no truncation
    truncate_limit = None if args.debug_truncate == 0 else args.debug_truncate
    debug_config = AdaptiveLLMProxyDebugStrategyConfig(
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
        AdaptiveLLMProxyDebugStrategy(debug_config),  # print request first
        AdaptiveLLMProxyRequestBufferStrategy(),  # buffer request
        AdaptiveLLMProxyOpenAIClientStrategy(openai_config),
        AdaptiveLLMProxyStreamingDataLoggingStrategy(streaming_config),
        AdaptiveLLMProxyDebugStrategy(debug_config),  # print response at end
    ]

    proxy = AdaptiveLLMProxy(strategies)

    logging.getLogger(__name__).info(f"OpenCode proxy starting with streaming data logging to: {args.rl_log_dir}")
    if not args.no_session_logging:
        logging.getLogger(__name__).info("Session-based logging enabled (default) - one JSON file per session")
    else:
        logging.getLogger(__name__).info("Session-based logging disabled - all entries go to single JSONL file")
    if args.debug:
        logging.getLogger(__name__).info("Debug mode enabled - request/response will be printed to terminal")
    run_server(proxy, config, reload=args.reload)


if __name__ == "__main__":
    main()
