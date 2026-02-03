#!/usr/bin/env python3
"""
Python script to launch the NemoSwitchyard OpenCode proxy server.

This is the programmatic equivalent of run_switchyard_opencode.sh.
It provides the same CLI arguments but can also be imported and customized.

Usage:
    # With environment variables
    export OPENAI_API_KEY="your-api-key"
    export OPENAI_BASE_URL="http://127.0.0.1:5000/v1"
    python run_switchyard_opencode.py

    # With CLI arguments
    python run_switchyard_opencode.py --api-key "your-key" --base-url "http://127.0.0.1:5000/v1" --model "your-model"

    # Local vLLM example
    python run_switchyard_opencode.py --base-url "http://127.0.0.1:5000/v1" --model "meta-llama/Llama-3.1-8B-Instruct" --api-key dummy
"""

import argparse
import logging
import os


def create_proxy(
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    rl_log_dir: str = "./rl_data",
    sync_mode: bool = True,
    debug: bool = False,
    debug_truncate: int | None = None,
):
    """
    Create a NemoSwitchyard proxy with the OpenCode strategy chain.

    Args:
        api_key: API key for the backend LLM provider.
        base_url: Base URL for the backend LLM API (include /v1).
        model: Model name to use (overrides model from incoming requests).
        rl_log_dir: Directory for RL data logs.
        sync_mode: If True, flush traces immediately. If False, buffer writes.
        debug: Enable debug printing of request/response.
        debug_truncate: Max characters in debug output (None = no truncation).

    Returns:
        NemoSwitchyard: Configured proxy instance.
    """
    from nemo_switchyard.nemo_switchyard import NemoSwitchyard
    from nemo_switchyard.nemo_switchyard_streaming_data_logging_strategy_config import (
        NemoSwitchyardStreamingDataLoggingStrategyConfig,
    )
    from nemo_switchyard.nemo_switchyard_debug_strategy_config import (
        NemoSwitchyardDebugStrategyConfig,
    )
    from nemo_switchyard.nemo_switchyard_openai_client_strategy_config import (
        NemoSwitchyardOpenAIClientStrategyConfig,
    )
    from nemo_switchyard.strategy import (
        NemoSwitchyardRequestBufferStrategy,
        NemoSwitchyardOpenAIClientStrategy,
        NemoSwitchyardStreamingDataLoggingStrategy,
        NemoSwitchyardDebugStrategy,
    )

    # Configure OpenAI client
    openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
    )

    # Configure streaming data logging
    streaming_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
        log_dir=rl_log_dir,
        sync_mode=sync_mode,
    )

    # Configure debug strategy
    debug_config = NemoSwitchyardDebugStrategyConfig(
        enabled=debug,
        truncate_content=debug_truncate,
    )

    # Build strategy chain:
    # 1. Debug: prints incoming request
    # 2. RequestBuffer: stores original request in ctx.metadata["original_request"]
    # 3. OpenAIClient: makes API call, returns response (may be AsyncStream)
    # 4. StreamingDataLogging: wraps AsyncStream to capture response while forwarding chunks
    # 5. Debug: prints response at the end
    strategies = [
        NemoSwitchyardDebugStrategy(debug_config),
        NemoSwitchyardRequestBufferStrategy(),
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardStreamingDataLoggingStrategy(streaming_config),
        NemoSwitchyardDebugStrategy(debug_config),
    ]

    return NemoSwitchyard(strategies)


def run(
    host: str = "127.0.0.1",
    port: int = 4000,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    rl_log_dir: str = "./rl_data",
    sync_mode: bool = True,
    debug: bool = False,
    debug_truncate: int | None = None,
    reload: bool = False,
):
    """
    Create and run the NemoSwitchyard OpenCode proxy server.

    Args:
        host: Host address to bind the server to.
        port: Port to bind the server to.
        api_key: API key for the backend LLM provider.
        base_url: Base URL for the backend LLM API (include /v1).
        model: Model name to use (overrides model from incoming requests).
        rl_log_dir: Directory for RL data logs.
        sync_mode: If True, flush traces immediately. If False, buffer writes.
        debug: Enable debug printing of request/response.
        debug_truncate: Max characters in debug output (None = no truncation).
        reload: Enable auto-reload for development.
    """
    from nemo_switchyard.server.nemo_switchyard_server import run_server
    from nemo_switchyard.server.nemo_switchyard_server_config import (
        NemoSwitchyardServerConfig,
        ApiFormat,
    )

    # Set log level based on debug flag
    log_level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Resolve API key and base URL: function args take precedence, then env vars
    resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY")
    resolved_base_url = (
        base_url
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
    )

    # Create proxy
    proxy = create_proxy(
        api_key=resolved_api_key,
        base_url=resolved_base_url,
        model=model,
        rl_log_dir=rl_log_dir,
        sync_mode=sync_mode,
        debug=debug,
        debug_truncate=debug_truncate,
    )

    # Create server config
    server_config = NemoSwitchyardServerConfig(
        host=host,
        port=port,
        api_format=ApiFormat.OPENAI,
    )

    logger.info(f"OpenCode proxy starting on {host}:{port}")
    logger.info(f"Session-based logging to: {rl_log_dir}")
    if resolved_base_url:
        logger.info(f"Backend URL: {resolved_base_url}")
    if model:
        logger.info(f"Model override: {model}")
    if debug:
        logger.info("Debug mode enabled - request/response will be printed to terminal")

    run_server(proxy, server_config, reload=reload)


def main():
    """CLI entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="NemoSwitchyard OpenCode Proxy Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using environment variables
  export OPENAI_API_KEY="your-api-key"
  export OPENAI_BASE_URL="https://api.openai.com/v1"
  python run_switchyard_opencode.py

  # Using CLI arguments
  python run_switchyard_opencode.py --api-key "your-key" --base-url "https://api.openai.com/v1"

  # Local vLLM server
  python run_switchyard_opencode.py \\
    --base-url "http://127.0.0.1:5000/v1" \\
    --model "meta-llama/Llama-3.1-8B-Instruct" \\
    --api-key dummy

  # With debug output
  python run_switchyard_opencode.py --debug --debug-truncate 500
        """,
    )

    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address to bind to (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=4000,
        help="Port to bind to (default: 4000)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the backend LLM provider (falls back to OPENAI_API_KEY env var)",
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
        "--rl-log-dir",
        type=str,
        default="./rl_data",
        help="Directory for RL data logs (default: ./rl_data)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug printing of request/response",
    )
    parser.add_argument(
        "--debug-truncate",
        type=int,
        default=None,
        help="Max characters in debug output (default: no truncation)",
    )
    parser.add_argument(
        "--async-mode",
        action="store_true",
        help="Enable async mode for RL logging (buffer until session ends)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )

    args = parser.parse_args()

    run(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        rl_log_dir=args.rl_log_dir,
        sync_mode=not args.async_mode,
        debug=args.debug,
        debug_truncate=args.debug_truncate,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
