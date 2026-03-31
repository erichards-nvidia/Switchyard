#!/usr/bin/env python3
"""
NemoSwitchyard Strategy Chaining Example

This example demonstrates how to chain multiple strategies together to build
a complete LLM proxy pipeline with request buffering, API calls, and logging.

Configuration (in priority order):
    1. Environment variables: NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL
    2. Secrets file: secrets/secrets.json

Usage:
    export NVIDIA_API_KEY="your-api-key"
    python examples/nemo_switchyard_example.py
"""

import asyncio
import json
import sys
from pathlib import Path

# Add package to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent))

from examples.utils import get_config, print_config, check_api_key
from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardOpenAIClientStrategyConfig,
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)
from nemo_switchyard.strategy import (
    NemoSwitchyardOpenAIClientStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
    NemoSwitchyardDebugStrategy,
    NemoSwitchyardNoOpStrategy,
)
from nemo_switchyard.config.nemo_switchyard_debug_strategy_config import (
    NemoSwitchyardDebugStrategyConfig,
)


async def run_examples():
    """Run strategy chaining examples."""

    # Load and validate configuration
    config = get_config()
    if not check_api_key(config):
        return

    print_config(config)

    api_key = config["api_key"]
    base_url = config["base_url"]
    model = config["model"]

    # ==========================================================================
    # Example 1: Minimal Setup (Single Strategy)
    # ==========================================================================

    print("=" * 60)
    print("Example 1: Minimal Setup")
    print("=" * 60)

    openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=api_key,
        base_url=base_url,
    )

    proxy_minimal = NemoSwitchyard([
        NemoSwitchyardOpenAIClientStrategy(openai_config),
    ])

    print(f"Created minimal proxy with {len(proxy_minimal.strategies)} strategy")

    response = proxy_minimal.completion(
        model=model,
        messages=[{"role": "user", "content": "Say hello!"}],
        max_tokens=50,
    )

    print(f"Response: {response.choices[0].message.content}")
    print()

    # ==========================================================================
    # Example 2: With Request Buffer and Debug
    # ==========================================================================

    print("=" * 60)
    print("Example 2: With Debug Logging")
    print("=" * 60)

    debug_config = NemoSwitchyardDebugStrategyConfig(
        enabled=True,
        truncate_content=100,
    )

    # Strategy chain:
    # 1. Debug - prints incoming request
    # 2. RequestBuffer - stores original request in ctx.metadata
    # 3. OpenAIClient - makes the API call
    # 4. Debug - prints the response
    proxy_debug = NemoSwitchyard([
        NemoSwitchyardDebugStrategy(debug_config),
        NemoSwitchyardRequestBufferStrategy(),
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardDebugStrategy(debug_config),
    ])

    print(f"Created debug proxy with {len(proxy_debug.strategies)} strategies")
    print("Strategy chain: Debug -> RequestBuffer -> OpenAIClient -> Debug")
    print("-" * 40)

    response = await proxy_debug.acompletion(
        model=model,
        messages=[{"role": "user", "content": "What is 2+2?"}],
        max_tokens=50,
    )

    print("-" * 40)
    print(f"Final: {response.choices[0].message.content}")
    print()

    # ==========================================================================
    # Example 3: With Streaming Data Logging
    # ==========================================================================

    print("=" * 60)
    print("Example 3: With Streaming Data Logging")
    print("=" * 60)

    log_dir = "./logs/example_streaming_data"

    logging_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
        log_dir=log_dir,
    )

    # Strategy chain for data collection:
    # 1. RequestBuffer - stores original request (required for logging)
    # 2. OpenAIClient - makes the API call
    # 3. StreamingDataLogging - logs request/response as JSON traces
    proxy_rl = NemoSwitchyard([
        NemoSwitchyardRequestBufferStrategy(),
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardStreamingDataLoggingStrategy(logging_config),
    ])

    print(f"Created logging proxy with {len(proxy_rl.strategies)} strategies")
    print("Strategy chain: RequestBuffer -> OpenAIClient -> StreamingDataLogging")
    print(f"Logs will be written to: {log_dir}")

    response = await proxy_rl.acompletion(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of Japan?"},
        ],
        max_tokens=50,
    )

    print(f"Response: {response.choices[0].message.content}")

    # Check the logged data
    log_path = Path(log_dir)
    if log_path.exists():
        log_files = list(log_path.glob("*.jsonl"))
        if log_files:
            print(f"\nLogged to: {log_files[0]}")
            with open(log_files[0]) as f:
                for line in f:
                    entry = json.loads(line)
                    print(f"  UUID: {entry['uuid'][:8]}...")
                    print(f"  Messages: {len(entry['messages'])} messages")
    print()

    # ==========================================================================
    # Example 4: NoOp Strategy (Pass-through)
    # ==========================================================================

    print("=" * 60)
    print("Example 4: NoOp Strategy")
    print("=" * 60)

    # NoOp strategy does nothing - useful for testing or conditional chains
    proxy_noop = NemoSwitchyard([
        NemoSwitchyardNoOpStrategy(),  # Does nothing, just passes data through
        NemoSwitchyardOpenAIClientStrategy(openai_config),
    ])

    print(f"Created proxy with NoOp + OpenAIClient")
    print("NoOp strategy is useful for testing or as a placeholder")

    response = await proxy_noop.acompletion(
        model=model,
        messages=[{"role": "user", "content": "Name a color."}],
        max_tokens=20,
    )

    print(f"Response: {response.choices[0].message.content}")
    print()

    print("=" * 60)
    print("Examples completed!")
    print("=" * 60)
    print()
    print("Key takeaways:")
    print("  - Strategies are chained in order")
    print("  - Each strategy processes data and passes to next")
    print("  - RequestBuffer stores original request for logging strategies")
    print("  - Debug strategy prints request/response for development")
    print("  - RLDataLogging captures data for model training")


if __name__ == "__main__":
    asyncio.run(run_examples())
