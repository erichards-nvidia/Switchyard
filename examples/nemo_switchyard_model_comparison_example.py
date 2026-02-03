#!/usr/bin/env python3
"""
NemoSwitchyard Model Comparison Strategy Example Script

This script demonstrates how to use the NemoSwitchyard library
with the Model Comparison strategy for A/B testing between two models.

The Model Comparison strategy randomly samples a percentage of traffic
to send to both a base model and a comparison model. The base model's
response is always returned to the user, while both responses are logged
for offline comparison analysis.

Environment variables:
    OPENAI_API_KEY: API key for the base model (OpenAI)
    COMPARISON_API_KEY: API key for the comparison model (optional, defaults to OPENAI_API_KEY)
    BASE_MODEL: Model name for base model (default: gpt-4o-mini)
    COMPARISON_MODEL: Model name for comparison model (default: gpt-4o)
    SAMPLING_RATE: Percentage of traffic to compare (default: 0.5 = 50%)
"""

import asyncio
import json
import os
import sys
from pathlib import Path

# Add package to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent))

from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardModelComparisonStrategy,
    NemoSwitchyardModelComparisonStrategyConfig,
    NemoSwitchyardOpenAIClientStrategyConfig,
    NemoSwitchyardRequestBufferStrategy,
)


def create_comparison_proxy(
    base_model: str,
    comparison_model: str,
    sampling_rate: float = 0.5,
    log_dir: str = "./logs/model_comparison",
) -> tuple[NemoSwitchyard, NemoSwitchyardModelComparisonStrategy]:
    """
    Create a NemoSwitchyard with the Model Comparison strategy.

    Args:
        base_model: The primary model to use (response returned to user)
        comparison_model: The model to compare against
        sampling_rate: Percentage of traffic to sample (0.0-1.0)
        log_dir: Directory for comparison logs

    Returns:
        Tuple of (proxy, comparison_strategy) for access to stats
    """
    # Get API keys from environment
    base_api_key = os.environ.get("OPENAI_API_KEY")
    comparison_api_key = os.environ.get("COMPARISON_API_KEY", base_api_key)

    if not base_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is required")

    # Configure base model
    base_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=base_api_key,
        model=base_model,
    )

    # Configure comparison model
    # You can use different base_url for different providers
    comparison_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=comparison_api_key,
        model=comparison_model,
    )

    # Create the comparison strategy config
    comparison_strategy_config = NemoSwitchyardModelComparisonStrategyConfig(
        base_model_config=base_config,
        comparison_model_config=comparison_config,
        sampling_rate=sampling_rate,
        log_dir=log_dir,
        buffer_size=10,  # Smaller buffer for demo
        flush_interval=5.0,  # Faster flush for demo
    )

    # Create the strategy
    comparison_strategy = NemoSwitchyardModelComparisonStrategy(
        comparison_strategy_config
    )

    # Create the proxy with RequestBufferStrategy first
    # (needed for logging the original request)
    strategies = [
        NemoSwitchyardRequestBufferStrategy(),
        comparison_strategy,
    ]

    proxy = NemoSwitchyard(strategies)
    return proxy, comparison_strategy


def example_basic_usage():
    """Example: Basic usage explanation."""
    print("=" * 60)
    print("Example 1: Model Comparison Strategy Overview")
    print("=" * 60)

    print("""
The Model Comparison strategy enables A/B testing between two models:

1. Configure a base model (response returned to user)
2. Configure a comparison model (for offline analysis)
3. Set a sampling rate (e.g., 0.5 = 50% of requests)

When a request is sampled:
- Both models receive the same request
- The base model's response is returned to the user
- Both responses are logged to a JSONL file

Example configuration:

    config = NemoSwitchyardModelComparisonStrategyConfig(
        base_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
            api_key="...", model="gpt-4o-mini"
        ),
        comparison_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
            api_key="...", model="gpt-4o"
        ),
        sampling_rate=0.1,  # Compare 10% of traffic
        log_dir="./logs/model_comparison",
    )
""")


def example_sync_completion(proxy: NemoSwitchyard, strategy):
    """Example: Synchronous completion with potential comparison."""
    print("\n" + "=" * 60)
    print("Example 2: Synchronous Completion")
    print("=" * 60)

    print("Making 5 requests (some may be sampled for comparison)...\n")

    for i in range(5):
        try:
            response = proxy.completion(
                messages=[
                    {"role": "system", "content": "You are a helpful assistant. Be concise."},
                    {"role": "user", "content": f"What is {i + 1} + {i + 1}?"},
                ],
                temperature=0.0,
                max_tokens=50,
            )

            content = response.choices[0].message.content
            print(f"  Request {i + 1}: {content.strip()}")

        except Exception as e:
            print(f"  Request {i + 1} Error: {type(e).__name__}: {e}")

    # Show stats
    stats = strategy.get_stats()
    print(f"\nStats after sync requests:")
    print(f"  Total requests: {stats['total_requests']}")
    print(f"  Sampled for comparison: {stats['sampled_requests']}")
    print(f"  Entries logged: {stats['entries_logged']}")


async def example_async_completion(proxy: NemoSwitchyard, strategy):
    """Example: Asynchronous completion with parallel comparison."""
    print("\n" + "=" * 60)
    print("Example 3: Asynchronous Completion (parallel comparison)")
    print("=" * 60)

    print("Making 5 async requests (some may be sampled for comparison)...\n")

    for i in range(5):
        try:
            response = await proxy.acompletion(
                messages=[
                    {"role": "system", "content": "You are a helpful assistant. Be concise."},
                    {"role": "user", "content": f"What is the capital of country number {i + 1} alphabetically?"},
                ],
                temperature=0.0,
                max_tokens=100,
            )

            content = response.choices[0].message.content
            print(f"  Request {i + 1}: {content.strip()[:80]}...")

        except Exception as e:
            print(f"  Request {i + 1} Error: {type(e).__name__}: {e}")

    # Show stats
    stats = strategy.get_stats()
    print(f"\nStats after async requests:")
    print(f"  Total requests: {stats['total_requests']}")
    print(f"  Sampled for comparison: {stats['sampled_requests']}")
    print(f"  Effective sampling rate: {stats['effective_rate'] * 100:.1f}%")


async def example_streaming(proxy: NemoSwitchyard, strategy):
    """Example: Streaming completion with comparison."""
    print("\n" + "=" * 60)
    print("Example 4: Streaming Completion")
    print("=" * 60)

    print("Making a streaming request (may be sampled for comparison)...\n")

    try:
        response = await proxy.acompletion(
            messages=[
                {"role": "user", "content": "Count from 1 to 5, with a brief pause between each number."},
            ],
            stream=True,
            max_tokens=100,
        )

        print("  Streaming response: ", end="", flush=True)
        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print()  # Newline after streaming

    except Exception as e:
        print(f"  Streaming Error: {type(e).__name__}: {e}")

    # Show stats
    stats = strategy.get_stats()
    print(f"\nStats after streaming:")
    print(f"  Total requests: {stats['total_requests']}")
    print(f"  Sampled for comparison: {stats['sampled_requests']}")


def example_view_logs(log_dir: str):
    """Example: View the comparison logs."""
    print("\n" + "=" * 60)
    print("Example 5: Viewing Comparison Logs")
    print("=" * 60)

    log_path = Path(log_dir)
    if not log_path.exists():
        print(f"  No logs found at {log_dir}")
        return

    # Find log files
    log_files = list(log_path.glob("model_comparison*.jsonl"))
    if not log_files:
        print(f"  No log files found in {log_dir}")
        return

    print(f"  Found {len(log_files)} log file(s) in {log_dir}\n")

    # Read and display a sample entry
    for log_file in log_files[:1]:  # Just show first file
        print(f"  Sample from {log_file.name}:")
        try:
            with open(log_file, "r") as f:
                for i, line in enumerate(f):
                    if i >= 2:  # Show max 2 entries
                        print(f"  ... and more entries")
                        break
                    entry = json.loads(line)
                    print(f"\n  Entry {i + 1}:")
                    print(f"    UUID: {entry['uuid'][:8]}...")
                    print(f"    Base model: {entry['base_model']}")
                    print(f"    Comparison model: {entry['comparison_model']}")
                    print(f"    Latency (base): {entry['latency_ms']['base']:.1f}ms")
                    print(f"    Latency (comparison): {entry['latency_ms']['comparison']:.1f}ms")
                    if entry.get('base_response', {}).get('content'):
                        content = entry['base_response']['content'][:50]
                        print(f"    Base response: {content}...")
                    if entry.get('comparison_response', {}).get('content'):
                        content = entry['comparison_response']['content'][:50]
                        print(f"    Comparison response: {content}...")
        except Exception as e:
            print(f"  Error reading log: {e}")


async def main():
    """Run all examples."""
    print("\n" + "#" * 60)
    print("# NemoSwitchyard Model Comparison Strategy Examples")
    print("#" * 60)

    # Check for API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("\nNote: OPENAI_API_KEY not set. API calls will fail.")
        print("Set your API key: export OPENAI_API_KEY=your-key")
        example_basic_usage()
        return

    # Get configuration from environment
    base_model = os.environ.get("BASE_MODEL", "gpt-4o-mini")
    comparison_model = os.environ.get("COMPARISON_MODEL", "gpt-4o")
    sampling_rate = float(os.environ.get("SAMPLING_RATE", "0.5"))
    log_dir = "./logs/model_comparison_example"

    print(f"\nConfiguration:")
    print(f"  Base model: {base_model}")
    print(f"  Comparison model: {comparison_model}")
    print(f"  Sampling rate: {sampling_rate * 100:.0f}%")
    print(f"  Log directory: {log_dir}")

    # Example 1: Overview
    example_basic_usage()

    # Create proxy with comparison strategy
    try:
        proxy, strategy = create_comparison_proxy(
            base_model=base_model,
            comparison_model=comparison_model,
            sampling_rate=sampling_rate,
            log_dir=log_dir,
        )
    except Exception as e:
        print(f"\nError creating proxy: {e}")
        return

    # Example 2: Sync completion
    example_sync_completion(proxy, strategy)

    # Example 3: Async completion
    await example_async_completion(proxy, strategy)

    # Example 4: Streaming
    await example_streaming(proxy, strategy)

    # Flush logs before viewing
    strategy.flush()

    # Example 5: View logs
    example_view_logs(log_dir)

    # Final stats
    print("\n" + "=" * 60)
    print("Final Statistics")
    print("=" * 60)
    stats = strategy.get_stats()
    print(f"  Total requests: {stats['total_requests']}")
    print(f"  Sampled for comparison: {stats['sampled_requests']}")
    print(f"  Effective sampling rate: {stats['effective_rate'] * 100:.1f}%")
    print(f"  Entries logged: {stats['entries_logged']}")
    print(f"  Entries flushed: {stats['entries_flushed']}")
    print(f"  Log file: {stats['log_file']}")

    print("\n" + "#" * 60)
    print("# Examples completed!")
    print("#" * 60)


if __name__ == "__main__":
    asyncio.run(main())
