#!/usr/bin/env python3
"""
AdaptiveLLMProxy Example Script

This script demonstrates how to use the AdaptiveLLMProxy library
with different strategy configurations.
"""

import asyncio
import sys
from pathlib import Path

# Add package to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent))

from adaptive_llm_proxy import (
    AdaptiveLLMProxy,
    AdaptiveLLMProxyNoOpStrategy,
    AdaptiveLLMProxyLiteLLMStrategy,
    AdaptiveLLMProxyRouteLLMStrategy,
    AdaptiveLLMProxyRouteLLMStrategyConfig,
)


def example_noop_strategy():
    """Example: NoOp strategy (pass-through, does nothing)."""
    print("=" * 60)
    print("Example 1: NoOp strategy (pass-through)")
    print("=" * 60)

    # NoOp + LiteLLM - simplest setup, NoOp does nothing
    strategies = [
        AdaptiveLLMProxyNoOpStrategy(),
        AdaptiveLLMProxyLiteLLMStrategy(),
    ]

    print(f"Created {len(strategies)} strategies:")
    for s in strategies:
        print(f"  - {s.__class__.__name__}")

    # Create proxy with strategies
    proxy = AdaptiveLLMProxy(strategies)
    print(f"Proxy initialized with {len(proxy.strategies)} strategies")

    return proxy


def example_routellm_strategy():
    """Example: RouteLLM strategy for intelligent model routing."""
    print("\n" + "=" * 60)
    print("Example 2: RouteLLM strategy (intelligent routing)")
    print("=" * 60)

    # Create strategy configs
    routellm_config = AdaptiveLLMProxyRouteLLMStrategyConfig(
        router_type="mf",
        strong_model="gpt-4",
        weak_model="gpt-3.5-turbo",
        threshold=0.5,
    )

    # Create strategy instances
    strategies = [
        AdaptiveLLMProxyRouteLLMStrategy(routellm_config),
        AdaptiveLLMProxyLiteLLMStrategy(),
    ]

    print(f"Created {len(strategies)} strategies:")
    for s in strategies:
        print(f"  - {s.__class__.__name__}")

    print(f"\nRouteLLM config:")
    print(f"  Router type: {routellm_config.router_type}")
    print(f"  Strong model: {routellm_config.strong_model}")
    print(f"  Weak model: {routellm_config.weak_model}")
    print(f"  Threshold: {routellm_config.threshold}")

    # Create proxy with strategies
    proxy = AdaptiveLLMProxy(strategies)
    print(f"Proxy initialized with {len(proxy.strategies)} strategies")

    return proxy


def example_litellm_only():
    """Example: Use LiteLLM strategy only (simplest case)."""
    print("\n" + "=" * 60)
    print("Example 3: LiteLLM only (no routing)")
    print("=" * 60)

    # Just LiteLLM - no routing, direct pass-through
    strategies = [AdaptiveLLMProxyLiteLLMStrategy()]

    proxy = AdaptiveLLMProxy(strategies)
    print(f"Proxy initialized with {len(proxy.strategies)} strategy (LiteLLM only)")

    return proxy


def example_sync_completion(proxy: AdaptiveLLMProxy):
    """Example: Make a synchronous completion call."""
    print("\n" + "=" * 60)
    print("Example 4: Sync completion call")
    print("=" * 60)

    # This would make an actual API call when properly configured
    # For demonstration, we just show the API:
    print("Sync call: proxy.completion(")
    print('    model="openai/gpt-4o",')
    print('    messages=[{"role": "user", "content": "Hello, how are you?"}]')
    print(")")
    print("\n# Uncomment below to make actual API call:")
    print("# response = proxy.completion(")
    print('#     model="openai/gpt-4o",')
    print('#     messages=[{"role": "user", "content": "Hello, how are you?"}]')
    print("# )")
    print("# print(response)")


async def example_async_completion(proxy: AdaptiveLLMProxy):
    """Example: Make an asynchronous completion call."""
    print("\n" + "=" * 60)
    print("Example 5: Async completion call")
    print("=" * 60)

    # This would make an actual API call when properly configured
    # For demonstration, we just show the API:
    print("Async call: await proxy.acompletion(")
    print('    model="openai/gpt-4o",')
    print('    messages=[{"role": "user", "content": "Hello, how are you?"}]')
    print(")")
    print("\n# Uncomment below to make actual API call:")
    print("# response = await proxy.acompletion(")
    print('#     model="openai/gpt-4o",')
    print('#     messages=[{"role": "user", "content": "Hello, how are you?"}]')
    print("# )")
    print("# print(response)")


async def main():
    """Run all examples."""
    print("AdaptiveLLMProxy Examples")
    print("=" * 60)
    print()

    # Example 1: NoOp strategy (pass-through)
    proxy1 = example_noop_strategy()

    # Example 2: RouteLLM strategy
    proxy2 = example_routellm_strategy()

    # Example 3: LiteLLM only
    proxy3 = example_litellm_only()

    # Example 4: Sync completion (demonstration)
    example_sync_completion(proxy1)

    # Example 5: Async completion (demonstration)
    await example_async_completion(proxy1)

    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
