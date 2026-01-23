#!/usr/bin/env python3
"""
AdaptiveLLMProxy Example Script

This script demonstrates how to use the AdaptiveLLMProxy library
as a drop-in replacement for LiteLLM with intelligent model routing.
"""

import asyncio
import sys
from pathlib import Path

# Add package to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent))

from adaptive_llm_proxy import (
    AdaptiveLLMProxy,
    AdaptiveLLMProxyRouteLLMStrategy,
    AdaptiveLLMProxyLiteLLMStrategy,
    AdaptiveLLMProxyRouteLLMStrategyConfig,
)


def example_programmatic():
    """Example: Create strategies programmatically."""
    print("=" * 60)
    print("Example 1: Programmatic configuration")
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
    
    # Create proxy with strategies
    proxy = AdaptiveLLMProxy(strategies)
    print(f"Proxy initialized with {len(proxy.strategies)} strategies")
    
    return proxy


def example_load_strategy_config_from_yaml():
    """Example: Load strategy config from its own YAML file."""
    print("\n" + "=" * 60)
    print("Example 2: Loading strategy config from YAML")
    print("=" * 60)
    
    # Load the RouteLLM strategy config from its own YAML
    strategy_config_path = (
        Path(__file__).parent.parent 
        / "config" 
        / "adaptive_llm_proxy_routellm_strategy_config.default.yaml"
    )
    routellm_config = AdaptiveLLMProxyRouteLLMStrategyConfig.from_yaml(strategy_config_path)
    
    print(f"Router type: {routellm_config.router_type}")
    print(f"Strong model: {routellm_config.strong_model}")
    print(f"Weak model: {routellm_config.weak_model}")
    print(f"Threshold: {routellm_config.threshold}")
    
    # Create strategy instances
    strategies = [
        AdaptiveLLMProxyRouteLLMStrategy(routellm_config),
        AdaptiveLLMProxyLiteLLMStrategy(),
    ]
    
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
    print('    messages=[{"role": "user", "content": "Hello, how are you?"}]')
    print(")")
    print("\n# Uncomment below to make actual API call:")
    print("# response = proxy.completion(")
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
    print('    messages=[{"role": "user", "content": "Hello, how are you?"}]')
    print(")")
    print("\n# Uncomment below to make actual API call:")
    print("# response = await proxy.acompletion(")
    print('#     messages=[{"role": "user", "content": "Hello, how are you?"}]')
    print("# )")
    print("# print(response)")


async def main():
    """Run all examples."""
    print("AdaptiveLLMProxy Examples")
    print("=" * 60)
    print()
    
    # Example 1: Programmatic configuration
    proxy1 = example_programmatic()
    
    # Example 2: Load strategy config from YAML
    proxy2 = example_load_strategy_config_from_yaml()
    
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
