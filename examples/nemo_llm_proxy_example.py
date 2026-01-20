#!/usr/bin/env python3
"""
NemoLLMProxy Example Script

This script demonstrates how to use the NemoLLMProxy library
as a drop-in replacement for LiteLLM with intelligent model routing.
"""

import asyncio
import sys
from pathlib import Path

# Add src to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent / "production" / "src"))

from nemo_llm_proxy import (
    NemoLLMProxy,
    NemoLLMProxyConfig,
    NemoLLMProxyStrategyEnum,
    NemoLLMProxyRouteLLMStrategyConfig,
)


def example_from_yaml():
    """Example: Load configuration from a YAML file."""
    print("=" * 60)
    print("Example 1: Loading config from YAML")
    print("=" * 60)
    
    # Load config from YAML
    config_path = Path(__file__).parent.parent / "production" / "config" / "nemo_llm_proxy_config.example.yaml"
    config = NemoLLMProxyConfig.from_yaml(config_path)
    
    print(f"Loaded strategies: {[s.value for s in config.strategies]}")
    print(f"Strategy configs: {config.strategy_configs}")
    
    # Create proxy
    proxy = NemoLLMProxy(config)
    print(f"Proxy initialized with {len(proxy.strategies)} strategies")
    
    return proxy


def example_programmatic():
    """Example: Create configuration programmatically."""
    print("\n" + "=" * 60)
    print("Example 2: Programmatic configuration")
    print("=" * 60)
    
    # Create config programmatically
    config = NemoLLMProxyConfig(
        strategies=[NemoLLMProxyStrategyEnum.ROUTELLM],
        strategy_configs={
            NemoLLMProxyStrategyEnum.ROUTELLM: NemoLLMProxyRouteLLMStrategyConfig(
                router_type="mf",
                strong_model="gpt-4",
                weak_model="gpt-3.5-turbo",
                threshold=0.5,
            )
        }
    )
    
    print(f"Created config with strategies: {[s.value for s in config.strategies]}")
    
    # Create proxy
    proxy = NemoLLMProxy(config)
    print(f"Proxy initialized with {len(proxy.strategies)} strategies")
    
    return proxy


def example_load_strategy_config_separately():
    """Example: Load strategy config from its own YAML file."""
    print("\n" + "=" * 60)
    print("Example 3: Loading strategy config separately")
    print("=" * 60)
    
    # Load the RouteLLM strategy config from its own YAML
    strategy_config_path = (
        Path(__file__).parent.parent 
        / "config" 
        / "nemo_llm_proxy_routellm_strategy_config.default.yaml"
    )
    routellm_config = NemoLLMProxyRouteLLMStrategyConfig.from_yaml(strategy_config_path)
    
    print(f"Router type: {routellm_config.router_type}")
    print(f"Strong model: {routellm_config.strong_model}")
    print(f"Weak model: {routellm_config.weak_model}")
    print(f"Threshold: {routellm_config.threshold}")
    
    # Use the loaded strategy config in a proxy config
    config = NemoLLMProxyConfig(
        strategies=[NemoLLMProxyStrategyEnum.ROUTELLM],
        strategy_configs={
            NemoLLMProxyStrategyEnum.ROUTELLM: routellm_config
        }
    )
    
    proxy = NemoLLMProxy(config)
    print(f"Proxy initialized with {len(proxy.strategies)} strategies")
    
    return proxy


def example_sync_completion(proxy: NemoLLMProxy):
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


async def example_async_completion(proxy: NemoLLMProxy):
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
    print("NemoLLMProxy Examples")
    print("=" * 60)
    print()
    
    # Example 1: Load from YAML
    proxy1 = example_from_yaml()
    
    # Example 2: Programmatic configuration
    proxy2 = example_programmatic()
    
    # Example 3: Load strategy config separately
    proxy3 = example_load_strategy_config_separately()
    
    # Example 4: Sync completion (demonstration)
    example_sync_completion(proxy1)
    
    # Example 5: Async completion (demonstration)
    await example_async_completion(proxy1)
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
