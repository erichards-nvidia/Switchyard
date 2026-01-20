#!/usr/bin/env python3
"""
NemoLLMProxy LiteLLM Strategy Example Script

This script demonstrates how to use the NemoLLMProxy library
with the LiteLLM strategy for unified access to 100+ LLM providers.

Configuration is loaded from config/nemo_llm_proxy_litellm_strategy_config.default.yaml
"""

import asyncio
import os
import sys
from pathlib import Path

import httpx

# Add src to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent / "production" / "src"))

from nemo_llm_proxy import (
    NemoLLMProxy,
    NemoLLMProxyConfig,
    NemoLLMProxyStrategyEnum,
    NemoLLMProxyLiteLLMStrategyConfig,
)

# Path to the default config file
DEFAULT_CONFIG_PATH = (
    Path(__file__).parent.parent 
    / "production"
    / "config" 
    / "nemo_llm_proxy_litellm_strategy_config.default.yaml"
)


def load_default_config() -> NemoLLMProxyLiteLLMStrategyConfig:
    """Load the default LiteLLM strategy config from YAML."""
    return NemoLLMProxyLiteLLMStrategyConfig.from_yaml(DEFAULT_CONFIG_PATH)


def list_available_models(config: NemoLLMProxyLiteLLMStrategyConfig):
    """Query the API to list available models."""
    print("=" * 60)
    print("Checking available models at API endpoint")
    print("=" * 60)
    
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Warning: OPENAI_API_KEY not set. Cannot query models.")
        return []
    
    api_base = config.api_base
    if not api_base:
        print("Warning: api_base not set in config. Cannot query models.")
        return []
    
    print(f"API Base: {api_base}")
    
    try:
        with httpx.Client() as client:
            response = client.get(
                f"{api_base}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=30.0,
            )
            response.raise_for_status()
            data = response.json()
            
            models = data.get("data", [])
            print(f"Found {len(models)} available models:\n")
            
            for model in models:
                model_id = model.get("id", "unknown")
                owned_by = model.get("owned_by", "unknown")
                print(f"  - {model_id} (owned by: {owned_by})")
            
            print()
            return models
            
    except httpx.HTTPStatusError as e:
        print(f"HTTP Error: {e.response.status_code} - {e.response.text}")
        return []
    except Exception as e:
        print(f"Error querying models: {type(e).__name__}: {e}")
        return []


def example_from_yaml(strategy_config: NemoLLMProxyLiteLLMStrategyConfig):
    """Example: Load LiteLLM configuration from a YAML file."""
    print("=" * 60)
    print("Example 1: Loading LiteLLM config from YAML")
    print("=" * 60)
    
    print(f"Loaded LiteLLM config:")
    print(f"  model: {strategy_config.model}")
    print(f"  api_base: {strategy_config.api_base}")
    print(f"  timeout: {strategy_config.timeout}")
    print(f"  max_retries: {strategy_config.max_retries}")
    
    # Create main config with the strategy
    config = NemoLLMProxyConfig(
        strategies=[NemoLLMProxyStrategyEnum.LITELLM],
        strategy_configs={
            NemoLLMProxyStrategyEnum.LITELLM: strategy_config
        }
    )
    
    # Create proxy
    proxy = NemoLLMProxy(config)
    print(f"Proxy initialized with {len(proxy.strategies)} strategies")
    
    return proxy


def example_programmatic(strategy_config: NemoLLMProxyLiteLLMStrategyConfig):
    """Example: Create LiteLLM configuration programmatically."""
    print("\n" + "=" * 60)
    print("Example 2: Programmatic LiteLLM configuration")
    print("=" * 60)
    
    # Create config programmatically using values from YAML config
    config = NemoLLMProxyConfig(
        strategies=[NemoLLMProxyStrategyEnum.LITELLM],
        strategy_configs={
            NemoLLMProxyStrategyEnum.LITELLM: NemoLLMProxyLiteLLMStrategyConfig(
                model=strategy_config.model,
                api_base=strategy_config.api_base,
                timeout=30.0,
                max_retries=3,
                drop_params=True,
            )
        }
    )
    
    print(f"Created config with strategies: {[s.value for s in config.strategies]}")
    print(f"  model: {strategy_config.model}")
    print(f"  api_base: {strategy_config.api_base}")
    
    # Create proxy
    proxy = NemoLLMProxy(config)
    print(f"Proxy initialized with {len(proxy.strategies)} strategies")
    
    return proxy


def example_different_providers(default_config: NemoLLMProxyLiteLLMStrategyConfig):
    """Example: Using LiteLLM with different providers."""
    print("\n" + "=" * 60)
    print("Example 3: Different LLM providers with LiteLLM")
    print("=" * 60)
    
    # Default provider (from YAML config)
    print(f"Default config (from YAML): model={default_config.model}")
    
    # Anthropic Claude
    anthropic_config = NemoLLMProxyLiteLLMStrategyConfig(
        model="claude-3-opus-20240229",
        timeout=60.0,
    )
    print(f"Anthropic config: model={anthropic_config.model}")
    
    # Azure OpenAI
    azure_config = NemoLLMProxyLiteLLMStrategyConfig(
        model="azure/gpt-4-deployment",
        api_base="https://your-resource.openai.azure.com",
        timeout=30.0,
    )
    print(f"Azure config: model={azure_config.model}")
    
    # Ollama (local)
    ollama_config = NemoLLMProxyLiteLLMStrategyConfig(
        model="ollama/llama2",
        api_base="http://localhost:11434",
        timeout=120.0,
    )
    print(f"Ollama config: model={ollama_config.model}")
    
    # Create proxy with default config
    config = NemoLLMProxyConfig(
        strategies=[NemoLLMProxyStrategyEnum.LITELLM],
        strategy_configs={
            NemoLLMProxyStrategyEnum.LITELLM: default_config
        }
    )
    
    proxy = NemoLLMProxy(config)
    print(f"\nProxy initialized with default provider")
    
    return proxy


def example_sync_completion(proxy: NemoLLMProxy):
    """Example: Make a synchronous completion request."""
    print("\n" + "=" * 60)
    print("Example 4: Synchronous completion")
    print("=" * 60)
    
    # Note: This requires a valid API key set in environment
    # For NVIDIA: export OPENAI_API_KEY=your-nvidia-api-key
    
    try:
        # Model is configured in the strategy, no need to specify here
        response = proxy.completion(
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the capital of France?"},
            ],
            temperature=0.7,
            max_tokens=100,
        )
        
        print("Response received:")
        print(f"  Model: {response.model}")
        print(f"  Content: {response.choices[0].message.content}")
        print(f"  Usage: {response.usage}")
        
        return response
        
    except Exception as e:
        print(f"Error (expected if no API key): {type(e).__name__}: {e}")
        return None


async def example_async_completion(proxy: NemoLLMProxy):
    """Example: Make an asynchronous completion request."""
    print("\n" + "=" * 60)
    print("Example 5: Asynchronous completion")
    print("=" * 60)
    
    try:
        # Model is configured in the strategy, no need to specify here
        response = await proxy.acompletion(
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
            temperature=0.0,
            max_tokens=50,
        )
        
        print("Async response received:")
        print(f"  Model: {response.model}")
        print(f"  Content: {response.choices[0].message.content}")
        
        return response
        
    except Exception as e:
        print(f"Error (expected if no API key): {type(e).__name__}: {e}")
        return None


def example_streaming(proxy: NemoLLMProxy):
    """Example: Streaming completion with LiteLLM."""
    print("\n" + "=" * 60)
    print("Example 6: Streaming completion")
    print("=" * 60)
    
    try:
        # LiteLLM supports streaming natively
        # Model is configured in the strategy, no need to specify here
        response = proxy.completion(
            messages=[
                {"role": "user", "content": "Count from 1 to 5."},
            ],
            stream=True,
        )
        
        print("Streaming response:")
        for chunk in response:
            if chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print()  # Newline after streaming
        
    except Exception as e:
        print(f"Error (expected if no API key): {type(e).__name__}: {e}")


def main():
    """Run all examples."""
    print("\n" + "#" * 60)
    print("# NemoLLMProxy LiteLLM Strategy Examples")
    print("#" * 60)
    print(f"\nConfig file: {DEFAULT_CONFIG_PATH}\n")
    
    # Load the default config from YAML (single source of truth)
    default_config = load_default_config()
    
    # First, list available models from API
    list_available_models(default_config)
    
    # Example 1: Load from YAML
    proxy1 = example_from_yaml(default_config)
    
    # Example 2: Programmatic config
    proxy2 = example_programmatic(default_config)
    
    # Example 3: Different providers
    proxy3 = example_different_providers(default_config)
    
    # Example 4: Sync completion (requires API key)
    example_sync_completion(proxy1)
    
    # Example 5: Async completion (requires API key)
    asyncio.run(example_async_completion(proxy1))
    
    # Example 6: Streaming (requires API key)
    example_streaming(proxy1)
    
    print("\n" + "#" * 60)
    print("# Examples completed!")
    print("#" * 60)


if __name__ == "__main__":
    main()
