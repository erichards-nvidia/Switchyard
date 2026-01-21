#!/usr/bin/env python3
"""
AdaptiveLLMProxy LiteLLM Strategy Example Script

This script demonstrates how to use the AdaptiveLLMProxy library
with the LiteLLM strategy for unified access to 100+ LLM providers.

The LiteLLM strategy requires no configuration - just set your API keys
as environment variables and specify the model per-request.

Environment variables:
    OPENAI_API_KEY: For OpenAI models
    ANTHROPIC_API_KEY: For Anthropic models
    (See LiteLLM docs for other providers)
"""

import asyncio
import os
import sys
from pathlib import Path

# Add package to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent))

from adaptive_llm_proxy import (
    AdaptiveLLMProxy,
    AdaptiveLLMProxyConfig,
    AdaptiveLLMProxyStrategyEnum,
)


def create_proxy() -> AdaptiveLLMProxy:
    """
    Create a AdaptiveLLMProxy with the LiteLLM strategy.
    
    No configuration needed - just specify the strategy.
    """
    config = AdaptiveLLMProxyConfig(
        strategies=[AdaptiveLLMProxyStrategyEnum.LITELLM]
    )
    return AdaptiveLLMProxy(config)


def example_basic_usage():
    """Example: Basic usage with different providers."""
    print("=" * 60)
    print("Example 1: Basic usage")
    print("=" * 60)
    
    proxy = create_proxy()
    print(f"Proxy initialized with {len(proxy.strategies)} strategy")
    
    # Show the pattern - model is specified per-request
    print("\nUsage pattern:")
    print("  # OpenAI")
    print('  response = proxy.completion(model="openai/gpt-4o", messages=[...])')
    print()
    print("  # Anthropic")
    print('  response = proxy.completion(model="anthropic/claude-sonnet-4-20250514", messages=[...])')
    print()
    print("  # Azure OpenAI")
    print('  response = proxy.completion(model="azure/gpt-4-deployment", messages=[...])')
    print()
    print("  # Ollama (local)")
    print('  response = proxy.completion(model="ollama/llama2", messages=[...])')
    
    return proxy


def example_sync_completion(proxy: AdaptiveLLMProxy, model: str):
    """Example: Make a synchronous completion request."""
    print("\n" + "=" * 60)
    print("Example 2: Synchronous completion")
    print("=" * 60)
    
    print(f"Using model: {model}")
    
    try:
        response = proxy.completion(
            model=model,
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


async def example_async_completion(proxy: AdaptiveLLMProxy, model: str):
    """Example: Make an asynchronous completion request."""
    print("\n" + "=" * 60)
    print("Example 3: Asynchronous completion")
    print("=" * 60)
    
    print(f"Using model: {model}")
    
    try:
        response = await proxy.acompletion(
            model=model,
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


def example_streaming(proxy: AdaptiveLLMProxy, model: str):
    """Example: Streaming completion with LiteLLM."""
    print("\n" + "=" * 60)
    print("Example 4: Streaming completion")
    print("=" * 60)
    
    print(f"Using model: {model}")
    
    try:
        response = proxy.completion(
            model=model,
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


def example_multiple_providers(proxy: AdaptiveLLMProxy):
    """Example: Using multiple providers with the same proxy."""
    print("\n" + "=" * 60)
    print("Example 5: Multiple providers with same proxy")
    print("=" * 60)
    
    print("The same proxy can call different providers - just change the model:")
    print()
    
    providers = [
        ("openai/gpt-4o", "OPENAI_API_KEY"),
        ("anthropic/claude-sonnet-4-20250514", "ANTHROPIC_API_KEY"),
        ("ollama/llama2", "(local, no key needed)"),
    ]
    
    for model, key_env in providers:
        print(f"  Model: {model}")
        print(f"    API Key env: {key_env}")
        print()


def main():
    """Run all examples."""
    print("\n" + "#" * 60)
    print("# AdaptiveLLMProxy LiteLLM Strategy Examples")
    print("#" * 60)
    
    # Check for API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        print(f"\nOPENAI_API_KEY is set")
    else:
        print("\nNote: OPENAI_API_KEY not set. API calls will fail.")
        print("Set your API key: export OPENAI_API_KEY=your-key")
    
    # Default model for examples
    # Change this to match your available models/API keys
    default_model = os.environ.get("MODEL", "openai/gpt-4o")
    print(f"Default model: {default_model}")
    print("(Set MODEL env var to change)")
    
    # Example 1: Basic usage
    proxy = example_basic_usage()
    
    # Example 2: Sync completion (requires API key)
    example_sync_completion(proxy, default_model)
    
    # Example 3: Async completion (requires API key)
    asyncio.run(example_async_completion(proxy, default_model))
    
    # Example 4: Streaming (requires API key)
    example_streaming(proxy, default_model)
    
    # Example 5: Multiple providers
    example_multiple_providers(proxy)
    
    print("\n" + "#" * 60)
    print("# Examples completed!")
    print("#" * 60)


if __name__ == "__main__":
    main()
