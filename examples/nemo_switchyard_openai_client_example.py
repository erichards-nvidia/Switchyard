#!/usr/bin/env python3
"""
NemoSwitchyard OpenAI Client Strategy Example Script

This script demonstrates how to use the NemoSwitchyard library
with the OpenAI Client strategy for direct OpenAI SDK usage.

The OpenAI Client strategy is ideal when:
- You want direct OpenAI SDK usage (not LiteLLM)
- You need custom base_url support (NVIDIA NIM, Azure OpenAI, vLLM, etc.)
- You want fine-grained control over the OpenAI client

Environment variables:
    OPENAI_API_KEY: API key for OpenAI or compatible API
    OPENAI_BASE_URL: Optional base URL for OpenAI-compatible APIs
"""

import asyncio
import os
import sys
from pathlib import Path

# Add package to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent))

from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.strategy import (
    NemoSwitchyardOpenAIClientStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardDebugStrategy,
)
from nemo_switchyard.nemo_switchyard_debug_strategy_config import (
    NemoSwitchyardDebugStrategyConfig,
)


def create_simple_proxy(
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> NemoSwitchyard:
    """
    Create a simple NemoSwitchyard with just the OpenAI Client strategy.

    Args:
        api_key: API key for the backend LLM provider.
        base_url: Base URL for the backend LLM API.
        model: Model name to use (overrides model from incoming requests).

    Returns:
        NemoSwitchyard: Configured proxy instance.
    """
    config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
    )

    strategies = [NemoSwitchyardOpenAIClientStrategy(config)]
    return NemoSwitchyard(strategies)


def create_proxy_with_debug(
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    debug_truncate: int | None = 500,
) -> NemoSwitchyard:
    """
    Create a NemoSwitchyard with OpenAI Client and debug logging.

    This pattern is useful for development and debugging.

    Args:
        api_key: API key for the backend LLM provider.
        base_url: Base URL for the backend LLM API.
        model: Model name to use.
        debug_truncate: Max characters in debug output.

    Returns:
        NemoSwitchyard: Configured proxy instance.
    """
    openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
    )

    debug_config = NemoSwitchyardDebugStrategyConfig(
        enabled=True,
        truncate_content=debug_truncate,
    )

    # Strategy chain:
    # 1. Debug: prints incoming request
    # 2. RequestBuffer: stores original request in ctx.metadata
    # 3. OpenAIClient: makes API call
    # 4. Debug: prints response
    strategies = [
        NemoSwitchyardDebugStrategy(debug_config),
        NemoSwitchyardRequestBufferStrategy(),
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardDebugStrategy(debug_config),
    ]

    return NemoSwitchyard(strategies)


def example_basic_setup():
    """Example: Basic OpenAI Client setup explanation."""
    print("=" * 60)
    print("Example 1: OpenAI Client Strategy Overview")
    print("=" * 60)

    print("""
The OpenAI Client strategy uses the official OpenAI Python SDK directly.

Key features:
- Direct OpenAI SDK usage (no LiteLLM dependency)
- Custom base_url support for OpenAI-compatible APIs
- Model override capability
- Streaming support with token usage capture

Common use cases:
- OpenAI API
- NVIDIA NIM endpoints
- Azure OpenAI
- Local vLLM/Ollama servers
- Any OpenAI-compatible API

Example configuration:

    config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key="your-api-key",
        base_url="https://api.openai.com/v1",  # Optional
        model="gpt-4o",  # Optional model override
    )

    strategies = [NemoSwitchyardOpenAIClientStrategy(config)]
    proxy = NemoSwitchyard(strategies)
""")


def example_sync_completion(proxy: NemoSwitchyard, model: str):
    """Example: Synchronous completion with OpenAI Client."""
    print("\n" + "=" * 60)
    print("Example 2: Synchronous Completion")
    print("=" * 60)

    print(f"Using model: {model}")

    try:
        response = proxy.completion(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Be concise."},
                {"role": "user", "content": "What is the capital of France?"},
            ],
            temperature=0.7,
            max_tokens=100,
        )

        print("Response received:")
        print(f"  Model: {response.model}")
        print(f"  Content: {response.choices[0].message.content}")
        if response.usage:
            print(f"  Usage: {response.usage.prompt_tokens} prompt + {response.usage.completion_tokens} completion = {response.usage.total_tokens} total")

        return response

    except Exception as e:
        print(f"Error (expected if no API key): {type(e).__name__}: {e}")
        return None


async def example_async_completion(proxy: NemoSwitchyard, model: str):
    """Example: Asynchronous completion with OpenAI Client."""
    print("\n" + "=" * 60)
    print("Example 3: Asynchronous Completion")
    print("=" * 60)

    print(f"Using model: {model}")

    try:
        response = await proxy.acompletion(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Be concise."},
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


async def example_streaming(proxy: NemoSwitchyard, model: str):
    """Example: Streaming completion with OpenAI Client."""
    print("\n" + "=" * 60)
    print("Example 4: Streaming Completion")
    print("=" * 60)

    print(f"Using model: {model}")

    try:
        response = await proxy.acompletion(
            model=model,
            messages=[
                {"role": "user", "content": "Count from 1 to 5."},
            ],
            stream=True,
            max_tokens=100,
        )

        print("Streaming response:")
        print("  ", end="", flush=True)
        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print()  # Newline after streaming

    except Exception as e:
        print(f"Error (expected if no API key): {type(e).__name__}: {e}")


def example_custom_endpoints():
    """Example: Using custom endpoints (NVIDIA NIM, vLLM, etc.)."""
    print("\n" + "=" * 60)
    print("Example 5: Custom Endpoints")
    print("=" * 60)

    print("""
The OpenAI Client strategy supports any OpenAI-compatible API via base_url:

# NVIDIA NIM
config = NemoSwitchyardOpenAIClientStrategyConfig(
    api_key=os.environ["NVIDIA_API_KEY"],
    base_url="https://integrate.api.nvidia.com/v1",
    model="meta/llama-3.1-70b-instruct",
)

# Local vLLM server
config = NemoSwitchyardOpenAIClientStrategyConfig(
    api_key="dummy",  # vLLM doesn't require auth
    base_url="http://localhost:8000/v1",
    model="meta-llama/Llama-3.1-8B-Instruct",
)

# Azure OpenAI
config = NemoSwitchyardOpenAIClientStrategyConfig(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    base_url="https://your-resource.openai.azure.com/openai/deployments/your-deployment",
)

# Ollama
config = NemoSwitchyardOpenAIClientStrategyConfig(
    api_key="ollama",  # Ollama doesn't require auth
    base_url="http://localhost:11434/v1",
    model="llama3.1",
)
""")


def example_strategy_chaining():
    """Example: Chaining strategies for production use."""
    print("\n" + "=" * 60)
    print("Example 6: Strategy Chaining")
    print("=" * 60)

    print("""
For production use, chain multiple strategies together:

from nemo_switchyard.strategy import (
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardOpenAIClientStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
    NemoSwitchyardDebugStrategy,
)

# Strategy chain for production with data logging:
strategies = [
    NemoSwitchyardDebugStrategy(debug_config),      # 1. Debug logging
    NemoSwitchyardRequestBufferStrategy(),          # 2. Store original request
    NemoSwitchyardOpenAIClientStrategy(config),     # 3. Make API call
    NemoSwitchyardStreamingDataLoggingStrategy(...), # 4. Log for RL training
    NemoSwitchyardDebugStrategy(debug_config),      # 5. Debug response
]

proxy = NemoSwitchyard(strategies)

This is the pattern used by run_switchyard_opencode.py for the OpenCode
integration with full request/response logging.
""")


async def main():
    """Run all examples."""
    print("\n" + "#" * 60)
    print("# NemoSwitchyard OpenAI Client Strategy Examples")
    print("#" * 60)

    # Check for API key
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")

    if api_key:
        print(f"\nOPENAI_API_KEY is set")
        if base_url:
            print(f"OPENAI_BASE_URL: {base_url}")
    else:
        print("\nNote: OPENAI_API_KEY not set. API calls will fail.")
        print("Set your API key: export OPENAI_API_KEY=your-key")

    # Default model for examples
    default_model = os.environ.get("MODEL", "gpt-4o-mini")
    print(f"Default model: {default_model}")
    print("(Set MODEL env var to change)")

    # Example 1: Overview
    example_basic_setup()

    # Create proxy for API examples
    proxy = create_simple_proxy(
        api_key=api_key,
        base_url=base_url,
    )

    # Example 2: Sync completion (requires API key)
    example_sync_completion(proxy, default_model)

    # Example 3: Async completion (requires API key)
    await example_async_completion(proxy, default_model)

    # Example 4: Streaming (requires API key)
    await example_streaming(proxy, default_model)

    # Example 5: Custom endpoints documentation
    example_custom_endpoints()

    # Example 6: Strategy chaining documentation
    example_strategy_chaining()

    print("\n" + "#" * 60)
    print("# Examples completed!")
    print("#" * 60)


if __name__ == "__main__":
    asyncio.run(main())
