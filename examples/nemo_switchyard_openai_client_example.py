#!/usr/bin/env python3
"""
NemoSwitchyard OpenAI Client Strategy Example

This example demonstrates how to use the OpenAI Client strategy for direct
OpenAI SDK usage with support for custom endpoints (NVIDIA NIM, vLLM, etc.)

Configuration (in priority order):
    1. Environment variables: NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL
    2. Secrets file: secrets/secrets.json

Usage:
    export NVIDIA_API_KEY="your-api-key"
    python examples/nemo_switchyard_openai_client_example.py
"""

import asyncio
import sys
from pathlib import Path

# Add package to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent))

from examples.utils import get_config, print_config, check_api_key
from nemo_switchyard import NemoSwitchyard, NemoSwitchyardOpenAIClientStrategyConfig
from nemo_switchyard.strategy import (
    NemoSwitchyardOpenAIClientStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardDebugStrategy,
)
from nemo_switchyard.config.nemo_switchyard_debug_strategy_config import (
    NemoSwitchyardDebugStrategyConfig,
)


async def run_examples():
    """Run OpenAI Client examples."""

    # Load and validate configuration
    config = get_config()
    if not check_api_key(config):
        return

    print_config(config)

    api_key = config["api_key"]
    base_url = config["base_url"]
    model = config["model"]

    # ==========================================================================
    # Create OpenAI Client Strategy
    # ==========================================================================

    openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
        api_key=api_key,
        base_url=base_url,
    )

    proxy = NemoSwitchyard([
        NemoSwitchyardOpenAIClientStrategy(openai_config),
    ])

    print(f"Created proxy with {len(proxy.strategies)} strategy")
    print()

    # ==========================================================================
    # Synchronous Completion
    # ==========================================================================

    print("=" * 60)
    print("Synchronous Completion")
    print("=" * 60)

    response = proxy.completion(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant. Be concise."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        temperature=0.7,
        max_tokens=100,
    )

    print(f"Model: {response.model}")
    print(f"Response: {response.choices[0].message.content}")
    if response.usage:
        print(f"Tokens: {response.usage.total_tokens}")
    print()

    # ==========================================================================
    # Asynchronous Completion
    # ==========================================================================

    print("=" * 60)
    print("Asynchronous Completion")
    print("=" * 60)

    response = await proxy.acompletion(
        model=model,
        messages=[
            {"role": "user", "content": "What is 2 + 2?"},
        ],
        temperature=0.0,
        max_tokens=50,
    )

    print(f"Model: {response.model}")
    print(f"Response: {response.choices[0].message.content}")
    print()

    # ==========================================================================
    # Streaming Completion
    # ==========================================================================

    print("=" * 60)
    print("Streaming Completion")
    print("=" * 60)

    stream = await proxy.acompletion(
        model=model,
        messages=[
            {"role": "user", "content": "Count from 1 to 5."},
        ],
        stream=True,
        max_tokens=100,
    )

    print("Response: ", end="", flush=True)
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print("\n")

    # ==========================================================================
    # With Debug Logging
    # ==========================================================================

    print("=" * 60)
    print("With Debug Strategy")
    print("=" * 60)

    debug_config = NemoSwitchyardDebugStrategyConfig(
        enabled=True,
        truncate_content=200,
    )

    proxy_with_debug = NemoSwitchyard([
        NemoSwitchyardDebugStrategy(debug_config),
        NemoSwitchyardRequestBufferStrategy(),
        NemoSwitchyardOpenAIClientStrategy(openai_config),
        NemoSwitchyardDebugStrategy(debug_config),
    ])

    print("Making request with debug logging enabled...")
    print("-" * 40)

    response = await proxy_with_debug.acompletion(
        model=model,
        messages=[
            {"role": "user", "content": "Say hello!"},
        ],
        max_tokens=50,
    )

    print("-" * 40)
    print(f"Final response: {response.choices[0].message.content}")
    print()

    print("=" * 60)
    print("Examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(run_examples())
