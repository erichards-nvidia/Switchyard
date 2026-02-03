#!/usr/bin/env python3
"""
NemoSwitchyard Model Comparison Strategy Example

This example demonstrates A/B testing between two models. The strategy randomly
samples a percentage of traffic to send to both models, logging results for
offline comparison analysis.

Configuration (in priority order):
    1. Environment variables: NVIDIA_API_KEY, NVIDIA_BASE_URL
    2. Secrets file: secrets/secrets.json

Usage:
    export NVIDIA_API_KEY="your-api-key"
    python examples/nemo_switchyard_model_comparison_example.py
"""

import asyncio
import json
import os
import sys
from pathlib import Path

# Add package to path for development (not needed when installed via pip)
sys.path.insert(0, str(Path(__file__).parent.parent))

from examples.utils import get_config, check_api_key
from nemo_switchyard import (
    NemoSwitchyard,
    NemoSwitchyardModelComparisonStrategy,
    NemoSwitchyardModelComparisonStrategyConfig,
    NemoSwitchyardOpenAIClientStrategyConfig,
    NemoSwitchyardRequestBufferStrategy,
)


# Model comparison specific defaults
DEFAULT_BASE_MODEL = "meta/llama-3.1-8b-instruct"
DEFAULT_COMPARISON_MODEL = "meta/llama-3.1-70b-instruct"
DEFAULT_SAMPLING_RATE = 0.5


async def run_examples():
    """Run model comparison examples."""

    # Load configuration
    config = get_config()
    if not check_api_key(config):
        return

    api_key = config["api_key"]
    base_url = config["base_url"]
    base_model = os.environ.get("BASE_MODEL") or DEFAULT_BASE_MODEL
    comparison_model = os.environ.get("COMPARISON_MODEL") or DEFAULT_COMPARISON_MODEL
    sampling_rate = float(os.environ.get("SAMPLING_RATE", DEFAULT_SAMPLING_RATE))
    log_dir = "./logs/model_comparison_example"

    print("Configuration:")
    print(f"  API Key: {'*' * 8}...{api_key[-4:]}")
    print(f"  Base URL: {base_url}")
    print(f"  Base model: {base_model}")
    print(f"  Comparison model: {comparison_model}")
    print(f"  Sampling rate: {sampling_rate * 100:.0f}%")
    print(f"  Log directory: {log_dir}")
    print()

    # ==========================================================================
    # Create Model Comparison Strategy
    # ==========================================================================

    comparison_config = NemoSwitchyardModelComparisonStrategyConfig(
        base_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
            api_key=api_key,
            base_url=base_url,
            model=base_model,
        ),
        comparison_model_config=NemoSwitchyardOpenAIClientStrategyConfig(
            api_key=api_key,
            base_url=base_url,
            model=comparison_model,
        ),
        sampling_rate=sampling_rate,
        log_dir=log_dir,
        buffer_size=5,  # Small buffer for demo (flush quickly)
    )

    comparison_strategy = NemoSwitchyardModelComparisonStrategy(comparison_config)

    proxy = NemoSwitchyard([
        NemoSwitchyardRequestBufferStrategy(),
        comparison_strategy,
    ])

    print(f"Created proxy with {len(proxy.strategies)} strategies")
    print()

    # ==========================================================================
    # Make Requests (some will be sampled for comparison)
    # ==========================================================================

    print("=" * 60)
    print("Making Requests")
    print("=" * 60)

    questions = [
        "What is 2 + 2?",
        "What is the capital of France?",
        "What color is the sky?",
        "How many days in a week?",
        "What is the largest planet?",
    ]

    for i, question in enumerate(questions):
        print(f"\nRequest {i + 1}: {question}")

        response = await proxy.acompletion(
            messages=[
                {"role": "system", "content": "Answer in one sentence."},
                {"role": "user", "content": question},
            ],
            max_tokens=50,
        )

        print(f"Response: {response.choices[0].message.content.strip()}")

    print()

    # ==========================================================================
    # Check Statistics
    # ==========================================================================

    print("=" * 60)
    print("Statistics")
    print("=" * 60)

    stats = comparison_strategy.get_stats()
    print(f"Total requests: {stats['total_requests']}")
    print(f"Sampled for comparison: {stats['sampled_requests']}")
    print(f"Effective sampling rate: {stats['effective_rate'] * 100:.1f}%")
    print(f"Entries logged: {stats['entries_logged']}")
    print()

    # ==========================================================================
    # Flush and View Logs
    # ==========================================================================

    print("=" * 60)
    print("Comparison Logs")
    print("=" * 60)

    comparison_strategy.flush()

    log_path = Path(log_dir)
    log_files = list(log_path.glob("model_comparison*.jsonl"))

    if not log_files:
        print("No comparison logs found (no requests were sampled)")
    else:
        log_file = log_files[0]
        print(f"Log file: {log_file}")
        print()

        with open(log_file, "r") as f:
            for i, line in enumerate(f):
                if i >= 2:  # Show max 2 entries
                    print("... more entries in log file")
                    break

                entry = json.loads(line)
                print(f"Entry {i + 1}:")
                print(f"  Base model: {entry['base_model']}")
                print(f"  Comparison model: {entry['comparison_model']}")
                print(f"  Base latency: {entry['latency_ms']['base']:.0f}ms")
                print(f"  Comparison latency: {entry['latency_ms']['comparison']:.0f}ms")

                base_content = entry.get('base_response', {}).get('content', '')[:60]
                comp_content = entry.get('comparison_response', {}).get('content', '')[:60]
                print(f"  Base response: {base_content}...")
                print(f"  Comparison response: {comp_content}...")
                print()

    print("=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(run_examples())
