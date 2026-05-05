# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Latency benchmarking template for Nemo Switchyard.

This script measures end-to-end latency for different routing configurations.
Useful for performance regression testing and optimization validation.

Usage:
    export OPENAI_API_KEY=...
    uv run python dev/benchmarks/latency_benchmark.py
"""

import asyncio
import time
from typing import Any

from switchyard import SwitchyardV2Recipes
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest


async def benchmark_recipe(
    name: str,
    recipe_factory,
    request: OpenAIChatRequest,
    warmup_runs: int = 1,
    benchmark_runs: int = 5,
) -> dict[str, Any]:
    """Benchmark a recipe with timing measurements."""
    switchyard = recipe_factory()

    # Warmup runs
    print(f"\n  Warming up ({warmup_runs} runs)...")
    for _ in range(warmup_runs):
        try:
            await switchyard.call_async(request)
        except Exception as e:
            print(f"    Warmup failed: {e}")

    # Benchmark runs
    print(f"  Benchmarking ({benchmark_runs} runs)...")
    latencies = []
    errors = 0

    for i in range(benchmark_runs):
        try:
            start = time.perf_counter()
            await switchyard.call_async(request)
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)
            print(f"    Run {i + 1}: {elapsed * 1000:.1f}ms")
        except Exception as e:
            print(f"    Run {i + 1}: ERROR - {e}")
            errors += 1

    if not latencies:
        return {
            "name": name,
            "runs": benchmark_runs,
            "errors": errors,
            "min_ms": None,
            "max_ms": None,
            "avg_ms": None,
            "p50_ms": None,
            "p95_ms": None,
        }

    latencies.sort()
    min_lat = min(latencies) * 1000
    max_lat = max(latencies) * 1000
    avg_lat = (sum(latencies) / len(latencies)) * 1000
    p50_lat = latencies[len(latencies) // 2] * 1000
    p95_lat = latencies[int(len(latencies) * 0.95)] * 1000

    return {
        "name": name,
        "runs": len(latencies),
        "errors": errors,
        "min_ms": f"{min_lat:.1f}",
        "max_ms": f"{max_lat:.1f}",
        "avg_ms": f"{avg_lat:.1f}",
        "p50_ms": f"{p50_lat:.1f}",
        "p95_ms": f"{p95_lat:.1f}",
    }


async def main():
    """Run latency benchmarks for multiple recipes."""
    print("🏃 Nemo Switchyard Latency Benchmark")
    print("=" * 50)

    # Create a sample request
    request = OpenAIChatRequest(
        {
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the capital of France? Answer briefly.",
                }
            ],
        }
    )

    # Define recipes to benchmark
    recipes = [
        (
            "Passthrough",
            lambda: SwitchyardV2Recipes.passthrough_recipe(
                api_key="",  # Uses OPENAI_API_KEY env var
            ),
        ),
    ]

    # Run benchmarks
    results = []
    for name, recipe_factory in recipes:
        print(f"\n📊 {name}")
        result = await benchmark_recipe(
            name,
            recipe_factory,
            request,
            warmup_runs=1,
            benchmark_runs=3,  # Reduce for quick testing
        )
        results.append(result)

    # Print summary
    print("\n" + "=" * 50)
    print("📈 Summary")
    print("=" * 50)
    print(
        f"{'Recipe':<20} {'Runs':>5} {'Err':>3} "
        f"{'Min':>8} {'Avg':>8} {'P95':>8} {'Max':>8}"
    )
    print("-" * 65)

    for r in results:
        print(
            f"{r['name']:<20} {r['runs']:>5} {r['errors']:>3} "
            f"{r['min_ms']:>8} {r['avg_ms']:>8} {r['p95_ms']:>8} {r['max_ms']:>8}"
        )

    print("\nNote: Times in milliseconds (ms)")


if __name__ == "__main__":
    asyncio.run(main())
