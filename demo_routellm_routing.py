#!/usr/bin/env python3
"""
Demo: Model routing with RouteLLM via NemoSwitchyard.

Routes requests between:
  - Strong model: Claude Opus 4.5 on NVIDIA Inference API
  - Weak model:   Qwen3-Coder-Next on local vLLM (localhost:8888)

The BERT router classifies each prompt locally and decides which model
should handle it based on a configurable threshold.

Usage:
    export NVIDIA_API_KEY="your-nvidia-api-key"
    python demo_routellm_routing.py
"""

import asyncio
import os
import sys
import time

# ── Environment setup ────────────────────────────────────────────────
os.environ.setdefault("OPENAI_API_KEY", os.environ.get("NVIDIA_API_KEY", ""))
os.environ.setdefault("OPENAI_API_BASE", "https://inference-api.nvidia.com/v1")
os.environ.setdefault("HOSTED_VLLM_API_BASE", "http://localhost:8888/v1")

if not os.environ.get("OPENAI_API_KEY"):
    print("Error: Set NVIDIA_API_KEY or OPENAI_API_KEY environment variable.")
    sys.exit(1)

STRONG_MODEL = "openai/aws/anthropic/claude-opus-4-5"
WEAK_MODEL = "hosted_vllm/Qwen3-Coder-Next"
ROUTER_TYPE = "bert"  # local classifier, no external API calls needed

from nemo_switchyard import NemoSwitchyard
from nemo_switchyard.strategy import NemoSwitchyardRouteLLMStrategy
from nemo_switchyard.nemo_switchyard_routellm_strategy_config import (
    NemoSwitchyardRouteLLMStrategyConfig,
)

# ── Helpers ──────────────────────────────────────────────────────────

def make_switchyard(threshold: float):
    """Create a NemoSwitchyard with RouteLLM at the given threshold."""
    cfg = NemoSwitchyardRouteLLMStrategyConfig(
        router_type=ROUTER_TYPE,
        strong_model=STRONG_MODEL,
        weak_model=WEAK_MODEL,
        threshold=threshold,
        progress_bar=True,
    )
    strat = NemoSwitchyardRouteLLMStrategy(cfg)
    return strat, NemoSwitchyard(strategies=[strat])


def banner(title: str):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


# ── Main demo ────────────────────────────────────────────────────────

def main():
    banner("RouteLLM Demo: Intelligent Model Routing")
    print(f"  Strong model : {STRONG_MODEL}")
    print(f"               -> {os.environ['OPENAI_API_BASE']}")
    print(f"  Weak model   : {WEAK_MODEL}")
    print(f"               -> {os.environ['HOSTED_VLLM_API_BASE']}")
    print(f"  Router       : {ROUTER_TYPE}")

    # ── Demo 1: Force strong model (threshold=0.0) ──────────────────
    banner("Demo 1 - Force STRONG model (threshold=0.0)")
    strategy_strong, sw_strong = make_switchyard(threshold=0.0)
    try:
        t0 = time.time()
        resp = sw_strong.completion(
            messages=[{"role": "user", "content": "What is 2+2? Answer briefly."}],
        )
        elapsed = time.time() - t0
        print(f"  Model used : {resp.model}")
        print(f"  Response   : {resp.choices[0].message.content[:200]}")
        print(f"  Latency    : {elapsed:.2f}s")
    except Exception as e:
        print(f"  FAILED: {e}")

    # ── Demo 2: Force weak model (threshold=1.0) ────────────────────
    banner("Demo 2 - Force WEAK model (threshold=1.0)")
    strategy_weak, sw_weak = make_switchyard(threshold=1.0)
    try:
        t0 = time.time()
        resp = sw_weak.completion(
            messages=[{"role": "user", "content": "What is 2+2? Answer briefly."}],
        )
        elapsed = time.time() - t0
        print(f"  Model used : {resp.model}")
        print(f"  Response   : {resp.choices[0].message.content[:200]}")
        print(f"  Latency    : {elapsed:.2f}s")
    except Exception as e:
        print(f"  FAILED: {e}")

    # ── Demo 3: Automatic routing at threshold=0.3 ──────────────────
    banner("Demo 3 - Automatic routing (threshold=0.3)")
    strategy_auto, sw_auto = make_switchyard(threshold=0.3)

    prompts = [
        # Simple prompts (likely -> weak model)
        ("simple", "What is 2+2?"),
        ("simple", "Say hello."),
        # Complex prompts (likely -> strong model)
        ("complex", "Write a Python async context manager that implements exponential backoff retry logic with jitter for database connections."),
        ("complex", "Explain the trade-offs between B-trees and LSM-trees for write-heavy workloads in distributed databases."),
        # Medium prompts
        ("medium", "Write a function to check if a string is a palindrome."),
        ("medium", "What are the SOLID principles in software engineering?"),
    ]

    results = []
    for difficulty, prompt in prompts:
        try:
            t0 = time.time()
            resp = sw_auto.completion(
                messages=[{"role": "user", "content": prompt}],
            )
            elapsed = time.time() - t0
            model = resp.model
            answer = resp.choices[0].message.content[:120].replace("\n", " ")
            is_strong = STRONG_MODEL.split("/")[-1] in model or "claude" in model.lower()
            routed_to = "STRONG" if is_strong else "WEAK"
            results.append((difficulty, routed_to, elapsed))
            print(f"\n  [{difficulty.upper():>7}] {prompt[:60]}...")
            print(f"           Routed to : {routed_to} ({model})")
            print(f"           Answer    : {answer}...")
            print(f"           Latency   : {elapsed:.2f}s")
        except Exception as e:
            results.append((difficulty, "ERROR", 0))
            print(f"\n  [{difficulty.upper():>7}] {prompt[:60]}...")
            print(f"           FAILED: {e}")

    # ── Demo 4: Async completion ─────────────────────────────────────
    banner("Demo 4 - Async completion")
    try:
        async def run_async():
            return await sw_auto.acompletion(
                messages=[{"role": "user", "content": "What is the capital of France? One word."}],
            )

        t0 = time.time()
        resp = asyncio.run(run_async())
        elapsed = time.time() - t0
        print(f"  Model used : {resp.model}")
        print(f"  Response   : {resp.choices[0].message.content[:200]}")
        print(f"  Latency    : {elapsed:.2f}s")
    except Exception as e:
        print(f"  FAILED: {e}")

    # ── Summary ──────────────────────────────────────────────────────
    banner("Routing Summary")
    print(f"\n  Router model counts (threshold=0.3):")
    for router, counts in strategy_auto.controller.model_counts.items():
        for model_name, count in counts.items():
            tag = "STRONG" if model_name == STRONG_MODEL else "WEAK"
            print(f"    {tag:>6} ({model_name}): {count} requests")

    strong_count = sum(
        1 for _, routed, _ in results if routed == "STRONG"
    )
    weak_count = sum(
        1 for _, routed, _ in results if routed == "WEAK"
    )
    print(f"\n  Total requests   : {len(results)}")
    print(f"  Routed to STRONG : {strong_count}")
    print(f"  Routed to WEAK   : {weak_count}")

    if strong_count + weak_count > 0:
        pct_strong = strong_count / (strong_count + weak_count) * 100
        print(f"  Strong model %   : {pct_strong:.0f}%")

    banner("Demo complete")


if __name__ == "__main__":
    main()
