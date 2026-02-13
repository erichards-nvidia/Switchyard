#!/usr/bin/env python3
"""
Test RouteLLM with two different endpoints using LiteLLM provider prefixes.

This test demonstrates how to use RouteLLM with:
- Strong model: NVIDIA API (or any OpenAI-compatible endpoint)
- Weak model: Local vLLM/OpenAI-compatible server

Configuration is done via environment variables:
- OPENAI_API_KEY: API key for the strong model endpoint
- OPENAI_API_BASE: Base URL for the strong model (e.g., https://inference-api.nvidia.com/v1)
- HOSTED_VLLM_API_BASE: Base URL for the weak model (e.g., http://localhost:8888/v1)

Usage:
    export OPENAI_API_KEY="your-api-key"
    export OPENAI_API_BASE="https://inference-api.nvidia.com/v1"
    export HOSTED_VLLM_API_BASE="http://localhost:8888/v1"
    python test_routellm_dual_endpoint.py
"""

import os
import sys

# Check required environment variables
required_vars = ["OPENAI_API_KEY", "OPENAI_API_BASE", "HOSTED_VLLM_API_BASE"]
missing = [v for v in required_vars if not os.environ.get(v)]
if missing:
    print("Missing required environment variables:")
    for v in missing:
        print(f"  - {v}")
    print("\nExample:")
    print('  export OPENAI_API_KEY="your-api-key"')
    print('  export OPENAI_API_BASE="https://inference-api.nvidia.com/v1"')
    print('  export HOSTED_VLLM_API_BASE="http://localhost:8888/v1"')
    sys.exit(1)

from routellm.controller import Controller

# Configuration
STRONG_MODEL = os.environ.get("STRONG_MODEL", "openai/aws/anthropic/us.anthropic.claude-sonnet-4-v1")
WEAK_MODEL = os.environ.get("WEAK_MODEL", "hosted_vllm/Qwen3-Coder-Next")
ROUTER_TYPE = os.environ.get("ROUTER_TYPE", "random")  # Use "mf" or "bert" for intelligent routing

print("=" * 60)
print("Testing RouteLLM with dual endpoints")
print("=" * 60)
print(f"Strong model: {STRONG_MODEL}")
print(f"  -> {os.environ['OPENAI_API_BASE']}")
print(f"Weak model: {WEAK_MODEL}")
print(f"  -> {os.environ['HOSTED_VLLM_API_BASE']}")
print(f"Router: {ROUTER_TYPE}")
print("=" * 60)

# Initialize RouteLLM Controller
client = Controller(
    routers=[ROUTER_TYPE],
    strong_model=STRONG_MODEL,
    weak_model=WEAK_MODEL,
    progress_bar=True,
)

# Test 1: Check routing decisions (only for intelligent routers)
if ROUTER_TYPE not in ["random"]:
    print("\n[Test 1] Routing decisions:")
    simple_query = "What is 2+2?"
    complex_query = "Explain the implications of quantum entanglement on modern cryptographic systems."

    simple_routed = client.route(simple_query, ROUTER_TYPE, 0.5)
    complex_routed = client.route(complex_query, ROUTER_TYPE, 0.5)

    print(f"  Simple query: '{simple_query}' -> {simple_routed}")
    print(f"  Complex query: '{complex_query[:40]}...' -> {complex_routed}")

# Test 2: Force strong model (threshold=0.0)
print(f"\n[Test 2] Force STRONG model (threshold=0.0):")
try:
    response = client.chat.completions.create(
        model=f"router-{ROUTER_TYPE}-0.0",
        messages=[{"role": "user", "content": "What is 2+2? Reply with just the number."}],
    )
    print(f"  Response: {response.choices[0].message.content[:100]}")
    print(f"  Model used: {response.model}")
except Exception as e:
    print(f"  FAILED: {e}")

# Test 3: Force weak model (threshold=1.0)
print(f"\n[Test 3] Force WEAK model (threshold=1.0):")
try:
    response = client.chat.completions.create(
        model=f"router-{ROUTER_TYPE}-1.0",
        messages=[{"role": "user", "content": "What is 2+2? Reply with just the number."}],
    )
    print(f"  Response: {response.choices[0].message.content[:100]}")
    print(f"  Model used: {response.model}")
except Exception as e:
    print(f"  FAILED: {e}")

# Test 4: Automatic routing (threshold=0.5)
print(f"\n[Test 4] Automatic routing (threshold=0.5):")
try:
    response = client.chat.completions.create(
        model=f"router-{ROUTER_TYPE}-0.5",
        messages=[{"role": "user", "content": "Explain quantum computing in one sentence."}],
    )
    print(f"  Response: {response.choices[0].message.content[:100]}")
    print(f"  Model used: {response.model}")
except Exception as e:
    print(f"  FAILED: {e}")

print("\n" + "=" * 60)
print("Model routing counts:")
for router, counts in client.model_counts.items():
    print(f"  Router '{router}': {dict(counts)}")
print("=" * 60)
print("\nAll tests completed!")
