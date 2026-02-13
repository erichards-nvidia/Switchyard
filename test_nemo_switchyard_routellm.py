#!/usr/bin/env python3
"""
Test NemoSwitchyard with RouteLLM strategy using two different endpoints.

This test demonstrates how to use NemoSwitchyard's RouteLLM strategy with:
- Strong model: NVIDIA API (or any OpenAI-compatible endpoint)
- Weak model: Local vLLM/OpenAI-compatible server

Configuration is done via environment variables:
- OPENAI_API_KEY: API key for the strong model endpoint (also used by LiteLLM openai/ prefix).
- OPENAI_API_BASE: Base URL for the strong model (e.g., https://inference-api.nvidia.com/v1)
- HOSTED_VLLM_API_BASE: Base URL for the weak model (e.g., http://localhost:8888/v1)

For mf/sw_ranking routers that need embeddings, configure where to get them:
- EMBEDDINGS_API_BASE: (Optional) Base URL for the embeddings endpoint.
                       Defaults to OPENAI_API_BASE if not set.
- EMBEDDINGS_API_KEY: (Optional) API key for the embeddings endpoint.
                      Defaults to OPENAI_API_KEY if not set.
- EMBEDDINGS_MODEL: (Optional) Embedding model name at the embeddings endpoint.
                    Defaults to "text-embedding-3-small". On NVIDIA, use
                    "azure/openai/text-embedding-3-small".

Usage (random/bert routers - no embeddings needed):
    export OPENAI_API_KEY="your-nvidia-key"
    export OPENAI_API_BASE="https://inference-api.nvidia.com/v1"
    export HOSTED_VLLM_API_BASE="http://localhost:8888/v1"
    python test_nemo_switchyard_routellm.py

Usage (mf router with embeddings from NVIDIA endpoint):
    export OPENAI_API_KEY="your-nvidia-key"
    export OPENAI_API_BASE="https://inference-api.nvidia.com/v1"
    export HOSTED_VLLM_API_BASE="http://localhost:8888/v1"
    export EMBEDDINGS_MODEL="azure/openai/text-embedding-3-small"
    export ROUTER_TYPE="mf"
    python test_nemo_switchyard_routellm.py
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
    print('  export OPENAI_API_KEY="your-nvidia-key"')
    print('  export OPENAI_API_BASE="https://inference-api.nvidia.com/v1"')
    print('  export HOSTED_VLLM_API_BASE="http://localhost:8888/v1"')
    sys.exit(1)

# Configuration via environment variables
STRONG_MODEL = os.environ.get("STRONG_MODEL", "openai/aws/anthropic/us.anthropic.claude-sonnet-4-v1")
WEAK_MODEL = os.environ.get("WEAK_MODEL", "hosted_vllm/Qwen3-Coder-Next")
ROUTER_TYPE = os.environ.get("ROUTER_TYPE", "random")  # Use "bert" for intelligent routing
THRESHOLD = float(os.environ.get("THRESHOLD", "0.5"))

# For routers that need embeddings (mf, sw_ranking), patch the RouteLLM embedding
# client to use a configurable endpoint/key/model. This allows using NVIDIA's hosted
# text-embedding-3-small instead of requiring a direct OpenAI API key.
EMBEDDING_ROUTERS = {"mf", "sw_ranking"}
EMBEDDINGS_API_BASE = os.environ.get("EMBEDDINGS_API_BASE", os.environ.get("OPENAI_API_BASE"))
EMBEDDINGS_API_KEY = os.environ.get("EMBEDDINGS_API_KEY", os.environ.get("OPENAI_API_KEY"))
EMBEDDINGS_MODEL = os.environ.get("EMBEDDINGS_MODEL")  # None = use RouteLLM default

if ROUTER_TYPE in EMBEDDING_ROUTERS:
    from openai import OpenAI
    import routellm.routers.similarity_weighted.utils as sw_utils
    client_kwargs = {"api_key": EMBEDDINGS_API_KEY}
    if EMBEDDINGS_API_BASE:
        client_kwargs["base_url"] = EMBEDDINGS_API_BASE
    sw_utils.OPENAI_CLIENT = OpenAI(**client_kwargs)
    print(f"[Setup] Patched RouteLLM embedding client -> {EMBEDDINGS_API_BASE or 'api.openai.com'}")
    if EMBEDDINGS_MODEL:
        print(f"[Setup] Will use embedding model: {EMBEDDINGS_MODEL}")

from nemo_switchyard import NemoSwitchyard
from nemo_switchyard.strategy import NemoSwitchyardRouteLLMStrategy
from nemo_switchyard.nemo_switchyard_routellm_strategy_config import NemoSwitchyardRouteLLMStrategyConfig

print("=" * 60)
print("Testing NemoSwitchyard with RouteLLM Strategy")
print("=" * 60)
print(f"Strong model: {STRONG_MODEL}")
print(f"  -> {os.environ['OPENAI_API_BASE']}")
print(f"Weak model: {WEAK_MODEL}")
print(f"  -> {os.environ['HOSTED_VLLM_API_BASE']}")
print(f"Router: {ROUTER_TYPE}, Threshold: {THRESHOLD}")
if ROUTER_TYPE in EMBEDDING_ROUTERS:
    print(f"Embeddings endpoint: {EMBEDDINGS_API_BASE or 'api.openai.com'}")
    print(f"Embeddings model: {EMBEDDINGS_MODEL or 'text-embedding-3-small (default)'}")
print("=" * 60)

def _patch_embedding_model(strat):
    """Patch the embedding model name on a strategy's router if EMBEDDINGS_MODEL is set."""
    if EMBEDDINGS_MODEL and ROUTER_TYPE in EMBEDDING_ROUTERS:
        router_obj = strat.controller.routers[ROUTER_TYPE]
        if hasattr(router_obj, "model") and hasattr(router_obj.model, "embedding_model"):
            router_obj.model.embedding_model = EMBEDDINGS_MODEL


def make_switchyard(threshold=THRESHOLD):
    """Create a NemoSwitchyard with the given threshold, applying embedding patches."""
    cfg = NemoSwitchyardRouteLLMStrategyConfig(
        router_type=ROUTER_TYPE,
        strong_model=STRONG_MODEL,
        weak_model=WEAK_MODEL,
        threshold=threshold,
        progress_bar=True,
    )
    strat = NemoSwitchyardRouteLLMStrategy(cfg)
    _patch_embedding_model(strat)
    return strat, NemoSwitchyard(strategies=[strat])


# Create primary NemoSwitchyard with RouteLLM strategy
# Do NOT pass api_key/api_base to config — let LiteLLM resolve per-provider env vars:
#   openai/ prefix  -> OPENAI_API_KEY + OPENAI_API_BASE
#   hosted_vllm/    -> HOSTED_VLLM_API_BASE (no key needed)
strategy, switchyard = make_switchyard()

if EMBEDDINGS_MODEL and ROUTER_TYPE in EMBEDDING_ROUTERS:
    print(f"[Setup] Patched embedding model -> {EMBEDDINGS_MODEL}")

# Test 1: Simple query (should route to weak model with higher threshold)
print("\n[Test 1] Simple query with configured threshold:")
try:
    response = switchyard.completion(
        messages=[{"role": "user", "content": "What is 2+2? Reply with just the number."}],
    )
    print(f"  Response: {response.choices[0].message.content[:100]}")
    print(f"  Model used: {response.model}")
except Exception as e:
    print(f"  FAILED: {e}")

# Test 2: Complex query (should route to strong model with lower threshold)
print("\n[Test 2] Complex query:")
try:
    response = switchyard.completion(
        messages=[{"role": "user", "content": "Explain quantum entanglement in one sentence."}],
    )
    print(f"  Response: {response.choices[0].message.content[:100]}")
    print(f"  Model used: {response.model}")
except Exception as e:
    print(f"  FAILED: {e}")

# Test 3: Force strong model by creating a new config with threshold=0.0
print("\n[Test 3] Force STRONG model (threshold=0.0):")
try:
    _, switchyard_strong = make_switchyard(threshold=0.0)

    response = switchyard_strong.completion(
        messages=[{"role": "user", "content": "Say 'hello from strong model' briefly."}],
    )
    print(f"  Response: {response.choices[0].message.content[:100]}")
    print(f"  Model used: {response.model}")
except Exception as e:
    print(f"  FAILED: {e}")

# Test 4: Force weak model by creating a new config with threshold=1.0
print("\n[Test 4] Force WEAK model (threshold=1.0):")
try:
    _, switchyard_weak = make_switchyard(threshold=1.0)

    response = switchyard_weak.completion(
        messages=[{"role": "user", "content": "Say 'hello from weak model' briefly."}],
    )
    print(f"  Response: {response.choices[0].message.content[:100]}")
    print(f"  Model used: {response.model}")
except Exception as e:
    print(f"  FAILED: {e}")

# Test 5: Async completion
print("\n[Test 5] Async completion:")
try:
    import asyncio

    async def test_async():
        response = await switchyard.acompletion(
            messages=[{"role": "user", "content": "What is 3+3? Reply with just the number."}],
        )
        return response

    response = asyncio.run(test_async())
    print(f"  Response: {response.choices[0].message.content[:100]}")
    print(f"  Model used: {response.model}")
except Exception as e:
    print(f"  FAILED: {e}")

print("\n" + "=" * 60)
print("Model routing counts from strategy.controller:")
for router, counts in strategy.controller.model_counts.items():
    print(f"  Router '{router}': {dict(counts)}")
print("=" * 60)
print("\nAll tests completed!")
