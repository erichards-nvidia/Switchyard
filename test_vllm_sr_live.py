#!/usr/bin/env python3
"""Live integration test for the vLLM Semantic Router plugin.

Prerequisites:
    - vLLM-SR running (vllm-sr serve) with classification API on port 8081
    - OPENAI_API_KEY set (NVIDIA API key for inference-api.nvidia.com)

Usage:
    python test_vllm_sr_live.py

    # Classification-only mode (no LLM calls, just test routing decisions):
    python test_vllm_sr_live.py --classify-only

    # Custom vLLM-SR port:
    python test_vllm_sr_live.py --sr-port 8081

    # Custom NVIDIA API base:
    python test_vllm_sr_live.py --api-base https://inference-api.nvidia.com/v1
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time

# Ensure the repo is importable
sys.path.insert(0, os.path.dirname(__file__))

from nemo_switchyard.plugins.vllm_semantic_router import (
    VLLMSemanticRouterConfig,
    VLLMSemanticRouterPlugin,
)
from nemo_switchyard.config.nemo_switchyard_plugin_router_strategy_config import (
    PluginRouterStrategyConfig,
)
from nemo_switchyard.strategy.nemo_switchyard_plugin_router_strategy import (
    NemoSwitchyardPluginRouterStrategy,
)
from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.core.proxy_context import ProxyContext

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s | %(message)s",
)
log = logging.getLogger("test_vllm_sr_live")

# ── Test prompts ──────────────────────────────────────────────────────────

TEST_CASES = [
    {
        "name": "Math question (→ strong model)",
        "prompt": "What is the derivative of x^3 + 2x?",
        "expect_decision": "math_route",
        "expect_model_contains": "gpt-oss-120b",
    },
    {
        "name": "Simple greeting (→ weak model)",
        "prompt": "Hello, how are you today?",
        "expect_decision": "quick_answer_route",
        "expect_model_contains": "gpt-oss-20b",
    },
    {
        "name": "Physics question (→ strong model, deep thinking)",
        "prompt": "Explain Newton's second law of motion and its applications.",
        "expect_decision": "deep_thinking_route",
        "expect_model_contains": "gpt-oss-120b",
    },
    {
        "name": "Computer science question (→ strong model, specialized)",
        "prompt": "What is the time complexity of quicksort?",
        "expect_decision": "high_confidence_specialized",
        "expect_model_contains": "gpt-oss-120b",
    },
    {
        "name": "General knowledge (→ weak model)",
        "prompt": "What is the capital of France?",
        "expect_decision": "general_route",
        "expect_model_contains": "gpt-oss-20b",
    },
]


def _fmt(obj):
    return json.dumps(obj, indent=2, default=str)


# ── Classification-only test ──────────────────────────────────────────────

def test_classification_only(plugin: VLLMSemanticRouterPlugin):
    """Test just the routing decisions (no LLM calls)."""
    log.info("=" * 70)
    log.info("CLASSIFICATION-ONLY TEST (no LLM calls)")
    log.info("=" * 70)

    passed = 0
    failed = 0

    for tc in TEST_CASES:
        log.info("")
        log.info("─" * 50)
        log.info("Test: %s", tc["name"])
        log.info("Prompt: %s", tc["prompt"])

        decision = plugin.route(tc["prompt"], [])

        log.info("  Model:      %s", decision.model)
        log.info("  Decision:   %s", decision.metadata.get("decision", "?"))
        log.info("  Confidence: %s", decision.metadata.get("confidence", "?"))
        log.info("  Signals:    %s", decision.metadata.get("signals", {}))
        log.info("  Rules:      %s", decision.metadata.get("matched_rules", []))

        ok = True
        if tc["expect_decision"] and decision.metadata.get("decision") != tc["expect_decision"]:
            log.warning("  MISMATCH: expected decision=%s, got=%s",
                        tc["expect_decision"], decision.metadata.get("decision"))
            ok = False
        if tc["expect_model_contains"] and tc["expect_model_contains"] not in decision.model:
            log.warning("  MISMATCH: expected model containing '%s', got=%s",
                        tc["expect_model_contains"], decision.model)
            ok = False

        if ok:
            log.info("  PASS")
            passed += 1
        else:
            log.info("  FAIL")
            failed += 1

    log.info("")
    log.info("=" * 70)
    log.info("Results: %d passed, %d failed out of %d", passed, failed, len(TEST_CASES))
    log.info("Plugin stats: %s", _fmt(plugin.get_stats()))
    log.info("=" * 70)
    return failed == 0


# ── Full end-to-end test (classification + LLM call) ─────────────────────

async def test_full_pipeline(strategy: NemoSwitchyardPluginRouterStrategy, api_key: str):
    """Test the full pipeline: classify → route → LLM call → response."""
    log.info("=" * 70)
    log.info("FULL PIPELINE TEST (classification + LLM call via NVIDIA API)")
    log.info("=" * 70)

    passed = 0
    failed = 0

    for tc in TEST_CASES:
        log.info("")
        log.info("─" * 50)
        log.info("Test: %s", tc["name"])
        log.info("Prompt: %s", tc["prompt"])

        ctx = ProxyContext()
        request = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant. Be concise."},
                {"role": "user", "content": tc["prompt"]},
            ],
            "max_tokens": 256,
            "temperature": 0.7,
        }

        start = time.monotonic()
        try:
            response = await strategy.aprocess(ctx, request)
            elapsed = (time.monotonic() - start) * 1000

            routing = ctx.metadata.get("routing_decision", {})
            log.info("  Routed to:  %s", routing.get("model", "?"))
            log.info("  Decision:   %s", routing.get("metadata", {}).get("decision", "?"))
            log.info("  Confidence: %s", routing.get("metadata", {}).get("confidence", "?"))
            log.info("  Signals:    %s", routing.get("metadata", {}).get("signals", {}))

            # Extract response content
            content = "?"
            if hasattr(response, "choices") and response.choices:
                content = response.choices[0].message.content or ""
            elif isinstance(response, dict) and "choices" in response:
                content = response["choices"][0]["message"]["content"]

            usage = getattr(response, "usage", None)
            prompt_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
            completion_tok = getattr(usage, "completion_tokens", 0) if usage else 0

            log.info("  Response:   %s", content[:120] + ("..." if len(content) > 120 else ""))
            log.info("  Tokens:     prompt=%d, completion=%d", prompt_tok, completion_tok)
            log.info("  Latency:    %.0fms", elapsed)

            # Validate
            ok = True
            if tc["expect_model_contains"] and tc["expect_model_contains"] not in routing.get("model", ""):
                log.warning("  MISMATCH: expected model containing '%s', got=%s",
                            tc["expect_model_contains"], routing.get("model"))
                ok = False

            if ok:
                log.info("  PASS")
                passed += 1
            else:
                log.info("  FAIL (routing mismatch, but LLM call succeeded)")
                failed += 1

        except Exception as exc:
            elapsed = (time.monotonic() - start) * 1000
            log.error("  ERROR after %.0fms: %s", elapsed, exc)
            failed += 1

    stats = strategy.get_routing_stats()
    log.info("")
    log.info("=" * 70)
    log.info("Results: %d passed, %d failed out of %d", passed, failed, len(TEST_CASES))
    log.info("Routing stats:\n%s", _fmt(stats))
    log.info("=" * 70)
    return failed == 0


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Live test for vLLM-SR plugin")
    parser.add_argument("--sr-port", type=int, default=8081,
                        help="vLLM-SR classification API port (default: 8081)")
    parser.add_argument("--api-base", default="https://inference-api.nvidia.com/v1",
                        help="LLM API base URL")
    parser.add_argument("--default-model", default="openai/nvidia/openai/gpt-oss-120b",
                        help="Fallback model (LiteLLM format, e.g. openai/nvidia/openai/gpt-oss-120b)")
    parser.add_argument("--classify-only", action="store_true",
                        help="Only test classification (no LLM calls)")
    parser.add_argument("--timeout", type=float, default=15.0,
                        help="Classification API timeout in seconds")
    args = parser.parse_args()

    classification_url = f"http://localhost:{args.sr_port}/api/v1/classify/intent"
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("NVIDIA_API_KEY")

    if not args.classify_only and not api_key:
        log.error("Set OPENAI_API_KEY or NVIDIA_API_KEY for full pipeline test, "
                   "or use --classify-only")
        sys.exit(1)

    log.info("Configuration:")
    log.info("  Classification URL: %s", classification_url)
    log.info("  API base:           %s", args.api_base)
    log.info("  Default model:      %s", args.default_model)
    log.info("  Mode:               %s", "classify-only" if args.classify_only else "full pipeline")
    log.info("")

    # vLLM-SR returns model names like "nvidia/openai/gpt-oss-120b" but
    # LiteLLM needs the "openai/" prefix to route to the OpenAI-compatible
    # provider.  The model_mapping translates between the two.
    model_mapping = {
        "nvidia/openai/gpt-oss-120b": "openai/nvidia/openai/gpt-oss-120b",
        "nvidia/openai/gpt-oss-20b": "openai/nvidia/openai/gpt-oss-20b",
    }

    router_config = VLLMSemanticRouterConfig(
        classification_url=classification_url,
        default_model=args.default_model,
        timeout=args.timeout,
        model_mapping=model_mapping,
    )
    plugin = VLLMSemanticRouterPlugin(router_config)
    plugin.initialize()

    if args.classify_only:
        ok = test_classification_only(plugin)
        plugin.shutdown()
        sys.exit(0 if ok else 1)

    strategy_config = PluginRouterStrategyConfig(
        default_model=args.default_model,
        api_base=args.api_base,
        api_key=api_key,
        enable_stats=True,
    )
    strategy = NemoSwitchyardPluginRouterStrategy(
        config=strategy_config,
        router=plugin,
    )

    ok_classify = test_classification_only(plugin)
    log.info("")
    ok_pipeline = asyncio.run(test_full_pipeline(strategy, api_key))

    plugin.shutdown()
    sys.exit(0 if (ok_classify and ok_pipeline) else 1)


if __name__ == "__main__":
    main()
