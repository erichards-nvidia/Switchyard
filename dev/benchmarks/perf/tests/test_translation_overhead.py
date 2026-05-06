# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translation overhead tests for the V2 chain.

The V2 backend's first line is
``ChatRequestTranslationEngine.to_any_of(request, supported_request_types)``,
so inbound-format mismatches pay a per-request translation cost.  The
cross-format scenarios defined in :mod:`benchmark.perf.scenarios`
pair non-matching request and backend formats to surface that cost;
these tests assert the cost stays below reasonable budgets and
compare relative magnitudes across conversion directions.
"""

from __future__ import annotations

import pytest

from dev.benchmarks.perf.perf_config import PerfConfig
from dev.benchmarks.perf.perf_runner import PerfRunner
from dev.benchmarks.perf.scenarios.scenarios import SCENARIOS


@pytest.mark.perf
def test_anthropic_in_openai_out_translation_overhead():
    """Anthropic -> OpenAI Chat translation must stay under budget."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["anthropic_in_openai_out"],
    )
    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["anthropic_in_openai_out"])

    backend_ms = result.component_breakdown.get("backend", 0.0)
    print("\nAnthropic -> OpenAI translation:")
    print(f"  Mean total: {result.mean_ms:.2f}ms")
    print(f"  Backend (incl. translation): {backend_ms:.4f}ms")

    assert result.mean_ms < 10.0, (
        f"anthropic_in_openai_out {result.mean_ms:.2f}ms exceeds 10ms"
    )
    assert backend_ms < 5.0, (
        f"Backend+translation {backend_ms:.4f}ms exceeds 5ms"
    )


@pytest.mark.perf
def test_openai_in_anthropic_out_translation_overhead():
    """OpenAI Chat -> Anthropic translation must stay under budget."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["openai_in_anthropic_out"],
    )
    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["openai_in_anthropic_out"])

    backend_ms = result.component_breakdown.get("backend", 0.0)
    print("\nOpenAI -> Anthropic translation:")
    print(f"  Mean total: {result.mean_ms:.2f}ms")
    print(f"  Backend (incl. translation): {backend_ms:.4f}ms")

    assert result.mean_ms < 10.0, (
        f"openai_in_anthropic_out {result.mean_ms:.2f}ms exceeds 10ms"
    )
    assert backend_ms < 5.0, (
        f"Backend+translation {backend_ms:.4f}ms exceeds 5ms"
    )


@pytest.mark.perf
def test_responses_in_openai_out_translation_overhead():
    """Responses API -> OpenAI Chat translation must stay under budget."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["responses_in_openai_out"],
    )
    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["responses_in_openai_out"])

    backend_ms = result.component_breakdown.get("backend", 0.0)
    print("\nResponses -> OpenAI translation:")
    print(f"  Mean total: {result.mean_ms:.2f}ms")
    print(f"  Backend (incl. translation): {backend_ms:.4f}ms")

    assert result.mean_ms < 10.0, (
        f"responses_in_openai_out {result.mean_ms:.2f}ms exceeds 10ms"
    )
    assert backend_ms < 5.0, (
        f"Backend+translation {backend_ms:.4f}ms exceeds 5ms"
    )


@pytest.mark.perf
def test_translation_adds_overhead_vs_passthrough():
    """Cross-format scenarios should show measurably higher backend time than passthrough.

    Compares ``standard`` (OpenAI inbound -> mock_any backend,
    passthrough via ``ChatRequestTranslationEngine.to_any_of``) against
    ``anthropic_in_openai_out`` (Anthropic inbound -> mock_openai_chat
    backend, forces a real translation).  The translation path should
    be slower; if it isn't, either the mock is short-circuiting the
    translator or the production engine got meaningfully faster — both
    outcomes are interesting to surface in CI.

    Uses a loose relative threshold because both values are in the
    microsecond range and measurement noise dominates small absolute
    differences.
    """
    config = PerfConfig(
        mock_backend=True,
        scenarios=["standard", "anthropic_in_openai_out"],
    )
    runner = PerfRunner(config)

    passthrough = runner.run_scenario(SCENARIOS["standard"])
    translated = runner.run_scenario(SCENARIOS["anthropic_in_openai_out"])

    passthrough_ms = passthrough.component_breakdown.get("backend", 0.0)
    translated_ms = translated.component_breakdown.get("backend", 0.0)

    print("\nPassthrough vs translation:")
    print(f"  Passthrough (OpenAI -> OpenAI): {passthrough_ms:.4f}ms")
    print(f"  Translation (Anthropic -> OpenAI): {translated_ms:.4f}ms")

    # Translation must be at least present; we don't assert a specific
    # ratio because the mock response synthesis dominates in absolute
    # terms.  Just require that the translated path is not faster than
    # the passthrough by more than 20% (which would indicate broken
    # wiring).
    assert translated_ms >= passthrough_ms * 0.8, (
        f"Translated backend time {translated_ms:.4f}ms unexpectedly "
        f"faster than passthrough {passthrough_ms:.4f}ms — check that "
        f"_ConstrainedMockBackend invokes ChatRequestTranslationEngine"
    )
