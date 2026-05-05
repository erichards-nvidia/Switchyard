# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-backend overhead tests on the V2 chain.

Replaces the V1 ``test_strategy_overhead.py`` — the V1 deepcopy-heavy
``RequestBufferStrategy`` is gone; on V2 the comparable overhead is
the :class:`InstrumentedLLMBackend` timing for synthesis of the
:class:`ChatResponse` plus (for cross-format scenarios) the
:class:`ChatRequestTranslationEngine` work baked into the backend.
"""

from __future__ import annotations

import pytest

from dev.benchmarks.perf.perf_config import PerfConfig
from dev.benchmarks.perf.perf_runner import PerfRunner
from dev.benchmarks.perf.scenarios.scenarios import SCENARIOS


@pytest.mark.perf
def test_backend_scaling_is_sub_quadratic():
    """Backend component time should not explode super-linearly with message count."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["minimal", "standard", "large_history"],
    )
    runner = PerfRunner(config)

    minimal = runner.run_scenario(SCENARIOS["minimal"])
    standard = runner.run_scenario(SCENARIOS["standard"])
    large = runner.run_scenario(SCENARIOS["large_history"])

    minimal_backend = minimal.component_breakdown.get("backend", 0.0)
    large_backend = large.component_breakdown.get("backend", 0.0)

    print("\nBackend synthesis overhead:")
    print(f"  Minimal (1 msg): {minimal_backend:.4f}ms")
    print(f"  Standard (10 msg): {standard.component_breakdown.get('backend', 0.0):.4f}ms")
    print(f"  Large (50 msg): {large_backend:.4f}ms")

    assert minimal_backend < 1.0, (
        f"Minimal backend {minimal_backend:.4f}ms exceeds 1ms"
    )
    # Message count scales 50x; accept up to 100x backend time before
    # flagging (responses are a constant size in the mock, so most of
    # the growth comes from context allocation + response-translation
    # cost which reads the history).
    if minimal_backend > 0:
        scaling = large_backend / minimal_backend
        print(f"  Scaling factor (50x messages): {scaling:.1f}x")
        assert scaling < 100, (
            f"Backend scaling factor {scaling:.1f}x suggests O(n^2) behaviour"
        )


@pytest.mark.perf
def test_streaming_overhead_bounded():
    """Streaming scenarios must finish in reasonable wall time."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["streaming_small", "streaming_large"],
    )
    runner = PerfRunner(config)

    small = runner.run_scenario(SCENARIOS["streaming_small"])
    large = runner.run_scenario(SCENARIOS["streaming_large"])

    print("\nStreaming overhead:")
    print(f"  Small: Mean {small.mean_ms:.2f}ms, P95 {small.p95_ms:.2f}ms")
    print(f"  Large: Mean {large.mean_ms:.2f}ms, P95 {large.p95_ms:.2f}ms")

    assert small.mean_ms < 20.0, f"Small streaming {small.mean_ms:.2f}ms exceeds 20ms"
    assert large.mean_ms < 100.0, f"Large streaming {large.mean_ms:.2f}ms exceeds 100ms"


@pytest.mark.perf
def test_tools_overhead_bounded():
    """Heavy tool scenarios must stay within a reasonable budget."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["minimal", "tools_heavy"],
    )
    runner = PerfRunner(config)

    minimal = runner.run_scenario(SCENARIOS["minimal"])
    tools = runner.run_scenario(SCENARIOS["tools_heavy"])

    overhead_ms = tools.mean_ms - minimal.mean_ms
    print("\nTools overhead:")
    print(f"  Minimal (0 tools): {minimal.mean_ms:.2f}ms")
    print(f"  Heavy (20 tools, 8 calls): {tools.mean_ms:.2f}ms")
    print(f"  Tool overhead: {overhead_ms:.2f}ms")

    assert tools.mean_ms < 20.0, f"Tools scenario {tools.mean_ms:.2f}ms exceeds 20ms"


@pytest.mark.perf
def test_component_breakdown_sum_bounded_by_total():
    """Sum of per-seat times cannot exceed total latency by more than 20%."""
    config = PerfConfig(mock_backend=True, scenarios=["standard"])
    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["standard"])

    component_total = sum(result.component_breakdown.values())
    print("\nComponent breakdown validation:")
    print(f"  Total latency: {result.mean_ms:.4f}ms")
    print(f"  Component sum: {component_total:.4f}ms")
    for component, ms in result.component_breakdown.items():
        percent = (ms / result.mean_ms * 100) if result.mean_ms > 0 else 0
        print(f"    {component}: {ms:.4f}ms ({percent:.1f}%)")

    # Components run serially inside ``SwitchyardV2.call``, so the
    # component sum must not exceed total latency (up to measurement
    # noise).  Lower bound is loose — V2 only wraps three seats
    # (request_processors, backend, translator) so the sum can be
    # meaningfully less than total because per-call overhead
    # (request object construction, asyncio scheduler) is not
    # attributed to any wrapper.
    assert component_total <= result.mean_ms * 1.2, (
        f"Component sum {component_total:.4f}ms > 120% of total "
        f"{result.mean_ms:.4f}ms"
    )
