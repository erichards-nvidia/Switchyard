# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for baseline overhead on the V2 chain."""

from __future__ import annotations

import time

import pytest

from dev.benchmarks.perf.perf_config import PerfConfig
from dev.benchmarks.perf.perf_runner import PerfRunner
from dev.benchmarks.perf.scenarios.scenarios import SCENARIOS
from switchyard.lib.proxy_context import ProxyContext


@pytest.mark.perf
def test_context_creation_overhead():
    """Measure :class:`ProxyContext` initialization cost (should be near-free)."""
    iterations = 1000
    timings: list[float] = []

    for _ in range(iterations):
        t0 = time.perf_counter()
        ProxyContext()
        timings.append((time.perf_counter() - t0) * 1000)

    mean_ms = sum(timings) / len(timings)
    print("\nProxyContext creation overhead:")
    print(f"  Mean: {mean_ms:.4f}ms")

    assert mean_ms < 0.1, (
        f"Context creation mean latency {mean_ms:.4f}ms exceeds 0.1ms threshold"
    )


@pytest.mark.perf
def test_minimal_scenario_overhead():
    """V2 minimal scenario with a mock backend must stay well under 5ms."""
    config = PerfConfig(mock_backend=True, scenarios=["minimal"])
    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["minimal"])

    print("\nMinimal scenario overhead:")
    print(f"  Mean: {result.mean_ms:.2f}ms")
    print(f"  P95: {result.p95_ms:.2f}ms")
    print(f"  P99: {result.p99_ms:.2f}ms")

    assert result.mean_ms < 5.0, (
        f"Minimal scenario mean {result.mean_ms:.2f}ms exceeds 5ms"
    )
    assert result.p95_ms < 10.0, (
        f"Minimal scenario P95 {result.p95_ms:.2f}ms exceeds 10ms"
    )


@pytest.mark.perf
def test_profile_stages_none_does_not_fail():
    """With ``profile_stages=set()`` no wrappers are attached; chain must still run."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["minimal"],
        profile_stages=set(),
    )
    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["minimal"])

    # No wrappers means no component breakdown entries — the harness
    # still measures total latency but can't attribute it to any seat.
    assert result.component_breakdown == {}, (
        "Expected empty component breakdown when all stages disabled; "
        f"got {result.component_breakdown!r}"
    )
    assert result.mean_ms >= 0.0
