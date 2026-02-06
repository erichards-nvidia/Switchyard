"""Tests for baseline overhead measurement."""

import time

import pytest

from benchmark.perf.perf_config import PerfScenario
from benchmark.perf.perf_runner import PerfRunner, PerfConfig
from benchmark.perf.scenarios.scenarios import SCENARIOS
from nemo_switchyard.proxy_context import ProxyContext


@pytest.mark.perf
def test_empty_chain_overhead():
    """Measure overhead of empty strategy chain (context creation only)."""
    iterations = 1000
    timings = []

    for _ in range(iterations):
        start = time.perf_counter()
        ctx = ProxyContext()
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings.append(elapsed_ms)
        # Use ctx to avoid unused variable warning
        assert ctx is not None

    mean_ms = sum(timings) / len(timings)
    p95_ms = sorted(timings)[int(len(timings) * 0.95)]

    print(f"\nEmpty chain overhead:")
    print(f"  Mean: {mean_ms:.4f}ms")
    print(f"  P95: {p95_ms:.4f}ms")

    # Context creation should be very fast
    assert mean_ms < 0.5, f"Empty chain mean latency {mean_ms:.4f}ms exceeds 0.5ms threshold"
    assert p95_ms < 1.0, f"Empty chain P95 latency {p95_ms:.4f}ms exceeds 1.0ms threshold"


@pytest.mark.perf
def test_context_creation_overhead():
    """Measure ProxyContext initialization cost."""
    iterations = 1000
    timings = []

    for _ in range(iterations):
        start = time.perf_counter()
        ProxyContext()
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings.append(elapsed_ms)

    mean_ms = sum(timings) / len(timings)

    print(f"\nProxyContext creation overhead:")
    print(f"  Mean: {mean_ms:.4f}ms")

    # Context creation should be extremely fast
    assert mean_ms < 0.1, f"Context creation mean latency {mean_ms:.4f}ms exceeds 0.1ms threshold"


@pytest.mark.perf
def test_minimal_scenario_overhead():
    """Test minimal scenario has acceptable overhead."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["minimal"],
    )

    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["minimal"])

    print(f"\nMinimal scenario overhead:")
    print(f"  Mean: {result.mean_ms:.2f}ms")
    print(f"  P95: {result.p95_ms:.2f}ms")
    print(f"  P99: {result.p99_ms:.2f}ms")

    # Minimal scenario should be very fast with mock backend
    assert result.mean_ms < 5.0, f"Minimal scenario mean {result.mean_ms:.2f}ms exceeds 5ms"
    assert result.p95_ms < 10.0, f"Minimal scenario P95 {result.p95_ms:.2f}ms exceeds 10ms"
