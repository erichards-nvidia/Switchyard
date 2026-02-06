"""Tests for per-strategy overhead measurement."""

import pytest

from benchmark.perf.perf_config import PerfConfig
from benchmark.perf.perf_runner import PerfRunner
from benchmark.perf.scenarios.scenarios import SCENARIOS


@pytest.mark.perf
def test_request_buffer_deepcopy_overhead():
    """Measure deepcopy scaling with request size.

    Tests the RequestBufferStrategy deepcopy operation across different
    message counts to verify linear scaling O(n).
    """
    config = PerfConfig(
        mock_backend=True,
        scenarios=["minimal", "standard", "large_history"],
    )

    runner = PerfRunner(config)

    # Run scenarios with increasing message counts
    minimal = runner.run_scenario(SCENARIOS["minimal"])
    standard = runner.run_scenario(SCENARIOS["standard"])
    large = runner.run_scenario(SCENARIOS["large_history"])

    print(f"\nRequest buffer deepcopy overhead:")
    print(f"  Minimal (1 msg): {minimal.component_breakdown.get('request_buffer', 0):.2f}ms")
    print(f"  Standard (10 msg): {standard.component_breakdown.get('request_buffer', 0):.2f}ms")
    print(f"  Large (50 msg): {large.component_breakdown.get('request_buffer', 0):.2f}ms")

    # Verify thresholds
    minimal_time = minimal.component_breakdown.get("request_buffer", 0)
    large_time = large.component_breakdown.get("request_buffer", 0)

    assert minimal_time < 1.0, f"Minimal deepcopy {minimal_time:.2f}ms exceeds 1ms"
    assert large_time < 20.0, f"Large deepcopy {large_time:.2f}ms exceeds 20ms"

    # Verify roughly linear scaling (allow some overhead)
    # Large has 50x messages, should be < 100x slower
    if minimal_time > 0:
        scaling_factor = large_time / minimal_time
        print(f"  Scaling factor (50x messages): {scaling_factor:.1f}x slower")
        assert scaling_factor < 100, f"Deepcopy scaling factor {scaling_factor:.1f}x suggests O(n²) behavior"


@pytest.mark.perf
def test_streaming_overhead():
    """Measure streaming accumulation overhead."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["streaming_small", "streaming_large"],
    )

    runner = PerfRunner(config)

    small = runner.run_scenario(SCENARIOS["streaming_small"])
    large = runner.run_scenario(SCENARIOS["streaming_large"])

    print(f"\nStreaming overhead:")
    print(f"  Small: Mean {small.mean_ms:.2f}ms, P95 {small.p95_ms:.2f}ms")
    print(f"  Large: Mean {large.mean_ms:.2f}ms, P95 {large.p95_ms:.2f}ms")

    # Streaming should have reasonable overhead
    assert small.mean_ms < 10.0, f"Small streaming {small.mean_ms:.2f}ms exceeds 10ms"
    assert large.mean_ms < 50.0, f"Large streaming {large.mean_ms:.2f}ms exceeds 50ms"


@pytest.mark.perf
def test_tools_overhead():
    """Measure overhead of tool definitions and calls."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["minimal", "tools_heavy"],
    )

    runner = PerfRunner(config)

    minimal = runner.run_scenario(SCENARIOS["minimal"])
    tools = runner.run_scenario(SCENARIOS["tools_heavy"])

    print(f"\nTools overhead:")
    print(f"  Minimal (0 tools): {minimal.mean_ms:.2f}ms")
    print(f"  Heavy (20 tools, 8 calls): {tools.mean_ms:.2f}ms")

    overhead_ms = tools.mean_ms - minimal.mean_ms
    print(f"  Tool overhead: {overhead_ms:.2f}ms")

    # Tools should add overhead but not be excessive
    assert tools.mean_ms < 20.0, f"Tools scenario {tools.mean_ms:.2f}ms exceeds 20ms"


@pytest.mark.perf
def test_component_breakdown_completeness():
    """Verify component breakdown sums to near total latency."""
    config = PerfConfig(
        mock_backend=True,
        scenarios=["standard"],
    )

    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["standard"])

    component_total = sum(result.component_breakdown.values())

    print(f"\nComponent breakdown validation:")
    print(f"  Total latency: {result.mean_ms:.2f}ms")
    print(f"  Component sum: {component_total:.2f}ms")

    for component, ms in result.component_breakdown.items():
        percent = (ms / result.mean_ms * 100) if result.mean_ms > 0 else 0
        print(f"    {component}: {ms:.2f}ms ({percent:.1f}%)")

    # Component breakdown should account for most of the time
    # Allow 20% tolerance for measurement overhead
    assert component_total >= result.mean_ms * 0.8, \
        f"Component sum {component_total:.2f}ms < 80% of total {result.mean_ms:.2f}ms"
    assert component_total <= result.mean_ms * 1.2, \
        f"Component sum {component_total:.2f}ms > 120% of total {result.mean_ms:.2f}ms"
