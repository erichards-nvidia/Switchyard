# Performance Testing Suite

A comprehensive performance testing framework for identifying and analyzing overhead in the nemo-switchyard library.

## Overview

This suite measures latency at each layer of the proxy chain:
- **Request buffering** - deepcopy overhead
- **Translation** - API format conversion
- **Streaming** - per-chunk processing
- **Logging** - data serialization

The suite uses instrumented strategy wrappers and mock LLM backends to eliminate network latency, providing precise measurements of library overhead.

## Quick Start

### Run All Scenarios

```bash
# Using the CLI script
python -m benchmark.perf.perf_runner --report

# Or using pytest
pytest benchmark/perf/tests/ -v
```

### Run Specific Scenarios

```bash
# Run minimal scenario only
python -m benchmark.perf.perf_runner --scenarios minimal --report

# Run multiple scenarios
python -m benchmark.perf.perf_runner --scenarios minimal,standard,large_history --report
```

### Save Results

```bash
# Save with custom filename
python -m benchmark.perf.perf_runner --output baseline_v1.json

# Results are also automatically saved to latest.json
cat benchmark/perf/results/latest.json | jq .
```

## Available Scenarios

| Scenario | Messages | Size | Tools | Tool Calls | Streaming | Purpose |
|----------|----------|------|-------|------------|-----------|---------|
| `minimal` | 1 | small | 0 | 0 | No | Baseline overhead |
| `standard` | 10 | medium | 5 | 2 | No | Typical usage |
| `large_history` | 50 | large | 10 | 5 | No | Deepcopy scaling test |
| `streaming_small` | 5 | small | 0 | 0 | Yes | Streaming overhead |
| `streaming_large` | 20 | large | 10 | 3 | Yes | Heavy streaming load |
| `tools_heavy` | 10 | medium | 20 | 8 | No | Tool translation overhead |

Message sizes (approximate):
- **small**: 50 characters
- **medium**: 500 characters
- **large**: 5000 characters

## Architecture

### Directory Structure

```
benchmark/perf/
├── __init__.py              # Package exports
├── README.md                # This file
├── perf_config.py           # Configuration models
├── perf_runner.py           # Main orchestrator + CLI
├── perf_results.py          # Result storage/loading
├── test_data.py             # Test data generation
├── reporting.py             # Report generation
├── scenarios/
│   ├── __init__.py
│   └── scenarios.py         # Predefined test scenarios
├── profilers/
│   ├── __init__.py
│   ├── strategy_profiler.py # Instrumented strategy wrapper
│   └── mock_llm_strategy.py # Mock LLM backend
├── tests/
│   ├── __init__.py
│   ├── test_baseline_overhead.py
│   ├── test_strategy_overhead.py
│   └── test_translation_overhead.py
└── results/
    ├── latest.json          # Most recent results
    └── YYYY-MM-DD_HH-MM-SS_perf.json  # Timestamped results
```

### Key Components

#### InstrumentedStrategy

Non-invasive wrapper that times strategy execution:

```python
from benchmark.perf.profilers import InstrumentedStrategy
from nemo_switchyard.strategy import NemoSwitchyardRequestBufferStrategy

strategy = NemoSwitchyardRequestBufferStrategy()
instrumented = InstrumentedStrategy(strategy, "request_buffer")

# Timings are automatically collected
result = instrumented.process(ctx, data)
print(f"Took {instrumented.get_latest_timing():.2f}ms")
```

#### MockLLMStrategy

Eliminates API latency for pure library overhead measurement:

```python
from benchmark.perf.profilers import MockLLMStrategy

mock_llm = MockLLMStrategy(
    response_tokens=100,  # Response size
    chunk_count=10,       # Streaming chunks
)
```

#### PerfRunner

Orchestrates test execution:

```python
from benchmark.perf import PerfRunner, PerfConfig
from benchmark.perf.scenarios import get_scenario

config = PerfConfig(mock_backend=True, scenarios=["minimal"])
runner = PerfRunner(config)

result = runner.run_scenario(get_scenario("minimal"))
print(f"Mean: {result.mean_ms:.2f}ms")
print(f"P95: {result.p95_ms:.2f}ms")
```

## Understanding Results

### Example Output

```
# Performance Test Results

## Summary

| Scenario | Mean (ms) | P95 (ms) | P99 (ms) | Requests/sec |
|----------|-----------|----------|----------|--------------|
| minimal | 0.01 | 0.01 | 0.02 | 100000 |
| large_history | 0.15 | 0.18 | 0.20 | 6500 |

## Detailed Results

### large_history

**Component Breakdown:**

request_buffer       ███████████████████░  95.3% (0.14ms)
mock_llm             ░░░░░░░░░░░░░░░░░░░░   4.7% (0.01ms)

## Bottleneck Analysis

⚠️ **large_history**: request_buffer accounts for 95.3% of overhead (0.14ms)

## Optimization Recommendations

- RequestBufferStrategy deepcopy overhead is significant in 'large_history' (0.14ms).
  Consider shallow copy for read-only fields.
```

### Metrics Explained

- **Mean**: Average latency across all iterations
- **Median**: Middle value (less sensitive to outliers)
- **P95/P99**: 95th/99th percentile (worst-case performance)
- **StdDev**: Standard deviation (consistency indicator)
- **Throughput**: Requests per second (1000 / mean_ms)

### Component Breakdown

The ASCII bar chart shows time attribution:
- Each █ represents ~5% of total time
- Percentages may sum to >100% due to measurement overhead
- Focus on components with >30% overhead

## Integration with pytest

The suite integrates with pytest using the `@pytest.mark.perf` marker:

```bash
# Run only perf tests
pytest -m perf

# Exclude perf tests from regular runs
pytest -m "not perf"

# Run specific test
pytest benchmark/perf/tests/test_baseline_overhead.py::test_minimal_scenario_overhead -v
```

## Extending the Suite

### Adding New Scenarios

Edit `benchmark/perf/scenarios/scenarios.py`:

```python
SCENARIOS = {
    # ... existing scenarios ...
    "custom_scenario": PerfScenario(
        name="custom_scenario",
        message_count=15,
        message_size="medium",
        tools_count=3,
        tool_calls_count=1,
        streaming=False,
        iterations=50,
        warmup_iterations=10,
    ),
}
```

### Adding New Strategies to the Chain

Edit `PerfRunner._build_instrumented_chain()` in `perf_runner.py`:

```python
def _build_instrumented_chain(self) -> list[InstrumentedStrategy]:
    strategies = []

    # Add your strategy
    from nemo_switchyard.strategy import MyNewStrategy
    my_strategy = MyNewStrategy()
    strategies.append(InstrumentedStrategy(my_strategy, "my_strategy"))

    # ... rest of chain ...
    return strategies
```

### Adding New Tests

Create a new test file in `benchmark/perf/tests/`:

```python
import pytest
from benchmark.perf import PerfRunner, PerfConfig
from benchmark.perf.scenarios import SCENARIOS

@pytest.mark.perf
def test_my_custom_measurement():
    """Test description."""
    config = PerfConfig(mock_backend=True, scenarios=["minimal"])
    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["minimal"])

    # Your assertions
    assert result.mean_ms < 1.0
```

## Comparing Results

```python
from benchmark.perf.perf_results import ResultsStore
from benchmark.perf.reporting import compare_results

store = ResultsStore("benchmark/perf/results")

baseline = store.load("2026-01-15_baseline.json")
current = store.load("latest.json")

report = compare_results(current, baseline)
print(report)
```

Output:
```
# Performance Comparison

| Scenario | Current (ms) | Baseline (ms) | Change | Status |
|----------|--------------|---------------|--------|--------|
| minimal | 0.01 | 0.02 | -50.0% | ✓✓ |
| standard | 0.06 | 0.06 | +0.0% | ✓ |
| large_history | 0.20 | 0.15 | +33.3% | ⚠️ |
```

## CI Integration (Future)

Example GitHub Actions workflow:

```yaml
- name: Run performance tests
  run: |
    python -m benchmark.perf.perf_runner --scenarios minimal,standard

- name: Check for regressions
  run: |
    python -m benchmark.perf.compare_with_baseline \
      --current results/latest.json \
      --baseline results/baseline.json \
      --max-regression-pct 10
```

## Tips & Best Practices

### Accurate Measurements

1. **Close background apps** - Browser, IDE, etc. can affect timing
2. **Run warmup iterations** - Let JIT compilation settle
3. **Use sufficient iterations** - More iterations = more stable results
4. **Avoid low-battery** - Thermal throttling affects results

### Interpreting Results

1. **Focus on P95/P99** - These represent worst-case user experience
2. **Look for O(n²) scaling** - Compare minimal vs large_history
3. **Check coefficient of variation** - High CV (>30%) means unstable results
4. **Component breakdown** - Components >30% are optimization targets

### When to Run

- **Before optimization** - Establish baseline
- **After optimization** - Verify improvement
- **Before releases** - Catch performance regressions
- **When adding features** - Understand overhead impact

## Troubleshooting

### Tests failing with timeout

Increase iterations or timeout in scenario definition:

```python
PerfScenario(
    name="slow_test",
    iterations=10,  # Reduce from 100
    # ...
)
```

### High variance in results

- Close background applications
- Disable CPU frequency scaling
- Run more warmup iterations

### Import errors

Ensure you're in the repo root and have dependencies installed:

```bash
cd /path/to/nemo-switchyard
pip install -e .
```

## Future Enhancements

Phase 2 and beyond (not yet implemented):

- **Memory profiling** - `tracemalloc` integration
- **CPU profiling** - `cProfile` flamegraphs
- **Load testing** - Concurrent request handling
- **Regression detection** - Automatic baseline comparison
- **Visualization** - Time-series graphs

## References

- Plan document: See implementation plan in project root
- Strategy pattern: `nemo_switchyard/strategy/`
- Proxy architecture: `nemo_switchyard/nemo_switchyard.py`
