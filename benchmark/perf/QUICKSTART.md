# Performance Suite Quick Start

## 5-Minute Quick Start

### 1. Run All Scenarios

```bash
python -m benchmark.perf.perf_runner --report
```

**Output**: Console report + saved JSON at `benchmark/perf/results/latest.json`

### 2. Run Specific Scenarios

```bash
# Just the basics
python -m benchmark.perf.perf_runner --scenarios minimal,standard --report

# Focus on streaming
python -m benchmark.perf.perf_runner --scenarios streaming_small,streaming_large --report

# Test scaling
python -m benchmark.perf.perf_runner --scenarios minimal,large_history --report
```

### 3. Using pytest

```bash
# Run all perf tests
pytest -m perf -v

# Run specific test
pytest benchmark/perf/tests/test_baseline_overhead.py::test_minimal_scenario_overhead -v

# Run with output
pytest -m perf -v -s
```

## Understanding the Output

### Console Output

```
Running scenario: minimal
  Messages: 1, Size: small
  Tools: 0, Tool calls: 0
  Streaming: False
  Iterations: 100 (warmup: 10)
  Warming up...
  Measuring...
    10/100
    ...
  Mean: 0.01ms | P95: 0.02ms | Throughput: 93922.1 req/s
```

**Key Metrics:**
- **Mean**: Average latency (lower is better)
- **P95**: 95th percentile (worst-case for most users)
- **Throughput**: Requests/second (higher is better)

### Report Output

```markdown
## Detailed Results

### large_history

**Component Breakdown:**

request_buffer       ███████████████████░  95.3% (0.14ms)
mock_llm             ░░░░░░░░░░░░░░░░░░░░   4.7% (0.01ms)

## Bottleneck Analysis

⚠️ **large_history**: request_buffer accounts for 95.3% of overhead (0.14ms)
```

**Interpretation:**
- Each █ = ~5% of total time
- Components >30% are optimization targets
- Bottleneck warnings highlight hotspots

## Common Tasks

### Establish Baseline

```bash
# Run all scenarios and save
python -m benchmark.perf.perf_runner --output baseline_v0.1.0.json --report

# Note the git commit
git rev-parse HEAD  # Save this commit hash
```

### Verify Optimization

```bash
# After making changes
python -m benchmark.perf.perf_runner --output after_optimization.json --report

# Compare results
python -c "
from benchmark.perf.perf_results import ResultsStore

store = ResultsStore('benchmark/perf/results')
baseline = store.load('baseline_v0.1.0.json')
current = store.load('after_optimization.json')

for b, c in zip(baseline, current):
    if b.scenario == c.scenario:
        delta_pct = ((c.mean_ms - b.mean_ms) / b.mean_ms * 100)
        print(f'{b.scenario}: {b.mean_ms:.3f}ms → {c.mean_ms:.3f}ms ({delta_pct:+.1f}%)')
"
```

### Test Specific Component

```bash
# Run just baseline tests (fast)
pytest benchmark/perf/tests/test_baseline_overhead.py -v

# Run just strategy tests (medium)
pytest benchmark/perf/tests/test_strategy_overhead.py -v
```

### View Results History

```bash
# List all result files
ls -lht benchmark/perf/results/*.json

# Compare two runs
diff <(cat benchmark/perf/results/2026-02-05_09-24-25_perf.json | jq '.results[0].mean_ms') \
     <(cat benchmark/perf/results/latest.json | jq '.results[0].mean_ms')

# View summary of latest
cat benchmark/perf/results/latest.json | jq -r '.results[] | "\(.scenario): \(.mean_ms)ms (P95: \(.p95_ms)ms)"'
```

## Scenarios at a Glance

| Scenario | Purpose | Iterations | Expected Time |
|----------|---------|------------|---------------|
| `minimal` | Baseline overhead | 100 | ~0.5s |
| `standard` | Typical usage | 50 | ~0.3s |
| `large_history` | Deepcopy scaling | 20 | ~0.2s |
| `streaming_small` | Streaming baseline | 50 | ~0.4s |
| `streaming_large` | Heavy streaming | 20 | ~0.3s |
| `tools_heavy` | Tool overhead | 30 | ~0.3s |

**Total time for all scenarios**: ~2-3 seconds

## Interpreting Scaling Results

### Linear Scaling O(n) - Good ✓

```
minimal (1 msg):    0.01ms
standard (10 msg):  0.06ms  (6x slower for 10x data)
large (50 msg):     0.15ms  (15x slower for 50x data)
```

**Interpretation**: Overhead grows proportionally with data size. Acceptable.

### Super-linear Scaling O(n²) - Bad ⚠️

```
minimal (1 msg):    0.01ms
standard (10 msg):  0.10ms  (10x slower for 10x data)
large (50 msg):     2.50ms  (250x slower for 50x data!)
```

**Interpretation**: Algorithm has nested loops or repeated work. Investigate immediately.

## Performance Thresholds

Current empirical thresholds (Phase 1):

| Scenario | Mean (ms) | P95 (ms) | Status |
|----------|-----------|----------|--------|
| minimal | < 1.0 | < 2.0 | ✓ Pass |
| standard | < 5.0 | < 10.0 | ✓ Pass |
| large_history | < 20.0 | < 30.0 | ✓ Pass |
| streaming_small | < 10.0 | < 20.0 | ✓ Pass |
| streaming_large | < 50.0 | < 80.0 | ✓ Pass |

## Troubleshooting

### High Variance (>30% CV)

**Symptom**: "High variance in 'scenario' (CV=45%)" warning

**Causes**:
- Background apps competing for CPU
- Thermal throttling
- Insufficient warmup

**Fix**:
```bash
# Close browser, IDE, etc.
# Let system cool down
# Increase warmup iterations in scenarios.py
```

### Tests Timing Out

**Symptom**: pytest timeout after 120s

**Fix**:
```python
# In scenarios.py, reduce iterations:
PerfScenario(
    name="large_history",
    iterations=10,  # Reduce from 20
    warmup_iterations=3,  # Reduce from 5
)
```

### Import Errors

**Symptom**: `ModuleNotFoundError: No module named 'benchmark.perf'`

**Fix**:
```bash
# Ensure you're in repo root
cd /path/to/nemo-switchyard

# Reinstall in editable mode
pip install -e .
```

## Integration with Development Workflow

### Pre-commit Hook

Add to `.git/hooks/pre-commit`:

```bash
#!/bin/bash
# Run quick perf check before commit
python -m benchmark.perf.perf_runner --scenarios minimal
if [ $? -ne 0 ]; then
    echo "Performance regression detected!"
    exit 1
fi
```

### PR Checks

```bash
# Run full suite before PR
pytest -m perf -v
python -m benchmark.perf.perf_runner --report > pr_perf_report.md

# Include pr_perf_report.md in PR description
```

### Release Process

```bash
# Before release
python -m benchmark.perf.perf_runner --output release_v0.2.0.json --report

# Compare with previous release
# Document any regressions in release notes
```

## Next: Deep Dive

For more details, see:
- [README.md](README.md) - Complete documentation
- [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) - What was built
- Original implementation plan - Full Phase 1-5 roadmap
