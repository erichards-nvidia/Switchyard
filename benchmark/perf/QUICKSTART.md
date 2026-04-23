# Performance Suite Quick Start (V2)

## 5-Minute Quick Start

### 1. Run all scenarios

```bash
python -m benchmark.perf.perf_runner --report
```

**Output**: Console report + saved JSON at `benchmark/perf/results/latest.json`.

### 2. Run specific scenarios

```bash
# Just the basics
python -m benchmark.perf.perf_runner --scenarios minimal,standard --report

# Focus on streaming
python -m benchmark.perf.perf_runner --scenarios streaming_small,streaming_large --report

# Test scaling
python -m benchmark.perf.perf_runner --scenarios minimal,large_history --report

# Exercise V2 cross-format translation
python -m benchmark.perf.perf_runner \
  --scenarios anthropic_in_openai_out,openai_in_anthropic_out,responses_in_openai_out \
  --report
```

### 3. Using pytest

```bash
# Run all perf tests
pytest -m perf -v

# Run a specific test
pytest benchmark/perf/tests/test_baseline_overhead.py::test_minimal_scenario_overhead -v

# Verbose with stdout
pytest -m perf -v -s
```

### 4. Disable profiling wrappers

`--profile-stages` accepts a comma-separated subset of
`{request_processors, backend, response_processors, translator}`
or the special value `none` to disable every wrapper:

```bash
# Zero-wrapper baseline run (measures total latency only)
python -m benchmark.perf.perf_runner --scenarios minimal --profile-stages none

# Only time the backend seat
python -m benchmark.perf.perf_runner --scenarios standard --profile-stages backend
```

## Understanding the output

### Console output

```
Running scenario: minimal
  Messages: 1, Size: small
  Tools: 0, Tool calls: 0
  Streaming: False
  Request format: openai_chat
  Backend format: mock_any
  Iterations: 100 (warmup: 10)
  Warming up...
  Measuring...
    10/100
    ...
  Mean: 0.13ms | P95: 0.14ms | Throughput: 7783 req/s
```

**Key metrics**:

- **Mean** — average latency (lower is better).
- **P95** — 95th percentile (tail latency).
- **Throughput** — requests per second.

### Report output

```markdown
## Detailed Results

### minimal

**Component Breakdown:**

backend              ███████████████████░  95.2% (0.01ms)
translator           ░░░░░░░░░░░░░░░░░░░░   3.1% (0.00ms)
request_processor    ░░░░░░░░░░░░░░░░░░░░   1.7% (0.00ms)

## Bottleneck Analysis

⚠️ **minimal**: backend accounts for 95.2% of overhead (0.01ms)
```

**Interpretation**:

- Each `█` ≈ 5% of total time.
- Components above 30% are optimization targets.
- Component timings are attributed per V2 role seat:
  `request_processor`, `backend`, `translator` (response
  processor seat is empty by default and therefore not reported).

## Common tasks

### Establish baseline

```bash
python -m benchmark.perf.perf_runner --output baseline_v2.json --report
git rev-parse HEAD
```

### Verify optimization

```bash
python -m benchmark.perf.perf_runner --output after_optimization.json --report

python -c "
from benchmark.perf.perf_results import ResultsStore

store = ResultsStore('benchmark/perf/results')
baseline = store.load('baseline_v2.json')
current = store.load('after_optimization.json')
for b, c in zip(baseline, current):
    if b.scenario == c.scenario:
        delta = ((c.mean_ms - b.mean_ms) / b.mean_ms * 100)
        print(f'{b.scenario}: {b.mean_ms:.3f}ms -> {c.mean_ms:.3f}ms ({delta:+.1f}%)')
"
```

### Test specific components

```bash
# Baseline tests only (fast)
pytest benchmark/perf/tests/test_baseline_overhead.py -v

# Backend scaling tests
pytest benchmark/perf/tests/test_backend_overhead.py -v

# Cross-format translation tests
pytest benchmark/perf/tests/test_translation_overhead.py -v
```

### View results history

```bash
ls -lht benchmark/perf/results/*.json

cat benchmark/perf/results/latest.json \
  | jq -r '.results[] | "\(.scenario): \(.mean_ms)ms (P95: \(.p95_ms)ms)"'
```

## Scenarios at a glance

| Scenario | Purpose | Iterations | Expected wall time |
|----------|---------|-----------:|-------------------:|
| `minimal` | Baseline overhead | 100 | ~0.5s |
| `standard` | Typical usage | 50 | ~0.3s |
| `large_history` | Scaling check | 20 | ~0.2s |
| `streaming_small` | Streaming baseline | 50 | ~0.4s |
| `streaming_large` | Heavy streaming | 20 | ~0.3s |
| `tools_heavy` | Tool overhead | 30 | ~0.3s |
| `anthropic_in_openai_out` | Translation cost | 50 | ~0.3s |
| `openai_in_anthropic_out` | Translation cost | 50 | ~0.3s |
| `responses_in_openai_out` | Translation cost | 50 | ~0.3s |

Full suite: ~2–3 seconds on a warm machine.

## Interpreting scaling results

### Linear scaling O(n) — good

```
minimal (1 msg):    0.01ms
standard (10 msg):  0.06ms  (6x slower for 10x data)
large (50 msg):     0.15ms  (15x slower for 50x data)
```

### Super-linear scaling O(n²) — bad

```
minimal (1 msg):    0.01ms
standard (10 msg):  0.10ms  (10x slower for 10x data)
large (50 msg):     2.50ms  (250x slower for 50x data!)
```

## Troubleshooting

### High variance (>30% CV)

- Close background apps.
- Let the system cool down to avoid thermal throttling.
- Increase `warmup_iterations` in `scenarios.py`.

### Tests timing out

Reduce `iterations` / `warmup_iterations` in `scenarios.py`:

```python
PerfScenario(
    name="large_history",
    iterations=10,  # was 20
    warmup_iterations=3,  # was 5
    ...
)
```

### Import errors

```bash
cd /path/to/nemo-switchyard
pip install -e .
```

## Next steps

See [README.md](README.md) for the full architecture overview and
[IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) for a tour
of what was built.
