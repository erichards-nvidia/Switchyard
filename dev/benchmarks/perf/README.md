# Performance Testing Suite (V2)

Offline benchmark harness for measuring overhead in the nemo-switchyard
V2 chain. Wraps the four V2 role seats
(`RequestProcessor` / `LLMBackend` / `ResponseProcessor` /
`ResponseTranslator`) with instrumented timing wrappers and drives
them with a mock LLM backend that returns real SDK-typed responses
— no network, no V1 strategies.

## Overview

The suite measures latency at each layer of the V2 chain:

- **Request processing** — per-request mutation / tagging
- **Backend call** — `LLMBackend.call` (including any
  `ChatRequestTranslationEngine.to_any_of` translation)
- **Response processing** — per-response post-processing
- **Response translation** — `ResponseTranslator.translate`
  (including `ChatResponseTranslationEngine` work for
  cross-format responses)

No production code under `nemo_switchyard/foundation/` is modified —
profiling is entirely opt-in and lives in this package.

## Quick Start

### Run all scenarios

```bash
python -m benchmark.perf.perf_runner --report
```

### Run specific scenarios

```bash
# Baseline scenarios (OpenAI Chat on both ends)
python -m benchmark.perf.perf_runner --scenarios minimal,standard --report

# Cross-format scenarios (exercise ChatRequestTranslationEngine)
python -m benchmark.perf.perf_runner \
  --scenarios anthropic_in_openai_out,openai_in_anthropic_out \
  --report

# Streaming scenarios
python -m benchmark.perf.perf_runner \
  --scenarios streaming_small,streaming_large \
  --report
```

### Pytest

```bash
# All perf tests
pytest -m perf -v

# Deselect in regular runs
pytest -m "not perf"
```

### Save results

```bash
python -m benchmark.perf.perf_runner --output baseline_v2.json
cat benchmark/perf/results/latest.json | jq .
```

### Disable profiling wrappers

Use `--profile-stages` to profile a subset of seats. Passing `none`
disables every wrapper — the chain still runs, but nothing is timed
per-component (useful as a zero-overhead baseline):

```bash
python -m benchmark.perf.perf_runner --scenarios minimal --profile-stages none
python -m benchmark.perf.perf_runner --scenarios minimal --profile-stages backend,translator
```

## Scenarios

| Scenario | Messages | Size | Request format | Backend format | Streaming | Purpose |
|----------|---------:|------|----------------|----------------|-----------|---------|
| `minimal` | 1 | small | openai_chat | mock_any | No | Baseline overhead |
| `standard` | 10 | medium | openai_chat | mock_any | No | Typical usage |
| `large_history` | 50 | large | openai_chat | mock_any | No | Scaling test |
| `streaming_small` | 5 | small | openai_chat | mock_any | Yes | Streaming baseline |
| `streaming_large` | 20 | large | openai_chat | mock_any | Yes | Heavy streaming |
| `tools_heavy` | 10 | medium | openai_chat | mock_any | No | Tool translation |
| `anthropic_in_openai_out` | 10 | medium | anthropic | mock_openai_chat | No | V2 translation cost |
| `openai_in_anthropic_out` | 10 | medium | openai_chat | mock_anthropic | No | V2 translation cost |
| `responses_in_openai_out` | 10 | medium | responses | mock_openai_chat | No | V2 translation cost |

Message sizes: `small`=50 chars, `medium`=500 chars, `large`=5000 chars.

## Architecture

```
benchmark/perf/
├── __init__.py              # Package exports
├── README.md                # This file
├── perf_config.py           # PerfConfig / PerfScenario / PerfResult / RequestMetrics
├── perf_runner.py           # Runner + CLI entry point
├── perf_results.py          # JSON persistence
├── test_data.py             # ChatRequest body generators (per format)
├── reporting.py             # Markdown report builder
├── scenarios/
│   └── scenarios.py         # Named scenarios
├── profilers/
│   ├── instrumented.py      # 4 async wrappers, one per V2 role
│   └── mock_llm_backend.py  # V2 LLMBackend returning SDK-typed responses
└── tests/
    ├── test_baseline_overhead.py
    ├── test_backend_overhead.py
    └── test_translation_overhead.py
```

### Instrumented wrappers

`profilers/instrumented.py` supplies four thin async wrappers, one per
V2 role ABC. Each records `time.perf_counter()` around the single
inner call and exposes a uniform `timings` / `get_latest_timing()`
API so the runner can treat every wrapper the same way.

```python
from benchmark.perf.profilers import (
    InstrumentedLLMBackend,
    InstrumentedRequestProcessor,
    InstrumentedResponseProcessor,
    InstrumentedResponseTranslator,
)
from nemo_switchyard.foundation.infra.backends.openai_llm_backend import OpenAILLMBackend

real_backend = OpenAILLMBackend(my_client)
timed = InstrumentedLLMBackend(real_backend, "backend")
# slot ``timed`` into SwitchyardV2(backend=timed, ...) — behaviour is unchanged,
# but ``timed.timings`` now contains per-call timings in milliseconds
```

### Mock backend

`profilers/mock_llm_backend.py` provides `MockLLMBackend`, a V2
`LLMBackend` that accepts all three inbound formats (OpenAI Chat,
Anthropic, Responses API) and returns real SDK-typed `ChatResponse`
subclasses for both streaming and non-streaming modes. The
translator runs against realistic shapes without a network roundtrip.

```python
from benchmark.perf.profilers import MockLLMBackend

mock = MockLLMBackend(response_tokens=100, chunk_count=10)
```

### Runner

`PerfRunner.run_scenario` assembles a `SwitchyardV2` chain with
instrumented wrappers around the seats listed in
`config.profile_stages`, warms it up, and records per-seat timings
for each measured iteration.

```python
from benchmark.perf import PerfConfig, PerfRunner
from benchmark.perf.scenarios.scenarios import get_scenario

config = PerfConfig(scenarios=["minimal"])
runner = PerfRunner(config)
result = runner.run_scenario(get_scenario("minimal"))
print(f"Mean: {result.mean_ms:.2f}ms  P95: {result.p95_ms:.2f}ms")
```

## Understanding results

### Example output

```
# Performance Test Results

## Summary

| Scenario | Mean (ms) | P95 (ms) | P99 (ms) | Requests/sec |
|----------|-----------|----------|----------|--------------|
| minimal | 0.13 | 0.14 | 0.19 | 7783 |

## Detailed Results

### minimal

**Component Breakdown:**

backend              ███████████████████░  95.2% (0.01ms)
translator           ░░░░░░░░░░░░░░░░░░░░   3.1% (0.00ms)
request_processor    ░░░░░░░░░░░░░░░░░░░░   1.7% (0.00ms)
```

### Metrics

- **Mean** — average latency across iterations.
- **Median** — middle value; less sensitive to outliers.
- **P95/P99** — 95th/99th percentile, representing tail latency.
- **StdDev** — consistency indicator.
- **Throughput** — `1000 / mean_ms`.

### Component breakdown

Each component bar represents roughly 5% of total time. Summed
components may fall below total latency because the async scheduler
work and object construction happen outside any wrapped seat.

## Extending the suite

### Adding scenarios

Edit [scenarios/scenarios.py](scenarios/scenarios.py):

```python
SCENARIOS["my_new_scenario"] = PerfScenario(
    name="my_new_scenario",
    message_count=15,
    message_size="medium",
    tools_count=3,
    tool_calls_count=1,
    streaming=False,
    iterations=50,
    warmup_iterations=10,
    request_format="openai_chat",     # or "anthropic" / "responses"
    backend_format="mock_any",        # or "mock_openai_chat" / "mock_anthropic"
)
```

### Adding processors to the chain

Edit `PerfRunner._build_instrumented_chain()` in
[perf_runner.py](perf_runner.py) — add your new
`RequestProcessor` / `ResponseProcessor`, wrap it with the matching
`InstrumentedRequestProcessor` / `InstrumentedResponseProcessor`, and
append to the `wrappers` list so its timing appears in the report.

### Adding tests

Create a new test file in [tests/](tests/):

```python
import pytest
from benchmark.perf import PerfConfig, PerfRunner
from benchmark.perf.scenarios.scenarios import SCENARIOS

@pytest.mark.perf
def test_my_custom_measurement():
    config = PerfConfig(scenarios=["minimal"])
    runner = PerfRunner(config)
    result = runner.run_scenario(SCENARIOS["minimal"])
    assert result.mean_ms < 1.0
```

## Comparing results

```python
from benchmark.perf.perf_results import ResultsStore
from benchmark.perf.reporting import compare_results

store = ResultsStore("benchmark/perf/results")
baseline = store.load("2026-04-22_baseline.json")
current = store.load("latest.json")

print(compare_results(current, baseline))
```

## Tips

- Close background apps to reduce variance.
- Let warmup iterations run so Python caches stabilize.
- Use enough iterations (20+ for streaming, 50+ for non-streaming).
- Compare `anthropic_in_openai_out` against `standard` to see the
  absolute cost added by `ChatRequestTranslationEngine.to_any_of`.

## References

- V2 chain executor: [nemo_switchyard/foundation/infra/switchyard_v2.py](../../nemo_switchyard/foundation/infra/switchyard_v2.py)
- V2 role ABCs: [nemo_switchyard/foundation/infra/roles.py](../../nemo_switchyard/foundation/infra/roles.py)
- Translation engine: [nemo_switchyard/foundation/translation/request_engine.py](../../nemo_switchyard/foundation/translation/request_engine.py)
