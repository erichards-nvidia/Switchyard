# V2 Performance Suite — Implementation Summary

The performance testing harness targets the V2 chain
(`RequestProcessor` / `LLMBackend` / `ResponseProcessor` /
`ResponseTranslator`). No V1 strategy types are referenced and
nothing under `nemo_switchyard/foundation/` is modified — profiling
lives entirely in `benchmark/perf/` and is opt-in via chain
composition.

## Files

### Core

| File | Purpose |
|------|---------|
| `perf_config.py` | `PerfScenario`, `PerfConfig`, `PerfResult`, `RequestMetrics`; validation of `request_format`, `backend_format`, `profile_stages`. |
| `perf_runner.py` | Builds the instrumented `SwitchyardV2` chain, drives scenarios, collects timings, exposes the `nemo-switchyard-perf` CLI. |
| `perf_results.py` | JSON persistence + git metadata (commit / branch / dirty flag). |
| `test_data.py` | Request body generators per inbound wire format (`OpenAIChatRequest`, `AnthropicChatRequest`, `ResponsesChatRequest`). |
| `reporting.py` | Markdown report, ASCII bar charts, bottleneck / regression checks. |

### Profilers

| File | Purpose |
|------|---------|
| `profilers/instrumented.py` | Four async wrappers, one per V2 role — each records `time.perf_counter()` around its single inner call. |
| `profilers/mock_llm_backend.py` | `MockLLMBackend(LLMBackend)` supporting all three V2 formats (OpenAI Chat / Anthropic / Responses) in both streaming and non-streaming modes, returning SDK-typed responses. |

### Scenarios

`scenarios/scenarios.py` — nine named scenarios:

- Six format-uniform (OpenAI Chat on both ends): `minimal`, `standard`, `large_history`, `streaming_small`, `streaming_large`, `tools_heavy`.
- Three cross-format exercising `ChatRequestTranslationEngine`: `anthropic_in_openai_out`, `openai_in_anthropic_out`, `responses_in_openai_out`.

### Tests (`@pytest.mark.perf`)

| File | Tests |
|------|-------|
| `tests/test_baseline_overhead.py` | Context creation, minimal-scenario budget, `profile_stages=set()` zero-wrapper run. |
| `tests/test_backend_overhead.py` | Backend scaling across message counts, streaming bounds, tool overhead, component-sum invariant. |
| `tests/test_translation_overhead.py` | Three cross-format conversions (Anthropic→OpenAI, OpenAI→Anthropic, Responses→OpenAI) plus a translation-vs-passthrough sanity check. |

## Principle checklist

1. **No pollution of normal code.** All profiling lives in
   `benchmark/perf/`. Production classes
   (`RequestProcessor` / `LLMBackend` / `ResponseProcessor` /
   `ResponseTranslator`) are wrapped, not modified. Search verifies
   zero imports from `nemo_switchyard.strategy.*` and no references
   to the V1 `NemoSwitchyard` proxy.
2. **Toggle via config.** `PerfConfig.profile_stages: set[str]`
   picks which V2 seats are wrapped; passing an empty set runs the
   chain with no timing wrappers at all. The
   `--profile-stages none` CLI flag exposes the same switch.
3. **V2-only.** All V1 profiler files
   (`strategy_profiler.py`, `mock_llm_strategy.py`) and the V1
   `test_strategy_overhead.py` are deleted. The runner imports only
   V2 types.

## CLI

```bash
nemo-switchyard-perf --scenarios minimal,standard --report
python -m benchmark.perf.perf_runner --scenarios anthropic_in_openai_out --report
python -m benchmark.perf.perf_runner --scenarios minimal --profile-stages none
```

Output: timestamped JSON + `latest.json` under
`benchmark/perf/results/`; optional markdown report to stdout when
`--report` is passed.

## What changed vs. V1

- Instrumented wrappers now implement the V2 role ABCs instead of
  `NemoSwitchyardStrategy`; each wrapper is a single-method async
  class matching the seat it wraps.
- `MockLLMBackend` replaces the V1 dict-emitting `MockLLMStrategy`
  and returns real SDK-typed `ChatResponse` subclasses so the V2
  translation engine runs against realistic shapes.
- Cross-format scenarios surface the V2-specific
  `ChatRequestTranslationEngine.to_any_of` cost that V1 did not have.
- `test_translation_overhead.py` no longer has skipped placeholders.
