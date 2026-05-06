# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""V2 performance test runner.

Assembles a ``SwitchyardV2`` in-process with instrumented wrappers
around every role seat, drives it through the configured scenarios
using a :class:`MockLLMBackend` to eliminate upstream latency, and
aggregates the per-component timings into a :class:`PerfResult`.

The harness is **offline-only** — it never listens on a port and
never imports any V1 strategy.  Wrappers wire into the V2 chain via
the four role ABCs (``RequestProcessor`` / ``LLMBackend`` /
``ResponseProcessor`` / ``ResponseTranslator``) so no production code
under ``nemo_switchyard/foundation/`` is modified.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Any

from dev.benchmarks.perf.perf_config import PerfConfig, PerfResult, PerfScenario, RequestMetrics
from dev.benchmarks.perf.perf_results import ResultsStore
from dev.benchmarks.perf.profilers.instrumented import (
    AnyInstrumented,
    InstrumentedLLMBackend,
    InstrumentedRequestProcessor,
    InstrumentedResponseTranslator,
)
from dev.benchmarks.perf.profilers.mock_llm_backend import MockLLMBackend
from dev.benchmarks.perf.scenarios.scenarios import get_scenario
from dev.benchmarks.perf.test_data import (
    calculate_request_size,
    calculate_response_size,
    generate_chat_request,
)
from switchyard.lib.chat_request.base import ChatRequest, ChatRequestType
from switchyard.lib.chat_response.base import ChatResponse
from switchyard.lib.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
)
from switchyard.lib.switchyard_v2 import SwitchyardV2
from switchyard.lib.translation.request_engine import (
    ChatRequestTranslationEngine,
)
from switchyard.lib.translators.default_response_translator import (
    DefaultResponseTranslator,
)


class _ModelTagRequestProcessor(RequestProcessor):
    """Trivial request processor used to populate the ``request_processors`` seat.

    Writes a marker onto ``ctx.metadata`` so the processor has
    observable behaviour; the goal is to give the
    :class:`InstrumentedRequestProcessor` something real to wrap
    without introducing production-coupled logic.
    """

    async def process(self, ctx: Any, request: ChatRequest) -> ChatRequest:
        ctx.metadata["_perf_request_processor_ran"] = True
        return request


class _ConstrainedMockBackend(LLMBackend):
    """Wraps :class:`MockLLMBackend` with a constrained ``supported_request_types``.

    Mirrors the "first line of a real backend": normalise the inbound
    request via :meth:`ChatRequestTranslationEngine.to_any_of` against
    the advertised supported types, then delegate to the underlying
    mock to synthesise a response.  The explicit ``to_any_of`` call
    exercises the same translation cost the production
    :class:`OpenAILLMBackend` and :class:`AnthropicNativeLLMBackend`
    incur — without it the cross-format scenarios would silently skip
    the V2-specific translation overhead they exist to measure.
    """

    def __init__(
        self, inner: MockLLMBackend, supported: list[ChatRequestType],
    ) -> None:
        self._inner = inner
        self._supported = supported

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return list(self._supported)

    async def call(self, ctx: Any, request: ChatRequest) -> ChatResponse:
        normalized = ChatRequestTranslationEngine.to_any_of(request, self._supported)
        return await self._inner.call(ctx, normalized)


def _backend_for(scenario: PerfScenario) -> LLMBackend:
    """Build the mock backend with the scenario's declared support list.

    * ``"mock_any"`` → accept every format (cheapest path; exercises
      the ``to_any_of`` passthrough branch).
    * ``"mock_openai_chat"`` → claim only OpenAI Chat support so that
      Anthropic/Responses inbound requests get translated by
      ``ChatRequestTranslationEngine`` before reaching the mock.
    * ``"mock_anthropic"`` → symmetric, Anthropic-only.
    """
    mock = MockLLMBackend()
    if scenario.backend_format == "mock_any":
        return mock
    if scenario.backend_format == "mock_openai_chat":
        return _ConstrainedMockBackend(mock, [ChatRequestType.OPENAI_CHAT])
    if scenario.backend_format == "mock_anthropic":
        return _ConstrainedMockBackend(mock, [ChatRequestType.ANTHROPIC])
    raise ValueError(
        f"Unsupported backend_format {scenario.backend_format!r} "
        f"on scenario {scenario.name!r}"
    )


class PerfRunner:
    """Runs perf scenarios against an instrumented V2 chain.

    Attributes:
        config: Runner configuration
        results_store: Persistence backend for :class:`PerfResult`
    """

    def __init__(self, config: PerfConfig) -> None:
        self.config = config
        self.results_store = ResultsStore(config.output_dir)

    def run_scenario(self, scenario: PerfScenario) -> PerfResult:
        """Run one scenario end-to-end and return the aggregated result."""
        print(f"\nRunning scenario: {scenario.name}")
        print(
            f"  Messages: {scenario.message_count}, "
            f"Size: {scenario.message_size}"
        )
        print(
            f"  Tools: {scenario.tools_count}, "
            f"Tool calls: {scenario.tool_calls_count}"
        )
        print(f"  Streaming: {scenario.streaming}")
        print(f"  Request format: {scenario.request_format}")
        print(f"  Backend format: {scenario.backend_format}")
        print(
            f"  Iterations: {scenario.iterations} "
            f"(warmup: {scenario.warmup_iterations})"
        )

        switchyard, wrappers = self._build_instrumented_chain(scenario)

        # One request template is fine: generators are deterministic
        # and we want to measure repeated-request overhead.  Streaming
        # responses are single-consume, so the runner builds a fresh
        # request (and a fresh ``SwitchyardV2`` would be equivalent)
        # per iteration; generating once is cheap and keeps allocation
        # costs out of the timing window.
        sample_request = generate_chat_request(scenario)
        request_size = calculate_request_size(sample_request)

        print("  Warming up...")
        for _ in range(scenario.warmup_iterations):
            self._reset_timings(wrappers)
            fresh = generate_chat_request(scenario)
            if scenario.streaming:
                asyncio.run(self._run_streaming(switchyard, fresh))
            else:
                asyncio.run(self._run_non_streaming(switchyard, fresh))

        print("  Measuring...")
        metrics_list: list[RequestMetrics] = []
        for i in range(scenario.iterations):
            if (i + 1) % 10 == 0:
                print(f"    {i + 1}/{scenario.iterations}")

            self._reset_timings(wrappers)
            fresh = generate_chat_request(scenario)

            t0 = time.perf_counter()
            if scenario.streaming:
                response = asyncio.run(self._run_streaming(switchyard, fresh))
            else:
                response = asyncio.run(self._run_non_streaming(switchyard, fresh))
            total_ms = (time.perf_counter() - t0) * 1000

            strategy_breakdown = {
                wrapper.name: wrapper.get_latest_timing() for wrapper in wrappers
            }
            response_size = 0 if scenario.streaming else calculate_response_size(response)

            metrics_list.append(
                RequestMetrics(
                    scenario=scenario.name,
                    total_latency_ms=total_ms,
                    strategy_breakdown=strategy_breakdown,
                    request_size_bytes=request_size,
                    response_size_bytes=response_size,
                )
            )

        result = PerfResult.from_metrics(scenario.name, metrics_list)
        print(
            f"  Mean: {result.mean_ms:.2f}ms | "
            f"P95: {result.p95_ms:.2f}ms | "
            f"Throughput: {result.throughput_rps:.1f} req/s"
        )
        return result

    def run_all_scenarios(
        self, scenario_names: list[str] | None = None,
    ) -> list[PerfResult]:
        """Run a list of named scenarios sequentially."""
        if scenario_names is None:
            scenario_names = self.config.scenarios
        return [self.run_scenario(get_scenario(name)) for name in scenario_names]

    # ------------------------------------------------------------------
    # Chain construction
    # ------------------------------------------------------------------

    def _build_instrumented_chain(
        self, scenario: PerfScenario,
    ) -> tuple[SwitchyardV2, list[AnyInstrumented]]:
        """Assemble the instrumented V2 chain for a scenario.

        ``config.profile_stages`` controls which seats carry their
        instrumented wrapper.  Seats that are not profiled still run
        their real implementation — timing is simply not recorded.
        """
        wrappers: list[AnyInstrumented] = []

        real_req_proc = _ModelTagRequestProcessor()
        if "request_processors" in self.config.profile_stages:
            instr_req = InstrumentedRequestProcessor(real_req_proc, "request_processor")
            wrappers.append(instr_req)
            request_processors: list[RequestProcessor] = [instr_req]
        else:
            request_processors = [real_req_proc]

        real_backend: LLMBackend = _backend_for(scenario)
        if "backend" in self.config.profile_stages:
            instr_backend = InstrumentedLLMBackend(real_backend, "backend")
            wrappers.append(instr_backend)
            backend: LLMBackend = instr_backend
        else:
            backend = real_backend

        real_resp_procs: list[ResponseProcessor] = []
        if "response_processors" in self.config.profile_stages:
            # V2 has no always-on response processor; an empty list is
            # still informative because it shows the response_processor
            # traversal cost (zero, modulo the Python for-loop).  If we
            # wanted a non-trivial one later, add a wrapper here.
            response_processors: list[ResponseProcessor] = real_resp_procs
        else:
            response_processors = real_resp_procs

        real_translator = DefaultResponseTranslator()
        if "translator" in self.config.profile_stages:
            instr_translator = InstrumentedResponseTranslator(
                real_translator, "translator",
            )
            wrappers.append(instr_translator)
            translator: ResponseTranslator = instr_translator
        else:
            translator = real_translator

        sy = SwitchyardV2(
            request_processors=request_processors,
            backend=backend,
            response_processors=response_processors,
            translator=translator,
        )
        return sy, wrappers

    # ------------------------------------------------------------------
    # Request drivers
    # ------------------------------------------------------------------

    async def _run_non_streaming(
        self, sy: SwitchyardV2, request: ChatRequest,
    ) -> Any:
        return await sy.call(request)

    async def _run_streaming(
        self, sy: SwitchyardV2, request: ChatRequest,
    ) -> Any:
        """Drive a streaming request to completion under the timer.

        ``SwitchyardV2.call`` returns the translator's output, which
        for streaming is an async iterable.  Drain it fully so that
        per-chunk translator/stream-tap work is included in the
        measurement (otherwise streaming scenarios would look
        artificially fast because the generator body never runs).
        """
        result = await sy.call(request)
        if isinstance(result, AsyncIterable):
            last: Any = None
            async for chunk in result:
                last = chunk
            return last
        return result

    @staticmethod
    def _reset_timings(wrappers: list[AnyInstrumented]) -> None:
        for wrapper in wrappers:
            wrapper.reset_timings()


def main() -> int:
    """CLI entry point (kept compatible with ``nemo-switchyard-perf``)."""
    import argparse

    parser = argparse.ArgumentParser(description="Run V2 performance tests")
    parser.add_argument(
        "--scenarios",
        type=str,
        help="Comma-separated scenario names (default: all registered scenarios)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output filename for results JSON",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print the markdown performance report after running",
    )
    parser.add_argument(
        "--profile-stages",
        type=str,
        default=None,
        help=(
            "Comma-separated stages to profile (default: all). "
            "Choices: request_processors,backend,response_processors,translator. "
            "Pass '' or 'none' to disable all wrappers (baseline-overhead mode)."
        ),
    )
    args = parser.parse_args()

    if args.scenarios:
        scenario_names = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    else:
        from dev.benchmarks.perf.scenarios.scenarios import list_scenarios
        scenario_names = list_scenarios()

    if args.profile_stages is None:
        from dev.benchmarks.perf.perf_config import VALID_PROFILE_STAGES
        profile_stages = set(VALID_PROFILE_STAGES)
    else:
        raw = args.profile_stages.strip()
        if raw in ("", "none"):
            profile_stages = set()
        else:
            profile_stages = {s.strip() for s in raw.split(",") if s.strip()}

    config = PerfConfig(
        mock_backend=True,
        scenarios=scenario_names,
        output_dir=Path("benchmark/perf/results"),
        profile_stages=profile_stages,
    )

    runner = PerfRunner(config)
    print("=" * 70)
    print("V2 Performance Test Suite")
    print("=" * 70)
    results = runner.run_all_scenarios(scenario_names)

    output_file = runner.results_store.save(results, filename=args.output)
    print(f"\n[ok] Results saved to: {output_file}")

    if args.report:
        from dev.benchmarks.perf.reporting import generate_performance_report
        report = generate_performance_report(results)
        print("\n" + report)

    return 0


if __name__ == "__main__":
    sys.exit(main())
