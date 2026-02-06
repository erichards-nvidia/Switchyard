"""Performance test runner and orchestrator."""

import asyncio
import sys
import time
from pathlib import Path
from typing import Optional

from benchmark.perf.perf_config import PerfConfig, PerfResult, PerfScenario, RequestMetrics
from benchmark.perf.perf_results import ResultsStore
from benchmark.perf.profilers.mock_llm_strategy import MockLLMStrategy
from benchmark.perf.profilers.strategy_profiler import InstrumentedStrategy
from benchmark.perf.scenarios.scenarios import get_scenario
from benchmark.perf.test_data import (
    calculate_request_size,
    calculate_response_size,
    generate_request_kwargs,
)
from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.proxy_context import ProxyContext
from nemo_switchyard.strategy.nemo_switchyard_request_buffer_strategy import (
    NemoSwitchyardRequestBufferStrategy,
)


class PerfRunner:
    """Orchestrator for performance testing.

    This class builds instrumented strategy chains and runs performance
    scenarios, collecting detailed timing metrics at each layer.

    Attributes:
        config: Performance test configuration
        results_store: Storage for test results
    """

    def __init__(self, config: PerfConfig):
        """Initialize performance runner.

        Args:
            config: Performance test configuration
        """
        self.config = config
        self.results_store = ResultsStore(config.output_dir)

    def run_scenario(self, scenario: PerfScenario) -> PerfResult:
        """Run a single performance scenario.

        Args:
            scenario: Scenario configuration

        Returns:
            Aggregated performance result
        """
        print(f"\nRunning scenario: {scenario.name}")
        print(f"  Messages: {scenario.message_count}, Size: {scenario.message_size}")
        print(f"  Tools: {scenario.tools_count}, Tool calls: {scenario.tool_calls_count}")
        print(f"  Streaming: {scenario.streaming}")
        print(f"  Iterations: {scenario.iterations} (warmup: {scenario.warmup_iterations})")

        # Build instrumented strategy chain
        instrumented_strategies = self._build_instrumented_chain()
        proxy = NemoSwitchyard(strategies=[s for s in instrumented_strategies])

        # Generate test request
        request_kwargs = generate_request_kwargs(scenario)
        request_size = calculate_request_size(request_kwargs)

        # Warmup iterations
        print(f"  Warming up...")
        for _ in range(scenario.warmup_iterations):
            self._reset_timings(instrumented_strategies)
            if scenario.streaming:
                asyncio.run(self._run_streaming_request(proxy, request_kwargs))
            else:
                self._run_request(proxy, request_kwargs)

        # Measured iterations
        print(f"  Measuring...")
        metrics_list = []
        for i in range(scenario.iterations):
            if (i + 1) % 10 == 0:
                print(f"    {i + 1}/{scenario.iterations}")

            self._reset_timings(instrumented_strategies)

            # Measure total time
            start = time.perf_counter()
            if scenario.streaming:
                response = asyncio.run(self._run_streaming_request(proxy, request_kwargs))
            else:
                response = self._run_request(proxy, request_kwargs)
            total_ms = (time.perf_counter() - start) * 1000

            # Collect component timings
            strategy_breakdown = {}
            for instrumented in instrumented_strategies:
                strategy_breakdown[instrumented.name] = instrumented.get_latest_timing()

            # Calculate response size
            response_size = calculate_response_size(response) if not scenario.streaming else 0

            # Create metrics
            metrics = RequestMetrics(
                scenario=scenario.name,
                total_latency_ms=total_ms,
                strategy_breakdown=strategy_breakdown,
                request_size_bytes=request_size,
                response_size_bytes=response_size,
            )
            metrics_list.append(metrics)

        # Aggregate results
        result = PerfResult.from_metrics(scenario.name, metrics_list)
        print(f"  Mean: {result.mean_ms:.2f}ms | P95: {result.p95_ms:.2f}ms | Throughput: {result.throughput_rps:.1f} req/s")

        return result

    def run_all_scenarios(self, scenario_names: Optional[list[str]] = None) -> list[PerfResult]:
        """Run multiple scenarios.

        Args:
            scenario_names: List of scenario names to run (default: all from config)

        Returns:
            List of performance results
        """
        if scenario_names is None:
            scenario_names = self.config.scenarios

        results = []
        for name in scenario_names:
            scenario = get_scenario(name)
            result = self.run_scenario(scenario)
            results.append(result)

        return results

    def _build_instrumented_chain(self) -> list[InstrumentedStrategy]:
        """Build a strategy chain with instrumentation.

        Returns:
            List of instrumented strategies
        """
        strategies = []

        # Add request buffer strategy (measures deepcopy overhead)
        buffer_strategy = NemoSwitchyardRequestBufferStrategy()
        strategies.append(InstrumentedStrategy(buffer_strategy, "request_buffer"))

        # Add mock LLM backend
        mock_llm = MockLLMStrategy(response_tokens=100, chunk_count=10)
        strategies.append(InstrumentedStrategy(mock_llm, "mock_llm"))

        return strategies

    def _run_request(self, proxy: NemoSwitchyard, kwargs: dict) -> dict:
        """Run a non-streaming request.

        Args:
            proxy: NemoSwitchyard instance
            kwargs: Request kwargs

        Returns:
            Response dict
        """
        return proxy.completion(**kwargs)

    async def _run_streaming_request(self, proxy: NemoSwitchyard, kwargs: dict) -> dict:
        """Run a streaming request and accumulate chunks.

        Args:
            proxy: NemoSwitchyard instance
            kwargs: Request kwargs

        Returns:
            Accumulated response (mock format)
        """
        response_gen = await proxy.acompletion(**kwargs)

        # Accumulate chunks
        chunks = []
        async for chunk in response_gen:
            chunks.append(chunk)

        # Return last chunk as representative response
        return chunks[-1] if chunks else {}

    def _reset_timings(self, instrumented_strategies: list[InstrumentedStrategy]) -> None:
        """Reset timing data for all instrumented strategies.

        Args:
            instrumented_strategies: List of instrumented strategies
        """
        for strategy in instrumented_strategies:
            strategy.reset_timings()


def main():
    """CLI entry point for performance runner."""
    import argparse

    parser = argparse.ArgumentParser(description="Run performance tests")
    parser.add_argument(
        "--scenarios",
        type=str,
        help="Comma-separated list of scenario names (default: all)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output filename for results",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate markdown report after running",
    )

    args = parser.parse_args()

    # Parse scenarios
    if args.scenarios:
        scenario_names = [s.strip() for s in args.scenarios.split(",")]
    else:
        from benchmark.perf.scenarios.scenarios import list_scenarios
        scenario_names = list_scenarios()

    # Build config
    config = PerfConfig(
        mock_backend=True,
        scenarios=scenario_names,
        output_dir=Path("benchmark/perf/results"),
    )

    # Run tests
    runner = PerfRunner(config)
    print("=" * 70)
    print("Performance Test Suite")
    print("=" * 70)
    results = runner.run_all_scenarios(scenario_names)

    # Save results
    output_file = runner.results_store.save(results, filename=args.output)
    print(f"\n✓ Results saved to: {output_file}")

    # Generate report if requested
    if args.report:
        from benchmark.perf.reporting import generate_performance_report
        report = generate_performance_report(results)
        print("\n" + report)

    return 0


if __name__ == "__main__":
    sys.exit(main())
