#!/usr/bin/env python3
"""CLI entry point for running benchmarks against an OpenAI-compatible endpoint.

Usage:
    # Run all benchmarks
    uv run python -m benchmark.run_benchmarks --all
    
    # Run specific benchmark
    uv run python -m benchmark.run_benchmarks --benchmark bfcl --model gpt-4o
    
    # Run with baseline comparison
    uv run python -m benchmark.run_benchmarks --benchmark hle --compare-baseline
    
    # Benchmark a specific endpoint
    uv run python -m benchmark.run_benchmarks -b hle -u https://api.openai.com/v1
    
    # Quick smoke test (minimal samples)
    uv run python -m benchmark.run_benchmarks --smoke-test
    
    # List available benchmarks
    uv run python -m benchmark.run_benchmarks --list
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.reporting import generate_json_report, generate_summary_report
from benchmark.utils import (
    check_endpoint_health,
    compare_results,
    save_result,
)

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the benchmark CLI."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )


def run_benchmark(
    benchmark_type: BenchmarkType,
    config: BenchmarkConfig,
    smoke_test: bool = False,
    bfcl_version: str = "bfclv3_ast",
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run a specific benchmark with optional baseline comparison.
    
    Args:
        benchmark_type: Which benchmark to run
        config: Benchmark configuration
        smoke_test: If True, run minimal samples
        bfcl_version: BFCL version to use (bfclv2, bfclv2_ast, bfclv3, bfclv3_ast)
        
    Returns:
        Tuple of (primary_result, baseline_result or None)
    """
    if benchmark_type == BenchmarkType.BFCL:
        from benchmark.runners.bfcl_runner import run_bfcl_comparison
        return run_bfcl_comparison(config, smoke_test=smoke_test, bfcl_version=bfcl_version)
    
    elif benchmark_type == BenchmarkType.HLE:
        from benchmark.runners.hle_runner import run_hle_comparison
        return run_hle_comparison(config, smoke_test=smoke_test)
    
    elif benchmark_type == BenchmarkType.GAIA:
        from benchmark.runners.gaia_runner import run_gaia_comparison
        return run_gaia_comparison(config, smoke_test=smoke_test)
    
    elif benchmark_type == BenchmarkType.TERMINALBENCH:
        from benchmark.runners.terminalbench_runner import run_terminalbench_comparison
        return run_terminalbench_comparison(config, smoke_test=smoke_test)
    
    elif benchmark_type == BenchmarkType.TERMINALBENCH2:
        from benchmark.runners.terminalbench_runner import run_terminalbench2_comparison
        return run_terminalbench2_comparison(config, smoke_test=smoke_test)
    
    elif benchmark_type == BenchmarkType.SWEBENCH:
        from benchmark.runners.swebench_runner import run_swebench_comparison
        return run_swebench_comparison(config, smoke_test=smoke_test)
    
    else:
        raise ValueError(f"Unknown benchmark type: {benchmark_type}")


def main() -> int:
    """Main entry point for the benchmark CLI."""
    parser = argparse.ArgumentParser(
        description="Run benchmarks against an OpenAI-compatible endpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    
    # Benchmark selection
    parser.add_argument(
        "--benchmark", "-b",
        type=str,
        choices=[b.value for b in BenchmarkType],
        help="Specific benchmark to run",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all available benchmarks",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available benchmarks and exit",
    )
    
    # Configuration
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="gpt-4o",
        help="Model to use for benchmarks (default: gpt-4o)",
    )
    parser.add_argument(
        "--endpoint-url", "-u",
        type=str,
        default="http://localhost:4000/v1",
        help="Primary endpoint URL to benchmark (default: http://localhost:4000/v1)",
    )
    parser.add_argument(
        "--baseline-url",
        type=str,
        default="https://api.openai.com/v1",
        help="Baseline API URL for comparison (default: https://api.openai.com/v1)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./benchmark/results",
        help="Directory to store results (default: ./benchmark/results)",
    )
    
    # Run options
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run minimal samples for quick validation",
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Also run benchmark against baseline URL for comparison",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip baseline comparison",
    )
    parser.add_argument(
        "--skip-health-check",
        action="store_true",
        help="Skip endpoint health check before running",
    )
    
    # BFCL-specific options
    parser.add_argument(
        "--bfcl-version",
        type=str,
        choices=["bfclv2", "bfclv2_ast", "bfclv3", "bfclv3_ast"],
        default="bfclv3_ast",
        help="BFCL version to use (default: bfclv3_ast)",
    )
    
    # Output options
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output file for report (default: print to stdout)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON instead of markdown",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    
    # Handle --list
    if args.list:
        print("Available benchmarks:")
        print()
        benchmarks_info = [
            ("bfcl", "Berkeley Function Calling Leaderboard", "Tests function calling correctness"),
            ("hle", "Humanity's Last Exam", "Tests raw model capability with expert questions"),
            ("gaia", "GAIA", "Tests multi-step agent reasoning (requires Docker)"),
            ("terminalbench", "TerminalBench", "Tests terminal/CLI capabilities with terminus agent (requires Docker)"),
            ("terminalbench2", "TerminalBench 2.0", "Tests terminal/CLI capabilities with terminus-2 agent (requires Docker)"),
            ("swebench", "SWE-bench", "Tests software engineering capabilities"),
        ]
        for name, full_name, desc in benchmarks_info:
            print(f"  {name:15} - {full_name}")
            print(f"                    {desc}")
            print()
        return 0
    
    # Validate arguments
    if not args.benchmark and not args.all:
        parser.error("Must specify --benchmark or --all")
    
    # Create configuration
    config = BenchmarkConfig(
        endpoint_url=args.endpoint_url,
        baseline_url=args.baseline_url,
        model=args.model,
        results_dir=args.results_dir,
        run_baseline=args.compare_baseline and not args.no_baseline,
    )

    if config.run_baseline:
        api_key_error = config.baseline_api_key_error()
        if api_key_error:
            logger.error(api_key_error)
            return 1
    
    # Check endpoint health
    if not args.skip_health_check:
        logger.info(f"Checking endpoint health at {config.endpoint_url}")
        if not check_endpoint_health(config):
            logger.error(
                f"Endpoint not available at {config.endpoint_url}. "
                "Ensure the endpoint is running or use --skip-health-check"
            )
            return 1
        logger.info("Endpoint is healthy")
    
    # Determine which benchmarks to run
    if args.all:
        benchmarks = list(BenchmarkType)
    else:
        benchmarks = [BenchmarkType(args.benchmark)]
    
    # Run benchmarks
    all_results: list[BenchmarkResult] = []
    all_comparisons: list[dict] = []
    
    for benchmark_type in benchmarks:
        logger.info(f"{'='*60}")
        logger.info(f"Running {benchmark_type.value} benchmark")
        logger.info(f"{'='*60}")
        
        try:
            primary_result, baseline_result = run_benchmark(
                benchmark_type,
                config,
                smoke_test=args.smoke_test,
                bfcl_version=args.bfcl_version,
            )
            
            all_results.append(primary_result)
            
            # Save primary result
            save_result(
                primary_result,
                config.get_results_path(benchmark_type, "primary"),
            )
            
            if primary_result.success:
                logger.info(f"{benchmark_type.value} (primary): {primary_result.score:.2%}")
            else:
                logger.error(f"{benchmark_type.value} (primary) failed: {primary_result.error}")
            
            # Handle baseline
            if baseline_result:
                all_results.append(baseline_result)
                save_result(
                    baseline_result,
                    config.get_results_path(benchmark_type, "baseline"),
                )
                
                if baseline_result.success:
                    logger.info(f"{benchmark_type.value} (baseline): {baseline_result.score:.2%}")
                else:
                    logger.error(f"{benchmark_type.value} (baseline) failed: {baseline_result.error}")
                
                # Compare results
                if primary_result.success and baseline_result.success:
                    comparison = compare_results(primary_result, baseline_result)
                    all_comparisons.append(comparison)
                    
                    delta = comparison.get("score_delta_percent")
                    if delta is not None:
                        logger.info(f"Score delta: {delta:+.2f}%")
        
        except Exception as e:
            logger.exception(f"Failed to run {benchmark_type.value}")
            all_results.append(
                BenchmarkResult(
                    benchmark=benchmark_type,
                    model=config.model,
                    error=str(e),
                )
            )
    
    # Generate report
    if args.json:
        output = json.dumps(
            generate_json_report(all_results, all_comparisons, config),
            indent=2,
        )
    else:
        output = generate_summary_report(all_results, all_comparisons, config)
    
    # Output report
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(output)
        logger.info(f"Report saved to {output_path}")
    else:
        print()
        print(output)
    
    # Return exit code based on results
    failed = sum(1 for r in all_results if not r.success)
    if failed > 0:
        logger.warning(f"{failed} benchmark(s) failed")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
