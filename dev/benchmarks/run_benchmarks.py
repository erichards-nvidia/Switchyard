#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entry point for running benchmarks via Harbor.

Usage:
    # Run a specific benchmark
    uv run python -m benchmark.run_benchmarks --benchmark bfcl

    # Run all benchmarks
    uv run python -m benchmark.run_benchmarks --all

    # Quick smoke test (minimal samples)
    uv run python -m benchmark.run_benchmarks --benchmark bfcl --smoke-test

    # Custom endpoint and model
    uv run python -m benchmark.run_benchmarks -b terminalbench2 \
        -u https://api.example.com/v1 -m openai/gpt-4o --n-concurrent 10

    # List available benchmarks
    uv run python -m benchmark.run_benchmarks --list
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from dev.benchmarks.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from dev.benchmarks.reporting import generate_json_report, generate_summary_report
from dev.benchmarks.utils import save_result

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False) -> None:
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
    n_tasks: int | None = None,
    task_name: str | None = None,
) -> BenchmarkResult:
    """Run a specific benchmark and return its result."""

    if benchmark_type == BenchmarkType.BFCL:
        from dev.benchmarks.runners.bfcl_runner import run_bfcl
        return run_bfcl(config, smoke_test=smoke_test)

    elif benchmark_type == BenchmarkType.HLE:
        from dev.benchmarks.runners.hle_runner import run_hle
        return run_hle(config, smoke_test=smoke_test)

    elif benchmark_type == BenchmarkType.GAIA:
        from dev.benchmarks.runners.gaia_runner import run_gaia
        return run_gaia(config, smoke_test=smoke_test)

    elif benchmark_type in (BenchmarkType.TERMINALBENCH, BenchmarkType.TERMINALBENCH2):
        from dev.benchmarks.runners.terminalbench_runner import run_terminalbench
        return run_terminalbench(
            config,
            smoke_test=smoke_test,
            benchmark_type=benchmark_type,
            n_tasks=n_tasks,
            task_name=task_name,
        )

    elif benchmark_type == BenchmarkType.SWEBENCH:
        from dev.benchmarks.runners.swebench_runner import run_swebench
        return run_swebench(
            config,
            smoke_test=smoke_test,
            n_tasks=n_tasks,
            task_name=task_name,
        )

    else:
        raise ValueError(f"Unknown benchmark type: {benchmark_type}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run benchmarks via Harbor against an OpenAI-compatible endpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--benchmark", "-b",
        type=str,
        choices=[b.value for b in BenchmarkType],
        help="Specific benchmark to run",
    )
    parser.add_argument("--all", action="store_true", help="Run all available benchmarks")
    parser.add_argument("--list", action="store_true", help="List available benchmarks and exit")

    parser.add_argument("--model", "-m", type=str, default="gpt-4o", help="Model identifier")
    parser.add_argument(
        "--endpoint-url", "-u",
        type=str,
        default="http://localhost:4000/v1",
        help="OpenAI-compatible endpoint URL (default: http://localhost:4000/v1)",
    )

    parser.add_argument(
        "--n-concurrent", "-n",
        type=int,
        default=4,
        help="Number of concurrent Harbor trials (default: 4)",
    )
    parser.add_argument(
        "--registry-path",
        type=str,
        default="benchmark/registry.json",
        help="Path to Harbor dataset registry (default: benchmark/registry.json)",
    )
    parser.add_argument(
        "--agent-import-path",
        type=str,
        default="benchmark.custom_agent:CustomMiniSweAgent",
        help="Python import path for the custom Harbor agent",
    )
    parser.add_argument(
        "--jobs-dir",
        type=str,
        default="./jobs",
        help="Directory for Harbor job output (default: ./jobs)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./benchmark/results",
        help="Directory for result summaries (default: ./benchmark/results)",
    )
    parser.add_argument(
        "--n-tasks",
        type=int,
        default=None,
        help="Run at most N tasks (Harbor; for swebench/terminalbench subset runs)",
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default=None,
        help="Run a specific task by name or glob (Harbor; for swebench/terminalbench)",
    )

    parser.add_argument("--smoke-test", action="store_true", help="Run minimal samples")
    parser.add_argument(
        "--skip-health-check", action="store_true",
        help="Skip endpoint health check before running",
    )

    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")
    parser.add_argument("--output", "-o", type=str, help="Output file for report")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.list:
        print("Available benchmarks:\n")
        benchmarks_info = [
            ("bfcl", "BFCL", "Function calling correctness (Harbor)"),
            ("hle", "HLE", "Humanity's Last Exam (OpenAI API direct)"),
            ("gaia", "GAIA", "Multi-step agent reasoning (Harbor)"),
            ("terminalbench", "TerminalBench v1", "Terminal/CLI capabilities, terminus agent (Harbor)"),
            ("terminalbench2", "TerminalBench v2", "Terminal/CLI capabilities, terminus-2 agent (Harbor)"),
            ("swebench", "SWE-bench Verified", "Software engineering tasks (Harbor)"),
        ]
        for name, full_name, desc in benchmarks_info:
            print(f"  {name:15} - {full_name}")
            print(f"                    {desc}\n")
        return 0

    if not args.benchmark and not args.all:
        parser.error("Must specify --benchmark or --all")

    config = BenchmarkConfig(
        endpoint_url=args.endpoint_url,
        model=args.model,
        agent_import_path=args.agent_import_path,
        registry_path=args.registry_path,
        n_concurrent=args.n_concurrent,
        jobs_dir=args.jobs_dir,
        results_dir=args.results_dir,
    )

    if not args.skip_health_check:
        from dev.benchmarks.utils import check_endpoint_health
        logger.info("Checking endpoint health at %s", config.endpoint_url)
        if not check_endpoint_health(config):
            logger.error(
                "Endpoint not available at %s. "
                "Ensure it is running or use --skip-health-check",
                config.endpoint_url,
            )
            return 1
        logger.info("Endpoint is healthy")

    benchmarks = list(BenchmarkType) if args.all else [BenchmarkType(args.benchmark)]

    all_results: list[BenchmarkResult] = []

    for benchmark_type in benchmarks:
        logger.info("=" * 60)
        logger.info("Running %s benchmark", benchmark_type.value)
        logger.info("=" * 60)

        try:
            result = run_benchmark(
                benchmark_type,
                config,
                smoke_test=args.smoke_test,
                n_tasks=args.n_tasks,
                task_name=args.task_name,
            )
            all_results.append(result)

            save_result(result, config.get_results_path(benchmark_type))

            if result.success:
                logger.info("%s: %.2f%%", benchmark_type.value, result.score * 100)
            else:
                logger.error("%s failed: %s", benchmark_type.value, result.error)

        except Exception as e:
            logger.exception("Failed to run %s", benchmark_type.value)
            all_results.append(
                BenchmarkResult(benchmark=benchmark_type, model=config.model, error=str(e))
            )

    if args.json:
        output = json.dumps(generate_json_report(all_results, config=config), indent=2)
    else:
        output = generate_summary_report(all_results, config=config)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(output)
        logger.info("Report saved to %s", output_path)
    else:
        print()
        print(output)

    failed = sum(1 for r in all_results if not r.success)
    if failed > 0:
        logger.warning("%d benchmark(s) failed", failed)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
