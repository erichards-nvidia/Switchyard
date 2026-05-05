# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TerminalBench benchmark runner via Harbor.

Runs the ``terminal-bench`` dataset through Harbor with the built-in
``terminus`` / ``terminus-2`` agents.

Dataset:   terminal-bench@2.0  (from benchmark/registry.json)
Agent:     terminus-2 (built-in Harbor agent, no custom import needed)
"""

import logging

from dev.benchmarks.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from dev.benchmarks.runners.harbor_runner import HarborRunConfig, run_harbor

logger = logging.getLogger(__name__)

DATASET_V2 = "terminal-bench@2.0"
AGENT_V1 = "terminus"
AGENT_V2 = "terminus-2"
DEFAULT_N_CONCURRENT = 4
SMOKE_TEST_N_TASKS = 1


def run_terminalbench(
    config: BenchmarkConfig,
    smoke_test: bool = False,
    n_tasks: int | None = None,
    task_name: str | None = None,
    benchmark_type: BenchmarkType = BenchmarkType.TERMINALBENCH2,
) -> BenchmarkResult:
    """Run TerminalBench via Harbor.

    Args:
        config: Benchmark configuration.
        smoke_test: If True, run a single task for quick validation.
        n_tasks: Override the number of tasks to run.
        task_name: Run a specific task (glob pattern supported).
        benchmark_type: TERMINALBENCH (v1, terminus) or TERMINALBENCH2 (v2, terminus-2).

    Returns:
        BenchmarkResult with score and metrics.
    """
    agent = AGENT_V1 if benchmark_type == BenchmarkType.TERMINALBENCH else AGENT_V2

    effective_n_tasks = n_tasks
    if smoke_test and effective_n_tasks is None:
        effective_n_tasks = SMOKE_TEST_N_TASKS

    harbor_cfg = HarborRunConfig(
        benchmark_type=benchmark_type,
        dataset=DATASET_V2,
        config=config,
        agent_name=agent,
        n_concurrent=DEFAULT_N_CONCURRENT,
        n_tasks=effective_n_tasks,
        task_name=task_name,
    )

    return run_harbor(harbor_cfg)
