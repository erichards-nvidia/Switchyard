# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SWE-bench Verified benchmark runner via Harbor.

Runs the ``swebench-verified`` dataset through Harbor with the custom
MiniSweAgent.

Dataset:   swebench-verified@1.0  (from benchmark/registry.json)
Agent:     benchmark.custom_agent:CustomMiniSweAgent
"""

import logging

from dev.benchmarks.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from dev.benchmarks.runners.harbor_runner import HarborRunConfig, run_harbor

logger = logging.getLogger(__name__)

DATASET = "swebench-verified@1.0"
DEFAULT_N_CONCURRENT = 4
SMOKE_TEST_N_TASKS = 3


def run_swebench(
    config: BenchmarkConfig,
    smoke_test: bool = False,
    n_tasks: int | None = None,
    task_name: str | None = None,
) -> BenchmarkResult:
    """Run SWE-bench Verified via Harbor.

    Args:
        config: Benchmark configuration.
        smoke_test: If True, run a few tasks for quick validation.
        n_tasks: Override the number of tasks to run.
        task_name: Run a specific task (glob pattern supported).

    Returns:
        BenchmarkResult with score and metrics.
    """
    effective_n_tasks = n_tasks
    if smoke_test and effective_n_tasks is None:
        effective_n_tasks = SMOKE_TEST_N_TASKS

    harbor_cfg = HarborRunConfig(
        benchmark_type=BenchmarkType.SWEBENCH,
        dataset=DATASET,
        config=config,
        agent_import_path=config.agent_import_path,
        n_concurrent=DEFAULT_N_CONCURRENT,
        n_tasks=effective_n_tasks,
        task_name=task_name,
    )

    return run_harbor(harbor_cfg)
