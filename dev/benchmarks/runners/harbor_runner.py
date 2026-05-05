# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Harbor invocation logic for all benchmark runners.

Each benchmark runner specifies its dataset, agent, and defaults, then calls
``run_harbor()`` which builds the ``harbor run`` CLI command, executes it,
and parses the structured job output into a ``BenchmarkResult``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from dev.benchmarks.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from dev.benchmarks.utils import run_subprocess_with_progress, timed_execution

logger = logging.getLogger(__name__)

DEFAULT_CUSTOM_AGENT = "dev.benchmarks.custom_agent:CustomMiniSweAgent"
DEFAULT_REGISTRY_PATH = "dev/benchmarks/registry.json"


@dataclass
class HarborRunConfig:
    """Parameters for a single ``harbor run`` invocation."""

    benchmark_type: BenchmarkType
    dataset: str
    config: BenchmarkConfig

    agent_name: str | None = None
    agent_import_path: str | None = None

    n_concurrent: int | None = None
    n_tasks: int | None = None
    task_name: str | None = None
    timeout_multiplier: float | None = None

    extra_args: list[str] = field(default_factory=list)


def _check_harbor_installed() -> tuple[bool, str]:
    """Return (ok, error_message) for the harbor CLI."""
    if shutil.which("harbor") is None:
        return False, "harbor CLI not found. Install with: uv tool install harbor"
    if shutil.which("docker") is None:
        return False, "Docker not installed or not in PATH"
    return True, ""


def _parse_harbor_progress(
    line: str,
) -> tuple[int | None, int | None, str] | None:
    """Parse ``harbor run`` progress output.

    Harbor emits lines like::

        ⠸   93/3641 Mean: 0.548 ━╺━━━ 0:14:12 2:56:19
    """
    match = re.search(r"(\d+)/(\d+)\s+Mean:\s*([\d.]+)", line)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        mean = match.group(3)
        return current, total, f"Mean: {mean}"

    match = re.search(r"(\d+)/(\d+)\s+Running trials", line)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        return current, total, "Running trials…"

    if any(kw in line.lower() for kw in ["running", "starting", "verifier"]):
        return None, None, line.strip()[:60]

    return None


def _find_latest_job_dir(jobs_dir: str) -> Path | None:
    """Return the most recently created job directory under *jobs_dir*."""
    base = Path(jobs_dir)
    if not base.is_dir():
        return None
    dirs = sorted(base.iterdir(), key=lambda p: p.name, reverse=True)
    for d in dirs:
        if d.is_dir() and (d / "result.json").exists():
            return d
    return None


def _parse_job_result(job_dir: Path) -> tuple[float | None, dict]:
    """Parse Harbor's job-level ``result.json`` into (score, metrics).

    The file contains aggregated stats in ``stats.evals`` where each eval
    key maps to ``{"n_trials": …, "n_errors": …, "metrics": [{"mean": …}]}``.
    """
    result_path = job_dir / "result.json"
    if not result_path.exists():
        return None, {}

    with open(result_path) as f:
        data = json.load(f)

    stats = data.get("stats", {})
    metrics: dict = {
        "n_trials": stats.get("n_trials", 0),
        "n_errors": stats.get("n_errors", 0),
        "n_total_trials": data.get("n_total_trials", 0),
        "job_dir": str(job_dir),
    }

    score: float | None = None
    evals = stats.get("evals", {})
    for eval_key, eval_data in evals.items():
        metrics["eval_key"] = eval_key
        metrics["eval_n_trials"] = eval_data.get("n_trials", 0)
        metrics["eval_n_errors"] = eval_data.get("n_errors", 0)

        eval_metrics = eval_data.get("metrics", [])
        if eval_metrics and isinstance(eval_metrics[0], dict):
            score = eval_metrics[0].get("mean")

        reward_stats = eval_data.get("reward_stats", {})
        if reward_stats:
            reward_dist = reward_stats.get("reward", {})
            metrics["reward_distribution"] = {
                str(k): len(v) if isinstance(v, list) else v
                for k, v in reward_dist.items()
            }

    return score, metrics


def run_harbor(run_config: HarborRunConfig) -> BenchmarkResult:
    """Execute ``harbor run`` and return a ``BenchmarkResult``.

    This is the single entry-point that all benchmark-specific runners call.
    """
    ok, err = _check_harbor_installed()
    if not ok:
        return BenchmarkResult(
            benchmark=run_config.benchmark_type,
            model=run_config.config.model,
            error=err,
        )

    cfg = run_config.config

    cmd: list[str] = ["harbor", "run"]

    cmd.extend(["--dataset", run_config.dataset])
    cmd.extend(["--model", cfg.model])

    if run_config.agent_import_path:
        cmd.extend(["--agent-import-path", run_config.agent_import_path])
    elif run_config.agent_name:
        cmd.extend(["--agent", run_config.agent_name])

    registry = cfg.registry_path
    if registry:
        cmd.extend(["--registry-path", registry])

    n_concurrent = run_config.n_concurrent or cfg.n_concurrent
    cmd.extend(["--n-concurrent", str(n_concurrent)])

    jobs_dir = cfg.jobs_dir
    cmd.extend(["--jobs-dir", jobs_dir])

    if run_config.n_tasks is not None:
        cmd.extend(["--n-tasks", str(run_config.n_tasks)])

    if run_config.task_name is not None:
        cmd.extend(["--task-name", run_config.task_name])

    if run_config.timeout_multiplier is not None:
        cmd.extend(["--timeout-multiplier", str(run_config.timeout_multiplier)])

    cmd.extend(run_config.extra_args)

    env = os.environ.copy()
    env["OPENAI_BASE_URL"] = cfg.endpoint_url
    if cfg.api_key:
        env["OPENAI_API_KEY"] = cfg.api_key

    logger.info("Running: %s", " ".join(cmd))

    try:
        with timed_execution() as timing:
            run_subprocess_with_progress(
                cmd,
                desc=f"Harbor ({run_config.benchmark_type.value})",
                env=env,
                timeout=cfg.timeout,
                parse_progress=_parse_harbor_progress,
            )
    except Exception as e:
        logger.exception("harbor run failed")
        return BenchmarkResult(
            benchmark=run_config.benchmark_type,
            model=cfg.model,
            error=str(e),
        )

    job_dir = _find_latest_job_dir(jobs_dir)
    if job_dir is None:
        return BenchmarkResult(
            benchmark=run_config.benchmark_type,
            model=cfg.model,
            error=f"No job result found under {jobs_dir}",
            duration_seconds=timing.get("duration_seconds"),
        )

    score, metrics = _parse_job_result(job_dir)

    return BenchmarkResult(
        benchmark=run_config.benchmark_type,
        model=cfg.model,
        score=score,
        metrics=metrics,
        duration_seconds=timing.get("duration_seconds"),
    )
