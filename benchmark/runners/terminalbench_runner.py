"""TerminalBench benchmark runner.

TerminalBench tests terminal/CLI capabilities - whether the agent can
effectively use the command line to accomplish tasks.

Installation:
    uv tool install terminal-bench

Prerequisites:
    - Docker installed and running
    - git installed

Documentation:
    https://www.tbench.ai/
    https://www.tbench.ai/docs
"""

import logging
import os
import re
import shutil
from typing import Optional

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.utils import run_subprocess, timed_execution

logger = logging.getLogger(__name__)

# Default dataset and agent
DEFAULT_DATASET = "terminal-bench-core==head"
DEFAULT_AGENT = "terminus"
SMOKE_TEST_TASK_ID = "hello-world"
TERMINALBENCH_TIMEOUT_MULTIPLIER = 30  # Dockerized tasks can take a while.


def check_terminalbench_dependencies() -> tuple[bool, str]:
    """Check if TerminalBench dependencies are installed."""
    errors = []
    
    # Check for tb CLI
    if not shutil.which("tb") and not shutil.which("terminal-bench"):
        errors.append(
            "terminal-bench not installed. Run: uv tool install terminal-bench"
        )
    
    # Check for Docker
    if not shutil.which("docker"):
        errors.append("Docker not installed or not in PATH")
    else:
        # Check if Docker daemon is running
        try:
            run_subprocess(["docker", "info"], capture_output=True)
        except Exception:
            errors.append("Docker daemon not running")
    
    # Check for git
    if not shutil.which("git"):
        errors.append("git not installed or not in PATH")
    
    if errors:
        return False, "; ".join(errors)
    
    return True, ""


def get_tb_command() -> str:
    """Get the terminal-bench CLI command name."""
    if shutil.which("tb"):
        return "tb"
    elif shutil.which("terminal-bench"):
        return "terminal-bench"
    return "tb"


def run_terminalbench(
    config: BenchmarkConfig,
    task_id: Optional[str] = None,
    dataset: str = DEFAULT_DATASET,
    agent: str = DEFAULT_AGENT,
    via_proxy: bool = True,
    smoke_test: bool = False,
) -> BenchmarkResult:
    """Run TerminalBench benchmark.
    
    Args:
        config: Benchmark configuration
        task_id: Specific task to run (None = run all)
        dataset: TerminalBench dataset to use
        agent: Agent to use (default: terminus)
        via_proxy: Whether to run through the proxy or direct
        smoke_test: If True, run only hello-world task
        
    Returns:
        BenchmarkResult with score and metrics
    """
    deps_ok, error_msg = check_terminalbench_dependencies()
    if not deps_ok:
        return BenchmarkResult(
            benchmark=BenchmarkType.TERMINALBENCH,
            model=config.model,
            via_proxy=via_proxy,
            error=error_msg,
        )

    if not via_proxy:
        api_key_error = config.direct_api_key_error()
        if api_key_error:
            return BenchmarkResult(
                benchmark=BenchmarkType.TERMINALBENCH,
                model=config.model,
                via_proxy=via_proxy,
                error=api_key_error,
            )
    
    # Get environment for proxy or direct
    env = config.get_env_for_proxy() if via_proxy else config.get_env_for_direct()
    
    # TerminalBench uses LiteLLM which respects OPENAI_BASE_URL
    
    # Determine task
    if smoke_test:
        task_id = SMOKE_TEST_TASK_ID
    
    tb_cmd = get_tb_command()
    logger.info(
        f"Running TerminalBench (via_proxy={via_proxy}, "
        f"task={task_id or 'all'}, agent={agent})"
    )
    
    try:
        with timed_execution() as timing:
            # Build command
            cmd = [
                tb_cmd, "run",
                "--dataset", dataset,
                "--agent", agent,
                "--model", f"openai/{config.model}",
            ]
            
            if task_id:
                cmd.extend(["--task-id", task_id])
            
            result = run_subprocess(
                cmd,
                env=env,
                timeout=config.timeout * TERMINALBENCH_TIMEOUT_MULTIPLIER,
            )
        
        # Parse results
        score, metrics = _parse_terminalbench_output(result.stdout)
        
        return BenchmarkResult(
            benchmark=BenchmarkType.TERMINALBENCH,
            model=config.model,
            score=score,
            metrics=metrics,
            via_proxy=via_proxy,
            duration_seconds=timing["duration_seconds"],
        )
        
    except Exception as e:
        logger.exception("TerminalBench failed")
        return BenchmarkResult(
            benchmark=BenchmarkType.TERMINALBENCH,
            model=config.model,
            via_proxy=via_proxy,
            error=str(e),
        )


def _parse_terminalbench_output(output: str) -> tuple[Optional[float], dict]:
    """Parse TerminalBench output to extract scores.
    
    Args:
        output: stdout from tb run command
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    metrics = {}
    overall_score = None
    
    lines = output.strip().split("\n")
    for line in lines:
        line = line.strip()
        
        # Look for pass/fail indicators
        if "pass" in line.lower():
            if "passed" in line.lower() or "pass:" in line.lower():
                numbers = re.findall(r"\d+", line)
                if numbers:
                    metrics["passed"] = int(numbers[0])
                    if len(numbers) > 1:
                        metrics["total"] = int(numbers[1])
        
        # Look for score/accuracy
        if "score" in line.lower() or "accuracy" in line.lower():
            match = re.search(r"(\d+\.?\d*)%?", line)
            if match:
                value = float(match.group(1))
                if value > 1:
                    value = value / 100
                overall_score = value
    
    # Calculate score from passed/total if not found
    if overall_score is None and "passed" in metrics and "total" in metrics:
        if metrics["total"] > 0:
            overall_score = metrics["passed"] / metrics["total"]
    
    return overall_score, metrics


def list_terminalbench_tasks(dataset: str = DEFAULT_DATASET) -> list[str]:
    """List available TerminalBench tasks.
    
    Args:
        dataset: Dataset to list tasks from
        
    Returns:
        List of task IDs
    """
    tb_cmd = get_tb_command()
    try:
        result = run_subprocess(
            [tb_cmd, "datasets", "list"],
            capture_output=True,
        )
        # Parse task list from output
        tasks = []
        for line in result.stdout.split("\n"):
            line = line.strip()
            if line and not line.startswith("#"):
                tasks.append(line)
        return tasks
    except Exception as e:
        logger.error(f"Failed to list tasks: {e}")
        return []


def run_terminalbench_comparison(
    config: BenchmarkConfig,
    task_id: Optional[str] = None,
    smoke_test: bool = False,
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run TerminalBench through proxy and optionally compare with baseline.
    
    Args:
        config: Benchmark configuration
        task_id: Specific task to run
        smoke_test: If True, run minimal subset
        
    Returns:
        Tuple of (proxy_result, baseline_result or None)
    """
    # Run through proxy
    proxy_result = run_terminalbench(
        config,
        task_id=task_id,
        via_proxy=True,
        smoke_test=smoke_test,
    )
    
    # Run baseline if configured
    baseline_result = None
    if config.run_baseline:
        baseline_result = run_terminalbench(
            config,
            task_id=task_id,
            via_proxy=False,
            smoke_test=smoke_test,
        )
    
    return proxy_result, baseline_result
