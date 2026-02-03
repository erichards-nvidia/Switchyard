"""SWE-bench benchmark runner using SWE-agent.

SWE-bench tests software engineering capability - whether the agent can
autonomously navigate a codebase and generate patches for real GitHub issues.

This runner uses SWE-agent (https://swe-agent.com) as the default agent framework.

Installation:
    uv pip install sweagent

Prerequisites:
    - Docker installed and running
    - Sufficient disk space for repositories
    - OPENAI_API_KEY environment variable set

Documentation:
    https://www.swebench.com/
    https://swe-agent.com/
    https://github.com/SWE-agent/SWE-agent
"""

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.utils import run_subprocess, run_subprocess_with_progress, timed_execution

logger = logging.getLogger(__name__)

# SWE-bench dataset variants
SWEBENCH_LITE = "lite"
SWEBENCH_VERIFIED = "verified"
SWEBENCH_FULL = "test"

# Default configuration
DEFAULT_SUBSET = SWEBENCH_LITE
DEFAULT_SPLIT = "dev"
SMOKE_TEST_MAX_INSTANCES = 3
SWEBENCH_TIMEOUT_MULTIPLIER = 120  # SWE-agent runs can take a very long time
DEFAULT_COST_LIMIT = 3.0  # Per-instance cost limit in USD
DEFAULT_NUM_WORKERS = 4  # Parallel workers for faster evaluation


def _parse_sweagent_progress(line: str) -> Optional[tuple[Optional[int], Optional[int], str]]:
    """Parse SWE-agent output for progress information.
    
    Args:
        line: A line from SWE-agent stdout
        
    Returns:
        Tuple of (current, total, status) or None if no progress info found
    """
    # Look for instance progress lines like "Instance 3/10" or "Processing 3 of 10"
    match = re.search(r"(?:instance|processing)\s*(\d+)\s*(?:/|of)\s*(\d+)", line, re.IGNORECASE)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        return current, total, line.strip()[:60]
    
    # Look for status updates
    if any(kw in line.lower() for kw in ["starting", "finished", "submitted", "error", "failed"]):
        return None, None, line.strip()[:60]
    
    return None


def check_sweagent_dependencies() -> tuple[bool, str]:
    """Check if SWE-agent dependencies are installed."""
    errors = []
    
    # Check for sweagent CLI
    if not shutil.which("sweagent"):
        errors.append(
            "sweagent not installed. Run: uv pip install sweagent"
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
    
    if errors:
        return False, "; ".join(errors)
    
    return True, ""


def run_swebench(
    config: BenchmarkConfig,
    subset: str = DEFAULT_SUBSET,
    split: str = DEFAULT_SPLIT,
    is_baseline: bool = False,
    smoke_test: bool = False,
    max_instances: Optional[int] = None,
    num_workers: int = DEFAULT_NUM_WORKERS,
    cost_limit: float = DEFAULT_COST_LIMIT,
    evaluate: bool = False,
) -> BenchmarkResult:
    """Run SWE-bench benchmark using SWE-agent.
    
    This runs SWE-agent on SWE-bench instances, generating patches for
    GitHub issues. The agent autonomously navigates codebases, identifies
    bugs, and generates fixes.
    
    Args:
        config: Benchmark configuration
        subset: SWE-bench subset to use ('lite', 'verified', or 'test')
        split: Dataset split to use ('dev' or 'test')
        is_baseline: Whether to run against the baseline endpoint
        smoke_test: If True, run only 3 instances
        max_instances: Maximum number of instances to process
        num_workers: Number of parallel workers
        cost_limit: Per-instance cost limit in USD
        evaluate: Whether to submit to sb-cli for evaluation (requires setup)
        
    Returns:
        BenchmarkResult with score and metrics
    """
    deps_ok, error_msg = check_sweagent_dependencies()
    if not deps_ok:
        return BenchmarkResult(
            benchmark=BenchmarkType.SWEBENCH,
            model=config.model,
            is_baseline=is_baseline,
            error=error_msg,
        )

    if is_baseline:
        api_key_error = config.baseline_api_key_error()
        if api_key_error:
            return BenchmarkResult(
                benchmark=BenchmarkType.SWEBENCH,
                model=config.model,
                is_baseline=is_baseline,
                error=api_key_error,
            )
    
    # Determine instance count
    if smoke_test:
        max_instances = SMOKE_TEST_MAX_INSTANCES
    
    # Get base URL for API calls
    api_base = config.baseline_url if is_baseline else config.endpoint_url
    
    # Set up environment
    env = os.environ.copy()
    if config.api_key:
        env["OPENAI_API_KEY"] = config.api_key
    
    # Output directory for this run
    output_dir = Path(config.results_dir) / "swebench_runs"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Build instance slice
    instance_slice = f":{max_instances}" if max_instances else ""
    
    mode_str = "baseline" if is_baseline else "primary"
    logger.info(
        f"Running SWE-bench with SWE-agent (endpoint={mode_str}, "
        f"subset={subset}, split={split}, max_instances={max_instances})"
    )
    
    try:
        with timed_execution() as timing:
            # Build SWE-agent command
            cmd = [
                "sweagent", "run-batch",
                "--config", "config/default.yaml",
                "--agent.model.name", config.model,
                "--agent.model.api_base", api_base,
                "--agent.model.per_instance_cost_limit", str(cost_limit),
                "--instances.type", "swe_bench",
                "--instances.subset", subset,
                "--instances.split", split,
                "--instances.shuffle=True",
                "--num_workers", str(num_workers),
                "--output_dir", str(output_dir),
            ]
            
            if instance_slice:
                cmd.extend(["--instances.slice", instance_slice])
            
            if evaluate:
                cmd.append("--evaluate=True")
            
            logger.info(f"Running: {' '.join(cmd)}")
            
            result = run_subprocess_with_progress(
                cmd,
                desc=f"SWE-agent ({mode_str})",
                env=env,
                timeout=config.timeout * SWEBENCH_TIMEOUT_MULTIPLIER,
                parse_progress=_parse_sweagent_progress,
            )
        
        # Parse results from output and preds.json
        score, metrics = _parse_sweagent_output(output_dir, result.stdout)
        
        return BenchmarkResult(
            benchmark=BenchmarkType.SWEBENCH,
            model=config.model,
            score=score,
            metrics=metrics,
            is_baseline=is_baseline,
            duration_seconds=timing["duration_seconds"],
        )
        
    except Exception as e:
        logger.exception("SWE-bench with SWE-agent failed")
        return BenchmarkResult(
            benchmark=BenchmarkType.SWEBENCH,
            model=config.model,
            is_baseline=is_baseline,
            error=str(e),
        )


def _parse_sweagent_output(
    output_dir: Path,
    stdout: str
) -> tuple[Optional[float], dict]:
    """Parse SWE-agent output to extract metrics.
    
    Args:
        output_dir: Directory containing SWE-agent outputs
        stdout: stdout from the sweagent command
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    metrics = {}
    
    # Try to load predictions from preds.json
    preds_file = output_dir / "preds.json"
    if preds_file.exists():
        try:
            with open(preds_file) as f:
                preds = json.load(f)
                metrics["total_instances"] = len(preds)
                
                # Count instances with patches
                with_patch = sum(
                    1 for p in preds.values() 
                    if p.get("model_patch") or p.get("patch")
                )
                metrics["instances_with_patch"] = with_patch
        except Exception as e:
            logger.warning(f"Failed to parse preds.json: {e}")
    
    # Parse stdout for exit status summary
    lines = stdout.strip().split("\n")
    exit_statuses = {}
    
    for line in lines:
        line = line.strip()
        
        # Look for exit status summary lines
        if "submitted" in line.lower() or "resolved" in line.lower():
            numbers = re.findall(r"\d+", line)
            if len(numbers) >= 2:
                metrics["resolved"] = int(numbers[0])
                metrics["total"] = int(numbers[1])
        
        # Look for exit_status counts (SWE-agent specific)
        if "exit_status" in line.lower() or "exit status" in line.lower():
            # Parse lines like "submitted: 5" or "exit_status=submitted: 5"
            match = re.search(r"(\w+):\s*(\d+)", line)
            if match:
                status, count = match.groups()
                exit_statuses[status.lower()] = int(count)
    
    if exit_statuses:
        metrics["exit_statuses"] = exit_statuses
        # 'submitted' status typically means a patch was generated
        if "submitted" in exit_statuses:
            metrics["submitted"] = exit_statuses["submitted"]
    
    # Calculate score
    score = None
    if "resolved" in metrics and "total" in metrics and metrics["total"] > 0:
        score = metrics["resolved"] / metrics["total"]
    elif "submitted" in metrics and metrics.get("total_instances", 0) > 0:
        # If no evaluation, use submission rate as a proxy metric
        score = metrics["submitted"] / metrics["total_instances"]
        metrics["note"] = "Score is submission rate (not resolution rate)"
    
    return score, metrics


def run_swebench_comparison(
    config: BenchmarkConfig,
    subset: str = DEFAULT_SUBSET,
    smoke_test: bool = False,
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run SWE-bench against primary endpoint and optionally compare with baseline.
    
    Args:
        config: Benchmark configuration
        subset: SWE-bench subset ('lite', 'verified', or 'test')
        smoke_test: If True, run minimal subset
        
    Returns:
        Tuple of (primary_result, baseline_result or None)
    """
    # Run against primary endpoint
    primary_result = run_swebench(
        config,
        subset=subset,
        is_baseline=False,
        smoke_test=smoke_test,
    )
    
    # Run baseline if configured
    baseline_result = None
    if config.run_baseline:
        baseline_result = run_swebench(
            config,
            subset=subset,
            is_baseline=True,
            smoke_test=smoke_test,
        )
    
    return primary_result, baseline_result


# Legacy function for backwards compatibility
def check_swebench_dependencies() -> tuple[bool, str]:
    """Alias for check_sweagent_dependencies for backwards compatibility."""
    return check_sweagent_dependencies()
