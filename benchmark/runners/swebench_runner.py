"""SWE-bench benchmark runner.

SWE-bench tests software engineering capability - whether the agent can
autonomously navigate a codebase and generate patches for real GitHub issues.

Installation:
    uv pip install swebench

Prerequisites:
    - Docker installed (for running evaluation)
    - Sufficient disk space for repositories

Documentation:
    https://www.swebench.com/
    https://github.com/princeton-nlp/SWE-bench

Note: SWE-bench is the most complex benchmark and typically requires an
agent framework (like SWE-agent or OpenHands) to orchestrate the
code exploration and patch generation. This runner provides basic
inference support, but full evaluation requires additional setup.
"""

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.utils import run_subprocess, timed_execution

logger = logging.getLogger(__name__)

# SWE-bench dataset variants
SWEBENCH_LITE = "princeton-nlp/SWE-bench_Lite"
SWEBENCH_VERIFIED = "princeton-nlp/SWE-bench_Verified"
SWEBENCH_FULL = "princeton-nlp/SWE-bench"
SWEBENCH_SMOKE_TEST_MAX_INSTANCES = 3
SWEBENCH_TIMEOUT_MULTIPLIER = 60  # Inference over SWE-bench is very slow.


def check_swebench_dependencies() -> tuple[bool, str]:
    """Check if SWE-bench dependencies are installed."""
    errors = []
    
    # Check for swebench package
    try:
        import swebench
    except ImportError:
        errors.append("swebench not installed. Run: uv pip install swebench")
    
    # Check for Docker (needed for evaluation)
    if not shutil.which("docker"):
        errors.append("Docker not installed or not in PATH (needed for evaluation)")
    
    if errors:
        return False, "; ".join(errors)
    
    return True, ""


def run_swebench(
    config: BenchmarkConfig,
    dataset: str = SWEBENCH_LITE,
    via_proxy: bool = True,
    smoke_test: bool = False,
    max_instances: Optional[int] = None,
    split: str = "test",
) -> BenchmarkResult:
    """Run SWE-bench benchmark (inference only).
    
    This runs the inference phase of SWE-bench, generating model predictions
    for each issue. Full evaluation requires running the generated patches
    in Docker containers.
    
    Args:
        config: Benchmark configuration
        dataset: SWE-bench dataset variant to use
        via_proxy: Whether to run through the proxy or direct
        smoke_test: If True, run only 3 instances
        max_instances: Maximum number of instances to process
        split: Dataset split to use
        
    Returns:
        BenchmarkResult with score and metrics
    """
    deps_ok, error_msg = check_swebench_dependencies()
    if not deps_ok:
        return BenchmarkResult(
            benchmark=BenchmarkType.SWEBENCH,
            model=config.model,
            via_proxy=via_proxy,
            error=error_msg,
        )

    if not via_proxy:
        api_key_error = config.direct_api_key_error()
        if api_key_error:
            return BenchmarkResult(
                benchmark=BenchmarkType.SWEBENCH,
                model=config.model,
                via_proxy=via_proxy,
                error=api_key_error,
            )
    
    # Determine instance count
    if smoke_test:
        max_instances = SWEBENCH_SMOKE_TEST_MAX_INSTANCES
    
    # Get environment for proxy or direct
    env = config.get_env_for_proxy() if via_proxy else config.get_env_for_direct()
    
    # Output directory for predictions
    output_dir = Path(config.results_dir) / "swebench_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(
        f"Running SWE-bench inference (via_proxy={via_proxy}, "
        f"dataset={dataset}, max_instances={max_instances})"
    )
    
    try:
        with timed_execution() as timing:
            # Run inference using swebench API
            cmd = [
                "python", "-m", "swebench.inference.run_api",
                "--dataset_name_or_path", dataset,
                "--model_name_or_path", config.model,
                "--output_dir", str(output_dir),
                "--split", split,
            ]
            
            if max_instances:
                cmd.extend(["--max_instances", str(max_instances)])
            
            result = run_subprocess(
                cmd,
                env=env,
                timeout=config.timeout * SWEBENCH_TIMEOUT_MULTIPLIER,
            )
        
        # Parse results
        score, metrics = _parse_swebench_output(output_dir, result.stdout)
        
        return BenchmarkResult(
            benchmark=BenchmarkType.SWEBENCH,
            model=config.model,
            score=score,
            metrics=metrics,
            via_proxy=via_proxy,
            duration_seconds=timing["duration_seconds"],
        )
        
    except Exception as e:
        logger.exception("SWE-bench inference failed")
        return BenchmarkResult(
            benchmark=BenchmarkType.SWEBENCH,
            model=config.model,
            via_proxy=via_proxy,
            error=str(e),
        )


def _parse_swebench_output(
    output_dir: Path,
    stdout: str
) -> tuple[Optional[float], dict]:
    """Parse SWE-bench output to extract metrics.
    
    Args:
        output_dir: Directory containing prediction outputs
        stdout: stdout from the inference command
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    metrics = {}
    
    # Count predictions generated
    prediction_files = list(output_dir.glob("*.json"))
    metrics["predictions_generated"] = len(prediction_files)
    
    # Try to load and analyze predictions
    valid_predictions = 0
    for pred_file in prediction_files:
        try:
            with open(pred_file) as f:
                pred = json.load(f)
                if pred.get("model_patch"):
                    valid_predictions += 1
        except Exception:
            pass
    
    metrics["valid_predictions"] = valid_predictions
    
    # Parse stdout for any reported metrics
    lines = stdout.strip().split("\n")
    for line in lines:
        line = line.strip()
        
        if "resolved" in line.lower() or "passed" in line.lower():
            numbers = re.findall(r"\d+", line)
            if len(numbers) >= 2:
                metrics["resolved"] = int(numbers[0])
                metrics["total"] = int(numbers[1])
    
    # Calculate score if we have resolved/total
    score = None
    if "resolved" in metrics and "total" in metrics and metrics["total"] > 0:
        score = metrics["resolved"] / metrics["total"]
    
    return score, metrics


def run_swebench_evaluation(
    predictions_dir: Path,
    dataset: str = SWEBENCH_LITE,
    timeout_per_instance: int = 1800,
) -> dict:
    """Run SWE-bench evaluation on generated predictions.
    
    This runs the actual evaluation by applying patches and running tests
    in Docker containers. This is a separate step from inference.
    
    Args:
        predictions_dir: Directory containing prediction JSON files
        dataset: SWE-bench dataset variant
        timeout_per_instance: Timeout per instance in seconds
        
    Returns:
        Dict with evaluation results
    """
    logger.info(f"Running SWE-bench evaluation on {predictions_dir}")
    
    try:
        cmd = [
            "python", "-m", "swebench.harness.run_evaluation",
            "--predictions_path", str(predictions_dir),
            "--dataset_name", dataset,
            "--timeout", str(timeout_per_instance),
        ]
        
        result = run_subprocess(cmd, timeout=timeout_per_instance * 100)
        
        # Parse evaluation results
        metrics = {}
        lines = result.stdout.strip().split("\n")
        for line in lines:
            if "resolved" in line.lower():
                numbers = re.findall(r"\d+", line)
                if len(numbers) >= 2:
                    metrics["resolved"] = int(numbers[0])
                    metrics["total"] = int(numbers[1])
                    metrics["resolution_rate"] = metrics["resolved"] / metrics["total"]
        
        return metrics
        
    except Exception as e:
        logger.exception("SWE-bench evaluation failed")
        return {"error": str(e)}


def run_swebench_comparison(
    config: BenchmarkConfig,
    dataset: str = SWEBENCH_LITE,
    smoke_test: bool = False,
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run SWE-bench through proxy and optionally compare with baseline.
    
    Args:
        config: Benchmark configuration
        dataset: SWE-bench dataset variant
        smoke_test: If True, run minimal subset
        
    Returns:
        Tuple of (proxy_result, baseline_result or None)
    """
    # Run through proxy
    proxy_result = run_swebench(
        config,
        dataset=dataset,
        via_proxy=True,
        smoke_test=smoke_test,
    )
    
    # Run baseline if configured
    baseline_result = None
    if config.run_baseline:
        baseline_result = run_swebench(
            config,
            dataset=dataset,
            via_proxy=False,
            smoke_test=smoke_test,
        )
    
    return proxy_result, baseline_result
