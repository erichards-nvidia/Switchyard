"""GAIA (General AI Assistants) benchmark runner.

GAIA tests multi-step agent reasoning - whether the agent can combine
reasoning, file reading, and tool usage to solve complex tasks.

Installation:
    uv pip install inspect_ai
    uv pip install git+https://github.com/UKGovernmentBEIS/inspect_evals

Prerequisites:
    - Docker installed and running
    - HuggingFace token with access to GAIA dataset (HF_TOKEN env var)

Documentation:
    https://inspect-evals.ai-safety-institute.org.uk/evals/assistants/gaia/
    https://huggingface.co/datasets/gaia-benchmark/GAIA
"""

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.utils import run_subprocess, run_subprocess_with_progress, timed_execution

logger = logging.getLogger(__name__)

# GAIA difficulty levels
GAIA_LEVELS = [1, 2, 3]
GAIA_SMOKE_TEST_LEVELS = [1]
GAIA_SMOKE_TEST_MAX_SAMPLES = 5
GAIA_TIMEOUT_MULTIPLIER = 60  # Inspect evals can take a long time.


def _parse_inspect_progress(line: str) -> Optional[tuple[Optional[int], Optional[int], str]]:
    """Parse inspect eval output for progress information.
    
    Args:
        line: A line from inspect eval stdout
        
    Returns:
        Tuple of (current, total, status) or None if no progress info found
    """
    # Look for progress lines like "Sample 3/10" or "Evaluating 3 of 10"
    match = re.search(r"(?:sample|evaluating|task)\s*(\d+)\s*(?:/|of)\s*(\d+)", line, re.IGNORECASE)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        return current, total, line.strip()[:60]
    
    # Look for percentage progress like "Progress: 30%"
    match = re.search(r"progress[:\s]*(\d+)%", line, re.IGNORECASE)
    if match:
        pct = int(match.group(1))
        return pct, 100, f"Progress: {pct}%"
    
    # Look for status updates
    if any(kw in line.lower() for kw in ["starting", "finished", "complete", "error", "running"]):
        return None, None, line.strip()[:60]
    
    return None


def check_gaia_dependencies() -> tuple[bool, str]:
    """Check if GAIA dependencies are installed."""
    errors = []
    
    # Check for inspect CLI
    if not shutil.which("inspect"):
        errors.append("inspect_ai not installed. Run: uv pip install inspect_ai")
    
    # Check for Docker
    if not shutil.which("docker"):
        errors.append("Docker not installed or not in PATH")
    else:
        # Check if Docker daemon is running
        try:
            result = run_subprocess(["docker", "info"], capture_output=True)
        except Exception:
            errors.append("Docker daemon not running")
    
    # Check for HuggingFace token
    if not os.getenv("HF_TOKEN"):
        errors.append("HF_TOKEN environment variable not set (needed for GAIA dataset access)")
    
    if errors:
        return False, "; ".join(errors)
    
    return True, ""


def run_gaia(
    config: BenchmarkConfig,
    level: Optional[int] = None,
    is_baseline: bool = False,
    smoke_test: bool = False,
    max_samples: Optional[int] = None,
) -> BenchmarkResult:
    """Run GAIA benchmark.
    
    Args:
        config: Benchmark configuration
        level: GAIA difficulty level (1, 2, or 3). None runs all levels.
        is_baseline: Whether to run against the baseline endpoint
        smoke_test: If True, run only level 1 with limited samples
        max_samples: Maximum number of samples per level
        
    Returns:
        BenchmarkResult with score and metrics
    """
    deps_ok, error_msg = check_gaia_dependencies()
    if not deps_ok:
        return BenchmarkResult(
            benchmark=BenchmarkType.GAIA,
            model=config.model,
            is_baseline=is_baseline,
            error=error_msg,
        )

    if is_baseline:
        api_key_error = config.baseline_api_key_error()
        if api_key_error:
            return BenchmarkResult(
                benchmark=BenchmarkType.GAIA,
                model=config.model,
                is_baseline=is_baseline,
                error=api_key_error,
            )
    
    # Determine levels to run
    if smoke_test:
        levels = GAIA_SMOKE_TEST_LEVELS
        max_samples = max_samples or GAIA_SMOKE_TEST_MAX_SAMPLES
    elif level:
        levels = [level]
    else:
        levels = GAIA_LEVELS
    
    # Get environment for primary endpoint or baseline
    env = config.get_env_for_baseline() if is_baseline else config.get_env_for_endpoint()
    
    # Add HuggingFace token
    env["HF_TOKEN"] = os.getenv("HF_TOKEN", "")
    
    mode_str = "baseline" if is_baseline else "primary"
    logger.info(f"Running GAIA benchmark (endpoint={mode_str}, levels={levels})")
    
    try:
        all_metrics = {}
        total_correct = 0
        total_samples = 0
        
        with timed_execution() as timing:
            for lvl in levels:
                logger.info(f"Running GAIA level {lvl}")
                
                # Build inspect command
                eval_name = f"inspect_evals/gaia_level{lvl}"
                cmd = [
                    "inspect", "eval", eval_name,
                    "--model", f"openai/{config.model}",
                ]
                
                if max_samples:
                    cmd.extend(["--limit", str(max_samples)])
                
                try:
                    result = run_subprocess_with_progress(
                        cmd,
                        desc=f"GAIA L{lvl} ({mode_str})",
                        env=env,
                        timeout=config.timeout * GAIA_TIMEOUT_MULTIPLIER,
                        parse_progress=_parse_inspect_progress,
                    )
                    
                    # Parse results from inspect output
                    level_metrics = _parse_inspect_output(result.stdout)
                    all_metrics[f"level_{lvl}"] = level_metrics
                    
                    if "correct" in level_metrics and "total" in level_metrics:
                        total_correct += level_metrics["correct"]
                        total_samples += level_metrics["total"]
                    
                except Exception as e:
                    logger.error(f"GAIA level {lvl} failed: {e}")
                    all_metrics[f"level_{lvl}"] = {"error": str(e)}
        
        # Calculate overall score
        accuracy = total_correct / total_samples if total_samples > 0 else None
        
        return BenchmarkResult(
            benchmark=BenchmarkType.GAIA,
            model=config.model,
            score=accuracy,
            metrics={
                "levels": all_metrics,
                "total_correct": total_correct,
                "total_samples": total_samples,
            },
            is_baseline=is_baseline,
            duration_seconds=timing["duration_seconds"],
        )
        
    except Exception as e:
        logger.exception("GAIA benchmark failed")
        return BenchmarkResult(
            benchmark=BenchmarkType.GAIA,
            model=config.model,
            is_baseline=is_baseline,
            error=str(e),
        )


def _parse_inspect_output(output: str) -> dict:
    """Parse inspect eval output to extract metrics.
    
    Args:
        output: stdout from inspect eval command
        
    Returns:
        Dict with parsed metrics
    """
    metrics = {}
    
    lines = output.strip().split("\n")
    for line in lines:
        line = line.strip()
        
        # Look for accuracy/score lines
        if "accuracy" in line.lower() or "score" in line.lower():
            parts = line.split(":")
            if len(parts) == 2:
                try:
                    value = float(parts[1].strip().rstrip("%"))
                    if value > 1:
                        value = value / 100
                    metrics["accuracy"] = value
                except ValueError:
                    pass
        
        # Look for correct/total counts
        if "correct" in line.lower():
            numbers = re.findall(r"\d+", line)
            if len(numbers) >= 2:
                metrics["correct"] = int(numbers[0])
                metrics["total"] = int(numbers[1])
            elif len(numbers) == 1:
                metrics["correct"] = int(numbers[0])
    
    return metrics


def run_gaia_comparison(
    config: BenchmarkConfig,
    level: Optional[int] = None,
    smoke_test: bool = False,
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run GAIA against primary endpoint and optionally compare with baseline.
    
    Args:
        config: Benchmark configuration
        level: GAIA difficulty level (1, 2, or 3)
        smoke_test: If True, run minimal subset
        
    Returns:
        Tuple of (primary_result, baseline_result or None)
    """
    # Run against primary endpoint
    primary_result = run_gaia(
        config,
        level=level,
        is_baseline=False,
        smoke_test=smoke_test,
    )
    
    # Run baseline if configured
    baseline_result = None
    if config.run_baseline:
        baseline_result = run_gaia(
            config,
            level=level,
            is_baseline=True,
            smoke_test=smoke_test,
        )
    
    return primary_result, baseline_result
