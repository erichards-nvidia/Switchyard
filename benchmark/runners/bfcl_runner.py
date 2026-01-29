"""BFCL (Berkeley Function Calling Leaderboard) benchmark runner.

BFCL tests function calling correctness - whether the model correctly
selects tools and formats arguments without syntax errors.

Installation:
    uv pip install bfcl-eval

Documentation:
    https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Optional

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.utils import run_subprocess, timed_execution

logger = logging.getLogger(__name__)

# Default test categories for a quick smoke test
SMOKE_TEST_CATEGORIES = ["simple"]

# BFCL subprocess timeouts (generation is slower than evaluation)
GENERATION_TIMEOUT_MULTIPLIER = 10
EVALUATION_TIMEOUT_MULTIPLIER = 1

# All available test categories
ALL_TEST_CATEGORIES = [
    "simple",
    "multiple",
    "parallel",
    "parallel_multiple",
    "java",
    "javascript",
    "rest",
    "sql",
    "chatable",
    "executable_simple",
    "executable_multiple",
    "executable_parallel",
    "executable_parallel_multiple",
]


def check_bfcl_installed() -> bool:
    """Check if bfcl-eval is installed."""
    return shutil.which("bfcl") is not None


def run_bfcl(
    config: BenchmarkConfig,
    test_categories: Optional[list[str]] = None,
    via_proxy: bool = True,
    smoke_test: bool = False,
) -> BenchmarkResult:
    """Run BFCL benchmark.
    
    Args:
        config: Benchmark configuration
        test_categories: Specific test categories to run (None = all)
        via_proxy: Whether to run through the proxy or direct
        smoke_test: If True, run only a minimal subset for quick validation
        
    Returns:
        BenchmarkResult with score and metrics
    """
    if not check_bfcl_installed():
        return BenchmarkResult(
            benchmark=BenchmarkType.BFCL,
            model=config.model,
            via_proxy=via_proxy,
            error="bfcl-eval not installed. Run: uv pip install bfcl-eval",
        )

    if not via_proxy:
        api_key_error = config.direct_api_key_error()
        if api_key_error:
            return BenchmarkResult(
                benchmark=BenchmarkType.BFCL,
                model=config.model,
                via_proxy=via_proxy,
                error=api_key_error,
            )
    
    # Determine test categories
    if smoke_test:
        categories = SMOKE_TEST_CATEGORIES
    elif test_categories:
        categories = test_categories
    else:
        categories = None  # Run all
    
    # Get environment for proxy or direct
    env = config.get_env_for_proxy() if via_proxy else config.get_env_for_direct()
    
    logger.info(f"Running BFCL benchmark (via_proxy={via_proxy}, categories={categories})")
    
    try:
        with timed_execution() as timing:
            # Step 1: Generate model responses
            gen_cmd = ["bfcl", "generate", "--model", config.model]
            if categories:
                for cat in categories:
                    gen_cmd.extend(["--test-category", cat])
            
            logger.info(f"Generating responses: {' '.join(gen_cmd)}")
            run_subprocess(
                gen_cmd,
                env=env,
                timeout=config.timeout * GENERATION_TIMEOUT_MULTIPLIER,
            )
            
            # Step 2: Evaluate the responses
            eval_cmd = ["bfcl", "evaluate", "--model", config.model]
            if categories:
                for cat in categories:
                    eval_cmd.extend(["--test-category", cat])
            
            logger.info(f"Evaluating responses: {' '.join(eval_cmd)}")
            eval_result = run_subprocess(
                eval_cmd,
                env=env,
                timeout=config.timeout * EVALUATION_TIMEOUT_MULTIPLIER,
            )
        
        # Parse evaluation results
        # BFCL outputs results to stdout in a structured format
        score, metrics = _parse_bfcl_output(eval_result.stdout)
        
        return BenchmarkResult(
            benchmark=BenchmarkType.BFCL,
            model=config.model,
            score=score,
            metrics=metrics,
            via_proxy=via_proxy,
            duration_seconds=timing["duration_seconds"],
        )
        
    except Exception as e:
        logger.exception("BFCL benchmark failed")
        return BenchmarkResult(
            benchmark=BenchmarkType.BFCL,
            model=config.model,
            via_proxy=via_proxy,
            error=str(e),
        )


def _parse_bfcl_output(output: str) -> tuple[Optional[float], dict]:
    """Parse BFCL evaluation output to extract scores.
    
    Args:
        output: stdout from bfcl evaluate command
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    metrics = {}
    overall_score = None
    
    # BFCL outputs results in various formats
    # Try to extract accuracy metrics from the output
    lines = output.strip().split("\n")
    
    for line in lines:
        line = line.strip()
        
        # Look for accuracy lines like "simple: 0.95" or "Accuracy: 95%"
        if ":" in line:
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip().lower().replace(" ", "_")
                value_str = parts[1].strip().rstrip("%")
                try:
                    value = float(value_str)
                    # Convert percentage to decimal if needed
                    if value > 1:
                        value = value / 100
                    metrics[key] = value
                    
                    # Use 'accuracy' or 'overall' as the main score
                    if key in ["accuracy", "overall", "overall_accuracy"]:
                        overall_score = value
                except ValueError:
                    pass
    
    # If no overall score found, calculate average of category scores
    if overall_score is None and metrics:
        category_scores = [v for k, v in metrics.items() if isinstance(v, (int, float))]
        if category_scores:
            overall_score = sum(category_scores) / len(category_scores)
    
    return overall_score, metrics


def run_bfcl_comparison(
    config: BenchmarkConfig,
    test_categories: Optional[list[str]] = None,
    smoke_test: bool = False,
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run BFCL through proxy and optionally compare with baseline.
    
    Args:
        config: Benchmark configuration
        test_categories: Specific test categories to run
        smoke_test: If True, run minimal subset
        
    Returns:
        Tuple of (proxy_result, baseline_result or None)
    """
    # Run through proxy
    proxy_result = run_bfcl(
        config,
        test_categories=test_categories,
        via_proxy=True,
        smoke_test=smoke_test,
    )
    
    # Run baseline if configured
    baseline_result = None
    if config.run_baseline:
        baseline_result = run_bfcl(
            config,
            test_categories=test_categories,
            via_proxy=False,
            smoke_test=smoke_test,
        )
    
    return proxy_result, baseline_result
