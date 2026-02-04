"""BFCL (Berkeley Function Calling Leaderboard) benchmark runner.

BFCL tests function calling correctness - whether the model correctly
selects tools and formats arguments without syntax errors.

This implementation uses the bfcl-eval package directly via its CLI tools:
- `bfcl generate` - Generate model responses against the endpoint
- `bfcl evaluate` - Score the generated responses

Installation:
    uv pip install bfcl-eval

Documentation:
    https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
"""

import csv
import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.utils import run_subprocess_with_progress, timed_execution

logger = logging.getLogger(__name__)

# Default test categories for a quick smoke test
SMOKE_TEST_CATEGORIES = ["simple_python"]

# Default BFCL version
DEFAULT_BFCL_VERSION = "v3"

# BFCL model name to use for requests routed through proxy.
# BFCL requires a model from its supported list, but since requests go through
# our proxy which routes to the actual model, we just need any valid BFCL model name.
BFCL_PROXY_MODEL_NAME = "gpt-4o-2024-11-20-FC"

# Non-executable test categories (don't require external API keys)
# These are the core function-calling tests that work without RapidAPI/OMDB/etc.
NON_EXECUTABLE_CATEGORIES = [
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
]

# Executable test categories (require external API keys: RapidAPI, OMDB, etc.)
EXECUTABLE_CATEGORIES = [
    "exec_simple",
    "exec_multiple",
    "exec_parallel",
    "exec_parallel_multiple",
]

# All available test categories
ALL_TEST_CATEGORIES = NON_EXECUTABLE_CATEGORIES + EXECUTABLE_CATEGORIES


def check_bfcl_installed() -> bool:
    """Check if bfcl CLI is installed."""
    return shutil.which("bfcl") is not None


def _parse_endpoint_url(url: str) -> tuple[str, int]:
    """Parse endpoint URL into host and port.
    
    Args:
        url: The endpoint URL (e.g., "http://localhost:4000/v1")
        
    Returns:
        Tuple of (host, port)
    """
    parsed = urlparse(url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host, port


def _get_bfcl_env(
    config: BenchmarkConfig,
    project_root: str,
    is_baseline: bool = False,
) -> dict[str, str]:
    """Get environment variables for bfcl CLI.
    
    Args:
        config: Benchmark configuration
        project_root: Path to BFCL project root (where results/scores are stored)
        is_baseline: Whether to configure for baseline endpoint
        
    Returns:
        Environment dictionary for subprocess
    """
    env = os.environ.copy()
    
    # Set BFCL project root
    env["BFCL_PROJECT_ROOT"] = project_root
    
    # Configure endpoint URL
    # For API models (like gpt-4o), BFCL uses REMOTE_OPENAI_BASE_URL
    # For self-hosted models, BFCL uses LOCAL_SERVER_ENDPOINT/PORT
    if is_baseline:
        endpoint_url = config.baseline_url
        host, port = _parse_endpoint_url(config.baseline_url)
    else:
        endpoint_url = config.endpoint_url
        host, port = _parse_endpoint_url(config.endpoint_url)
    
    # Set both local and remote endpoint configurations
    # BFCL chooses which to use based on the model type
    env["LOCAL_SERVER_ENDPOINT"] = host
    env["LOCAL_SERVER_PORT"] = str(port)
    
    # REMOTE_OPENAI_BASE_URL is used for API models (gpt-4o-*, etc.)
    # This tells BFCL to route API model requests through our proxy
    env["REMOTE_OPENAI_BASE_URL"] = endpoint_url
    
    # Set API key for the remote endpoint (our proxy will use its own key)
    # We use a dummy key since the proxy handles authentication
    if config.api_key:
        env["REMOTE_OPENAI_API_KEY"] = config.api_key
        env["OPENAI_API_KEY"] = config.api_key
    
    return env


def _parse_bfcl_progress(line: str) -> Optional[tuple[Optional[int], Optional[int], str]]:
    """Parse bfcl CLI output for progress information.
    
    Args:
        line: A line from bfcl stdout
        
    Returns:
        Tuple of (current, total, status) or None if no progress info found
    """
    # Look for progress patterns like "Processing 3/10" or "Evaluating: 50%"
    match = re.search(r"(\d+)\s*/\s*(\d+)", line)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        return current, total, line.strip()[:60]
    
    # Look for percentage progress
    match = re.search(r"(\d+)%", line)
    if match:
        pct = int(match.group(1))
        return pct, 100, f"Progress: {pct}%"
    
    # Look for status updates
    if any(kw in line.lower() for kw in ["generating", "evaluating", "complete", "finished", "starting", "loading"]):
        return None, None, line.strip()[:60]
    
    return None


def _clear_bfcl_results(project_root: str, model_name: str) -> None:
    """Clear existing BFCL results to force regeneration.
    
    BFCL skips generation if results already exist, so we need to clear them
    to ensure fresh generation each run.
    
    Args:
        project_root: BFCL project root directory
        model_name: Model name used in bfcl
    """
    result_dir = Path(project_root) / "result" / model_name
    score_dir = Path(project_root) / "score" / model_name
    
    for dir_path in [result_dir, score_dir]:
        if dir_path.exists():
            logger.info(f"Clearing existing BFCL results: {dir_path}")
            shutil.rmtree(dir_path)


def _run_bfcl_generate(
    model_name: str,
    categories: list[str],
    env: dict[str, str],
    timeout: int,
    num_threads: int = 1,
    project_root: str | None = None,
) -> tuple[bool, str]:
    """Run bfcl generate command.
    
    Args:
        model_name: Model identifier for bfcl
        categories: Test categories to run
        env: Environment variables
        timeout: Timeout in seconds
        num_threads: Number of parallel threads
        project_root: BFCL project root (for clearing old results)
        
    Returns:
        Tuple of (success, output_or_error)
    """
    # Clear existing results to force fresh generation
    if project_root:
        _clear_bfcl_results(project_root, model_name)
    
    # Build the generate command
    cmd = [
        "bfcl", "generate",
        "--model", model_name,
        "--test-category", ",".join(categories),
        "--skip-server-setup",  # We're using an existing endpoint
        "--num-threads", str(num_threads),
    ]
    
    logger.info(f"Running BFCL generate: {' '.join(cmd)}")
    
    try:
        result = run_subprocess_with_progress(
            cmd,
            desc=f"BFCL generate ({model_name})",
            env=env,
            timeout=timeout,
            parse_progress=_parse_bfcl_progress,
        )
        return True, result.stdout
    except Exception as e:
        logger.error(f"BFCL generate failed: {e}")
        return False, str(e)


def _run_bfcl_evaluate(
    model_name: str,
    categories: list[str],
    env: dict[str, str],
    timeout: int,
) -> tuple[bool, str]:
    """Run bfcl evaluate command.
    
    Args:
        model_name: Model identifier for bfcl
        categories: Test categories to evaluate
        env: Environment variables
        timeout: Timeout in seconds
        
    Returns:
        Tuple of (success, output_or_error)
    """
    cmd = [
        "bfcl", "evaluate",
        "--model", model_name,
        "--test-category", ",".join(categories),
    ]
    
    logger.info(f"Running BFCL evaluate: {' '.join(cmd)}")
    
    try:
        result = run_subprocess_with_progress(
            cmd,
            desc=f"BFCL evaluate ({model_name})",
            env=env,
            timeout=timeout,
            parse_progress=_parse_bfcl_progress,
        )
        return True, result.stdout
    except Exception as e:
        logger.error(f"BFCL evaluate failed: {e}")
        return False, str(e)


def _parse_bfcl_scores(
    project_root: str,
    model_name: str,
) -> tuple[Optional[float], dict]:
    """Parse BFCL scores from the score directory.
    
    Args:
        project_root: BFCL project root directory
        model_name: Model name used in bfcl
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    score_dir = Path(project_root) / "score"
    metrics = {}
    overall_score = None
    
    # Try to parse from data_overall.csv first (most reliable)
    overall_csv = score_dir / "data_overall.csv"
    if overall_csv.exists():
        try:
            with open(overall_csv, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Find the row for our model
                    row_model = row.get("Model", row.get("model", ""))
                    if model_name in row_model or row_model in model_name:
                        # Extract scores from the row
                        for key, value in row.items():
                            if key.lower() in ["model", "rank"]:
                                continue
                            try:
                                float_val = float(value)
                                # Normalize percentage to decimal if needed
                                if float_val > 1:
                                    float_val = float_val / 100.0
                                metrics[key] = float_val
                                
                                # Use Overall Acc as primary score
                                if "overall" in key.lower() and "acc" in key.lower():
                                    if "non_live" in key.lower():
                                        overall_score = float_val
                                    elif overall_score is None:
                                        overall_score = float_val
                            except (ValueError, TypeError):
                                pass
                        break
        except Exception as e:
            logger.warning(f"Failed to parse data_overall.csv: {e}")
    
    # Try individual score files if CSV didn't work
    if not metrics:
        model_score_dir = score_dir / model_name
        if model_score_dir.exists():
            for score_file in model_score_dir.glob("*.json"):
                try:
                    with open(score_file) as f:
                        data = json.load(f)
                    
                    # Extract category name from filename
                    # e.g., BFCL_v3_simple_score.json -> simple
                    category = score_file.stem.replace("BFCL_v3_", "").replace("_score", "")
                    
                    # Parse score data
                    if isinstance(data, dict):
                        for key, value in data.items():
                            if isinstance(value, (int, float)):
                                normalized = value / 100.0 if value > 1 else value
                                metrics[f"{category}_{key}"] = normalized
                            elif isinstance(value, dict) and "accuracy" in value:
                                acc = value["accuracy"]
                                if isinstance(acc, (int, float)):
                                    normalized = acc / 100.0 if acc > 1 else acc
                                    metrics[f"{category}_accuracy"] = normalized
                                    
                except (json.JSONDecodeError, IOError) as e:
                    logger.warning(f"Failed to parse {score_file}: {e}")
    
    # Also try data_non_live.csv for detailed non-live scores
    non_live_csv = score_dir / "data_non_live.csv"
    if non_live_csv.exists() and not overall_score:
        try:
            with open(non_live_csv, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row_model = row.get("Model", row.get("model", ""))
                    if model_name in row_model or row_model in model_name:
                        for key, value in row.items():
                            if key.lower() in ["model", "rank"]:
                                continue
                            try:
                                float_val = float(value)
                                if float_val > 1:
                                    float_val = float_val / 100.0
                                metrics[f"non_live_{key}"] = float_val
                            except (ValueError, TypeError):
                                pass
                        break
        except Exception as e:
            logger.warning(f"Failed to parse data_non_live.csv: {e}")
    
    # Calculate overall score if not found
    if overall_score is None and metrics:
        # Look for specific accuracy metrics
        for key in ["Non_Live Overall Acc", "Overall Acc", "non_live_Overall Acc"]:
            if key in metrics:
                overall_score = metrics[key]
                break
        
        # Fall back to average of accuracy metrics
        if overall_score is None:
            acc_metrics = [v for k, v in metrics.items() 
                          if "acc" in k.lower() and isinstance(v, (int, float))]
            if acc_metrics:
                overall_score = sum(acc_metrics) / len(acc_metrics)
    
    return overall_score, metrics


def _parse_stdout_results(output: str) -> tuple[Optional[float], dict]:
    """Parse BFCL results from command stdout (fallback).
    
    Args:
        output: stdout from bfcl command
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    metrics = {}
    overall_score = None
    
    lines = output.strip().split("\n")
    
    for line in lines:
        line = line.strip()
        
        # Look for accuracy lines like "simple: 0.95" or "Accuracy: 95%"
        if ":" in line:
            parts = line.split(":")
            if len(parts) >= 2:
                key = parts[0].strip().lower().replace(" ", "_")
                value_str = parts[-1].strip().rstrip("%")
                try:
                    value = float(value_str)
                    # Convert percentage to decimal if needed
                    if value > 1 and "%" in line:
                        value = value / 100
                    metrics[key] = value
                    
                    # Use 'accuracy' or 'overall' as the main score
                    if "accuracy" in key or "overall" in key:
                        overall_score = value
                except ValueError:
                    pass
        
        # Also look for table-style output with pipe separators: | category | score |
        if "|" in line:
            parts = [p.strip() for p in line.split("|") if p.strip()]
            # Skip header/separator lines
            if len(parts) >= 2 and not all(c in "-=" for c in parts[0]):
                key = parts[0].lower().replace(" ", "_")
                # Try to parse each remaining column as a number
                for part in parts[1:]:
                    try:
                        value = float(part.rstrip("%"))
                        if value > 1 and "%" in line:
                            value = value / 100
                        metrics[key] = value
                        if "overall" in key or "acc" in key:
                            overall_score = value
                        break
                    except ValueError:
                        continue
        
        # Look for patterns like "Overall Accuracy: 85.5%" or "simple_python accuracy: 0.92"
        match = re.search(r"([\w_]+)(?:\s+accuracy)?[:\s]+(\d+\.?\d*)%?", line, re.IGNORECASE)
        if match:
            key = match.group(1).lower().replace(" ", "_")
            try:
                value = float(match.group(2))
                if value > 1:
                    value = value / 100
                if key not in metrics:  # Don't overwrite already parsed values
                    metrics[key] = value
                if ("overall" in key or "accuracy" in key) and overall_score is None:
                    overall_score = value
            except ValueError:
                pass
    
    # If no overall score found, calculate average
    if overall_score is None and metrics:
        numeric_scores = [v for v in metrics.values() if isinstance(v, (int, float))]
        if numeric_scores:
            overall_score = sum(numeric_scores) / len(numeric_scores)
    
    return overall_score, metrics


def run_bfcl(
    config: BenchmarkConfig,
    test_categories: Optional[list[str]] = None,
    is_baseline: bool = False,
    smoke_test: bool = False,
    bfcl_version: str = DEFAULT_BFCL_VERSION,
    num_threads: int = 1,
) -> BenchmarkResult:
    """Run BFCL benchmark using bfcl-eval CLI.
    
    Args:
        config: Benchmark configuration
        test_categories: Specific test categories to run (None = non-executable defaults)
        is_baseline: Whether to run against the baseline endpoint
        smoke_test: If True, run only a minimal subset for quick validation
        bfcl_version: BFCL version (v2, v3) - currently only affects naming
        num_threads: Number of parallel threads for generation
        
    Returns:
        BenchmarkResult with score and metrics
    """
    if not check_bfcl_installed():
        return BenchmarkResult(
            benchmark=BenchmarkType.BFCL,
            model=config.model,
            is_baseline=is_baseline,
            error="bfcl CLI not installed. Run: uv pip install bfcl-eval",
        )
    
    if is_baseline:
        api_key_error = config.baseline_api_key_error()
        if api_key_error:
            return BenchmarkResult(
                benchmark=BenchmarkType.BFCL,
                model=config.model,
                is_baseline=is_baseline,
                error=api_key_error,
            )
    
    # Determine test categories
    if smoke_test:
        categories = SMOKE_TEST_CATEGORIES
    elif test_categories:
        categories = test_categories
    else:
        categories = NON_EXECUTABLE_CATEGORIES
    
    mode_str = "baseline" if is_baseline else "primary"
    logger.info(f"Running BFCL benchmark (endpoint={mode_str}, version={bfcl_version}, categories={categories})")
    
    # Use a BFCL-supported model name for the CLI (actual model is determined by proxy config)
    model_name = BFCL_PROXY_MODEL_NAME
    logger.info(f"Using BFCL model name '{model_name}' (actual model: {config.model})")
    
    # Set up project root in results directory
    project_root = os.path.join(config.results_dir, f"bfcl_{bfcl_version}_{mode_str}")
    os.makedirs(project_root, exist_ok=True)
    
    # Get environment
    env = _get_bfcl_env(config, project_root, is_baseline)
    
    try:
        with timed_execution() as timing:
            # Step 1: Generate responses
            success, output = _run_bfcl_generate(
                model_name=model_name,
                categories=categories,
                env=env,
                timeout=config.timeout * 10,  # BFCL can be slow
                num_threads=num_threads,
                project_root=project_root,
            )
            
            if not success:
                return BenchmarkResult(
                    benchmark=BenchmarkType.BFCL,
                    model=config.model,
                    is_baseline=is_baseline,
                    error=f"BFCL generate failed: {output}",
                    duration_seconds=timing.get("duration_seconds"),
                )
            
            generate_output = output
            
            # Step 2: Evaluate responses
            success, output = _run_bfcl_evaluate(
                model_name=model_name,
                categories=categories,
                env=env,
                timeout=config.timeout * 5,
            )
            
            if not success:
                return BenchmarkResult(
                    benchmark=BenchmarkType.BFCL,
                    model=config.model,
                    is_baseline=is_baseline,
                    error=f"BFCL evaluate failed: {output}",
                    duration_seconds=timing.get("duration_seconds"),
                )
            
            evaluate_output = output
            
            # Step 3: Parse results
            logger.debug(f"Looking for scores in project_root: {project_root}")
            score_dir = Path(project_root) / "score"
            if score_dir.exists():
                logger.debug(f"Score directory exists: {list(score_dir.iterdir())}")
            else:
                logger.warning(f"Score directory does not exist: {score_dir}")
            
            score, metrics = _parse_bfcl_scores(project_root, model_name)
            logger.debug(f"Parsed scores from files: score={score}, metrics={metrics}")
            
            # If score parsing failed, try stdout
            if score is None:
                logger.debug(f"Trying to parse results from stdout (length={len(evaluate_output)})")
                logger.debug(f"Evaluate output:\n{evaluate_output[:2000]}")
                score, stdout_metrics = _parse_stdout_results(evaluate_output)
                logger.debug(f"Parsed from stdout: score={score}, metrics={stdout_metrics}")
                if stdout_metrics:
                    metrics.update(stdout_metrics)
        
        return BenchmarkResult(
            benchmark=BenchmarkType.BFCL,
            model=config.model,
            score=score,
            metrics=metrics,
            is_baseline=is_baseline,
            duration_seconds=timing["duration_seconds"],
        )
        
    except Exception as e:
        logger.exception("BFCL benchmark failed")
        return BenchmarkResult(
            benchmark=BenchmarkType.BFCL,
            model=config.model,
            is_baseline=is_baseline,
            error=str(e),
        )


def run_bfcl_comparison(
    config: BenchmarkConfig,
    test_categories: Optional[list[str]] = None,
    smoke_test: bool = False,
    bfcl_version: str = DEFAULT_BFCL_VERSION,
    num_threads: int = 1,
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run BFCL against primary endpoint and optionally compare with baseline.
    
    Args:
        config: Benchmark configuration
        test_categories: Specific test categories to run
        smoke_test: If True, run minimal subset
        bfcl_version: BFCL version to use
        num_threads: Number of parallel threads for generation
        
    Returns:
        Tuple of (primary_result, baseline_result or None)
    """
    # Run against primary endpoint
    primary_result = run_bfcl(
        config,
        test_categories=test_categories,
        is_baseline=False,
        smoke_test=smoke_test,
        bfcl_version=bfcl_version,
        num_threads=num_threads,
    )
    
    # Run baseline if configured
    baseline_result = None
    if config.run_baseline:
        baseline_result = run_bfcl(
            config,
            test_categories=test_categories,
            is_baseline=True,
            smoke_test=smoke_test,
            bfcl_version=bfcl_version,
            num_threads=num_threads,
        )
    
    return primary_result, baseline_result
