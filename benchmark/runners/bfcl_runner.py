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
# We use an OSS (Open Source) model name because OSS handlers respect LOCAL_SERVER_ENDPOINT
# and use chat.completions API (not the newer /v1/responses API).
# The actual model is determined by the proxy's TARGET_MODEL configuration.
BFCL_PROXY_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

# Non-executable test categories (don't require external API keys)
# These are the core function-calling tests that work without RapidAPI/OMDB/etc.
NON_EXECUTABLE_CATEGORIES = [
    "all_scoring"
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


def _parse_endpoint_url(url: str) -> tuple[str, int, str]:
    """Parse endpoint URL into host, port, and base URL.
    
    Args:
        url: The endpoint URL (e.g., "http://localhost:4000/v1")
        
    Returns:
        Tuple of (host, port, base_url) where base_url is scheme://host
    """
    parsed = urlparse(url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    scheme = parsed.scheme or "http"
    base_url = f"{scheme}://{host}"
    return host, port, base_url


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
        host, port, base_url = _parse_endpoint_url(config.baseline_url)
    else:
        endpoint_url = config.endpoint_url
        host, port, base_url = _parse_endpoint_url(config.endpoint_url)
    
    # Set local server endpoint for OSS model handlers
    # OSS handlers construct URL as: http://{LOCAL_SERVER_ENDPOINT}:{LOCAL_SERVER_PORT}/v1
    # So LOCAL_SERVER_ENDPOINT should be just the hostname (e.g., "127.0.0.1")
    env["LOCAL_SERVER_ENDPOINT"] = host
    env["LOCAL_SERVER_PORT"] = str(port)
    
    # OPENAI_BASE_URL is the correct env var that bfcl-eval's OpenAI client uses
    # (bfcl-eval reads this in _build_client_kwargs via os.getenv("OPENAI_BASE_URL"))
    env["OPENAI_BASE_URL"] = endpoint_url
    
    # Also set REMOTE_OPENAI_BASE_URL for backwards compatibility with older bfcl versions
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


def _clear_bfcl_results(bfcl_results_path: str, model_name: str) -> None:
    """Clear existing BFCL results to force regeneration.
    
    BFCL skips generation if results already exist, so we need to clear them
    to ensure fresh generation each run.
    
    Args:
        bfcl_results_path: Path to BFCL results directory (e.g., ./benchmark/results/bfcl_v3_ast_primary)
        model_name: Model name used in bfcl
    """
    result_dir = Path(bfcl_results_path) / "result" / model_name
    score_dir = Path(bfcl_results_path) / "score" / model_name
    
    for dir_path in [result_dir, score_dir]:
        if dir_path.exists():
            logger.info(f"Clearing existing BFCL results: {dir_path}")
            shutil.rmtree(dir_path)


def _run_bfcl_generate(
    model_name: str,
    categories: list[str],
    env: dict[str, str],
    timeout: int,
    num_threads: int = 100,
    bfcl_results_path: str | None = None,
) -> tuple[bool, str]:
    """Run bfcl generate command.
    
    Args:
        model_name: Model identifier for bfcl
        categories: Test categories to run
        env: Environment variables
        timeout: Timeout in seconds
        num_threads: Number of parallel threads
        bfcl_results_path: Path to BFCL results directory for clearing old results
        
    Returns:
        Tuple of (success, output_or_error)
    """
    # Clear existing results to force fresh generation
    if bfcl_results_path:
        _clear_bfcl_results(bfcl_results_path, model_name)
    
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
                    # Normalize model names for matching
                    # BFCL uses formats like "Llama-3.1-8B-Instruct (Prompt)" 
                    # while we use "meta-llama/Llama-3.1-8B-Instruct"
                    row_model_normalized = row_model.split("(")[0].strip().replace("_", "-")
                    model_name_normalized = model_name.split("/")[-1].replace("_", "-")
                    if model_name_normalized in row_model_normalized or row_model_normalized in model_name_normalized:
                        # Extract scores from the row
                        for key, value in row.items():
                            if key.lower() in ["model", "rank"]:
                                continue
                            try:
                                # FIX: Strip "%" before parsing - CSV values like "8.45%" need cleaning
                                value_clean = str(value).rstrip("%").strip()
                                float_val = float(value_clean)
                                # Normalize percentage to decimal if needed
                                # Values that had "%" or are > 1 should be divided by 100
                                if "%" in str(value) or float_val > 1:
                                    float_val = float_val / 100.0
                                metrics[key] = float_val
                                
                                # FIX: Prioritize Non-Live AST Acc for non-live benchmarks
                                # Column names: "Overall Acc", "Non-Live AST Acc", etc.
                                key_lower = key.lower().replace("-", "_")  # normalize "Non-Live" to "non_live"
                                if "acc" in key_lower:
                                    # Prefer "Non-Live AST Acc" (84%) over "Overall Acc" (8%)
                                    # because we only run non-live categories
                                    if "non_live" in key_lower and "ast" in key_lower:
                                        overall_score = float_val  # Best match: Non-Live AST Acc
                                    elif "non_live" in key_lower and "overall" in key_lower and overall_score is None:
                                        overall_score = float_val  # Second: Non-Live Overall Acc
                                    elif "overall" in key_lower and overall_score is None:
                                        overall_score = float_val  # Fallback: Overall Acc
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
                    # FIX: Normalize model names for matching (same as above)
                    row_model_norm = row_model.split("(")[0].strip().replace("_", "-")
                    model_name_norm = model_name.split("/")[-1].replace("_", "-")
                    if model_name_norm in row_model_norm or row_model_norm in model_name_norm:
                        for key, value in row.items():
                            if key.lower() in ["model", "rank"]:
                                continue
                            try:
                                # FIX: Strip "%" before parsing
                                value_clean = str(value).rstrip("%").strip()
                                float_val = float(value_clean)
                                if "%" in str(value) or float_val > 1:
                                    float_val = float_val / 100.0
                                metrics[f"non_live_{key}"] = float_val
                            except (ValueError, TypeError):
                                pass
                        break
        except Exception as e:
            logger.warning(f"Failed to parse data_non_live.csv: {e}")
    
    # Calculate overall score if not found
    if overall_score is None and metrics:
        # Look for specific accuracy metrics (prioritize Non-Live AST Acc for non-live runs)
        for key in ["Non-Live AST Acc", "Non_Live AST Acc", "Non-Live Overall Acc", "Non_Live Overall Acc", "non_live_Non-Live Overall Acc", "Overall Acc"]:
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
    num_threads: int = 100,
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
    
    # BFCL_PROJECT_ROOT should be the workspace root (.)
    # BFCL creates its own benchmark/results/ structure inside this root
    # Using a subdirectory causes double-nesting issues
    project_root = "."
    
    # Calculate the path where BFCL will store results
    bfcl_results_path = os.path.join(project_root, config.results_dir, f"bfcl_{bfcl_version}_{mode_str}")
    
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
                bfcl_results_path=bfcl_results_path,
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
            # BFCL creates scores in {BFCL_PROJECT_ROOT}/benchmark/results/bfcl_{version}_{mode}/score/
            logger.debug(f"Looking for scores in: {bfcl_results_path}")
            score_dir = Path(bfcl_results_path) / "score"
            if score_dir.exists():
                logger.debug(f"Score directory exists: {list(score_dir.iterdir())}")
            else:
                logger.warning(f"Score directory does not exist: {score_dir}")
            
            # BFCL writes scores to {BFCL_PROJECT_ROOT}/score/, not under bfcl_results_path
            # Pass project_root instead of bfcl_results_path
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
    num_threads: int = 100,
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
