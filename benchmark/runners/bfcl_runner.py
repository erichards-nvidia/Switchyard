"""BFCL (Berkeley Function Calling Leaderboard) benchmark runner.

BFCL tests function calling correctness - whether the model correctly
selects tools and formats arguments without syntax errors.

This implementation uses NeMo Evaluator which supports BFCL v2 and v3
and works with any OpenAI-compatible endpoint.

Installation:
    uv pip install nemo-evaluator-launcher

Documentation:
    https://github.com/NVIDIA-NeMo/Evaluator
    https://docs.nvidia.com/nemo/microservices/latest/evaluate/evaluation-types/bfcl.html
"""

import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

import yaml

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.utils import run_subprocess, run_subprocess_with_progress, timed_execution

logger = logging.getLogger(__name__)

# Default test categories for a quick smoke test
SMOKE_TEST_CATEGORIES = ["simple"]

# Default BFCL version - use AST prompting version by default (more reliable)
DEFAULT_BFCL_VERSION = "bfclv3"

# Supported BFCL versions
SUPPORTED_BFCL_VERSIONS = ["bfclv2", "bfclv2_ast", "bfclv3", "bfclv3_ast"]

# Non-executable test categories (don't require external API keys)
# These are the core function-calling tests that work without RapidAPI/OMDB/etc.
NON_EXECUTABLE_CATEGORIES = [
    "simple",
    "multiple", 
    "parallel",
    "parallel_multiple",
    "java",
    "javascript",
    "rest",
]

# Executable test categories (require external API keys: RapidAPI, OMDB, etc.)
EXECUTABLE_CATEGORIES = [
    "exec_simple",
    "exec_multiple",
    "exec_parallel",
    "exec_parallel_multiple",
]

# All available test categories (task types in NeMo Evaluator)
ALL_TEST_CATEGORIES = NON_EXECUTABLE_CATEGORIES + EXECUTABLE_CATEGORIES

# NeMo Evaluator job polling settings
JOB_POLL_INTERVAL_SECONDS = 5
JOB_MAX_POLL_ATTEMPTS = 360  # 30 minutes max


def check_nemo_evaluator_installed() -> bool:
    """Check if nemo-evaluator-launcher is installed."""
    return shutil.which("nemo-evaluator-launcher") is not None


def _generate_bfcl_config(
    api_base: str,
    model: str,
    bfcl_version: str,
    output_dir: str,
) -> dict:
    """Generate NeMo Evaluator BFCL configuration.
    
    Args:
        api_base: Base URL of the OpenAI-compatible endpoint
        model: Model identifier
        bfcl_version: BFCL version (bfclv2, bfclv2_ast, bfclv3, bfclv3_ast)
        output_dir: Directory for output files
        
    Returns:
        Configuration dictionary for NeMo Evaluator
    """
    # Ensure URL ends with /chat/completions for the API endpoint
    chat_url = api_base.rstrip("/")
    if not chat_url.endswith("/chat/completions"):
        if chat_url.endswith("/v1"):
            chat_url = f"{chat_url}/chat/completions"
        else:
            chat_url = f"{chat_url}/v1/chat/completions"
    
    # Build the config using NeMo Evaluator's expected structure
    # Keep it simple - overrides will be passed via CLI -o arguments
    config = {
        "defaults": [
            {"execution": "local"},
            {"deployment": "none"},
            "_self_",
        ],
        "target": {
            "api_endpoint": {
                "url": chat_url,
                "model_id": model,
                "api_key_name": "OPENAI_API_KEY",
            },
        },
        "execution": {
            "type": "local",
            "output_dir": output_dir,
        },
        "evaluation": {
            "tasks": [{"name": bfcl_version}],
        },
    }
    
    return config


def _build_cli_overrides(
    categories: Optional[list[str]],
    parallelism: int = 5,
    limit_samples: Optional[int] = None,
) -> list[str]:
    """Build CLI override arguments for NeMo Evaluator.
    
    Args:
        categories: Test categories to run (None = non-executable defaults)
        parallelism: Number of concurrent requests
        limit_samples: Limit number of samples per category (for smoke tests)
        
    Returns:
        List of CLI arguments for overrides
    """
    overrides = []
    
    # Note: Use '+' prefix to add new keys to config (Hydra syntax)
    
    # Parallelism override
    if parallelism != 5:
        overrides.extend(["-o", f"+evaluation.nemo_evaluator_config.config.params.parallelism={parallelism}"])
    
    # Sample limit for smoke tests
    if limit_samples:
        overrides.extend(["-o", f"+evaluation.nemo_evaluator_config.config.params.limit_samples={limit_samples}"])
    
    # Specify categories to run - exclude executable categories by default
    # (they require external API keys for RapidAPI, OMDB, etc.)
    cats = categories if categories else NON_EXECUTABLE_CATEGORIES
    # Format as a list for the CLI override
    cats_str = "[" + ",".join(cats) + "]"
    overrides.extend(["-o", f"+evaluation.nemo_evaluator_config.config.params.test_category={cats_str}"])
    
    return overrides


def _parse_nemo_progress(line: str) -> Optional[tuple[Optional[int], Optional[int], str]]:
    """Parse NeMo Evaluator output for progress information.
    
    Args:
        line: A line from NeMo Evaluator stdout
        
    Returns:
        Tuple of (current, total, status) or None if no progress info found
    """
    # Look for progress lines like "Processing 3/10" or "Sample 3 of 10"
    match = re.search(r"(?:processing|sample|task)\s*(\d+)\s*(?:/|of)\s*(\d+)", line, re.IGNORECASE)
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
    if any(kw in line.lower() for kw in ["running", "evaluating", "complete", "finished", "starting"]):
        return None, None, line.strip()[:60]
    
    return None


def _get_latest_invocation_id() -> Optional[str]:
    """Get the latest invocation ID from NeMo Evaluator's exec-db.
    
    Returns:
        Invocation ID string or None if not found
    """
    exec_db_path = Path.home() / ".nemo-evaluator" / "exec-db" / "exec.v1.jsonl"
    
    if not exec_db_path.exists():
        return None
    
    try:
        # Read the last line (most recent invocation)
        with open(exec_db_path) as f:
            lines = f.readlines()
            if lines:
                last_line = lines[-1].strip()
                if last_line:
                    data = json.loads(last_line)
                    return data.get("invocation_id")
    except (json.JSONDecodeError, KeyError, IOError) as e:
        logger.warning(f"Failed to read exec-db: {e}")
    
    return None


def _extract_invocation_id(output: str) -> Optional[str]:
    """Extract invocation ID from NeMo Evaluator launcher output.
    
    Args:
        output: stdout from nemo-evaluator-launcher run command
        
    Returns:
        Invocation ID string or None if not found
    """
    # Look for invocation_id in output
    # Common patterns: "invocation_id: abc123", "Invocation ID: abc123"
    for line in output.split("\n"):
        # Look for hex-like IDs (NeMo uses 16-char hex IDs)
        match = re.search(r"(?:invocation_id|invocation|job_id|job)[:\s]+([a-f0-9]{16})", line, re.IGNORECASE)
        if match:
            return match.group(1)
        # Also look for "Started evaluation" messages
        match = re.search(r"([a-f0-9]{16})", line)
        if match and "start" in line.lower():
            return match.group(1)
    return None


def _export_and_parse_results(
    invocation_id: str,
    output_dir: str,
    env: dict,
) -> tuple[Optional[float], dict]:
    """Export results using NeMo Evaluator and parse them.
    
    Args:
        invocation_id: The invocation ID from the run
        output_dir: Directory to export results to
        env: Environment variables
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    try:
        # Export results to JSON
        export_cmd = [
            "nemo-evaluator-launcher", "export",
            invocation_id,
            "--dest", "local",
            "--format", "json",
            "--output-dir", output_dir,
        ]
        
        logger.debug(f"Exporting results: {' '.join(export_cmd)}")
        result = run_subprocess(export_cmd, env=env, timeout=60)
        
        # Look for the exported JSON file
        export_path = Path(output_dir)
        json_files = list(export_path.glob("**/processed_results.json")) + \
                     list(export_path.glob("**/*results*.json"))
        
        for json_file in json_files:
            try:
                with open(json_file) as f:
                    data = json.load(f)
                
                score, metrics = _parse_export_json(data)
                if metrics:
                    return score, metrics
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Failed to parse export file {json_file}: {e}")
                continue
        
        # Also try to parse from stdout
        return _parse_stdout_results(result.stdout)
        
    except Exception as e:
        logger.warning(f"Failed to export results: {e}")
        return None, {}


def _parse_export_json(data: dict) -> tuple[Optional[float], dict]:
    """Parse the exported JSON from NeMo Evaluator.
    
    Args:
        data: Parsed JSON data from export
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    metrics = {}
    overall_score = None
    
    # Handle list format (multiple results)
    if isinstance(data, list):
        for item in data:
            s, m = _parse_export_json(item)
            metrics.update(m)
            if s is not None:
                overall_score = s
        return overall_score, metrics
    
    # Parse NeMo Evaluator processed_results.json format:
    # {"benchmarks": {"bfclv3_ast": {"models": {"model-name": [{"scores": {...}}]}}}}
    if "benchmarks" in data:
        for benchmark_name, benchmark_data in data["benchmarks"].items():
            if "models" in benchmark_data:
                for model_name, model_results in benchmark_data["models"].items():
                    for result in model_results:
                        if "scores" in result:
                            for score_name, score_value in result["scores"].items():
                                if isinstance(score_value, (int, float)):
                                    # BFCL returns percentages (0-100), normalize to decimals (0-1)
                                    normalized_value = score_value / 100.0 if score_value > 1 else score_value
                                    metrics[score_name] = normalized_value
                                    # Use non_live_overall_acc as primary score (non-executable tests)
                                    if "non_live_overall_acc" in score_name:
                                        overall_score = normalized_value
                                    elif "overall_acc" in score_name and overall_score is None:
                                        overall_score = normalized_value
        return overall_score, metrics
    
    # Parse individual result with direct "scores" key
    if "scores" in data:
        for score_name, score_value in data["scores"].items():
            if isinstance(score_value, (int, float)):
                # BFCL returns percentages (0-100), normalize to decimals (0-1)
                normalized_value = score_value / 100.0 if score_value > 1 else score_value
                metrics[score_name] = normalized_value
                if "non_live_overall_acc" in score_name:
                    overall_score = normalized_value
                elif "overall_acc" in score_name and overall_score is None:
                    overall_score = normalized_value
        return overall_score, metrics
    
    # Parse individual result with "metrics" key
    if "metrics" in data:
        for metric_name, metric_value in data["metrics"].items():
            if isinstance(metric_value, dict) and "value" in metric_value:
                value = metric_value["value"]
            elif isinstance(metric_value, (int, float)):
                value = metric_value
            else:
                continue
            
            key = metric_name.lower().replace(" ", "_")
            metrics[key] = value
            
            # Look for overall accuracy
            if "overall" in key and "acc" in key:
                overall_score = value
            elif "accuracy" in key and overall_score is None:
                overall_score = value
    
    # Check for task-level metrics
    if "tasks" in data:
        for task_name, task_data in data["tasks"].items():
            if isinstance(task_data, dict) and "metrics" in task_data:
                for metric_name, metric_value in task_data["metrics"].items():
                    if isinstance(metric_value, dict):
                        if "scores" in metric_value:
                            for score_name, score_data in metric_value["scores"].items():
                                if "value" in score_data:
                                    key = f"{task_name}_{metric_name}_{score_name}".lower().replace(" ", "_")
                                    metrics[key] = score_data["value"]
                                    if "overall" in key and "acc" in key:
                                        overall_score = score_data["value"]
                        elif "value" in metric_value:
                            key = f"{task_name}_{metric_name}".lower().replace(" ", "_")
                            metrics[key] = metric_value["value"]
    
    # Calculate average if no overall score
    if overall_score is None and metrics:
        numeric_scores = [v for v in metrics.values() if isinstance(v, (int, float))]
        if numeric_scores:
            overall_score = sum(numeric_scores) / len(numeric_scores)
    
    return overall_score, metrics


def _wait_for_job_completion(
    job_id: str,
    env: dict,
    timeout: int,
) -> tuple[bool, str]:
    """Wait for NeMo Evaluator job to complete.
    
    Args:
        job_id: Job ID to poll
        env: Environment variables for the command
        timeout: Maximum time to wait in seconds
        
    Returns:
        Tuple of (success, final_status_output)
    """
    max_attempts = min(JOB_MAX_POLL_ATTEMPTS, timeout // JOB_POLL_INTERVAL_SECONDS)
    
    for attempt in range(max_attempts):
        try:
            result = run_subprocess(
                ["nemo-evaluator-launcher", "status", job_id],
                env=env,
                timeout=30,
            )
            
            output = result.stdout.lower()
            
            # Check for completion states
            if "completed" in output or "succeeded" in output or "finished" in output:
                return True, result.stdout
            elif "failed" in output or "error" in output:
                return False, result.stdout
            elif "running" in output or "pending" in output:
                # Still in progress
                time.sleep(JOB_POLL_INTERVAL_SECONDS)
            else:
                # Unknown state, continue polling
                time.sleep(JOB_POLL_INTERVAL_SECONDS)
                
        except Exception as e:
            logger.warning(f"Error polling job status: {e}")
            time.sleep(JOB_POLL_INTERVAL_SECONDS)
    
    return False, "Job timed out waiting for completion"


def _parse_bfcl_results(output_dir: str) -> tuple[Optional[float], dict]:
    """Parse BFCL results from NeMo Evaluator output directory.
    
    Args:
        output_dir: Directory containing NeMo Evaluator output files
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    metrics = {}
    overall_score = None
    
    output_path = Path(output_dir)
    
    # Look for results JSON files in various locations
    # NeMo Evaluator creates:
    # - output_dir/<invocation_id>/processed_results.json (from export)
    # - output_dir/<timestamp>-<invocation_id>/<task_name>/artifacts/results.yml
    result_files = (
        list(output_path.glob("**/processed_results.json")) +  # Exported results
        list(output_path.glob("**/results*.json")) +
        list(output_path.glob("**/output*.json")) +
        list(output_path.glob("**/evaluation_results.json")) +
        list(output_path.glob("**/*_results.json"))
    )
    
    # Prioritize processed_results.json as it has the clean format (sort True before False)
    result_files = sorted(result_files, key=lambda f: "processed" not in str(f.name))
    
    for result_file in result_files:
        try:
            with open(result_file) as f:
                data = json.load(f)
            
            # Use unified parsing function that handles all formats
            score, file_metrics = _parse_export_json(data)
            
            if file_metrics:
                metrics.update(file_metrics)
                if score is not None:
                    overall_score = score
                # Return early if we found good results
                if metrics and overall_score is not None:
                    return overall_score, metrics
                            
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse result file {result_file}: {e}")
            continue
    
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
) -> BenchmarkResult:
    """Run BFCL benchmark using NeMo Evaluator.
    
    Args:
        config: Benchmark configuration
        test_categories: Specific test categories to run (None = all)
        is_baseline: Whether to run against the baseline endpoint
        smoke_test: If True, run only a minimal subset for quick validation
        bfcl_version: BFCL version to use (bfclv2, bfclv2_ast, bfclv3, bfclv3_ast)
        
    Returns:
        BenchmarkResult with score and metrics
    """
    if not check_nemo_evaluator_installed():
        return BenchmarkResult(
            benchmark=BenchmarkType.BFCL,
            model=config.model,
            is_baseline=is_baseline,
            error="nemo-evaluator-launcher not installed. Run: uv pip install nemo-evaluator-launcher",
        )
    
    if bfcl_version not in SUPPORTED_BFCL_VERSIONS:
        return BenchmarkResult(
            benchmark=BenchmarkType.BFCL,
            model=config.model,
            is_baseline=is_baseline,
            error=f"Unsupported BFCL version: {bfcl_version}. Supported: {SUPPORTED_BFCL_VERSIONS}",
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
        categories = None  # Run all
    
    # Get endpoint URL based on mode
    api_base = config.baseline_url if is_baseline else config.endpoint_url
    
    # Get environment variables
    env = config.get_env_for_baseline() if is_baseline else config.get_env_for_endpoint()
    
    mode_str = "baseline" if is_baseline else "primary"
    logger.info(f"Running BFCL benchmark (endpoint={mode_str}, version={bfcl_version}, categories={categories})")
    
    try:
        with timed_execution() as timing:
            # Use persistent output directory in results folder
            output_dir = os.path.join(config.results_dir, f"bfcl_{bfcl_version}_{mode_str}")
            os.makedirs(output_dir, exist_ok=True)
            
            # Create a temp directory just for the config file
            with tempfile.TemporaryDirectory(prefix="bfcl_config_") as config_dir:
                # Generate BFCL configuration (basic config without overrides)
                bfcl_config = _generate_bfcl_config(
                    api_base=api_base,
                    model=config.model,
                    bfcl_version=bfcl_version,
                    output_dir=output_dir,
                )
                
                # Write config to file
                config_path = os.path.join(config_dir, "bfcl_config.yaml")
                with open(config_path, "w") as f:
                    yaml.dump(bfcl_config, f, default_flow_style=False)
                
                logger.debug(f"BFCL config written to {config_path}")
                logger.debug(f"Config contents: {json.dumps(bfcl_config, indent=2)}")
                
                # Build CLI overrides for categories, parallelism, etc.
                cli_overrides = _build_cli_overrides(
                    categories=categories,
                    parallelism=5,
                    limit_samples=5 if smoke_test else None,
                )
                
                # Run NeMo Evaluator with config and CLI overrides
                run_cmd = [
                    "nemo-evaluator-launcher", "run",
                    "--config", config_path,
                ] + cli_overrides
                
                logger.info(f"Running NeMo Evaluator: {' '.join(run_cmd)}")
                
                result = run_subprocess_with_progress(
                    run_cmd,
                    desc=f"BFCL {bfcl_version} ({mode_str})",
                    env=env,
                    timeout=config.timeout * 10,  # BFCL can be slow
                    parse_progress=_parse_nemo_progress,
                )
            
            # Extract invocation ID for result export
            # Try from stdout first, then from exec-db
            invocation_id = _extract_invocation_id(result.stdout)
            if not invocation_id:
                invocation_id = _get_latest_invocation_id()
                logger.debug(f"Got invocation ID from exec-db: {invocation_id}")
            
            # Try to export results using the invocation ID
            score, metrics = None, {}
            if invocation_id:
                logger.info(f"Exporting results for invocation: {invocation_id}")
                score, metrics = _export_and_parse_results(invocation_id, output_dir, env)
            
            # If export didn't work, try parsing from output directory
            if not metrics:
                logger.debug("Trying to parse results from output directory")
                score, metrics = _parse_bfcl_results(output_dir)
            
            # If still no results, try parsing stdout
            if not metrics:
                logger.debug("Trying to parse results from stdout")
                score, metrics = _parse_stdout_results(result.stdout)
        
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


def _parse_stdout_results(output: str) -> tuple[Optional[float], dict]:
    """Parse BFCL results from command stdout (fallback).
    
    Args:
        output: stdout from nemo-evaluator-launcher command
        
    Returns:
        Tuple of (overall_score, metrics_dict)
    """
    metrics = {}
    overall_score = None
    
    lines = output.strip().split("\n")
    
    for line in lines:
        line = line.strip()
        
        # Look for accuracy lines like "simple: 0.95" or "Accuracy: 95%"
        # or NeMo format "Overall Acc: 85.5"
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
    
    # If no overall score found, calculate average
    if overall_score is None and metrics:
        numeric_scores = [v for v in metrics.values() if isinstance(v, (int, float))]
        if numeric_scores:
            overall_score = sum(numeric_scores) / len(numeric_scores)
    
    return overall_score, metrics


def run_bfcl_comparison(
    config: BenchmarkConfig,
    test_categories: Optional[list[str]] = None,
    smoke_test: bool = False,
    bfcl_version: str = DEFAULT_BFCL_VERSION,
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run BFCL against primary endpoint and optionally compare with baseline.
    
    Args:
        config: Benchmark configuration
        test_categories: Specific test categories to run
        smoke_test: If True, run minimal subset
        bfcl_version: BFCL version to use (bfclv2, bfclv2_ast, bfclv3, bfclv3_ast)
        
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
        )
    
    return primary_result, baseline_result
