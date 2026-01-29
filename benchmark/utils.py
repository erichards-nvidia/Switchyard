"""Utility functions for benchmark runners."""

import json
import logging
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator, Optional
from urllib.parse import urlparse

import httpx

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType

logger = logging.getLogger(__name__)


def check_proxy_health(config: BenchmarkConfig, timeout: float = 5.0) -> bool:
    """Check if the proxy server is running and healthy.
    
    Args:
        config: Benchmark configuration with proxy URL
        timeout: Request timeout in seconds
        
    Returns:
        True if proxy is healthy, False otherwise
    """
    # Try the models endpoint as a health check
    health_url = f"{config.proxy_base_url}/v1/models"
    parsed = urlparse(health_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        logger.error(
            "Invalid proxy URL %s (expected http(s)://host[:port]).", config.proxy_url
        )
        return False
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(health_url)
            return response.status_code == 200
    except Exception as e:
        logger.debug(f"Proxy health check failed: {e}")
        return False


def wait_for_proxy(
    config: BenchmarkConfig,
    max_wait: float = 30.0,
    check_interval: float = 1.0
) -> bool:
    """Wait for the proxy server to become available.
    
    Args:
        config: Benchmark configuration with proxy URL
        max_wait: Maximum time to wait in seconds
        check_interval: Time between health checks
        
    Returns:
        True if proxy became available, False if timeout
    """
    start_time = time.time()
    while time.time() - start_time < max_wait:
        if check_proxy_health(config):
            logger.info(f"Proxy is ready at {config.proxy_url}")
            return True
        time.sleep(check_interval)
    
    logger.error(f"Proxy did not become available within {max_wait}s")
    return False


@contextmanager
def managed_proxy_server(
    config: BenchmarkConfig,
    script_path: str = "./run_proxy_openai.sh"
) -> Generator[subprocess.Popen, None, None]:
    """Context manager that starts and stops the proxy server.
    
    Args:
        config: Benchmark configuration
        script_path: Path to the proxy startup script
        
    Yields:
        The subprocess running the proxy server
        
    Example:
        with managed_proxy_server(config) as proc:
            run_benchmark(config)
    """
    logger.info(f"Starting proxy server from {script_path}")
    
    # Start the proxy server
    proc = subprocess.Popen(
        [script_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    try:
        # Wait for proxy to be ready
        if not wait_for_proxy(config):
            proc.terminate()
            raise RuntimeError("Failed to start proxy server")
        
        yield proc
    finally:
        logger.info("Stopping proxy server")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@contextmanager
def timed_execution() -> Generator[dict, None, None]:
    """Context manager that tracks execution time.
    
    Yields:
        A dict that will be populated with 'duration_seconds' after the block
        
    Example:
        with timed_execution() as timing:
            do_something()
        print(f"Took {timing['duration_seconds']}s")
    """
    timing = {}
    start_time = time.time()
    try:
        yield timing
    finally:
        timing["duration_seconds"] = time.time() - start_time


def save_result(result: BenchmarkResult, path: Path) -> None:
    """Save a benchmark result to a JSON file.
    
    Args:
        result: The benchmark result to save
        path: Path to save the result to
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    
    logger.info(f"Saved result to {path}")


def load_result(path: Path) -> Optional[BenchmarkResult]:
    """Load a benchmark result from a JSON file.
    
    Args:
        path: Path to the result file
        
    Returns:
        The loaded BenchmarkResult, or None if file doesn't exist
    """
    if not path.exists():
        return None
    
    with open(path) as f:
        data = json.load(f)
    
    return BenchmarkResult(
        benchmark=BenchmarkType(data["benchmark"]),
        model=data["model"],
        score=data.get("score"),
        metrics=data.get("metrics", {}),
        via_proxy=data.get("via_proxy", True),
        duration_seconds=data.get("duration_seconds"),
        error=data.get("error"),
    )


def compare_results(
    proxy_result: BenchmarkResult,
    baseline_result: BenchmarkResult
) -> dict:
    """Compare proxy and baseline benchmark results.
    
    Args:
        proxy_result: Result from running through the proxy
        baseline_result: Result from direct API access
        
    Returns:
        Comparison metrics including score delta and overhead
    """
    comparison = {
        "benchmark": proxy_result.benchmark.value,
        "model": proxy_result.model,
        "proxy_score": proxy_result.score,
        "baseline_score": baseline_result.score,
        "score_delta": None,
        "score_delta_percent": None,
        "proxy_duration": proxy_result.duration_seconds,
        "baseline_duration": baseline_result.duration_seconds,
        "overhead_seconds": None,
        "overhead_percent": None,
    }
    
    # Calculate score delta
    if proxy_result.score is not None and baseline_result.score is not None:
        comparison["score_delta"] = proxy_result.score - baseline_result.score
        if baseline_result.score != 0:
            comparison["score_delta_percent"] = (
                (proxy_result.score - baseline_result.score) / baseline_result.score * 100
            )
    
    # Calculate timing overhead
    if proxy_result.duration_seconds and baseline_result.duration_seconds:
        comparison["overhead_seconds"] = (
            proxy_result.duration_seconds - baseline_result.duration_seconds
        )
        if baseline_result.duration_seconds != 0:
            comparison["overhead_percent"] = (
                comparison["overhead_seconds"] / baseline_result.duration_seconds * 100
            )
    
    return comparison


def generate_report(
    results: list[BenchmarkResult],
    comparisons: Optional[list[dict]] = None,
    output_path: Optional[Path] = None
) -> str:
    """Generate a markdown report from benchmark results.
    
    Args:
        results: List of benchmark results
        comparisons: Optional list of proxy vs baseline comparisons
        output_path: Optional path to save the report
        
    Returns:
        The markdown report as a string
    """
    lines = [
        "# Benchmark Results",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Summary",
        "",
        "| Benchmark | Model | Score | Duration (s) | Status |",
        "|-----------|-------|-------|--------------|--------|",
    ]
    
    for result in results:
        status = "Pass" if result.success else f"Fail: {result.error}"
        score = f"{result.score:.2%}" if result.score is not None else "N/A"
        duration = (
            f"{result.duration_seconds:.1f}"
            if result.duration_seconds is not None
            else "N/A"
        )
        mode = "(proxy)" if result.via_proxy else "(baseline)"
        lines.append(
            f"| {result.benchmark.value} {mode} | {result.model} | {score} | {duration} | {status} |"
        )
    
    if comparisons:
        lines.extend([
            "",
            "## Proxy vs Baseline Comparison",
            "",
            "| Benchmark | Proxy Score | Baseline Score | Delta | Overhead |",
            "|-----------|-------------|----------------|-------|----------|",
        ])
        
        for comp in comparisons:
            proxy_score = (
                f"{comp['proxy_score']:.2%}"
                if comp.get("proxy_score") is not None
                else "N/A"
            )
            baseline_score = (
                f"{comp['baseline_score']:.2%}"
                if comp.get("baseline_score") is not None
                else "N/A"
            )
            delta = (
                f"{comp['score_delta_percent']:+.2f}%"
                if comp.get("score_delta_percent") is not None
                else "N/A"
            )
            overhead = (
                f"{comp['overhead_percent']:+.1f}%"
                if comp.get("overhead_percent") is not None
                else "N/A"
            )
            lines.append(
                f"| {comp['benchmark']} | {proxy_score} | {baseline_score} | {delta} | {overhead} |"
            )
    
    report = "\n".join(lines)
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(report)
        logger.info(f"Saved report to {output_path}")
    
    return report


def run_subprocess(
    cmd: list[str],
    env: Optional[dict] = None,
    timeout: Optional[float] = None,
    capture_output: bool = True
) -> subprocess.CompletedProcess:
    """Run a subprocess with proper error handling.
    
    Args:
        cmd: Command and arguments to run
        env: Environment variables
        timeout: Optional timeout in seconds
        capture_output: Whether to capture stdout/stderr
        
    Returns:
        CompletedProcess instance
        
    Raises:
        subprocess.CalledProcessError: If the command fails
        subprocess.TimeoutExpired: If timeout is exceeded
    """
    logger.debug(f"Running command: {' '.join(cmd)}")
    
    result = subprocess.run(
        cmd,
        env=env,
        timeout=timeout,
        capture_output=capture_output,
        text=True
    )
    
    if result.returncode != 0:
        logger.error(f"Command failed with return code {result.returncode}")
        if result.stderr:
            logger.error(f"stderr: {result.stderr}")
        result.check_returncode()
    
    return result
