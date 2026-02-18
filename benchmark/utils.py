"""Utility functions for benchmark runners."""

import json
import logging
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable, Generator, Optional
from urllib.parse import urlparse

import httpx

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.progress import SpinnerProgress, StreamingProgress

logger = logging.getLogger(__name__)


def check_endpoint_health(config: BenchmarkConfig, timeout: float = 5.0) -> bool:
    """Check if the endpoint is running and healthy.
    
    Args:
        config: Benchmark configuration with endpoint URL
        timeout: Request timeout in seconds
        
    Returns:
        True if endpoint is healthy, False otherwise
    """
    url = config.endpoint_url.rstrip("/")
    if not url.endswith("/v1"):
        health_url = f"{url}/v1/models"
    else:
        health_url = f"{url}/models"
    parsed = urlparse(health_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        logger.error(
            "Invalid endpoint URL %s (expected http(s)://host[:port]).", config.endpoint_url
        )
        return False
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(health_url)
            return response.status_code == 200
    except Exception as e:
        logger.debug(f"Endpoint health check failed: {e}")
        return False


def wait_for_endpoint(
    config: BenchmarkConfig,
    max_wait: float = 30.0,
    check_interval: float = 1.0
) -> bool:
    """Wait for the endpoint to become available.
    
    Args:
        config: Benchmark configuration with endpoint URL
        max_wait: Maximum time to wait in seconds
        check_interval: Time between health checks
        
    Returns:
        True if endpoint became available, False if timeout
    """
    start_time = time.time()
    while time.time() - start_time < max_wait:
        if check_endpoint_health(config):
            logger.info(f"Endpoint is ready at {config.endpoint_url}")
            return True
        time.sleep(check_interval)
    
    logger.error(f"Endpoint did not become available within {max_wait}s")
    return False


@contextmanager
def managed_server(
    config: BenchmarkConfig,
    script_path: str = "./run_server.sh"
) -> Generator[subprocess.Popen, None, None]:
    """Context manager that starts and stops a server.
    
    Args:
        config: Benchmark configuration
        script_path: Path to the server startup script
        
    Yields:
        The subprocess running the server
        
    Example:
        with managed_server(config, "./run_server.sh") as proc:
            run_benchmark(config)
    """
    logger.info(f"Starting server from {script_path}")
    
    # Start the server
    proc = subprocess.Popen(
        [script_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    try:
        # Wait for server to be ready
        if not wait_for_endpoint(config):
            proc.terminate()
            raise RuntimeError("Failed to start server")
        
        yield proc
    finally:
        logger.info("Stopping server")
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
    
    # Support both old 'via_proxy' and new 'is_baseline' formats
    is_baseline = data.get("is_baseline")
    if is_baseline is None:
        # Legacy format: via_proxy=True means primary (not baseline)
        is_baseline = not data.get("via_proxy", True)
    
    return BenchmarkResult(
        benchmark=BenchmarkType(data["benchmark"]),
        model=data["model"],
        score=data.get("score"),
        metrics=data.get("metrics", {}),
        is_baseline=is_baseline,
        duration_seconds=data.get("duration_seconds"),
        error=data.get("error"),
    )


def compare_results(
    primary_result: BenchmarkResult,
    baseline_result: BenchmarkResult
) -> dict:
    """Compare primary and baseline benchmark results.
    
    Args:
        primary_result: Result from running against the primary endpoint
        baseline_result: Result from baseline API access
        
    Returns:
        Comparison metrics including score delta and overhead
    """
    comparison = {
        "benchmark": primary_result.benchmark.value,
        "model": primary_result.model,
        "primary_score": primary_result.score,
        "baseline_score": baseline_result.score,
        "score_delta": None,
        "score_delta_percent": None,
        "primary_duration": primary_result.duration_seconds,
        "baseline_duration": baseline_result.duration_seconds,
        "overhead_seconds": None,
        "overhead_percent": None,
    }
    
    # Calculate score delta
    if primary_result.score is not None and baseline_result.score is not None:
        comparison["score_delta"] = primary_result.score - baseline_result.score
        if baseline_result.score != 0:
            comparison["score_delta_percent"] = (
                (primary_result.score - baseline_result.score) / baseline_result.score * 100
            )
    
    # Calculate timing overhead
    if primary_result.duration_seconds and baseline_result.duration_seconds:
        comparison["overhead_seconds"] = (
            primary_result.duration_seconds - baseline_result.duration_seconds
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
        comparisons: Optional list of primary vs baseline comparisons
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
        mode = "(baseline)" if result.is_baseline else "(primary)"
        lines.append(
            f"| {result.benchmark.value} {mode} | {result.model} | {score} | {duration} | {status} |"
        )
    
    if comparisons:
        lines.extend([
            "",
            "## Primary vs Baseline Comparison",
            "",
            "| Benchmark | Primary Score | Baseline Score | Delta | Overhead |",
            "|-----------|---------------|----------------|-------|----------|",
        ])
        
        for comp in comparisons:
            primary_score = (
                f"{comp['primary_score']:.2%}"
                if comp.get("primary_score") is not None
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
                f"| {comp['benchmark']} | {primary_score} | {baseline_score} | {delta} | {overhead} |"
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


def run_subprocess_with_progress(
    cmd: list[str],
    desc: str,
    env: Optional[dict] = None,
    timeout: Optional[float] = None,
    parse_progress: Optional[Callable[[str], Optional[tuple]]] = None,
) -> subprocess.CompletedProcess:
    """Run a subprocess with streaming output and progress display.
    
    Streams stdout in real-time while showing a spinner or progress bar.
    Useful for long-running benchmark tools like sweagent, inspect, etc.
    
    Args:
        cmd: Command and arguments to run
        desc: Description to show in the progress display
        env: Environment variables
        timeout: Optional timeout in seconds
        parse_progress: Optional function to parse progress from output lines.
                       Should return (current, total, status) tuple or None.
                       If it returns a total, switches from spinner to progress bar.
        
    Returns:
        CompletedProcess-like object with stdout and returncode
        
    Raises:
        subprocess.CalledProcessError: If the command fails
        subprocess.TimeoutExpired: If timeout is exceeded
        
    Example:
        def parse_sweagent(line):
            # Parse lines like "Processing instance 5/10"
            match = re.search(r"instance (\d+)/(\d+)", line)
            if match:
                return int(match.group(1)), int(match.group(2)), line.strip()
            return None
            
        result = run_subprocess_with_progress(
            ["sweagent", "run-batch", ...],
            desc="SWE-agent",
            parse_progress=parse_sweagent,
        )
    """
    import select
    import sys
    
    logger.debug(f"Running command with progress: {' '.join(cmd)}")
    
    # Start the subprocess with pipes for stdout/stderr
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # Merge stderr into stdout
        text=True,
        bufsize=1,  # Line buffered
    )
    
    stdout_lines: list[str] = []
    progress = StreamingProgress(desc, parse_progress)
    progress.start()
    
    try:
        start_time = time.time()
        
        while True:
            # Check for timeout
            if timeout and (time.time() - start_time) > timeout:
                proc.kill()
                progress.stop("Timeout!")
                raise subprocess.TimeoutExpired(cmd, timeout)
            
            # Read available output
            if proc.stdout:
                line = proc.stdout.readline()
                if line:
                    stdout_lines.append(line.rstrip("\n"))
                    progress.feed(line.rstrip("\n"))
                elif proc.poll() is not None:
                    # Process finished and no more output
                    break
            else:
                break
        
        # Get any remaining output
        if proc.stdout:
            remaining = proc.stdout.read()
            if remaining:
                for line in remaining.strip().split("\n"):
                    if line:
                        stdout_lines.append(line)
                        progress.feed(line)
        
        returncode = proc.wait()
        
        # Determine final message
        elapsed = time.time() - start_time
        if returncode == 0:
            final_msg = f"Done in {elapsed:.1f}s"
        else:
            final_msg = f"Failed (exit code {returncode})"
        
        progress.stop(final_msg)
        
        # Create a CompletedProcess-like result
        result = subprocess.CompletedProcess(
            args=cmd,
            returncode=returncode,
            stdout="\n".join(stdout_lines),
            stderr="",  # Already merged into stdout
        )
        
        if returncode != 0:
            logger.error(f"Command failed with return code {returncode}")
            # Display captured output to help diagnose the failure
            if stdout_lines:
                # Look for error messages in the output (last 20 lines typically contain the error)
                error_lines = stdout_lines[-20:]
                # Filter to find actual error messages (not just UI formatting)
                meaningful_lines = [
                    line for line in error_lines 
                    if line.strip() and not line.strip().startswith(('│', '╰', '╭', '├'))
                ]
                if meaningful_lines:
                    logger.error("Command output:")
                    for line in meaningful_lines[-10:]:
                        logger.error(f"  {line}")
            result.check_returncode()
        
        return result
        
    except Exception:
        proc.kill()
        progress.stop("Error!")
        raise
