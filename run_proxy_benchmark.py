#!/usr/bin/env python3
"""Run benchmarks through the nemo-switchyard proxy.

This script:
1. Configures the proxy with a backend API endpoint and model
2. Starts the proxy server
3. Waits for it to be healthy
4. Runs the selected benchmark(s)
5. Cleans up on exit

Usage:
    # Run HLE benchmark through the plain OpenAI proxy
    uv run python run_proxy_benchmark.py --benchmark hle --model gpt-4o

    # Run BFCL benchmark with smoke test
    uv run python run_proxy_benchmark.py --benchmark bfcl --smoke-test

    # Run all benchmarks
    uv run python run_proxy_benchmark.py --benchmark all --model gpt-4o

    # With custom API endpoint
    uv run python run_proxy_benchmark.py --benchmark gaia \
        --api-base https://api.openai.com/v1 --model gpt-4o

    # Run TerminalBench through the RouteLLM router
    uv run python run_proxy_benchmark.py --benchmark terminalbench2 --recipe routellm \
        --strong-model gpt-4o --weak-model gpt-4o-mini --threshold 0.3

    # Router smoke test
    uv run python run_proxy_benchmark.py --benchmark terminalbench2 --recipe routellm \
        --strong-model gpt-4o --weak-model gpt-4o-mini --smoke-test

    # SWE-bench subset (see docs/swe_bench_testing.md)
    uv run python run_proxy_benchmark.py --benchmark swebench --n-tasks 10
    uv run python run_proxy_benchmark.py --benchmark swebench --smoke-test
"""

import argparse
import atexit
import getpass
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import requests

REPO_ROOT = Path(__file__).parent
LOG_DIR = REPO_ROOT / "tmp" / "logs"


def _log_path(prefix: str, port: int) -> Path:
    """Build a user-scoped log path inside the repo-local tmp/logs/ directory."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    username = getpass.getuser()
    return LOG_DIR / f"{prefix}_{port}_{username}.log"

# ANSI color codes for terminal output
class Colors:
    RED = "\033[0;31m"
    GREEN = "\033[0;32m"
    YELLOW = "\033[1;33m"
    BLUE = "\033[0;34m"
    NC = "\033[0m"  # No Color


def colored(text: str, color: str) -> str:
    """Wrap text in ANSI color codes."""
    return f"{color}{text}{Colors.NC}"


class ProxyManager:
    """Manages the proxy server lifecycle."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4000,
        router_mode: bool = False,
        strong_model: str = "gpt-4o",
        weak_model: str = "gpt-4o-mini",
        router_type: str = "bert",
        threshold: float = 0.3,
        router_api_base: Optional[str] = None,
        max_context_tokens: int = 0,
    ):
        self.host = host
        self.port = port
        self.router_mode = router_mode
        self.strong_model = strong_model
        self.weak_model = weak_model
        self.router_type = router_type
        self.threshold = threshold
        self.router_api_base = router_api_base
        self.max_context_tokens = max_context_tokens
        self.process: Optional[subprocess.Popen] = None
        self._registered_cleanup = False
        self._log_file = None

    @property
    def url(self) -> str:
        """Get the proxy base URL."""
        return f"http://{self.host}:{self.port}/v1"

    @property
    def health_url(self) -> str:
        """Get the proxy health check URL."""
        return f"http://{self.host}:{self.port}/health"

    def start(self, verbose: bool = False) -> bool:
        """Start the proxy server.

        Args:
            verbose: If True, show proxy output directly in terminal.

        Returns:
            True if started successfully, False otherwise.
        """
        if self.process is not None:
            print(colored("Proxy is already running.", Colors.YELLOW))
            return True

        mode_label = "router" if self.router_mode else "proxy"
        print(colored(
            f"Starting {mode_label} server on {self.host}:{self.port}...", Colors.GREEN
        ))

        try:
            # Run the server module directly to use local code (not installed package)
            # This ensures any local changes are picked up
            if self.router_mode:
                cmd = [
                    sys.executable, "-m", "nemo_switchyard.server.run_router_server",
                    "--host", self.host, "--port", str(self.port),
                    "--strong-model", self.strong_model,
                    "--weak-model", self.weak_model,
                    "--router-type", self.router_type,
                    "--threshold", str(self.threshold),
                ]
                if self.router_api_base:
                    cmd.extend(["--api-base", self.router_api_base])
                if self.max_context_tokens > 0:
                    cmd.extend(["--max-context-tokens", str(self.max_context_tokens)])
            else:
                cmd = [
                    sys.executable, "-m", "nemo_switchyard.server.run_openai_server",
                    "--host", self.host, "--port", str(self.port),
                ]
            
            # In verbose mode, let proxy output go to terminal
            # Otherwise, capture to a log file for debugging
            if verbose:
                self.process = subprocess.Popen(cmd)
            else:
                # Redirect to log file so we can show errors if health check fails
                self._log_path = _log_path("proxy", self.port)
                self._log_file = open(self._log_path, "w")
                self.process = subprocess.Popen(
                    cmd,
                    stdout=self._log_file,
                    stderr=subprocess.STDOUT,
                )
        except FileNotFoundError:
            print(colored("Error: Could not start proxy server.", Colors.RED))
            print("Make sure the nemo_switchyard package is available.")
            return False
        except Exception as e:
            print(colored(f"Error starting proxy: {e}", Colors.RED))
            return False

        # Give it a moment to start
        time.sleep(1)

        # Check if process is still running
        if self.process.poll() is not None:
            print(colored("Error: Proxy server failed to start.", Colors.RED))
            self._show_proxy_log()
            self.process = None
            return False

        # Register cleanup handler
        if not self._registered_cleanup:
            atexit.register(self.stop)
            self._registered_cleanup = True

        return True

    def _show_proxy_log(self, lines: int = 50) -> None:
        """Show recent proxy log output for debugging."""
        log_path = getattr(self, "_log_path", None)
        if not log_path:
            return
        try:
            with open(log_path, "r") as f:
                content = f.read()
                if content:
                    print(colored("Proxy output:", Colors.YELLOW))
                    # Show last N lines
                    log_lines = content.strip().split("\n")
                    for line in log_lines[-lines:]:
                        print(f"  {line}")
        except FileNotFoundError:
            pass

    def wait_for_healthy(self, timeout: int = 30) -> bool:
        """Wait for the proxy to become healthy.

        Args:
            timeout: Maximum time to wait in seconds.

        Returns:
            True if healthy, False if timeout.
        """
        print("Waiting for proxy to be ready", end="", flush=True)
        start_time = time.time()

        while time.time() - start_time < timeout:
            # Check if proxy process died
            if self.process and self.process.poll() is not None:
                print()  # New line after dots
                print(colored("Error: Proxy process exited unexpectedly.", Colors.RED))
                self._show_proxy_log()
                return False

            try:
                response = requests.get(self.health_url, timeout=2)
                if response.status_code == 200:
                    print()  # New line after dots
                    return True
            except requests.RequestException:
                pass

            print(".", end="", flush=True)
            time.sleep(1)

        print()  # New line after dots
        print(colored("Timeout waiting for proxy to become healthy.", Colors.RED))
        self._show_proxy_log()
        return False

    def stop(self) -> None:
        """Stop the proxy server."""
        if self.process is None:
            return

        print(colored(f"Stopping proxy server (PID: {self.process.pid})...", Colors.YELLOW))

        # Try graceful shutdown first
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # Force kill if graceful shutdown fails
            print(colored("Force killing proxy...", Colors.YELLOW))
            self.process.kill()
            self.process.wait()

        self.process = None

        # Close log file if open
        if self._log_file:
            self._log_file.close()
            self._log_file = None

        print(colored("Proxy stopped.", Colors.GREEN))


def run_benchmark(
    benchmark: str,
    model: str,
    endpoint_url: str,
    smoke_test: bool = False,
    results_dir: Optional[str] = None,
    n_concurrent: Optional[int] = None,
    registry_path: Optional[str] = None,
    agent_import_path: Optional[str] = None,
    jobs_dir: Optional[str] = None,
    n_tasks: Optional[int] = None,
    task_name: Optional[str] = None,
    verbose: bool = False,
    output_file: Optional[str] = None,
    json_output: bool = False,
) -> int:
    """Run a benchmark using the benchmark CLI.

    Args:
        benchmark: Benchmark name or 'all'.
        model: Model to use.
        endpoint_url: Endpoint URL (proxy URL).
        smoke_test: Run minimal samples.
        results_dir: Directory for results.
        n_concurrent: Number of concurrent Harbor trials.
        registry_path: Path to Harbor dataset registry.
        agent_import_path: Python import path for custom Harbor agent.
        jobs_dir: Directory for Harbor job output.
        n_tasks: Max number of tasks (swebench/terminalbench subset).
        task_name: Specific task name or glob (swebench/terminalbench).
        verbose: Enable verbose logging.
        output_file: Output file for report.
        json_output: Output as JSON.

    Returns:
        Exit code from the benchmark.
    """
    cmd = [
        sys.executable, "-m", "benchmark.run_benchmarks",
        "--model", model,
        "--endpoint-url", endpoint_url,
        "--skip-health-check",
    ]

    if benchmark == "all":
        cmd.append("--all")
    else:
        cmd.extend(["--benchmark", benchmark])

    if smoke_test:
        cmd.append("--smoke-test")

    if results_dir:
        cmd.extend(["--results-dir", results_dir])

    if n_concurrent is not None:
        cmd.extend(["--n-concurrent", str(n_concurrent)])

    if registry_path:
        cmd.extend(["--registry-path", registry_path])

    if agent_import_path:
        cmd.extend(["--agent-import-path", agent_import_path])

    if jobs_dir:
        cmd.extend(["--jobs-dir", jobs_dir])

    if n_tasks is not None:
        cmd.extend(["--n-tasks", str(n_tasks)])

    if task_name:
        cmd.extend(["--task-name", task_name])

    if verbose:
        cmd.append("--verbose")

    if output_file:
        cmd.extend(["--output", output_file])

    if json_output:
        cmd.append("--json")

    print(colored(f"Running benchmark: {benchmark}", Colors.BLUE))
    print(f"Command: {' '.join(cmd)}")
    print()

    result = subprocess.run(cmd)
    return result.returncode


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run benchmarks through the nemo-switchyard proxy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Benchmark selection
    parser.add_argument(
        "--benchmark", "-b",
        type=str,
        required=True,
        choices=["bfcl", "hle", "gaia", "terminalbench", "terminalbench2", "swebench", "all"],
        help="Benchmark to run (or 'all' for all benchmarks)",
    )

    # API configuration
    parser.add_argument(
        "--api-base",
        type=str,
        default=os.environ.get("OPENAI_API_BASE", os.environ.get("OPENAI_BASE_URL", "")),
        help="Backend API endpoint (default: from OPENAI_API_BASE env)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="API key for backend (default: from OPENAI_API_KEY env)",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="gpt-4o",
        help="Model to use (default: gpt-4o)",
    )

    # Proxy configuration
    parser.add_argument(
        "--port",
        type=int,
        default=4000,
        help="Proxy port (default: 4000)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Proxy host (default: 127.0.0.1)",
    )

    # Recipe selection
    parser.add_argument(
        "--recipe",
        type=str,
        default="openai",
        choices=["openai", "routellm", "anthropic"],
        help="Switchyard recipe to use (default: openai). "
        "'routellm' routes requests between strong and weak models. "
        "'openai' is a plain OpenAI proxy. 'anthropic' is an Anthropic proxy.",
    )
    parser.add_argument(
        "--strong-model",
        type=str,
        default="gpt-4o",
        help="Strong (expensive) model for complex queries (default: gpt-4o). "
        "Only used with --router.",
    )
    parser.add_argument(
        "--weak-model",
        type=str,
        default="gpt-4o-mini",
        help="Weak (cheap) model for simple queries (default: gpt-4o-mini). "
        "Only used with --router.",
    )
    parser.add_argument(
        "--router-type",
        type=str,
        default="bert",
        choices=["bert", "causal_llm", "mf", "sw_ranking", "random"],
        help="Router algorithm (default: bert). Only used with --router.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Routing threshold 0.0-1.0 (default: 0.3). "
        "Lower = more traffic to strong model. Only used with --router.",
    )

    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=0,
        help="Maximum input token budget for context-window trimming. "
        "Falls back to MAX_CONTEXT_TOKENS env var. 0 = disabled (default). "
        "Only used with --router.",
    )

    # Benchmark options
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run minimal samples for quick validation",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./benchmark/results",
        help="Directory to store results (default: ./benchmark/results)",
    )

    # Harbor options
    parser.add_argument(
        "--n-concurrent",
        type=int,
        default=None,
        help="Number of concurrent Harbor trials (default: per-benchmark)",
    )
    parser.add_argument(
        "--registry-path",
        type=str,
        default=None,
        help="Path to Harbor dataset registry (default: benchmark/registry.json)",
    )
    parser.add_argument(
        "--agent-import-path",
        type=str,
        default=None,
        help="Python import path for the custom Harbor agent",
    )
    parser.add_argument(
        "--jobs-dir",
        type=str,
        default=None,
        help="Directory for Harbor job output (default: ./jobs)",
    )
    parser.add_argument(
        "--n-tasks",
        type=int,
        default=None,
        help="Run at most N tasks (for swebench/terminalbench subset runs)",
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default=None,
        help="Run a specific task by name or glob (for swebench/terminalbench)",
    )

    # Output options
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output file for report (default: print to stdout)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON instead of markdown",
    )

    args = parser.parse_args()

    # Validate API key
    if not args.api_key:
        print(colored("Error: API key is required.", Colors.RED))
        print("Set OPENAI_API_KEY environment variable or use --api-key option.")
        return 1

    is_router = args.recipe == "routellm"

    # In router mode, api-base is not required (RouteLLM Controller talks to
    # model APIs directly). In plain proxy mode, we need it.
    if not is_router:
        if not args.api_base:
            print(colored(
                "Warning: No API base URL specified. Using OpenAI default.", Colors.YELLOW
            ))
            args.api_base = "https://api.openai.com/v1"

    # Print configuration
    print("=" * 50)
    if is_router:
        print(colored("Router Benchmark Runner", Colors.GREEN))
        print("=" * 50)
        print(f"Benchmark:     {args.benchmark}")
        print(f"Recipe:        {args.recipe}")
        print(f"Strong Model:  {args.strong_model}")
        print(f"Weak Model:    {args.weak_model}")
        print(f"Router Type:   {args.router_type}")
        print(f"Threshold:     {args.threshold}")
        if args.api_base:
            print(f"API Base:      {args.api_base}")
        print(f"Server Port:   {args.port}")
        print(f"Smoke Test:    {'yes' if args.smoke_test else 'no'}")
    else:
        print(colored("Proxy Benchmark Runner", Colors.GREEN))
        print("=" * 50)
        print(f"Benchmark:   {args.benchmark}")
        print(f"API Base:    {args.api_base}")
        print(f"Model:       {args.model}")
        print(f"Proxy Port:  {args.port}")
        print(f"Smoke Test:  {'yes' if args.smoke_test else 'no'}")
    print("=" * 50)
    print()

    # Set environment variables for the proxy/router subprocess
    os.environ["OPENAI_API_KEY"] = args.api_key
    if not is_router:
        os.environ["OPENAI_API_BASE"] = args.api_base
        os.environ["OPENAI_BASE_URL"] = args.api_base
    os.environ["TARGET_MODEL"] = args.model

    # Create proxy manager
    router_api_base = args.api_base if is_router else None
    max_context_tokens = args.max_context_tokens or int(
        os.environ.get("MAX_CONTEXT_TOKENS", "0")
    )

    proxy = ProxyManager(
        host=args.host,
        port=args.port,
        router_mode=is_router,
        strong_model=args.strong_model,
        weak_model=args.weak_model,
        router_type=args.router_type,
        threshold=args.threshold,
        router_api_base=router_api_base,
        max_context_tokens=max_context_tokens,
    )

    # Set up signal handlers for graceful shutdown
    def signal_handler(signum, frame):
        print()
        print(colored("Received interrupt signal. Cleaning up...", Colors.YELLOW))
        proxy.stop()
        sys.exit(130)  # 128 + SIGINT

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start proxy
    if not proxy.start(verbose=args.verbose):
        return 1

    # Wait for proxy to be healthy
    # Router mode needs more time on first run (RouteLLM downloads BERT model ~100MB)
    health_timeout = 120 if is_router else 30
    if not proxy.wait_for_healthy(timeout=health_timeout):
        proxy.stop()
        return 1

    mode_label = "Router" if is_router else "Proxy"
    print(colored(f"{mode_label} is ready!", Colors.GREEN))
    print()

    # Run benchmark
    print("=" * 50)
    print(f"Running {args.benchmark.upper()} Benchmark")
    print("=" * 50)
    print()

    # In router mode, use the strong model name as the model parameter
    # (the router server overrides it, but tb/benchmarks need a valid model name)
    benchmark_model = args.strong_model if is_router else args.model

    exit_code = run_benchmark(
        benchmark=args.benchmark,
        model=benchmark_model,
        endpoint_url=proxy.url,
        smoke_test=args.smoke_test,
        results_dir=args.results_dir,
        n_concurrent=args.n_concurrent,
        registry_path=args.registry_path,
        agent_import_path=args.agent_import_path,
        jobs_dir=args.jobs_dir,
        n_tasks=args.n_tasks,
        task_name=args.task_name,
        verbose=args.verbose,
        output_file=args.output,
        json_output=args.json,
    )

    # Stop proxy
    proxy.stop()

    # Print summary
    print()
    print("=" * 50)
    if exit_code == 0:
        print(colored("Benchmark completed successfully!", Colors.GREEN))
    else:
        print(colored(f"Benchmark failed with exit code: {exit_code}", Colors.RED))
    print("=" * 50)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
