#!/usr/bin/env python3
"""Start a RouteLLM router server for TerminalBench testing.

This script:
1. Checks that dependencies are available (Docker, API key)
2. Starts a RouteLLM router server on the given port
3. Waits for the server to become healthy
4. Prints the exact `tb run` command to copy-paste into another terminal
5. Blocks until Ctrl+C, then gracefully shuts down

Usage:
    # Start with defaults (reads secrets/secrets.json for API key)
    python run_routellm_server.py

    # Custom models and threshold
    python run_routellm_server.py \\
        --strong-model gpt-4o --weak-model gpt-4o-mini --threshold 0.5

    # Explicit port
    python run_routellm_server.py --port 4001

See docs/terminal_bench_testing.md for the full testing workflow.
"""

import argparse
import atexit
import getpass
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from nemo_switchyard.config.nemo_switchyard_routellm_strategy_config import RouteLLMConfigPreset

# Force unbuffered output so progress appears immediately.
os.environ["PYTHONUNBUFFERED"] = "1"
try:
    sys.stdout.reconfigure(line_buffering=False, write_through=True)
    sys.stderr.reconfigure(line_buffering=False, write_through=True)
except (AttributeError, TypeError):
    pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent
LOG_DIR = REPO_ROOT / "tmp" / "logs"

DEFAULT_PORT = 4000
DEFAULT_STRONG_MODEL = "openai/openai/openai/gpt-5.2"
DEFAULT_WEAK_MODEL = "openai/nvidia/nvidia/nemotron-3-super-preview"
DEFAULT_ROUTER_TYPE = "bert"
DEFAULT_THRESHOLD = 0.6
DEFAULT_DATASET = "terminal-bench-core==0.1.1"

ROUTER_SERVER_STARTUP_TIMEOUT = 120

SECRETS_FILE = REPO_ROOT / "secrets" / "secrets.json"


# ---------------------------------------------------------------------------
# Terminal formatting
# ---------------------------------------------------------------------------


class Colors:
    RED = "\033[0;31m"
    GREEN = "\033[0;32m"
    YELLOW = "\033[1;33m"
    BLUE = "\033[0;34m"
    CYAN = "\033[0;36m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    NC = "\033[0m"


def colored(text: str, color: str) -> str:
    return f"{color}{text}{Colors.NC}"


def step(msg: str) -> None:
    print(colored(f"\n>>> {msg}", Colors.CYAN), flush=True)


def info(msg: str) -> None:
    print(colored(f"  {msg}", Colors.DIM), flush=True)


def success(msg: str) -> None:
    print(colored(f"  + {msg}", Colors.GREEN), flush=True)


def error(msg: str) -> None:
    print(colored(f"  x {msg}", Colors.RED), flush=True)


def warn(msg: str) -> None:
    print(colored(f"  ! {msg}", Colors.YELLOW), flush=True)


def banner(title: str, items: list[tuple[str, str]]) -> None:
    width = 60
    print(flush=True)
    print(colored("=" * width, Colors.BOLD), flush=True)
    print(colored(f"  {title}", Colors.BOLD), flush=True)
    print(colored("=" * width, Colors.BOLD), flush=True)
    for label, value in items:
        print(f"  {label:<16} {value}", flush=True)
    print(colored("=" * width, Colors.BOLD), flush=True)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def _log_path(prefix: str, port: int) -> Path:
    """Build a user-scoped log path inside the repo-local tmp/logs/ directory."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LOG_DIR / f"{prefix}_{port}_{getpass.getuser()}.log"


def find_free_port() -> int:
    """Find a free port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        return s.getsockname()[1]


def kill_port_holder(port: int) -> None:
    """Kill any process listening on *port* (best-effort, macOS/Linux)."""
    try:
        result = subprocess.run(
            ["lsof", "-ti", f"tcp:{port}"],
            capture_output=True, text=True, timeout=5,
        )
        pids = result.stdout.strip().split()
        if not pids:
            return
        for pid in pids:
            pid = pid.strip()
            if not pid:
                continue
            warn(f"Port {port} in use by PID {pid} — killing it")
            os.kill(int(pid), signal.SIGKILL)
        time.sleep(0.5)
    except Exception as exc:
        warn(f"Could not clear port {port}: {exc}")


def load_secrets() -> dict:
    """Load secrets from secrets/secrets.json."""
    if SECRETS_FILE.exists():
        with open(SECRETS_FILE) as f:
            return json.load(f)
    return {}


def get_api_config() -> dict[str, Optional[str | int]]:
    """Get API configuration from env vars or secrets file.

    Priority:
    1. NVIDIA_API_KEY / NVIDIA_BASE_URL env vars
    2. secrets/secrets.json nvidia section
    3. OPENAI_API_KEY env var
    4. secrets/secrets.json first provider

    Also reads ``server.port`` from secrets.json when present.
    """
    secrets = load_secrets()

    nvidia_api_key = os.environ.get("NVIDIA_API_KEY")
    nvidia_base_url = os.environ.get("NVIDIA_BASE_URL")

    if not nvidia_api_key and secrets:
        nvidia_secrets = secrets.get("nvidia", {})
        nvidia_api_key = nvidia_secrets.get("api_key")
        nvidia_base_url = nvidia_base_url or nvidia_secrets.get("base_url")

    api_key = nvidia_api_key or os.environ.get("OPENAI_API_KEY")
    api_base = nvidia_base_url or os.environ.get("OPENAI_BASE_URL")

    if not api_key and secrets:
        first_provider = next(iter(secrets.values()), {})
        if isinstance(first_provider, dict):
            api_key = api_key or first_provider.get("api_key")
            api_base = api_base or first_provider.get("base_url")

    port: Optional[int] = None
    server_section = secrets.get("server", {})
    if isinstance(server_section, dict) and "port" in server_section:
        port = int(server_section["port"])

    return {"api_key": api_key, "api_base": api_base, "port": port}


def check_dependencies() -> list[str]:
    """Check required dependencies. Returns list of error messages."""
    errors = []

    if not shutil.which("docker"):
        errors.append("Docker not installed or not in PATH")
    else:
        try:
            subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=10,
                check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            errors.append("Docker daemon not running. Start Docker and try again")

    try:
        import routellm  # noqa: F401
    except ImportError:
        errors.append("routellm not installed. Run: pip install routellm")

    return errors


# ---------------------------------------------------------------------------
# Router Server
# ---------------------------------------------------------------------------


class RouterServer:
    """Manages the RouteLLM router server subprocess lifecycle."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        strong_model: str = DEFAULT_STRONG_MODEL,
        weak_model: str = DEFAULT_WEAK_MODEL,
        router_type: str = DEFAULT_ROUTER_TYPE,
        threshold: float = DEFAULT_THRESHOLD,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        max_routing_tokens: int = 96,
        no_cache_for_benchmark: bool = False,
        embeddings_api_base: Optional[str] = None,
        embeddings_api_key: Optional[str] = None,
        embeddings_model: Optional[str] = None,
        max_context_tokens: int = 0,
        router_checkpoint: Optional[str] = None,
        strong_reasoning_policy: str | None = None,
        weak_reasoning_policy: str | None = None,
        strong_max_output_tokens: Optional[int] = None,
        weak_max_output_tokens: Optional[int] = None,
        router_config: Optional[str] = None,
    ):
        self.router_config = router_config
        self.host = host
        self.port = port or find_free_port()
        self.strong_model = strong_model
        self.weak_model = weak_model
        self.router_type = router_type
        self.threshold = threshold
        self.api_key = api_key
        self.api_base = api_base
        self.max_routing_tokens = max_routing_tokens
        self.no_cache_for_benchmark = no_cache_for_benchmark
        self.embeddings_api_base = embeddings_api_base
        self.embeddings_api_key = embeddings_api_key
        self.embeddings_model = embeddings_model
        self.router_checkpoint = router_checkpoint
        self.max_context_tokens = max_context_tokens
        self.strong_reasoning_policy = strong_reasoning_policy
        self.weak_reasoning_policy = weak_reasoning_policy
        self.strong_max_output_tokens = strong_max_output_tokens
        self.weak_max_output_tokens = weak_max_output_tokens
        self.process: Optional[subprocess.Popen] = None
        self._log_file = None
        self._log_path: Optional[Path] = None
        self._registered_cleanup = False

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def endpoint_url(self) -> str:
        return f"{self.base_url}/v1"

    def start(self) -> bool:
        """Start the router server subprocess. Returns True on success."""
        if self.process is not None:
            warn("Server is already running")
            return True

        kill_port_holder(self.port)

        step("Starting RouteLLM router server")
        info(f"Port:         {self.port}")
        info(f"Strong model: {self.strong_model}")
        info(f"Weak model:   {self.weak_model}")
        info(f"Router:       {self.router_type} (threshold={self.threshold})")
        if self.api_base:
            info(f"API base:     {self.api_base}")

        # Use the project venv Python so the subprocess has access to
        # routellm, nemo_switchyard, and the HuggingFace model cache.
        venv_python = REPO_ROOT / ".venv" / "bin" / "python"
        python_exe = str(venv_python) if venv_python.exists() else sys.executable
        if not venv_python.exists():
            warn(f"Venv not found at {venv_python}, falling back to {sys.executable}")

        info(f"Python:       {python_exe}")

        cmd = [
            python_exe, "-m", "nemo_switchyard.server.run_router_server",
            "--host", self.host,
            "--port", str(self.port),
            "--strong-model", self.strong_model,
            "--weak-model", self.weak_model,
            "--router-type", self.router_type,
            "--threshold", str(self.threshold),
            "--max-routing-tokens", str(self.max_routing_tokens),
        ]

        if self.router_checkpoint:
            cmd.extend(["--router-checkpoint", self.router_checkpoint])

        if self.router_config:
            cmd.extend(["--router-config", self.router_config])

        if self.no_cache_for_benchmark:
            cmd.append("--no-cache-for-benchmark")
        if self.max_context_tokens > 0:
            cmd.extend(["--max-context-tokens", str(self.max_context_tokens)])
        if self.strong_reasoning_policy:
            cmd.extend(["--strong-reasoning-policy", self.strong_reasoning_policy])
        if self.weak_reasoning_policy:
            cmd.extend(["--weak-reasoning-policy", self.weak_reasoning_policy])
        if self.strong_max_output_tokens is not None:
            cmd.extend(["--strong-max-output-tokens", str(self.strong_max_output_tokens)])
        if self.weak_max_output_tokens is not None:
            cmd.extend(["--weak-max-output-tokens", str(self.weak_max_output_tokens)])

        if self.api_key:
            cmd.extend(["--api-key", self.api_key])
        if self.api_base:
            cmd.extend(["--api-base", self.api_base])
        if self.embeddings_api_base:
            cmd.extend(["--embeddings-api-base", self.embeddings_api_base])
        if self.embeddings_api_key:
            cmd.extend(["--embeddings-api-key", self.embeddings_api_key])
        if self.embeddings_model:
            cmd.extend(["--embeddings-model", self.embeddings_model])

        try:
            self._log_path = _log_path("routellm_server", self.port)
            self._log_file = open(self._log_path, "w")
            info(f"Log file:     {self._log_path}")
            self.process = subprocess.Popen(
                cmd,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                cwd=str(REPO_ROOT),
            )
        except Exception as e:
            error(f"Failed to start server: {e}")
            return False

        time.sleep(1)
        if self.process.poll() is not None:
            error("Server process exited immediately")
            self._show_log()
            self.process = None
            return False

        if not self._registered_cleanup:
            atexit.register(self.stop)
            self._registered_cleanup = True

        info(f"Server process started (PID: {self.process.pid})")
        return True

    def wait_for_healthy(
        self, timeout: int = ROUTER_SERVER_STARTUP_TIMEOUT
    ) -> bool:
        """Wait for the server to accept connections. Returns True when ready."""
        step(f"Waiting for server to be ready (timeout: {timeout}s)")
        info("Note: First run downloads the BERT router model (~100MB)")

        start_time = time.time()
        last_progress_time = start_time
        attempt = 0

        sys.stdout.write("  ")
        sys.stdout.flush()

        while time.time() - start_time < timeout:
            attempt += 1
            elapsed = time.time() - start_time

            if self.process and self.process.poll() is not None:
                print(flush=True)
                error("Server process exited unexpectedly")
                self._show_log()
                return False

            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(1.0)
                    s.connect(("127.0.0.1", self.port))
                    print(flush=True)
                    success(f"Server ready after {elapsed:.1f}s (attempt {attempt})")
                    return True
            except (socket.timeout, ConnectionRefusedError, OSError):
                now = time.time()
                if now - last_progress_time >= 10.0:
                    sys.stdout.write(f" ({elapsed:.0f}s)")
                    sys.stdout.flush()
                    last_progress_time = now
                elif now - last_progress_time >= 2.0:
                    sys.stdout.write(".")
                    sys.stdout.flush()
                    last_progress_time = now
                time.sleep(0.5)

        print(flush=True)
        error(f"Server failed to start after {timeout}s ({attempt} attempts)")
        self._show_log()
        return False

    def _show_log(self, tail_lines: int = 30) -> None:
        log_path = getattr(self, "_log_path", None)
        if not log_path:
            return
        try:
            with open(log_path) as f:
                content = f.read()
                if content:
                    warn("Server log (last lines):")
                    for line in content.strip().split("\n")[-tail_lines:]:
                        print(f"    {line}", flush=True)
        except FileNotFoundError:
            pass

    def stop(self) -> None:
        """Stop the server gracefully, falling back to SIGKILL."""
        if self.process is None or self.process.poll() is not None:
            if self._log_file:
                self._log_file.close()
                self._log_file = None
            return

        step(f"Stopping router server (PID: {self.process.pid})")

        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            warn("Force killing server...")
            self.process.kill()
            self.process.wait()

        self.process = None

        if self._log_file:
            self._log_file.close()
            self._log_file = None

        success("Server stopped")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Start a RouteLLM router server for TerminalBench testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--router-config", type=str, default=None,
        choices=[p.value for p in RouteLLMConfigPreset],
        help="Named configuration preset. Individual flags override preset values.",
    )
    parser.add_argument(
        "--strong-model", type=str, default=DEFAULT_STRONG_MODEL,
        help=f"Strong model for complex queries (default: {DEFAULT_STRONG_MODEL})",
    )
    parser.add_argument(
        "--weak-model", type=str, default=DEFAULT_WEAK_MODEL,
        help=f"Weak model for simple queries (default: {DEFAULT_WEAK_MODEL})",
    )
    parser.add_argument(
        "--router-type", type=str, default=DEFAULT_ROUTER_TYPE,
        choices=["bert", "causal_llm", "mf", "sw_ranking", "random"],
        help=f"Router algorithm (default: {DEFAULT_ROUTER_TYPE})",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help=f"Routing threshold 0.0-1.0 (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--max-routing-tokens", type=int, default=96,
        help="Max tokens from tail of user prompt for routing classifier (default: 96, 0=off)",
    )
    parser.add_argument(
        "--port", type=int, default=None,
        help=f"Server port (default: {DEFAULT_PORT}, or server.port from secrets.json)",
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1",
        help="Server host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--api-key", type=str, default=None,
        help="API key (default: from NVIDIA_API_KEY, OPENAI_API_KEY, or secrets.json)",
    )
    parser.add_argument(
        "--api-base", type=str, default=None,
        help="API base URL (default: from NVIDIA_BASE_URL or secrets.json)",
    )
    parser.add_argument(
        "--no-cache-for-benchmark",
        action="store_true",
        default=False,
        help="Inject cache={no-cache: true} into every request to disable "
        "provider-side caching (useful for benchmarking).",
    )
    parser.add_argument(
        "--embeddings-api-base",
        type=str,
        default=None,
        help="Base URL for embeddings API (mf/sw_ranking routers)",
    )
    parser.add_argument(
        "--embeddings-api-key",
        type=str,
        default=None,
        help="API key for embeddings API (mf/sw_ranking routers)",
    )
    parser.add_argument(
        "--embeddings-model",
        type=str,
        default=None,
        help="Embedding model name for mf/sw_ranking routers",
    )
    parser.add_argument(
        "--router-checkpoint",
        type=str,
        default=None,
        help="HuggingFace checkpoint for the router model "
        "(default: routellm/bert_mmlu_augmented). "
        "See https://huggingface.co/routellm for available checkpoints.",
    )
    parser.add_argument(
        "--max-context-tokens", type=int, default=0,
        help="Maximum input token budget for context-window trimming. "
        "Falls back to MAX_CONTEXT_TOKENS env var. 0 = disabled (default).",
    )
    _policy_choices = [
        "passthrough", "strip", "force_high", "force_medium", "force_low",
    ]
    parser.add_argument(
        "--strong-reasoning-policy",
        choices=_policy_choices,
        default=None,
        help="Reasoning effort policy for the strong model "
        f"(choices: {', '.join(_policy_choices)}).",
    )
    parser.add_argument(
        "--weak-reasoning-policy",
        choices=_policy_choices,
        default=None,
        help="Reasoning effort policy for the weak model "
        f"(choices: {', '.join(_policy_choices)}).",
    )
    parser.add_argument(
        "--strong-max-output-tokens",
        type=int,
        default=None,
        help="Explicit max output tokens for the strong model. "
        "Overrides litellm registry and default_max_tokens fallback.",
    )
    parser.add_argument(
        "--weak-max-output-tokens",
        type=int,
        default=None,
        help="Explicit max output tokens for the weak model. "
        "Overrides litellm registry and default_max_tokens fallback.",
    )
    parser.add_argument(
        "--agent", type=str, default="terminus-2",
        choices=["terminus", "terminus-2"],
        help="Agent name shown in the copy-paste tb command (default: terminus-2)",
    )
    parser.add_argument(
        "--dataset", type=str, default=DEFAULT_DATASET,
        help=f"Dataset shown in the copy-paste tb command (default: {DEFAULT_DATASET})",
    )

    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    banner("RouteLLM Server", [
        ("Started", timestamp),
        ("Strong model", args.strong_model),
        ("Weak model", args.weak_model),
        ("Router", f"{args.router_type} (threshold={args.threshold})"),
    ])

    # --- Pre-flight checks ---
    step("Checking dependencies")
    dep_errors = check_dependencies()
    if dep_errors:
        for err in dep_errors:
            error(err)
        return 1
    success("All dependencies available (Docker, routellm)")

    # --- Resolve API credentials and port ---
    api_config = get_api_config()
    api_key = args.api_key or api_config["api_key"]
    api_base = args.api_base or api_config["api_base"]
    port = args.port or api_config.get("port") or DEFAULT_PORT

    if not api_key:
        warn(
            "No global API key found. Running in dual-endpoint mode — "
            "LiteLLM will resolve per-provider env vars "
            "(OPENAI_API_KEY, HOSTED_VLLM_API_KEY, etc.)"
        )
    else:
        key_display = f"{'*' * 8}...{api_key[-4:]}" if len(api_key) > 4 else "****"
        info(f"API key:  {key_display}")
    if api_base:
        info(f"API base: {api_base}")
    elif not api_key:
        info("API base: per-provider (from environment variables)")

    # --- Start server ---
    max_context_tokens = args.max_context_tokens or int(
        os.environ.get("MAX_CONTEXT_TOKENS", "0")
    )

    server = RouterServer(
        host=args.host,
        port=port,
        strong_model=args.strong_model,
        weak_model=args.weak_model,
        router_type=args.router_type,
        threshold=args.threshold,
        api_key=api_key,
        api_base=api_base,
        max_routing_tokens=args.max_routing_tokens,
        no_cache_for_benchmark=args.no_cache_for_benchmark,
        embeddings_api_base=args.embeddings_api_base,
        embeddings_api_key=args.embeddings_api_key,
        embeddings_model=args.embeddings_model,
        router_checkpoint=args.router_checkpoint,
        max_context_tokens=max_context_tokens,
        strong_reasoning_policy=args.strong_reasoning_policy,
        weak_reasoning_policy=args.weak_reasoning_policy,
        strong_max_output_tokens=args.strong_max_output_tokens,
        weak_max_output_tokens=args.weak_max_output_tokens,
        router_config=args.router_config,
    )

    def signal_handler(signum, frame):
        print(flush=True)
        warn(f"Received signal {signum}. Shutting down...")
        server.stop()
        sys.exit(130)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    if not server.start():
        return 1

    if not server.wait_for_healthy():
        server.stop()
        return 1

    # --- Print the tb command to copy-paste ---
    model_name = f"openai/{args.strong_model.removeprefix('openai/')}"
    tb_cmd = (
        f"OPENAI_BASE_URL={server.endpoint_url} "
        f"OPENAI_API_KEY=dummy "
        f"tb run "
        f"--dataset {args.dataset} "
        f"--agent {args.agent} "
        f"--model {model_name}"
    )
    tb_smoke_cmd = f"{tb_cmd} --task-id hello-world"

    print(flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(colored("  Server is ready!", Colors.GREEN), flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(flush=True)
    print("  Open another terminal and run one of:", flush=True)
    print(flush=True)
    print(colored("  Smoke test (single task, ~2 min):", Colors.BOLD), flush=True)
    print(f"    {tb_smoke_cmd}", flush=True)
    print(flush=True)
    print(colored("  Full TerminalBench run (~2-6 hours):", Colors.BOLD), flush=True)
    print(f"    {tb_cmd}", flush=True)
    print(flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(colored("  Press Ctrl+C to stop the server.", Colors.DIM), flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(flush=True)

    # --- Block until interrupted ---
    try:
        while True:
            # Check that the server process is still alive
            if server.process and server.process.poll() is not None:
                error("Server process exited unexpectedly")
                server._show_log()
                return 1
            time.sleep(2)
    except KeyboardInterrupt:
        pass

    server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
