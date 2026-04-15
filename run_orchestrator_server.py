#!/usr/bin/env python3
"""Start an OpenAI Agents orchestrator server for TerminalBench 2.0 testing.

Mirrors ``run_routellm_server.py``, but uses the ``orchestrator`` subcommand
instead of RouteLLM: a central orchestrator with strong/weak specialists as
agent-tools.

The server is launched as a subprocess via
``nemo_switchyard.server.run_orchestrator_server`` (which delegates to
``nemo-switchyard orchestrator``).  This script manages the subprocess
lifecycle, waits for health, and prints copy-paste commands.

Usage:
    python run_orchestrator_server.py

    python run_orchestrator_server.py \\
        --orchestrator-model openai/openai/gpt-5.2 \\
        --strong-model openai/openai/gpt-5.2 \\
        --weak-model nvidia/nvidia/nemotron-3-super-v3 \\
        --port 4001

Pair with ``run_terminal_bench_harbor_orchestration.sh``. See
``docs/openai_orchestrator_design_doc.md``.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

os.environ["PYTHONUNBUFFERED"] = "1"
try:
    sys.stdout.reconfigure(line_buffering=False, write_through=True)
    sys.stderr.reconfigure(line_buffering=False, write_through=True)
except (AttributeError, TypeError):
    pass

from run_routellm_server import (
    DEFAULT_PORT,
    ROUTER_SERVER_STARTUP_TIMEOUT,
    Colors,
    banner,
    colored,
    error,
    get_api_config,
    info,
    kill_port_holder,
    step,
    success,
    warn,
)

from nemo_switchyard.config.routellm import (
    ReasoningEffortPolicy,
)

REPO_ROOT = Path(__file__).parent

DEFAULT_ORCHESTRATOR_MODEL = os.environ.get(
    "ORCHESTRATOR_MODEL",
    "openai/openai/gpt-5.2",
)
DEFAULT_STRONG_MODEL = os.environ.get("ORCHESTRATOR_STRONG_MODEL", DEFAULT_ORCHESTRATOR_MODEL)
DEFAULT_WEAK_MODEL = os.environ.get(
    "ORCHESTRATOR_WEAK_MODEL",
    "nvidia/nvidia/nemotron-3-super-v3",
)
DEFAULT_DATASET = "terminal-bench@2.0"


def _log_path(prefix: str, port: int) -> Path:
    import getpass
    log_dir = REPO_ROOT / "tmp" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{prefix}_{port}_{getpass.getuser()}.log"


class OrchestratorServer:
    """Manages the orchestrator server subprocess lifecycle."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        orchestrator_model: str = DEFAULT_ORCHESTRATOR_MODEL,
        strong_model: str | None = None,
        weak_model: str | None = None,
        strong_description: str | None = None,
        weak_description: str | None = None,
        strong_reasoning_policy: str = "passthrough",
        weak_reasoning_policy: str = "strip",
        strong_max_output_tokens: int | None = None,
        weak_max_output_tokens: int | None = None,
        max_delegation_depth: int = 3,
        api_key: str | None = None,
        api_base: str | None = None,
    ):
        self.host = host
        self.port = port
        self.orchestrator_model = orchestrator_model
        self.strong_model = strong_model
        self.weak_model = weak_model
        self.strong_description = strong_description
        self.weak_description = weak_description
        self.strong_reasoning_policy = strong_reasoning_policy
        self.weak_reasoning_policy = weak_reasoning_policy
        self.strong_max_output_tokens = strong_max_output_tokens
        self.weak_max_output_tokens = weak_max_output_tokens
        self.max_delegation_depth = max_delegation_depth
        self.api_key = api_key
        self.api_base = api_base
        self.process: subprocess.Popen | None = None
        self._log_file = None
        self._log_path: Path | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def endpoint_url(self) -> str:
        return f"{self.base_url}/v1"

    def start(self) -> bool:
        if self.process is not None:
            warn("Server is already running")
            return True

        kill_port_holder(self.port)

        step("Starting orchestrator server")
        info(f"Port:               {self.port}")
        info(f"Orchestrator model: {self.orchestrator_model}")
        if self.strong_model:
            info(f"Strong model:       {self.strong_model}")
        if self.weak_model:
            info(f"Weak model:         {self.weak_model}")
        info(f"Delegation depth:   {self.max_delegation_depth}")
        if self.api_base:
            info(f"API base:           {self.api_base}")

        venv_python = REPO_ROOT / ".venv" / "bin" / "python"
        python_exe = str(venv_python) if venv_python.exists() else sys.executable
        if not venv_python.exists():
            warn(f"Venv not found at {venv_python}, falling back to {sys.executable}")
        info(f"Python:             {python_exe}")

        cmd = [
            python_exe, "-m", "nemo_switchyard.server.run_orchestrator_server",
            "--host", self.host,
            "--port", str(self.port),
            "--orchestrator-model", self.orchestrator_model,
            "--max-delegation-depth", str(self.max_delegation_depth),
        ]

        if self.strong_model:
            cmd.extend(["--strong-model", self.strong_model])
        if self.weak_model:
            cmd.extend(["--weak-model", self.weak_model])
        if self.strong_description:
            cmd.extend(["--strong-description", self.strong_description])
        if self.weak_description:
            cmd.extend(["--weak-description", self.weak_description])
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

        try:
            self._log_path = _log_path("orchestrator_server", self.port)
            self._log_file = open(self._log_path, "w")
            info(f"Log file:           {self._log_path}")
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

        info(f"Server process started (PID: {self.process.pid})")
        return True

    def wait_for_healthy(self, timeout: int = ROUTER_SERVER_STARTUP_TIMEOUT) -> bool:
        import socket

        step(f"Waiting for server to be ready (timeout: {timeout}s)")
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
        if not self._log_path:
            return
        try:
            with open(self._log_path) as f:
                content = f.read()
                if content:
                    warn("Server log (last lines):")
                    for line in content.strip().split("\n")[-tail_lines:]:
                        print(f"    {line}", flush=True)
        except FileNotFoundError:
            pass

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            if self._log_file:
                self._log_file.close()
                self._log_file = None
            return

        step(f"Stopping orchestrator server (PID: {self.process.pid})")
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Start an orchestrator proxy server for TerminalBench 2.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    from nemo_switchyard.config.orchestrator.recipes import OrchestratorRecipeFactory
    parser.add_argument(
        "--preset", type=str, default=None,
        choices=OrchestratorRecipeFactory.RECIPES,
        help="Named recipe preset. Overrides specialist/prompt defaults.",
    )
    parser.add_argument(
        "--orchestrator-model", type=str, default=DEFAULT_ORCHESTRATOR_MODEL,
        help=f"Model id for the central orchestrator agent (default: {DEFAULT_ORCHESTRATOR_MODEL})",
    )
    parser.add_argument(
        "--strong-model", type=str, default=DEFAULT_STRONG_MODEL,
        help="Specialist model id (strong)",
    )
    parser.add_argument(
        "--weak-model", type=str, default=DEFAULT_WEAK_MODEL,
        help=f"Weak specialist model id (default: {DEFAULT_WEAK_MODEL})",
    )
    parser.add_argument(
        "--strong-description", type=str,
        default=(
            "Expert-level model for complex tasks: multi-step debugging, "
            "architectural reasoning, intricate algorithms, hard system "
            "administration, and problems requiring deep analysis."
        ),
    )
    parser.add_argument(
        "--weak-description", type=str,
        default=(
            "Fast model for routine tasks: simple shell commands, "
            "file operations, boilerplate code, straightforward lookups, "
            "and quick factual answers."
        ),
    )
    parser.add_argument(
        "--strong-reasoning-policy",
        choices=[p.value for p in ReasoningEffortPolicy], default="passthrough",
    )
    parser.add_argument(
        "--weak-reasoning-policy",
        choices=[p.value for p in ReasoningEffortPolicy], default="strip",
    )
    parser.add_argument("--strong-max-output-tokens", type=int, default=None)
    parser.add_argument("--weak-max-output-tokens", type=int, default=None)
    parser.add_argument("--max-delegation-depth", type=int, default=3)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-base", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument(
        "--agent", type=str, default="terminus-2", choices=["terminus", "terminus-2"],
    )
    parser.add_argument("--harbor-model", type=str, default="openai/gpt-5.2")

    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    banner("Orchestrator Server (OpenAI Agents)", [
        ("Started", timestamp),
        ("Orchestrator", args.orchestrator_model),
        ("Strong tool", args.strong_model),
        ("Weak tool", args.weak_model),
        ("Delegation depth", str(args.max_delegation_depth)),
    ])

    api_config = get_api_config()
    api_key: Optional[str] = args.api_key or api_config["api_key"]
    api_base: Optional[str] = args.api_base or api_config["api_base"]
    port = args.port or api_config.get("port") or DEFAULT_PORT

    if not api_base:
        error(
            "No API base URL. Set --api-base, NVIDIA_BASE_URL, OPENAI_BASE_URL, "
            "or add base_url in secrets/secrets.json."
        )
        return 1
    if not api_key:
        warn(
            "No API key set — provider calls may fail. "
            "Use --api-key, NVIDIA_API_KEY, OPENAI_API_KEY, or secrets.json."
        )

    if api_key and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = api_key

    server = OrchestratorServer(
        host=args.host,
        port=port,
        orchestrator_model=args.orchestrator_model,
        strong_model=args.strong_model,
        weak_model=args.weak_model,
        strong_description=args.strong_description,
        weak_description=args.weak_description,
        strong_reasoning_policy=args.strong_reasoning_policy,
        weak_reasoning_policy=args.weak_reasoning_policy,
        strong_max_output_tokens=args.strong_max_output_tokens,
        weak_max_output_tokens=args.weak_max_output_tokens,
        max_delegation_depth=args.max_delegation_depth,
        api_key=api_key,
        api_base=api_base,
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

    endpoint_url = server.endpoint_url
    harbor_cmd = (
        f"OPENAI_BASE_URL={endpoint_url} "
        f"OPENAI_API_KEY=dummy "
        f"harbor run "
        f"--dataset {args.dataset} "
        f"--agent {args.agent} "
        f"--model {args.harbor_model}"
    )
    harbor_smoke = (
        f"OPENAI_BASE_URL={endpoint_url} "
        f"OPENAI_API_KEY=dummy "
        f"harbor run "
        f"--dataset hello-world@1.0 "
        f"--agent {args.agent} "
        f"--model {args.harbor_model}"
    )

    print(flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(colored("  Server is ready!", Colors.GREEN), flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(flush=True)
    print("  Open another terminal and run:", flush=True)
    print(flush=True)
    print(colored("  Orchestrated TerminalBench (wrapper script):", Colors.BOLD), flush=True)
    print(f"    ./run_terminal_bench_harbor_orchestration.sh --port {port}", flush=True)
    print(flush=True)
    print(colored("  Smoke test (hello-world, ~2 min):", Colors.BOLD), flush=True)
    print(f"    {harbor_smoke}", flush=True)
    print(flush=True)
    print(colored("  Full TerminalBench run (~2-6 hours):", Colors.BOLD), flush=True)
    print(f"    {harbor_cmd}", flush=True)
    print(flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(colored("  Press Ctrl+C to stop the server.", Colors.DIM), flush=True)
    print(colored("=" * 60, Colors.BOLD), flush=True)
    print(flush=True)

    try:
        while True:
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
