# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pytest fixtures for OpenCode proxy integration tests."""

import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from datetime import datetime
from pathlib import Path

import pytest

# Configure logging for test progress visibility
# This helps users understand what's happening during slow test runs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger("offline_tests")

# Path to secrets file (relative to repo root)
REPO_ROOT = Path(__file__).parent.parent.parent
SECRETS_FILE = REPO_ROOT / "secrets" / "secrets.json"

# Path to tmp directory for test data (persisted for inspection)
TMP_DIR = REPO_ROOT / "tmp"

# Path to mock MCP server
MOCK_MCP_SERVER_PATH = Path(__file__).parent / "mock_mcp_server.py"


def load_secrets() -> dict:
    """
    Load secrets from the secrets.json file.

    Returns:
        Dictionary with secrets, or empty dict if file doesn't exist.
    """
    if SECRETS_FILE.exists():
        with open(SECRETS_FILE) as f:
            return json.load(f)
    return {}


def get_nvidia_config() -> dict:
    """
    Get NVIDIA API configuration from environment variables or secrets file.

    Priority:
    1. Environment variables (NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL)
    2. Secrets file (secrets/secrets.json)

    Returns:
        Dictionary with api_key, base_url, and model.
        api_key will be None if not found in either source.
    """
    secrets = load_secrets()
    nvidia_secrets = secrets.get("nvidia", {})

    return {
        "api_key": os.environ.get("NVIDIA_API_KEY") or nvidia_secrets.get("api_key"),
        "base_url": os.environ.get("NVIDIA_BASE_URL")
            or nvidia_secrets.get("base_url")
            or "https://inference-api.nvidia.com/v1",
        "model": os.environ.get("NVIDIA_MODEL")
            or nvidia_secrets.get("model")
            or "openai/openai/gpt-5.2",
    }


def find_free_port() -> int:
    """Find a free port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        return s.getsockname()[1]


def wait_for_server(port: int, timeout: float = 30.0, server_name: str = "server") -> bool:
    """Wait for the server to be ready to accept connections."""
    start_time = time.time()
    last_log_time = start_time
    attempt = 0

    while time.time() - start_time < timeout:
        attempt += 1
        elapsed = time.time() - start_time
        try:
            # Just check if the port is accepting connections
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(1.0)
                s.connect(("127.0.0.1", port))
                logger.info(f"  {server_name} ready after {elapsed:.1f}s (attempt {attempt})")
                return True
        except (TimeoutError, ConnectionRefusedError, OSError):
            # Log progress every 5 seconds to show we're still waiting
            if time.time() - last_log_time >= 5.0:
                logger.info(f"  Still waiting for {server_name}... ({elapsed:.1f}s elapsed, attempt {attempt})")
                last_log_time = time.time()
            time.sleep(0.5)

    logger.warning(f"  {server_name} failed to start after {timeout:.1f}s ({attempt} attempts)")
    return False


# ---------------------------------------------------------------------------
# Shared HTTP retry + subprocess helpers
# ---------------------------------------------------------------------------
# These helpers were originally local to ``test_orchestrator_e2e.py``.
# They are promoted here so multiple integration-test files (e.g. the
# LangGraph orchestrator e2e tests) can share the same retry policy,
# rate-limit cadence, and subprocess teardown without copy-pasting.

HTTP_TIMEOUT = 120
HTTP_MAX_RETRIES = 3
HTTP_RETRY_BACKOFF = 10
SERVER_STARTUP_TIMEOUT = 120.0
RATE_LIMIT_DELAY_SECONDS = 5.0


def post_with_retry(
    url: str,
    json_body: dict,
    headers: dict | None = None,
    timeout: int = HTTP_TIMEOUT,
    max_retries: int = HTTP_MAX_RETRIES,
    backoff: int = HTTP_RETRY_BACKOFF,
):
    """Send a POST request with retry on 429 / 5xx / timeouts.

    Lives in ``conftest.py`` so every integration test file can reuse
    the same retry cadence.  Imported by both
    ``test_orchestrator_e2e.py`` and
    ``test_langgraph_orchestrator_e2e.py``.
    """
    import requests

    last_exc: Exception | None = None
    response = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(url, json=json_body, headers=headers, timeout=timeout)
            if response.status_code == 429 or response.status_code >= 500:
                logger.warning(
                    f"  [Retry] Attempt {attempt}/{max_retries}: "
                    f"HTTP {response.status_code}, retrying in {backoff}s..."
                )
                time.sleep(backoff)
                continue
            return response
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_exc = exc
            logger.warning(
                f"  [Retry] Attempt {attempt}/{max_retries}: "
                f"{type(exc).__name__}, retrying in {backoff}s..."
            )
            time.sleep(backoff)

    if last_exc is not None:
        raise last_exc
    return response


def stop_server_subprocess(proc: subprocess.Popen, kill_timeout: float = 5.0) -> None:
    """Gracefully terminate a subprocess, force-killing if it hangs."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=kill_timeout)
    except subprocess.TimeoutExpired:
        logger.warning("[Subprocess] Did not stop gracefully, killing...")
        proc.kill()
        proc.wait()


@pytest.fixture
def rate_limit_between_tests():
    """Opt-in rate-limit fixture.

    Usage::

        @pytest.fixture(autouse=True)
        def _rate_limit(rate_limit_between_tests):
            yield

    Sleeps ``RATE_LIMIT_DELAY_SECONDS`` AFTER each test to stay inside
    the NVIDIA inference-hub quota.  Kept opt-in so fast unit-style
    integration tests don't pay the cost.
    """
    yield
    logger.debug(f"  [RateLimit] Sleeping {RATE_LIMIT_DELAY_SECONDS}s between tests...")
    time.sleep(RATE_LIMIT_DELAY_SECONDS)


# Default port that matches OpenCode's configuration
DEFAULT_PROXY_PORT = 4000

# Default port for Claude Code proxy (Anthropic format)
DEFAULT_CLAUDE_PROXY_PORT = 8080

# Path to the streamable-HTTP MCP test server
MCP_HTTP_SERVER_PATH = Path(__file__).parent / "mcp_http_server.py"


@pytest.fixture(scope="module")
def mcp_http_server() -> Generator[dict, None, None]:
    """Boot a streamable-HTTP MCP test server on a free port.

    Yields ``{"url", "port", "process"}``.  The URL is ready to paste
    into an :class:`MCPServerSpec`::

        MCPServerSpec(
            name="test-tools",
            transport="streamable_http",
            url=mcp_http_server["url"],
        )

    Tools available on the server are ``calculate``, ``get_weather``,
    and ``echo`` (see ``mcp_http_server.py``).
    """
    port = find_free_port()
    env = os.environ.copy()
    env["MCP_HOST"] = "127.0.0.1"
    env["MCP_PORT"] = str(port)

    logger.info(f"[MCP-HTTP] Starting test MCP server on port {port}...")
    proc = subprocess.Popen(
        [sys.executable, str(MCP_HTTP_SERVER_PATH)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    server_ready = wait_for_server(port, timeout=15.0, server_name="MCP-HTTP")
    if not server_ready:
        proc.terminate()
        proc.wait()
        stdout = proc.stdout.read().decode() if proc.stdout else ""
        stderr = proc.stderr.read().decode() if proc.stderr else ""
        pytest.fail(
            f"MCP HTTP test server failed to start on port {port}.\n"
            f"stdout: {stdout[:1000]}\nstderr: {stderr[:1000]}"
        )

    url = f"http://127.0.0.1:{port}/mcp"
    logger.info(f"[MCP-HTTP] Ready at {url}")

    yield {"url": url, "port": port, "process": proc}

    logger.info("[MCP-HTTP] Shutting down test MCP server...")
    stop_server_subprocess(proc)
    logger.info("[MCP-HTTP] Test MCP server stopped")


@pytest.fixture(scope="module")
def module_test_root(request) -> Generator[Path, None, None]:
    """
    Create a module-level root directory for all test traces.

    Structure: tmp/rl_data_YYYYMMDD_HHMMSS/
    Each test will create its own subfolder within this root.

    This fixture is module-scoped so all tests in a module share the same root,
    making it easy to find all traces from a test run.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root_dir = TMP_DIR / f"rl_data_{timestamp}"
    root_dir.mkdir(parents=True, exist_ok=True)

    module_name = request.module.__name__.split(".")[-1]
    logger.info("")
    logger.info(f"[TestRoot] {'='*60}")
    logger.info(f"[TestRoot] Module: {module_name}")
    logger.info(f"[TestRoot] Root directory: {root_dir}")
    logger.info(f"[TestRoot] {'='*60}")

    yield root_dir

    # Cleanup: optionally delete generated trace files
    # By default, traces are KEPT for inspection
    # Set CLEANUP_TRACES=1 to delete them after tests
    if os.environ.get("CLEANUP_TRACES") == "1" and root_dir.exists():
        shutil.rmtree(root_dir)
        logger.info(f"[TestRoot] Cleaned up: {root_dir}")


@pytest.fixture(scope="module")
def module_proxy_server(request, module_test_root: Path) -> Generator[dict, None, None]:
    """
    Start a single proxy server shared across all tests in a module.

    This fixture starts ONE proxy server at the beginning of the test module
    and keeps it running until all tests in the module complete. This is
    significantly faster than starting a new server for each test.

    The RL data is logged to the module root directory. Each test's traces
    are distinguished by their timestamps in the filename.

    Configuration sources (in priority order):
    1. Environment variables: NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL
    2. Secrets file: secrets/secrets.json
    """
    # Get NVIDIA config from env vars or secrets file
    config = get_nvidia_config()
    api_key = config["api_key"]
    base_url = config["base_url"]
    model = config["model"]

    if not api_key:
        pytest.skip(
            "NVIDIA API key not found. Set NVIDIA_API_KEY environment variable "
            "or create secrets/secrets.json (copy from secrets/secrets.template.json)"
        )

    module_name = request.module.__name__.split(".")[-1]
    rl_dir = module_test_root
    port = DEFAULT_PROXY_PORT

    # Start the proxy server
    logger.info("")
    logger.info(f"[Proxy] {'='*60}")
    logger.info(f"[Proxy] Starting MODULE-SCOPED proxy for: {module_name}")
    logger.info(f"[Proxy] {'='*60}")
    logger.info(f"[Proxy] Starting proxy server on port {port}...")
    logger.info(f"[Proxy] RL data will be logged to: {rl_dir}")
    logger.info(f"[Proxy] Using model: {model}")

    # Use full path to the command in the venv
    opencode_cmd = REPO_ROOT / ".venv" / "bin" / "nemo-switchyard-opencode"

    # Get processor type from environment (default to pair for OpenCode trace format)
    # Note: session_id is now passed per-request via the proxy_x_session_id header
    processor_type = os.environ.get("PROCESSOR_TYPE", "pair")
    provider_id = os.environ.get("PROVIDER_ID", "openai")
    agent = os.environ.get("AGENT", "assistant")

    cmd = [
        str(opencode_cmd),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
        "--base-url", base_url,
        "--model", model,
        "--rl-log-dir", str(rl_dir),
        "--processor-type", processor_type,
        "--provider-id", provider_id,
        "--agent", agent,
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Wait for server to be ready
    logger.info("[Proxy] Waiting for server to be ready...")
    server_ready = wait_for_server(port, timeout=30.0, server_name="Proxy")
    if not server_ready:
        proc.terminate()
        proc.wait()
        stdout, stderr = proc.communicate()
        pytest.fail(
            f"Server failed to start within timeout.\n"
            f"stdout: {stdout.decode()}\n"
            f"stderr: {stderr.decode()}"
        )

    logger.info(f"[Proxy] Server ready at http://127.0.0.1:{port}")

    yield {
        "process": proc,
        "port": port,
        "rl_dir": rl_dir,
        "base_url": f"http://127.0.0.1:{port}",
        "model": model,
        "module_name": module_name,
    }

    # Cleanup: terminate the server
    logger.info(f"[Proxy] Shutting down module proxy for {module_name}...")
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        logger.warning("[Proxy] Server did not stop gracefully, killing...")
        proc.kill()
        proc.wait()
    logger.info("[Proxy] Module proxy stopped")


@pytest.fixture(scope="function")
def proxy_server(request, module_proxy_server: dict, module_test_root: Path) -> Generator[dict, None, None]:
    """
    Provide a proxy server for each test, reusing the module-scoped server.

    This fixture wraps the module-scoped proxy server and provides each test
    with its own RL data directory while sharing the same running server.

    This is MUCH faster than starting a new server for each test:
    - Old: 50 tests = 50 server startups (~2-5 seconds each) = 100-250s overhead
    - New: 50 tests = 1 server startup = ~2-5s overhead

    Directory structure:
        tmp/rl_data_YYYYMMDD_HHMMSS/           (module root, server logs here)
            └── TestClassName__test_name/      (per-test folder, for isolation)
                └── {timestamp}_trace_xxx.json (symlinked or copied if needed)
    """
    # Create test-specific subdirectory for trace organization
    test_name = request.node.name
    if request.node.cls:
        test_name = f"{request.node.cls.__name__}__{test_name}"
    test_name = test_name.replace("[", "_").replace("]", "_").replace("/", "_")

    # Log which test is running
    logger.info("")
    logger.info(f"[Test] {'='*60}")
    logger.info(f"[Test] Running: {test_name}")
    logger.info(f"[Test] {'='*60}")

    # Return the shared server info with test-specific metadata
    # Note: rl_dir points to module root where all traces are written
    yield {
        "process": module_proxy_server["process"],
        "port": module_proxy_server["port"],
        "rl_dir": module_proxy_server["rl_dir"],  # All traces go to module root
        "base_url": module_proxy_server["base_url"],
        "model": module_proxy_server["model"],
        "test_name": test_name,
    }

    logger.info(f"[Test] Completed: {test_name}")


# Path to the Python script wrapper
PYTHON_SCRIPT_PATH = REPO_ROOT / "run_switchyard_opencode.py"


@pytest.fixture(scope="function")
def proxy_server_python_script(request, module_test_root: Path) -> Generator[dict, None, None]:
    """
    Start a proxy server using the Python script wrapper (run_switchyard_opencode.py).

    This fixture is similar to proxy_server but uses the Python script instead of
    the CLI entry point, to verify the script wrapper works correctly.
    """
    # Get NVIDIA config from env vars or secrets file
    config = get_nvidia_config()
    api_key = config["api_key"]
    base_url = config["base_url"]
    model = config["model"]

    if not api_key:
        pytest.skip(
            "NVIDIA API key not found. Set NVIDIA_API_KEY environment variable "
            "or create secrets/secrets.json (copy from secrets/secrets.template.json)"
        )

    # Create test-specific subdirectory
    test_name = request.node.name
    if request.node.cls:
        test_name = f"{request.node.cls.__name__}__{test_name}"
    test_name = test_name.replace("[", "_").replace("]", "_").replace("/", "_")

    rl_dir = module_test_root / test_name
    rl_dir.mkdir(parents=True, exist_ok=True)
    port = DEFAULT_PROXY_PORT

    # Start the proxy server using Python script
    logger.info("")
    logger.info(f"[Proxy-Script] {'='*60}")
    logger.info(f"[Proxy-Script] Test: {test_name}")
    logger.info(f"[Proxy-Script] {'='*60}")
    logger.info(f"[Proxy-Script] Starting proxy server via Python script on port {port}...")
    logger.info(f"[Proxy-Script] Script path: {PYTHON_SCRIPT_PATH}")
    logger.info(f"[Proxy-Script] RL data will be logged to: {rl_dir}")
    logger.info(f"[Proxy-Script] Using model: {model}")

    # Use full path to python in the venv
    python_cmd = REPO_ROOT / ".venv" / "bin" / "python"

    proc = subprocess.Popen(
        [
            str(python_cmd),
            str(PYTHON_SCRIPT_PATH),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key", api_key,
            "--base-url", base_url,
            "--model", model,
            "--rl-log-dir", str(rl_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),  # Run from repo root
    )

    # Wait for server to be ready
    logger.info("[Proxy-Script] Waiting for server to be ready...")
    server_ready = wait_for_server(port, timeout=30.0, server_name="Proxy-Script")
    if not server_ready:
        proc.terminate()
        proc.wait()
        stdout, stderr = proc.communicate()
        if rl_dir.exists():
            shutil.rmtree(rl_dir)
        pytest.fail(
            f"Server (Python script) failed to start within timeout.\n"
            f"stdout: {stdout.decode()}\n"
            f"stderr: {stderr.decode()}"
        )

    logger.info(f"[Proxy-Script] Server ready at http://127.0.0.1:{port}")

    yield {
        "process": proc,
        "port": port,
        "rl_dir": rl_dir,
        "base_url": f"http://127.0.0.1:{port}",
        "model": model,
        "test_name": test_name,
        "launch_method": "python_script",
    }

    # Cleanup: terminate the server
    logger.info(f"[Proxy-Script] Shutting down server for {test_name}...")
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        logger.warning("[Proxy-Script] Server did not stop gracefully, killing...")
        proc.kill()
        proc.wait()
    logger.info("[Proxy-Script] Server stopped")


@pytest.fixture(scope="function")
def claude_proxy_server(request, module_test_root: Path) -> Generator[dict, None, None]:
    """
    Start a Claude Code proxy server (Anthropic format) for each individual test.

    This fixture:
    1. Creates a test-specific subdirectory for RL data logs
    2. Starts a fresh Anthropic proxy server on port 8080
    3. Waits for the server to be ready
    4. Yields server info to the test
    5. Shuts down the server after the test completes

    Configuration sources (in priority order):
    1. Environment variables: NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL
    2. Secrets file: secrets/secrets.json
    """
    # Get NVIDIA config from env vars or secrets file
    config = get_nvidia_config()
    api_key = config["api_key"]
    base_url = config["base_url"]
    model = config["model"]

    if not api_key:
        pytest.skip(
            "NVIDIA API key not found. Set NVIDIA_API_KEY environment variable "
            "or create secrets/secrets.json (copy from secrets/secrets.template.json)"
        )

    # Create test-specific subdirectory
    test_name = request.node.name
    if request.node.cls:
        test_name = f"{request.node.cls.__name__}__{test_name}"
    test_name = test_name.replace("[", "_").replace("]", "_").replace("/", "_")

    rl_dir = module_test_root / test_name
    rl_dir.mkdir(parents=True, exist_ok=True)
    port = DEFAULT_CLAUDE_PROXY_PORT

    # Start the Anthropic proxy server
    logger.info("")
    logger.info(f"[ClaudeProxy] {'='*60}")
    logger.info(f"[ClaudeProxy] Test: {test_name}")
    logger.info(f"[ClaudeProxy] {'='*60}")
    logger.info(f"[ClaudeProxy] Starting Anthropic proxy server on port {port}...")
    logger.info(f"[ClaudeProxy] RL data will be logged to: {rl_dir}")
    logger.info(f"[ClaudeProxy] Using model: {model}")

    # Set environment variables for the proxy
    # Note: run_anthropic_server.py uses OPENAI_BASE_URL (not OPENAI_API_BASE)
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = api_key
    env["OPENAI_BASE_URL"] = base_url

    # Use full path to the command in the venv
    anthropic_cmd = REPO_ROOT / ".venv" / "bin" / "nemo-switchyard-anthropic"

    # Get processor type from environment (default to pair for OpenCode trace format)
    # Note: session_id is now passed per-request via the proxy_x_session_id header
    processor_type = os.environ.get("PROCESSOR_TYPE", "pair")
    provider_id = os.environ.get("PROVIDER_ID", "openai")
    agent = os.environ.get("AGENT", "assistant")

    cmd = [
        str(anthropic_cmd),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model", model,  # Override model from Claude to target backend
        "--enable-rl-logging",
        "--rl-log-dir", str(rl_dir),
        "--processor-type", processor_type,
        "--provider-id", provider_id,
        "--agent", agent,
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    # Wait for server to be ready
    logger.info("[ClaudeProxy] Waiting for server to be ready...")
    server_ready = wait_for_server(port, timeout=30.0, server_name="ClaudeProxy")
    if not server_ready:
        proc.terminate()
        proc.wait()
        stdout, stderr = proc.communicate()
        if rl_dir.exists():
            shutil.rmtree(rl_dir)
        pytest.fail(
            f"Claude proxy server failed to start within timeout.\n"
            f"stdout: {stdout.decode()}\n"
            f"stderr: {stderr.decode()}"
        )

    logger.info(f"[ClaudeProxy] Server ready at http://127.0.0.1:{port}")

    yield {
        "process": proc,
        "port": port,
        "rl_dir": rl_dir,
        "base_url": f"http://127.0.0.1:{port}",
        "model": model,
        "test_name": test_name,
    }

    # Cleanup: terminate the server
    logger.info(f"[ClaudeProxy] Shutting down server for {test_name}...")
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        logger.warning("[ClaudeProxy] Server did not stop gracefully, killing...")
        proc.kill()
        proc.wait()
    logger.info("[ClaudeProxy] Server stopped")


def is_claude_cli_available() -> bool:
    """Check if Claude CLI is available in PATH."""
    try:
        result = subprocess.run(
            ["claude", "--version"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def run_claude_cli(
    prompt: str,
    port: int = DEFAULT_CLAUDE_PROXY_PORT,
    timeout: float = 120.0,
    max_turns: int = 3,
    output_format: str = "json",
    working_dir: Path | None = None,
) -> subprocess.CompletedProcess:
    """
    Run Claude Code CLI command against the Anthropic proxy.

    Args:
        prompt: The prompt to send
        port: The proxy server port
        timeout: Command timeout in seconds
        max_turns: Maximum agentic turns (default: 3 for faster tests)
        output_format: Output format (default: "json")
        working_dir: Optional working directory for Claude

    Returns:
        CompletedProcess with stdout, stderr, and return code
    """
    if not is_claude_cli_available():
        pytest.skip("Claude CLI not installed. Install with: npm install -g @anthropic-ai/claude-code")

    cmd = [
        "claude", "-p", prompt,
        "--dangerously-skip-permissions",
        "--output-format", output_format,
        "--max-turns", str(max_turns),
    ]

    # Set up environment
    env = os.environ.copy()
    env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{port}"
    env["ANTHROPIC_API_KEY"] = "test-key"  # Proxy doesn't validate this

    # Print progress for visibility
    prompt_preview = prompt[:50] + "..." if len(prompt) > 50 else prompt
    logger.info(f"  [Claude CLI] Running prompt: {prompt_preview}")
    logger.info(f"  [Claude CLI] Command: claude -p '...' --max-turns {max_turns}")
    logger.info(f"  [Claude CLI] Timeout: {timeout}s - waiting for API response...")

    start_time = time.time()

    # Use Popen for better progress monitoring on long-running commands
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=working_dir,
    )

    # Monitor progress while waiting for completion
    last_log_time = start_time
    while True:
        try:
            stdout, stderr = proc.communicate(timeout=5.0)
            elapsed = time.time() - start_time
            status = "OK" if proc.returncode == 0 else f"FAILED (code={proc.returncode})"
            logger.info(f"  [Claude CLI] {status} in {elapsed:.1f}s")
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=proc.returncode,
                stdout=stdout,
                stderr=stderr,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.time() - start_time
            if elapsed >= timeout:
                logger.warning(f"  [Claude CLI] Timeout after {elapsed:.1f}s, killing process...")
                proc.kill()
                stdout, stderr = proc.communicate()
                raise subprocess.TimeoutExpired(cmd, timeout, output=stdout, stderr=stderr) from exc
            # Log progress every 10 seconds
            if time.time() - last_log_time >= 10.0:
                logger.info(f"  [Claude CLI] Still running... ({elapsed:.1f}s elapsed, waiting for API response)")
                last_log_time = time.time()


def normalize_trace(trace: dict) -> dict:
    """
    Normalize a trace to a common format for test assertions.

    Handles both formats:
    - message_history format: {uuid, messages, tools, ...}
    - pair format: {requestID, request: {messages, tools}, response: {...}, ...}

    Returns a dict with normalized fields:
    - uuid: unique identifier
    - messages: list of all messages (request + response)
    - tools: tool definitions
    - token_count: usage statistics

    Args:
        trace: Raw trace dictionary

    Returns:
        Normalized trace dictionary
    """
    # Check if this is pair format (has requestID and request object)
    if "requestID" in trace and "request" in trace:
        # Pair format - normalize to common structure
        messages = list(trace.get("request", {}).get("messages", []))

        # Add assistant response message if present
        response = trace.get("response")
        if response and "choices" in response:
            for choice in response.get("choices", []):
                msg = choice.get("message", {})
                if msg:
                    assistant_msg = {"role": msg.get("role", "assistant")}
                    if msg.get("content"):
                        assistant_msg["content"] = msg["content"]
                    if msg.get("tool_calls"):
                        assistant_msg["tool_calls"] = msg["tool_calls"]
                    messages.append(assistant_msg)

        # Extract tools from request
        tools = trace.get("request", {}).get("tools", [])

        # Extract token count from response usage
        usage = trace.get("response", {}).get("usage", {}) if trace.get("response") else {}
        token_count = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        }

        normalized = {
            "uuid": trace.get("requestID", ""),
            "messages": messages,
            "tools": tools if tools else [],
            "tool_choice": "auto",
            "token_count": token_count,
            "is_valid": True,
            # Preserve original pair format fields for tests that need them
            "_original": trace,
            "_format": "pair",
        }

        # Include sessionID at top level if present in the trace
        if "sessionID" in trace:
            normalized["sessionID"] = trace["sessionID"]

        return normalized
    else:
        # Already in message_history format
        trace["_format"] = "message_history"
        return trace


def get_claude_traces(rl_dir: Path) -> list[dict]:
    """
    Get all traces from the Claude proxy RL data directory.

    Supports both:
    - JSONL format (one JSON object per line)
    - JSON format (single JSON object per file) from StreamingDataLoggingStrategy

    Traces are normalized to a common format for test compatibility.

    Args:
        rl_dir: Path to the RL data directory

    Returns:
        List of all parsed and normalized JSON traces
    """
    traces = []

    # Handle .json files (streaming strategy format - single object per file)
    for file in sorted(rl_dir.glob("*.json")):
        with open(file) as f:
            traces.append(normalize_trace(json.load(f)))

    # Handle .jsonl files (RL logging strategy format)
    for file in sorted(rl_dir.glob("*.jsonl")):
        with open(file) as f:
            for line in f:
                line = line.strip()
                if line:
                    traces.append(normalize_trace(json.loads(line)))

    return traces


def get_latest_claude_trace(rl_dir: Path) -> dict | None:
    """
    Get the most recent trace from the Claude proxy RL data directory.

    Args:
        rl_dir: Path to the RL data directory

    Returns:
        The parsed JSON trace, or None if no traces found
    """
    traces = get_claude_traces(rl_dir)
    return traces[-1] if traces else None


def is_opencode_cli_available() -> bool:
    """Check if OpenCode CLI is available in PATH."""
    try:
        result = subprocess.run(
            ["opencode", "--version"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def run_opencode_cli(
    prompt: str,
    port: int = DEFAULT_PROXY_PORT,
    timeout: float = 120.0,
    session_id: str | None = None,
    continue_last: bool = False,
    output_format: str = "json",
    config_file: Path | None = None,
) -> subprocess.CompletedProcess:
    """
    Run OpenCode CLI command against the proxy.

    OpenCode uses its own config file (~/.config/opencode/opencode.json) which
    should be configured to point to http://127.0.0.1:4000/v1.

    Args:
        prompt: The prompt to send
        port: The proxy server port (for documentation, OpenCode uses its config)
        timeout: Command timeout in seconds (default 60s, reduced since mock MCP tools are instant)
        session_id: Optional session ID to continue a specific session (from previous response)
        continue_last: If True, continue the last session (uses --continue flag)
        output_format: Output format (default: "json")
        config_file: Optional path to OpenCode config file (sets OPENCODE_CONFIG env var)

    Returns:
        CompletedProcess with stdout, stderr, and return code

    Raises:
        pytest.skip: If OpenCode has a known startup bug (not a proxy issue)
    """
    if not is_opencode_cli_available():
        pytest.skip("OpenCode CLI not installed. See OpenCode documentation for installation.")

    cmd = ["opencode", "run", prompt, "--format", output_format]

    if session_id:
        cmd.extend(["--session", session_id])
    elif continue_last:
        cmd.append("--continue")

    # Set up environment with optional custom config
    env = os.environ.copy()
    # CI=true prevents OpenCode from blocking on interactive TTY detection
    env["CI"] = "true"
    if config_file:
        env["OPENCODE_CONFIG"] = str(config_file)

    # Print progress for visibility during test runs
    prompt_preview = prompt[:50] + "..." if len(prompt) > 50 else prompt
    logger.info(f"  [OpenCode CLI] Running prompt: {prompt_preview}")
    logger.info(f"  [OpenCode CLI] Command: {' '.join(cmd[:4])}...")
    logger.info(f"  [OpenCode CLI] Timeout: {timeout}s - waiting for API response...")

    start_time = time.time()

    # Use Popen for better progress monitoring on long-running commands
    # stdin=DEVNULL + CI=true prevent OpenCode from blocking on TTY detection
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    # Monitor progress while waiting for completion
    last_log_time = start_time
    while True:
        try:
            stdout, stderr = proc.communicate(timeout=5.0)
            elapsed = time.time() - start_time
            status = "OK" if proc.returncode == 0 else f"FAILED (code={proc.returncode})"
            logger.info(f"  [OpenCode CLI] {status} in {elapsed:.1f}s")

            return subprocess.CompletedProcess(
                args=cmd,
                returncode=proc.returncode,
                stdout=stdout,
                stderr=stderr,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.time() - start_time
            if elapsed >= timeout:
                logger.warning(f"  [OpenCode CLI] Timeout after {elapsed:.1f}s, killing process...")
                proc.kill()
                stdout, stderr = proc.communicate()
                raise subprocess.TimeoutExpired(cmd, timeout, output=stdout, stderr=stderr) from exc
            # Log progress every 10 seconds
            if time.time() - last_log_time >= 10.0:
                logger.info(f"  [OpenCode CLI] Still running... ({elapsed:.1f}s elapsed, waiting for API response)")
                last_log_time = time.time()


def extract_session_id(result: subprocess.CompletedProcess) -> str | None:
    """
    Extract session ID from OpenCode CLI JSON output.

    When using --format json, OpenCode returns newline-delimited JSON events.
    The session ID appears in events like step_start:
    {"type": "step_start", "sessionID": "ses_XXX", ...}

    Args:
        result: CompletedProcess from run_opencode_cli

    Returns:
        Session ID string if found, None otherwise
    """
    if result.returncode != 0 or not result.stdout:
        return None

    # Parse newline-delimited JSON events
    for line in result.stdout.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
            # Session ID can appear in various event types
            if "sessionID" in event:
                return event["sessionID"]
            # Also check for nested session info
            if isinstance(event.get("session"), dict):
                return event["session"].get("id")
        except json.JSONDecodeError:
            continue

    return None


def get_recent_traces(rl_dir: Path, count: int = 1) -> list[dict]:
    """
    Get the most recent N traces from the RL data directory.

    Args:
        rl_dir: Path to the RL data directory
        count: Number of recent traces to retrieve

    Returns:
        List of the most recent parsed JSON traces
    """
    all_traces = get_all_traces(rl_dir)
    return all_traces[-count:] if len(all_traces) >= count else all_traces


def count_traces_with_tool_calls(traces: list[dict]) -> int:
    """
    Count traces that contain tool calls in assistant messages.

    Args:
        traces: List of trace dictionaries

    Returns:
        Number of traces with tool calls
    """
    count = 0
    for trace in traces:
        messages = trace.get("messages", [])
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                count += 1
                break
    return count


def wait_for_traces(rl_dir: Path, expected_count: int, timeout: float = 10.0) -> list[dict]:
    """
    Wait for a specific number of traces to be written.

    Args:
        rl_dir: Path to the RL data directory
        expected_count: Minimum number of traces expected
        timeout: Maximum time to wait in seconds

    Returns:
        List of all traces once expected count is reached
    """
    start_time = time.time()
    last_log_time = start_time
    while time.time() - start_time < timeout:
        traces = get_all_traces(rl_dir, wait=0)  # No wait - we're polling
        if len(traces) >= expected_count:
            logger.info(f"  [Traces] Found {len(traces)}/{expected_count} traces")
            return traces
        elapsed = time.time() - start_time
        if time.time() - last_log_time >= 3.0:
            logger.info(f"  [Traces] Waiting for traces: {len(traces)}/{expected_count} ({elapsed:.1f}s elapsed)")
            last_log_time = time.time()
        time.sleep(0.5)
    traces = get_all_traces(rl_dir, wait=0)  # No wait - final check
    logger.warning(f"  [Traces] Timeout waiting for traces: got {len(traces)}/{expected_count}")
    return traces


def get_latest_trace(rl_dir: Path, wait: float = 5.0) -> dict | None:
    """
    Get the most recent trace from the RL data directory.

    Each request/response pair is written to its own JSON file.
    Traces are normalized to a common format for test compatibility.

    Args:
        rl_dir: Path to the RL data directory
        wait: Seconds to wait for background writer before checking (default: 1.0)

    Returns:
        The parsed and normalized JSON trace, or None if no traces found
    """
    # Wait for background writer to flush traces to disk
    if wait > 0:
        time.sleep(wait)

    files = sorted(rl_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None

    # Read the most recent trace file (single JSON object)
    with open(files[0]) as f:
        return normalize_trace(json.load(f))


def get_all_traces(rl_dir: Path, wait: float = 5.0) -> list[dict]:
    """
    Get all traces from the RL data directory.

    Each request/response pair is written to its own JSON file.
    Traces are normalized to a common format for test compatibility.

    Args:
        rl_dir: Path to the RL data directory
        wait: Seconds to wait for background writer before checking (default: 1.0)

    Returns:
        List of all parsed and normalized JSON traces
    """
    # Wait for background writer to flush traces to disk
    if wait > 0:
        time.sleep(wait)

    traces = []
    for file in sorted(rl_dir.glob("*.json")):
        with open(file) as f:
            traces.append(normalize_trace(json.load(f)))
    return traces


def get_messages_by_role(trace: dict, role: str) -> list[dict]:
    """
    Get all messages with a specific role from a trace.

    Args:
        trace: The trace dictionary
        role: The role to filter by ("user", "assistant", "system", "tool")

    Returns:
        List of messages with the specified role
    """
    return [m for m in trace.get("messages", []) if m.get("role") == role]


def get_tool_calls_from_trace(trace: dict) -> list[dict]:
    """
    Extract all tool calls from assistant messages in a trace.

    Args:
        trace: The trace dictionary

    Returns:
        List of tool call dictionaries
    """
    tool_calls = []
    for msg in trace.get("messages", []):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            tool_calls.extend(msg.get("tool_calls", []))
    return tool_calls


def get_tool_results_from_trace(trace: dict) -> list[dict]:
    """
    Extract all tool result messages from a trace.

    Args:
        trace: The trace dictionary

    Returns:
        List of tool result message dictionaries
    """
    return [m for m in trace.get("messages", []) if m.get("role") == "tool"]


def trace_has_tool_calls(trace: dict) -> bool:
    """
    Check if a trace contains any tool calls.

    Args:
        trace: The trace dictionary

    Returns:
        True if the trace has tool calls, False otherwise
    """
    return len(get_tool_calls_from_trace(trace)) > 0


def verify_tool_call_structure(tool_call: dict) -> None:
    """
    Verify that a tool call has the expected structure.

    Args:
        tool_call: The tool call dictionary

    Raises:
        AssertionError if structure is invalid
    """
    assert "id" in tool_call, "Tool call should have an id"
    assert "type" in tool_call, "Tool call should have a type"
    assert "function" in tool_call, "Tool call should have function info"

    func = tool_call.get("function", {})
    assert "name" in func, "Function should have a name"
    assert "arguments" in func, "Function should have arguments"


def parse_tool_arguments(tool_call: dict) -> dict:
    """
    Parse tool call arguments from string or dict format.

    Args:
        tool_call: The tool call dictionary

    Returns:
        Parsed arguments as a dictionary
    """
    args = tool_call.get("function", {}).get("arguments", "{}")
    if isinstance(args, str):
        return json.loads(args)
    return args


def parse_cli_events(result: subprocess.CompletedProcess) -> list[dict]:
    """
    Parse JSONL events from OpenCode CLI --format json output.

    OpenCode CLI with --format json writes one JSON object per line (JSONL)
    to stdout. Each line has a 'type' field indicating the event type:
    step_start, tool_use, text, step_finish, error.

    Args:
        result: CompletedProcess from run_opencode_cli (must use --format json)

    Returns:
        List of parsed event dictionaries
    """
    events = []
    if not result.stdout:
        return events
    for line in result.stdout.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def cli_has_subagent_invocation(result: subprocess.CompletedProcess) -> bool:
    """
    Check if the CLI output contains a 'task' tool_use event (sub-agent spawn).

    When a primary agent invokes a sub-agent (e.g., @explore, @general),
    it uses the 'task' tool. This function checks for completed 'task'
    tool_use events in the CLI JSON output.

    Args:
        result: CompletedProcess from run_opencode_cli (must use --format json)

    Returns:
        True if a 'task' tool invocation was found, False otherwise
    """
    for event in parse_cli_events(result):
        if (event.get("type") == "tool_use"
                and event.get("part", {}).get("tool") == "task"):
            return True
    return False


def get_cli_task_tool_events(result: subprocess.CompletedProcess) -> list[dict]:
    """
    Extract all 'task' tool_use events from CLI output.

    Each event contains the sub-agent invocation details including
    the agent type, prompt, and output.

    Args:
        result: CompletedProcess from run_opencode_cli (must use --format json)

    Returns:
        List of task tool_use event dictionaries
    """
    return [
        event for event in parse_cli_events(result)
        if (event.get("type") == "tool_use"
            and event.get("part", {}).get("tool") == "task")
    ]


def get_cli_session_ids(result: subprocess.CompletedProcess) -> set[str]:
    """
    Extract all unique session IDs from CLI JSON output.

    When sub-agents are spawned, they create child sessions with different
    session IDs. Multiple session IDs indicate sub-agent invocation.

    Args:
        result: CompletedProcess from run_opencode_cli (must use --format json)

    Returns:
        Set of unique session ID strings
    """
    session_ids = set()
    for event in parse_cli_events(result):
        sid = event.get("sessionID")
        if sid:
            session_ids.add(sid)
    return session_ids


def get_cli_text_content(result: subprocess.CompletedProcess) -> str:
    """
    Extract all text content from CLI JSON output.

    Concatenates all 'text' events to reconstruct the full assistant response.

    Args:
        result: CompletedProcess from run_opencode_cli (must use --format json)

    Returns:
        Combined text content string
    """
    texts = []
    for event in parse_cli_events(result):
        if event.get("type") == "text":
            text = event.get("part", {}).get("text", "")
            if text:
                texts.append(text)
    return "\n".join(texts)


@pytest.fixture(scope="function")
def test_workspace(tmp_path) -> Path:
    """
    Create a temporary workspace directory for tool calling tests.

    This workspace contains sample files that can be used to test
    OpenCode's built-in tools (file read, grep, etc.).

    Returns:
        Path to the temporary workspace directory
    """
    workspace = tmp_path / "test_workspace"
    workspace.mkdir()

    # Create a sample text file
    sample_txt = workspace / "sample.txt"
    sample_txt.write_text(
        "This is a test file for OpenCode integration tests.\n"
        "It contains multiple lines of text.\n"
        "Line 3: Hello World!\n"
        "Line 4: Testing tool calls.\n"
    )

    # Create a sample Python file
    sample_py = workspace / "sample.py"
    sample_py.write_text(
        '"""Sample Python file for testing."""\n\n'
        "def hello_world():\n"
        '    """Print hello world."""\n'
        '    print("Hello, World!")\n\n'
        "def add_numbers(a: int, b: int) -> int:\n"
        '    """Add two numbers."""\n'
        "    return a + b\n"
    )

    # Create a subdirectory with more files
    subdir = workspace / "subdir"
    subdir.mkdir()
    (subdir / "nested.txt").write_text("This is a nested file.\n")

    return workspace


# Path to integration test OpenCode config template
OPENCODE_CONFIG_TEMPLATE = Path(__file__).parent / "opencode_integration_tests.json"


def _create_opencode_config(
    tmp_path: Path,
    include_mcp: bool = False,
    proxy_session_id: str | None = None,
) -> Path:
    """
    Create an OpenCode configuration file from the template.

    The template already includes permissions for non-interactive test execution.
    See: https://opencode.ai/docs/permissions/

    Args:
        tmp_path: Temp directory to write the config file to
        include_mcp: If True, include MCP tools config; if False, remove it
        proxy_session_id: If provided, set the proxy_x_session_id header in config.
            If None, removes the header from config.

    Returns:
        Path to the configuration file
    """
    # Load the base config template (includes permissions)
    with open(OPENCODE_CONFIG_TEMPLATE) as f:
        config = json.load(f)

    # Handle MCP configuration
    if include_mcp:
        # Update MCP command to use absolute path to mock server and venv Python
        # (needed because OpenCode may run from a different working directory,
        # and system Python may be too old - project requires Python 3.10+)
        config["mcp"]["mocktools"]["command"] = [sys.executable, str(MOCK_MCP_SERVER_PATH)]
    else:
        # Remove MCP configuration - not needed for most tests (faster startup)
        if "mcp" in config:
            del config["mcp"]

    # Load API key from secrets or environment variable
    nvidia_config = get_nvidia_config()
    if nvidia_config.get("api_key"):
        for _, provider_config in config.get("provider", {}).items():
            if isinstance(provider_config, dict) and "options" in provider_config:
                provider_config["options"]["apiKey"] = nvidia_config["api_key"]

    # Handle proxy_x_session_id header
    # Headers are specified in options.headers for @ai-sdk/openai-compatible
    for _, provider_config in config.get("provider", {}).items():
        if isinstance(provider_config, dict) and "options" in provider_config:
            options = provider_config["options"]
            if proxy_session_id is not None:
                # Set the session ID header
                if "headers" not in options:
                    options["headers"] = {}
                options["headers"]["proxy_x_session_id"] = proxy_session_id
            else:
                # Remove the header if it exists
                if "headers" in options:
                    options["headers"].pop("proxy_x_session_id", None)
                    # Clean up empty dict
                    if not options["headers"]:
                        del options["headers"]

    # Write to a temp file
    config_dir = tmp_path / "opencode_config"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "opencode.json"
    config_file.write_text(json.dumps(config, indent=2))

    return config_file


def create_opencode_config_with_session_id(tmp_path: Path, session_id: str) -> Path:
    """
    Create an OpenCode configuration file with a specific proxy_x_session_id.

    This is a convenience function for tests that need to verify session ID behavior.

    Args:
        tmp_path: Temp directory to write the config file to
        session_id: The session ID to set in the proxy_x_session_id header

    Returns:
        Path to the configuration file
    """
    return _create_opencode_config(tmp_path, include_mcp=False, proxy_session_id=session_id)


@pytest.fixture(scope="function")
def opencode_config_file(tmp_path, proxy_server) -> Path:
    """
    Create a simple OpenCode configuration file WITHOUT MCP tools.

    Use this for tests that don't need MCP tools - it's faster because
    OpenCode doesn't need to spawn MCP server subprocesses.

    Returns:
        Path to the configuration file
    """
    return _create_opencode_config(tmp_path, include_mcp=False)


@pytest.fixture(scope="function")
def mcp_config_file(tmp_path, proxy_server) -> Path:
    """
    Create an OpenCode configuration file WITH mock MCP tools.

    Use this ONLY for tests that actually need MCP tools (TestMCPToolCalling).
    For other tests, use opencode_config_file instead - it's faster.

    Returns:
        Path to the configuration file
    """
    return _create_opencode_config(tmp_path, include_mcp=True)


# ---------------------------------------------------------------------------
# Direct-requester proxy fixtures (no CLI intermediary)
# ---------------------------------------------------------------------------
# These fixtures start a switchyard proxy using the OpenAI client strategy
# and provide an OpenAI SDK client for sending requests directly.
# This gives full control over request parameters (stream, messages, etc.)

# Default port for the direct-requester proxy
DEFAULT_DIRECT_PROXY_PORT = 4001


@pytest.fixture(scope="module")
def module_direct_proxy_server(request, module_test_root: Path) -> Generator[dict, None, None]:
    """
    Start a proxy server using the OpenAI client strategy (no LiteLLM).

    This server is shared across all tests in the module.  Unlike the
    opencode/claude proxy fixtures it is intended for *direct* HTTP
    requests via the OpenAI Python SDK — no CLI intermediary.

    The strategy chain is:
        Debug -> RequestBuffer -> OpenAIClient -> StreamingDataLogging -> Debug

    Configuration sources (in priority order):
    1. Environment variables: NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL
    2. Secrets file: secrets/secrets.json
    """
    config = get_nvidia_config()
    api_key = config["api_key"]
    base_url = config["base_url"]
    model = config["model"]

    if not api_key:
        pytest.skip(
            "NVIDIA API key not found. Set NVIDIA_API_KEY environment variable "
            "or create secrets/secrets.json (copy from secrets/secrets.template.json)"
        )

    module_name = request.module.__name__.split(".")[-1]
    rl_dir = module_test_root
    port = find_free_port()

    logger.info("")
    logger.info(f"[DirectProxy] {'='*60}")
    logger.info(f"[DirectProxy] Starting MODULE-SCOPED direct proxy for: {module_name}")
    logger.info(f"[DirectProxy] {'='*60}")
    logger.info(f"[DirectProxy] Port: {port}")
    logger.info(f"[DirectProxy] RL data dir: {rl_dir}")
    logger.info(f"[DirectProxy] Model: {model}")

    # Use nemo-switchyard-opencode entry point (OpenAI client strategy stack)
    opencode_cmd = REPO_ROOT / ".venv" / "bin" / "nemo-switchyard-opencode"

    processor_type = os.environ.get("PROCESSOR_TYPE", "pair")
    provider_id = os.environ.get("PROVIDER_ID", "openai")
    agent = os.environ.get("AGENT", "assistant")

    cmd = [
        str(opencode_cmd),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
        "--base-url", base_url,
        "--model", model,
        "--rl-log-dir", str(rl_dir),
        "--processor-type", processor_type,
        "--provider-id", provider_id,
        "--agent", agent,
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    logger.info("[DirectProxy] Waiting for server to be ready...")
    server_ready = wait_for_server(port, timeout=30.0, server_name="DirectProxy")
    if not server_ready:
        proc.terminate()
        proc.wait()
        stdout, stderr = proc.communicate()
        pytest.fail(
            f"Direct proxy server failed to start within timeout.\n"
            f"stdout: {stdout.decode()}\n"
            f"stderr: {stderr.decode()}"
        )

    logger.info(f"[DirectProxy] Server ready at http://127.0.0.1:{port}")

    yield {
        "process": proc,
        "port": port,
        "rl_dir": rl_dir,
        "base_url": f"http://127.0.0.1:{port}",
        "model": model,
        "module_name": module_name,
    }

    logger.info(f"[DirectProxy] Shutting down module proxy for {module_name}...")
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        logger.warning("[DirectProxy] Server did not stop gracefully, killing...")
        proc.kill()
        proc.wait()
    logger.info("[DirectProxy] Module proxy stopped")


@pytest.fixture(scope="function")
def direct_proxy_server(request, module_direct_proxy_server: dict, module_test_root: Path) -> Generator[dict, None, None]:
    """
    Provide a direct-requester proxy for each test, reusing the module server.

    Similar to ``proxy_server`` but backed by ``module_direct_proxy_server``.
    Each test gets its own metadata while sharing the same running server.
    """
    test_name = request.node.name
    if request.node.cls:
        test_name = f"{request.node.cls.__name__}__{test_name}"
    test_name = test_name.replace("[", "_").replace("]", "_").replace("/", "_")

    logger.info("")
    logger.info(f"[Test] {'='*60}")
    logger.info(f"[Test] Running (direct): {test_name}")
    logger.info(f"[Test] {'='*60}")

    yield {
        "process": module_direct_proxy_server["process"],
        "port": module_direct_proxy_server["port"],
        "rl_dir": module_direct_proxy_server["rl_dir"],
        "base_url": module_direct_proxy_server["base_url"],
        "model": module_direct_proxy_server["model"],
        "test_name": test_name,
    }

    logger.info(f"[Test] Completed (direct): {test_name}")


@pytest.fixture(scope="function")
def harness(direct_proxy_server: dict) -> "SwitchyardDummyHarness":
    """Provide a SwitchyardDummyHarness connected to the module proxy server.

    This is the recommended way to interact with the proxy in tests::

        def test_something(self, harness):
            result = harness.chat("Say hello")
            assert result["content"]
    """
    return SwitchyardDummyHarness(
        base_url=direct_proxy_server["base_url"],
        model=direct_proxy_server["model"],
    )


class SwitchyardDummyHarness:
    """A test harness that sends requests to the switchyard proxy and handles responses.

    This replaces CLI-based harnesses (OpenCode, Claude) with a direct
    OpenAI SDK client.  It can:

    - Send single-shot requests (``chat``)
    - Run a full agentic tool-calling loop (``chat_with_tools``)
    - Control streaming/non-streaming per request
    - Track session IDs via the ``proxy_x_session_id`` header

    Usage::

        harness = SwitchyardDummyHarness(base_url="http://127.0.0.1:4001", model="gpt-4")

        # Simple request
        result = harness.chat("Say hello")

        # With tools
        harness.register_tool(
            name="get_weather",
            description="Get weather for a city.",
            parameters={...},
            handler=lambda args: json.dumps({"temp": "22C"}),
        )
        result = harness.chat_with_tools("What is the weather in Tokyo?")
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 120.0,
        session_id: str | None = None,
    ) -> None:
        import openai

        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.session_id = session_id

        extra_headers = {}
        if session_id:
            extra_headers["proxy_x_session_id"] = session_id

        self._client = openai.OpenAI(
            base_url=f"{base_url}/v1",
            api_key="not-used-proxy-handles-auth",
            timeout=timeout,
            max_retries=0,
            default_headers=extra_headers,
        )

        # Tool registry: name -> {definition, handler}
        self._tools: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Tool registration
    # ------------------------------------------------------------------

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: dict,
        handler: object,  # Callable[[dict], str]
    ) -> "SwitchyardDummyHarness":
        """Register a tool with its definition and handler.

        Args:
            name: Function name (e.g. "get_weather")
            description: Human-readable description
            parameters: JSON Schema for the function parameters
            handler: Callable that receives parsed args dict and returns a string

        Returns:
            self (for chaining)
        """
        self._tools[name] = {
            "definition": {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            },
            "handler": handler,
        }
        return self

    def clear_tools(self) -> "SwitchyardDummyHarness":
        """Remove all registered tools."""
        self._tools.clear()
        return self

    @property
    def tool_definitions(self) -> list[dict]:
        """Return OpenAI-format tool definitions for all registered tools."""
        return [t["definition"] for t in self._tools.values()]

    # ------------------------------------------------------------------
    # Simple chat (single request, no tool resolution)
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: str | list[dict],
        stream: bool = False,
        **kwargs,
    ) -> dict:
        """Send a single chat completion request.  Does NOT resolve tool calls.

        Args:
            messages: Either a plain string (wrapped as a user message)
                or a list of message dicts.
            stream: Whether to request a streaming response.
            **kwargs: Additional keyword arguments forwarded to the SDK
                (e.g. ``tools``, ``tool_choice``, ``temperature``).

        Returns:
            For non-streaming: dict with ``content``, ``role``,
            ``tool_calls``, ``usage``, ``raw``.
            For streaming: dict with ``content``, ``chunks``, ``usage``.
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        prompt_preview = str(messages[-1].get("content", ""))[:60]
        logger.info(f"  [Harness] Sending {'streaming' if stream else 'non-streaming'} request: {prompt_preview}...")

        start_time = time.time()

        if stream:
            response_stream = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                **kwargs,
            )
            content_parts: list[str] = []
            chunks: list = []
            usage = None
            for chunk in response_stream:
                chunks.append(chunk)
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    content_parts.append(chunk.choices[0].delta.content)
                if hasattr(chunk, "usage") and chunk.usage:
                    usage = {
                        "prompt_tokens": chunk.usage.prompt_tokens or 0,
                        "completion_tokens": chunk.usage.completion_tokens or 0,
                        "total_tokens": chunk.usage.total_tokens or 0,
                    }

            elapsed = time.time() - start_time
            logger.info(f"  [Harness] Streaming done in {elapsed:.1f}s ({len(chunks)} chunks)")
            return {
                "content": "".join(content_parts),
                "chunks": chunks,
                "usage": usage,
            }
        else:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=False,
                **kwargs,
            )
            elapsed = time.time() - start_time
            logger.info(f"  [Harness] Non-streaming done in {elapsed:.1f}s")

            choice = response.choices[0]
            return {
                "content": choice.message.content or "",
                "role": choice.message.role,
                "tool_calls": [tc.model_dump() for tc in choice.message.tool_calls] if choice.message.tool_calls else None,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                } if response.usage else None,
                "raw": response,
            }

    # ------------------------------------------------------------------
    # Agentic chat (tool-calling loop with automatic resolution)
    # ------------------------------------------------------------------

    def chat_with_tools(
        self,
        messages: str | list[dict],
        stream: bool = False,
        tools: list[dict] | None = None,
        tool_handlers: dict[str, object] | None = None,
        max_turns: int = 10,
        **kwargs,
    ) -> dict:
        """Send a request and automatically resolve tool calls in a loop.

        The agentic loop:
        1. Send request with tool definitions
        2. If the model returns tool_calls, execute each via the handler
        3. Append assistant message + tool results to the conversation
        4. Send again — repeat until the model responds with text or max_turns

        Each iteration produces a separate trace file in the proxy.

        Args:
            messages: Plain string (wrapped as user message) or message list.
            stream: Whether to use streaming for each turn.
            tools: OpenAI-format tool definitions.  If None, uses tools
                registered via ``register_tool``.
            tool_handlers: Dict mapping function names to callables.
                If None, uses handlers from ``register_tool``.
            max_turns: Maximum number of LLM round-trips (safety limit).
            **kwargs: Additional kwargs forwarded to the SDK
                (e.g. ``tool_choice``).

        Returns:
            dict with:
            - ``content`` (str): Final assistant text response
            - ``turns`` (list[dict]): Per-turn results with ``role``,
              ``content``, ``tool_calls``, ``tool_results``
            - ``messages`` (list[dict]): Full conversation history
            - ``total_usage`` (dict): Aggregated token usage

        Raises:
            ValueError: If a tool call has no matching handler
            RuntimeError: If max_turns exceeded without a final response
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        # Resolve tools and handlers
        if tools is None:
            tools = self.tool_definitions
        if tool_handlers is None:
            tool_handlers = {name: t["handler"] for name, t in self._tools.items()}

        conversation = list(messages)
        turns: list[dict] = []
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        start_time = time.time()

        for turn_num in range(1, max_turns + 1):
            prompt_preview = str(conversation[-1].get("content", ""))[:60]
            logger.info(
                f"  [Harness] Turn {turn_num}/{max_turns} "
                f"({'streaming' if stream else 'non-streaming'}): {prompt_preview}..."
            )

            turn_start = time.time()

            if stream:
                content, tool_calls_list, finish_reason = self._stream_turn(
                    conversation, tools, total_usage, **kwargs
                )
            else:
                content, tool_calls_list, finish_reason = self._non_stream_turn(
                    conversation, tools, total_usage, **kwargs
                )

            turn_elapsed = time.time() - turn_start
            logger.info(
                f"  [Harness] Turn {turn_num} done in {turn_elapsed:.1f}s "
                f"(finish_reason={finish_reason}, "
                f"tool_calls={len(tool_calls_list) if tool_calls_list else 0})"
            )

            # --- If no tool calls, we're done ---
            if not tool_calls_list:
                turns.append({
                    "role": "assistant",
                    "content": content,
                    "tool_calls": None,
                    "tool_results": None,
                })
                conversation.append({"role": "assistant", "content": content})
                break

            # --- Resolve tool calls ---
            conversation.append({
                "role": "assistant",
                "content": content or None,
                "tool_calls": tool_calls_list,
            })

            tool_results = self._resolve_tool_calls(
                tool_calls_list, tool_handlers, conversation
            )

            turns.append({
                "role": "assistant",
                "content": content,
                "tool_calls": tool_calls_list,
                "tool_results": tool_results,
            })
        else:
            raise RuntimeError(
                f"Agentic loop did not complete within {max_turns} turns. "
                f"Last turn had {len(tool_calls_list) if tool_calls_list else 0} tool calls."
            )

        total_elapsed = time.time() - start_time
        logger.info(
            f"  [Harness] Completed in {total_elapsed:.1f}s "
            f"({len(turns)} turns, {total_usage['total_tokens']} total tokens)"
        )

        return {
            "content": turns[-1]["content"] if turns else "",
            "turns": turns,
            "messages": conversation,
            "total_usage": total_usage,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _stream_turn(self, conversation, tools, total_usage, **kwargs):
        """Execute one streaming turn, returning (content, tool_calls, finish_reason)."""
        response_stream = self._client.chat.completions.create(
            model=self.model,
            messages=conversation,
            tools=tools,
            stream=True,
            **kwargs,
        )

        content_parts: list[str] = []
        tool_calls_by_index: dict[int, dict] = {}
        finish_reason = None

        for chunk in response_stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                content_parts.append(delta.content)
            if delta and delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_by_index:
                        tool_calls_by_index[idx] = {
                            "id": tc_delta.id or "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    tc_entry = tool_calls_by_index[idx]
                    if tc_delta.id:
                        tc_entry["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tc_entry["function"]["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            tc_entry["function"]["arguments"] += tc_delta.function.arguments
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason
            if hasattr(chunk, "usage") and chunk.usage:
                total_usage["prompt_tokens"] += chunk.usage.prompt_tokens or 0
                total_usage["completion_tokens"] += chunk.usage.completion_tokens or 0
                total_usage["total_tokens"] += chunk.usage.total_tokens or 0

        content = "".join(content_parts)
        tool_calls_list = (
            [tool_calls_by_index[i] for i in sorted(tool_calls_by_index)]
            if tool_calls_by_index else None
        )
        return content, tool_calls_list, finish_reason

    def _non_stream_turn(self, conversation, tools, total_usage, **kwargs):
        """Execute one non-streaming turn, returning (content, tool_calls, finish_reason)."""
        response = self._client.chat.completions.create(
            model=self.model,
            messages=conversation,
            tools=tools,
            stream=False,
            **kwargs,
        )
        choice = response.choices[0]
        content = choice.message.content or ""
        tool_calls_list = (
            [tc.model_dump() for tc in choice.message.tool_calls]
            if choice.message.tool_calls
            else None
        )
        finish_reason = choice.finish_reason

        if response.usage:
            total_usage["prompt_tokens"] += response.usage.prompt_tokens
            total_usage["completion_tokens"] += response.usage.completion_tokens
            total_usage["total_tokens"] += response.usage.total_tokens

        return content, tool_calls_list, finish_reason

    def _resolve_tool_calls(self, tool_calls_list, tool_handlers, conversation):
        """Execute tool handlers and append results to conversation."""
        tool_results = []
        for tc in tool_calls_list:
            func_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]

            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {"_raw": raw_args}

            handler = tool_handlers.get(func_name)
            if handler is None:
                raise ValueError(
                    f"Tool call '{func_name}' has no handler. "
                    f"Available: {list(tool_handlers.keys())}"
                )

            logger.info(f"  [Harness] Executing tool '{func_name}' with args: {str(args)[:100]}")
            try:
                result_content = handler(args)
            except Exception as e:
                result_content = json.dumps({"error": str(e)})
                logger.warning(f"  [Harness] Tool '{func_name}' raised: {e}")

            if not isinstance(result_content, str):
                result_content = json.dumps(result_content)

            conversation.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result_content,
            })
            tool_results.append({
                "tool_call_id": tc["id"],
                "function_name": func_name,
                "arguments": args,
                "result": result_content,
            })

        return tool_results


# Convenience aliases for backward compatibility
def send_openai_request(base_url, model, messages, **kwargs):
    """Shorthand: create a temporary harness and call ``chat``."""
    session_id = kwargs.pop("session_id", None)
    timeout = kwargs.pop("timeout", 120.0)
    harness = SwitchyardDummyHarness(base_url=base_url, model=model, timeout=timeout, session_id=session_id)
    return harness.chat(messages, **kwargs)


def send_openai_agentic_request(base_url, model, messages, tools, tool_handlers, **kwargs):
    """Shorthand: create a temporary harness and call ``chat_with_tools``."""
    session_id = kwargs.pop("session_id", None)
    timeout = kwargs.pop("timeout", 120.0)
    harness = SwitchyardDummyHarness(base_url=base_url, model=model, timeout=timeout, session_id=session_id)
    return harness.chat_with_tools(messages, tools=tools, tool_handlers=tool_handlers, **kwargs)


# ---------------------------------------------------------------------------
# V2-specific fixtures and constants
# ---------------------------------------------------------------------------

V2_SERVER_STARTUP_TIMEOUT = 60.0


@pytest.fixture(scope="session")
def nvidia_config() -> dict:
    """NVIDIA inference-api configuration shared across V2 e2e tests."""
    config = get_nvidia_config()
    if not config["api_key"]:
        pytest.skip(
            "NVIDIA API key not found. Set NVIDIA_API_KEY or add "
            "secrets/secrets.json with a 'nvidia' section."
        )
    return config


def _start_v2_passthrough_server(
    port: int,
    api_key: str,
    base_url: str,
) -> subprocess.Popen:
    """Launch ``nemo-switchyard passthrough`` as a subprocess.

    Invoked via ``python -m switchyard.cli.switchyard_v2_cli``
    (not ``.venv/bin/nemo-switchyard``) so the tests are independent of
    whether the editable-install script shim has been regenerated.

    Uses ``--inbound both`` so the one server exposes all three V2
    inbound formats (``/v1/chat/completions``, ``/v1/responses``,
    ``/v1/messages``) simultaneously.  The Chat Completions, Responses,
    and Anthropic sibling test files can then share this single server.
    """
    cmd = [
        sys.executable,
        "-m",
        "switchyard.cli.switchyard_v2_cli",
        "passthrough",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--inbound", "both",
        "--api-key", api_key,
        "--base-url", base_url,
    ]

    env = os.environ.copy()
    env.setdefault("OPENAI_API_KEY", api_key)

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
        env=env,
    )


@pytest.fixture(scope="session")
def v2_passthrough_server(nvidia_config: dict) -> Generator[dict, None, None]:
    """Start a real ``SwitchyardV2`` passthrough server on a free port.

    Session-scoped: all V2 e2e files (Chat Completions, Responses,
    Anthropic Messages) share this one running server, saving ~2s of
    server startup per file and keeping subprocess count low.

    Yields a dict with::

        {"process": Popen, "port": int, "base_url": str, "model": str}
    """
    port = find_free_port()

    logger.info("")
    logger.info(f"[V2Passthrough] {'=' * 60}")
    logger.info("[V2Passthrough] Starting SwitchyardV2 passthrough server")
    logger.info(f"[V2Passthrough] Port:    {port}")
    logger.info(f"[V2Passthrough] Backend: {nvidia_config['base_url']}")
    logger.info(f"[V2Passthrough] Model:   {nvidia_config['model']}")
    logger.info(f"[V2Passthrough] {'=' * 60}")

    proc = _start_v2_passthrough_server(
        port=port,
        api_key=nvidia_config["api_key"],
        base_url=nvidia_config["base_url"],
    )

    server_ready = wait_for_server(
        port,
        timeout=V2_SERVER_STARTUP_TIMEOUT,
        server_name="V2Passthrough",
    )
    if not server_ready:
        stop_server_subprocess(proc)
        stdout = proc.stdout.read().decode() if proc.stdout else ""
        stderr = proc.stderr.read().decode() if proc.stderr else ""
        pytest.fail(
            f"V2 passthrough server failed to start within "
            f"{V2_SERVER_STARTUP_TIMEOUT}s.\n"
            f"stdout: {stdout[:2000]}\n"
            f"stderr: {stderr[:2000]}"
        )

    base_url = f"http://127.0.0.1:{port}"
    logger.info(f"[V2Passthrough] Server ready at {base_url}")

    yield {
        "process": proc,
        "port": port,
        "base_url": base_url,
        "model": nvidia_config["model"],
    }

    logger.info("[V2Passthrough] Shutting down server...")
    stop_server_subprocess(proc)
    logger.info("[V2Passthrough] Server stopped")
