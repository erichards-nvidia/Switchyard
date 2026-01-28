"""Pytest fixtures for OpenCode proxy integration tests."""

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Generator

import pytest

# Path to secrets file (relative to repo root)
REPO_ROOT = Path(__file__).parent.parent.parent
SECRETS_FILE = REPO_ROOT / "secrets" / "secrets.json"

# Path to tmp directory for test data (persisted for inspection)
TMP_DIR = REPO_ROOT / "tmp"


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
            or "nvidia/openai/gpt-oss-20b",
    }


def find_free_port() -> int:
    """Find a free port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        return s.getsockname()[1]


def wait_for_server(port: int, timeout: float = 30.0) -> bool:
    """Wait for the server to be ready to accept connections."""
    start_time = time.time()

    while time.time() - start_time < timeout:
        try:
            # Just check if the port is accepting connections
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(1.0)
                s.connect(("127.0.0.1", port))
                return True
        except (socket.timeout, ConnectionRefusedError, OSError):
            time.sleep(0.5)

    return False


# Default port that matches OpenCode's configuration
DEFAULT_PROXY_PORT = 4000


@pytest.fixture(scope="module")
def proxy_server() -> Generator[dict, None, None]:
    """
    Start the proxy server as a subprocess for integration testing.

    This fixture:
    1. Creates a directory for RL data logs in tmp/rl_data/
    2. Starts the proxy server on port 4000 (matches OpenCode's config)
    3. Waits for the server to be ready
    4. Yields server info to tests
    5. Shuts down the server after tests complete

    Configuration sources (in priority order):
    1. Environment variables: NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL
    2. Secrets file: secrets/secrets.json

    To set up secrets file, copy secrets/secrets.template.json to secrets/secrets.json
    and fill in your API key.

    Note: The proxy runs on port 4000 to match the OpenCode configuration in
    ~/.config/opencode/opencode.json. Make sure no other process is using this port.

    Note: Test data is written to tmp/rl_data/ and persisted for inspection.
    This directory is git-ignored. Clear it manually if needed.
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

    # Create directory for RL data logs (persisted in tmp/ for inspection)
    rl_dir = TMP_DIR / "rl_data"
    rl_dir.mkdir(parents=True, exist_ok=True)
    port = DEFAULT_PROXY_PORT

    # Start the proxy server
    proc = subprocess.Popen(
        [
            "adaptive-llm-proxy-opencode",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key", api_key,
            "--base-url", base_url,
            "--model", model,
            "--rl-log-dir", str(rl_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Wait for server to be ready
    server_ready = wait_for_server(port, timeout=30.0)
    if not server_ready:
        proc.terminate()
        proc.wait()
        stdout, stderr = proc.communicate()
        pytest.fail(
            f"Server failed to start within timeout.\n"
            f"stdout: {stdout.decode()}\n"
            f"stderr: {stderr.decode()}"
        )

    yield {
        "process": proc,
        "port": port,
        "rl_dir": rl_dir,
        "base_url": f"http://127.0.0.1:{port}",
        "model": model,
    }

    # Cleanup: terminate the server
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_opencode_cli(
    prompt: str,
    port: int = DEFAULT_PROXY_PORT,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess:
    """
    Run OpenCode CLI command against the proxy.

    OpenCode uses its own config file (~/.config/opencode/opencode.json) which
    should be configured to point to http://127.0.0.1:4000/v1.

    Args:
        prompt: The prompt to send
        port: The proxy server port (for documentation, OpenCode uses its config)
        timeout: Command timeout in seconds

    Returns:
        CompletedProcess with stdout, stderr, and return code
    """
    return subprocess.run(
        ["opencode", "run", prompt, "--format", "json"],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def get_latest_trace(rl_dir: Path) -> dict | None:
    """
    Get the most recent trace from the RL data directory.

    Args:
        rl_dir: Path to the RL data directory

    Returns:
        The parsed JSON trace, or None if no traces found
    """
    files = sorted(rl_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None

    # Read the last line of the most recent file
    with open(files[0]) as f:
        lines = f.readlines()
        if not lines:
            return None
        return json.loads(lines[-1])


def get_all_traces(rl_dir: Path) -> list[dict]:
    """
    Get all traces from the RL data directory.

    Args:
        rl_dir: Path to the RL data directory

    Returns:
        List of all parsed JSON traces
    """
    traces = []
    for file in sorted(rl_dir.glob("*.jsonl")):
        with open(file) as f:
            for line in f:
                if line.strip():
                    traces.append(json.loads(line))
    return traces
