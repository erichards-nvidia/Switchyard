"""Pytest fixtures for OpenCode proxy integration tests."""

import json
import os
import shutil
import socket
import subprocess
import time
import uuid as uuid_lib
from datetime import datetime
from pathlib import Path
from typing import Generator

import pytest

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
    1. Creates a timestamped directory for RL data logs (tmp/rl_data_YYYYMMDD_HHMMSS/)
    2. Starts the proxy server on port 4000 (matches OpenCode's config)
    3. Waits for the server to be ready
    4. Yields server info to tests
    5. Shuts down the server and cleans up trace files after tests complete

    Configuration sources (in priority order):
    1. Environment variables: NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL
    2. Secrets file: secrets/secrets.json

    To set up secrets file, copy secrets/secrets.template.json to secrets/secrets.json
    and fill in your API key.

    Note: The proxy runs on port 4000 to match the OpenCode configuration in
    ~/.config/opencode/opencode.json. Make sure no other process is using this port.

    Note: Each test run creates a unique timestamped directory under tmp/.
    Trace files are automatically cleaned up after tests complete.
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

    # Create timestamped directory for RL data logs
    # Each test run gets a unique folder: tmp/rl_data_20240130_153045/
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rl_dir = TMP_DIR / f"rl_data_{timestamp}"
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
        # Clean up the empty directory on failure
        if rl_dir.exists():
            shutil.rmtree(rl_dir)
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

    # Cleanup: optionally delete generated trace files
    # By default, traces are KEPT for inspection
    # Set CLEANUP_TRACES=1 to delete them after tests
    if os.environ.get("CLEANUP_TRACES") == "1" and rl_dir.exists():
        shutil.rmtree(rl_dir)


def run_opencode_cli(
    prompt: str,
    port: int = DEFAULT_PROXY_PORT,
    timeout: float = 60.0,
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
    """
    cmd = ["opencode", "run", prompt, "--format", output_format]
    
    if session_id:
        cmd.extend(["--session", session_id])
    elif continue_last:
        cmd.append("--continue")
    
    # Set up environment with optional custom config
    env = os.environ.copy()
    if config_file:
        env["OPENCODE_CONFIG"] = str(config_file)
    
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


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
    while time.time() - start_time < timeout:
        traces = get_all_traces(rl_dir)
        if len(traces) >= expected_count:
            return traces
        time.sleep(0.5)
    return get_all_traces(rl_dir)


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

    Supports both:
    - .jsonl files (one JSON object per line)
    - .json files (JSON array, used by session-based logging)

    Args:
        rl_dir: Path to the RL data directory

    Returns:
        List of all parsed JSON traces
    """
    traces = []
    # Handle .jsonl files (one JSON object per line)
    for file in sorted(rl_dir.glob("*.jsonl")):
        with open(file) as f:
            for line in f:
                if line.strip():
                    traces.append(json.loads(line))
    # Handle .json files (session-based logging, JSON array)
    for file in sorted(rl_dir.glob("*.json")):
        with open(file) as f:
            data = json.load(f)
            if isinstance(data, list):
                traces.extend(data)
            else:
                traces.append(data)
    return traces


@pytest.fixture(scope="module")
def test_workspace(tmp_path_factory) -> Path:
    """
    Create a temporary workspace directory for tool calling tests.

    This workspace contains sample files that can be used to test
    OpenCode's built-in tools (file read, grep, etc.).

    Returns:
        Path to the temporary workspace directory
    """
    workspace = tmp_path_factory.mktemp("test_workspace")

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


# Path to integration test OpenCode config template (in project/data_collection/)
OPENCODE_CONFIG_TEMPLATE = REPO_ROOT / "project" / "data_collection" / "opencode_integration_tests.json"


@pytest.fixture(scope="module")
def mcp_config_file(tmp_path_factory, proxy_server) -> Path:
    """
    Create an OpenCode configuration file with:
    1. The proxy server as the provider (port 4000)
    2. The mock MCP server registered with absolute path
    3. API key loaded from secrets/secrets.json

    This config is based on opencode_integration_tests.json but updates:
    - MCP server command to use an absolute path to mock_mcp_server.py
    - API key from secrets file (or environment variable)

    The config is used via OPENCODE_CONFIG environment variable to override
    OpenCode's default configuration, ensuring:
    - Requests go through our test proxy
    - Mock MCP tools are available instead of real external services

    Returns:
        Path to the configuration file
    """
    # Load the base config template
    with open(OPENCODE_CONFIG_TEMPLATE) as f:
        config = json.load(f)

    # Update MCP command to use absolute path to mock server
    # (needed because OpenCode may run from a different working directory)
    config["mcp"]["mock-tools"]["command"] = ["python", str(MOCK_MCP_SERVER_PATH)]

    # Load API key from secrets or environment variable
    nvidia_config = get_nvidia_config()
    if nvidia_config.get("api_key"):
        # Find the provider config and update apiKey
        # The provider name is dynamic (nvidia_internal), so we iterate
        for provider_name, provider_config in config.get("provider", {}).items():
            if isinstance(provider_config, dict) and "options" in provider_config:
                provider_config["options"]["apiKey"] = nvidia_config["api_key"]

    # Write to a temp file (we can't modify the template in-place)
    config_dir = tmp_path_factory.mktemp("opencode_config")
    config_file = config_dir / "opencode.json"
    config_file.write_text(json.dumps(config, indent=2))

    return config_file
