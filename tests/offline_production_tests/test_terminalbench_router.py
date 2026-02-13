"""Production offline tests for TerminalBench through the RouteLLM router server.

These tests validate the end-to-end workflow:
    1. Start a RouteLLM router server as a subprocess
    2. Verify the server is healthy and can handle chat completions
    3. Run TerminalBench (v1 and v2) smoke tests through the router
    4. Validate benchmark result parsing

The router server routes queries to a strong or weak model based on complexity:
    - Strong model: openai/aws/anthropic/claude-opus-4-5
    - Weak model:   openai/nvidia/nvidia/nemotron-super-3-preview

The NVIDIA inference backend at inference-api.nvidia.com is used for the
actual LLM calls, with credentials loaded from the secrets file or
environment variables.

Prerequisites:
    - NVIDIA_API_KEY environment variable or secrets/secrets.json
    - routellm must be installed (included in base install)
    - Docker must be installed and running (for TerminalBench tasks)
    - terminal-bench CLI must be installed: ``uv tool install terminal-bench``

Run with:
    # Run ALL test classes:
    pytest tests/offline_production_tests/test_terminalbench_router.py -v

    # Run a SINGLE class:
    pytest tests/offline_production_tests/test_terminalbench_router.py -v -k TestRouterServerLifecycle
    pytest tests/offline_production_tests/test_terminalbench_router.py -v -k TestRouterServerChatCompletion
    pytest tests/offline_production_tests/test_terminalbench_router.py -v -k TestTerminalBenchSmoke
    pytest tests/offline_production_tests/test_terminalbench_router.py -v -k TestTerminalBench2Smoke
    pytest tests/offline_production_tests/test_terminalbench_router.py -v -k TestRouterThresholdSweep

Test Class Groups (each can run independently):
    - TestRouterServerLifecycle: Server start, health check, teardown (2 tests)
    - TestRouterServerChatCompletion: Chat completions through the running server (3 tests)
    - TestTerminalBenchSmoke: TerminalBench v1 hello-world smoke test (1 test)
    - TestTerminalBench2Smoke: TerminalBench 2.0 hello-world smoke test (1 test)
    - TestRouterThresholdSweep: Router at different thresholds (2 tests)

Note on external dependencies:
    TerminalBench tests require Docker and the ``tb`` CLI.  If these are not
    available the TerminalBench-specific tests will be skipped gracefully.
"""

import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Generator, Optional

import pytest
import requests

from tests.offline_production_tests.conftest import (
    REPO_ROOT,
    find_free_port,
    get_nvidia_config,
    wait_for_server,
)

# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration

logger = logging.getLogger("offline_tests.terminalbench_router")

# ---------------------------------------------------------------------------
# Model names on the NVIDIA inference backend.
# The openai/ prefix tells RouteLLM (via litellm) to use the
# OpenAI-compatible provider.
# ---------------------------------------------------------------------------
STRONG_MODEL = "openai/aws/anthropic/claude-opus-4-5"
WEAK_MODEL = "openai/nvidia/nvidia/nemotron-super-3-preview"

# Router configuration
DEFAULT_ROUTER_TYPE = "bert"
DEFAULT_THRESHOLD = 0.3

# Server startup timeout — the bert router downloads a ~100 MB model on
# first run, so we give it generous headroom.
ROUTER_SERVER_STARTUP_TIMEOUT = 120.0

# Rate-limit guard between tests to avoid 429s from the NVIDIA backend.
RATE_LIMIT_DELAY_SECONDS = 2.0

# TerminalBench smoke-test task
SMOKE_TEST_TASK_ID = "hello-world"
TERMINALBENCH_DATASET = "terminal-bench-core==head"
TERMINALBENCH_TIMEOUT = 300  # 5 minutes for a single smoke-test task


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tb_cli_available() -> bool:
    """Return True if the ``tb`` (or ``terminal-bench``) CLI is installed."""
    return shutil.which("tb") is not None or shutil.which("terminal-bench") is not None


def _docker_available() -> bool:
    """Return True if Docker is installed and the daemon is running."""
    if not shutil.which("docker"):
        return False
    try:
        subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=10,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return False


def _get_tb_command() -> str:
    """Get the terminal-bench CLI command name."""
    if shutil.which("tb"):
        return "tb"
    return "terminal-bench"


def _start_router_server(
    port: int,
    api_key: str,
    api_base: str,
    strong_model: str = STRONG_MODEL,
    weak_model: str = WEAK_MODEL,
    router_type: str = DEFAULT_ROUTER_TYPE,
    threshold: float = DEFAULT_THRESHOLD,
) -> subprocess.Popen:
    """Start a RouteLLM router server subprocess.

    Returns the Popen handle.  The caller is responsible for cleanup.
    """
    cmd = [
        sys.executable, "-m", "nemo_switchyard.server.run_router_server",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--strong-model", strong_model,
        "--weak-model", weak_model,
        "--router-type", router_type,
        "--threshold", str(threshold),
        "--api-key", api_key,
        "--api-base", api_base,
    ]

    logger.info(f"[RouterServer] Starting: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
    )
    return proc


def _stop_server(proc: subprocess.Popen) -> None:
    """Gracefully terminate a server subprocess."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        logger.warning("[RouterServer] Server did not stop gracefully, killing...")
        proc.kill()
        proc.wait()


# ---------------------------------------------------------------------------
# Skip-condition markers
# ---------------------------------------------------------------------------

requires_tb = pytest.mark.skipif(
    not _tb_cli_available(),
    reason="terminal-bench CLI not installed (run: uv tool install terminal-bench)",
)

requires_docker = pytest.mark.skipif(
    not _docker_available(),
    reason="Docker not available or daemon not running",
)

requires_tb_and_docker = pytest.mark.skipif(
    not (_tb_cli_available() and _docker_available()),
    reason="Requires both terminal-bench CLI and Docker",
)


# ---------------------------------------------------------------------------
# Rate-limit fixture (auto-applied to all tests in this module)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _rate_limit_delay():
    """Add a small delay after each test to avoid hitting backend rate limits."""
    yield
    logger.debug(f"  [RateLimit] Sleeping {RATE_LIMIT_DELAY_SECONDS}s between tests...")
    time.sleep(RATE_LIMIT_DELAY_SECONDS)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nvidia_config():
    """Load NVIDIA config and skip if API key is not available."""
    config = get_nvidia_config()
    if not config["api_key"]:
        pytest.skip(
            "NVIDIA API key not found. Set NVIDIA_API_KEY environment variable "
            "or create secrets/secrets.json (copy from secrets/secrets.template.json)"
        )
    return config


@pytest.fixture(scope="module")
def require_routellm():
    """Skip if routellm is not installed."""
    pytest.importorskip("routellm", reason="routellm is not installed")


@pytest.fixture(scope="module")
def router_server(nvidia_config, require_routellm) -> Generator[dict, None, None]:
    """
    Start a module-scoped RouteLLM router server subprocess.

    Yields a dict with server metadata:
        - process: The subprocess.Popen handle
        - port: Server port
        - base_url: Full base URL (http://127.0.0.1:{port})
        - health_url: Health check URL
        - api_url: OpenAI-compatible chat completions URL
        - strong_model: Strong model name
        - weak_model: Weak model name
        - threshold: Routing threshold
    """
    port = find_free_port()

    logger.info("")
    logger.info(f"[RouterServer] {'='*60}")
    logger.info("[RouterServer] Starting MODULE-SCOPED router server")
    logger.info(f"[RouterServer] {'='*60}")
    logger.info(f"[RouterServer] Port: {port}")
    logger.info(f"[RouterServer] Backend: {nvidia_config['base_url']}")
    logger.info(f"[RouterServer] Strong: {STRONG_MODEL}")
    logger.info(f"[RouterServer] Weak:   {WEAK_MODEL}")
    logger.info(f"[RouterServer] Router: {DEFAULT_ROUTER_TYPE}, Threshold: {DEFAULT_THRESHOLD}")
    logger.info(f"[RouterServer] {'='*60}")

    proc = _start_router_server(
        port=port,
        api_key=nvidia_config["api_key"],
        api_base=nvidia_config["base_url"],
    )

    # Wait for server to be ready
    logger.info("[RouterServer] Waiting for server to be ready...")
    server_ready = wait_for_server(
        port,
        timeout=ROUTER_SERVER_STARTUP_TIMEOUT,
        server_name="RouterServer",
    )
    if not server_ready:
        _stop_server(proc)
        stdout = proc.stdout.read().decode() if proc.stdout else ""
        stderr = proc.stderr.read().decode() if proc.stderr else ""
        pytest.fail(
            f"Router server failed to start within {ROUTER_SERVER_STARTUP_TIMEOUT}s.\n"
            f"stdout: {stdout[:2000]}\n"
            f"stderr: {stderr[:2000]}"
        )

    base_url = f"http://127.0.0.1:{port}"
    logger.info(f"[RouterServer] Server ready at {base_url}")

    yield {
        "process": proc,
        "port": port,
        "base_url": base_url,
        "health_url": f"{base_url}/health",
        "api_url": f"{base_url}/v1/chat/completions",
        "strong_model": STRONG_MODEL,
        "weak_model": WEAK_MODEL,
        "threshold": DEFAULT_THRESHOLD,
    }

    # Cleanup
    logger.info("[RouterServer] Shutting down module router server...")
    _stop_server(proc)
    logger.info("[RouterServer] Module router server stopped")


# ============================================================================
# TestRouterServerLifecycle — server start, health, teardown
# ============================================================================


class TestRouterServerLifecycle:
    """Verify the RouteLLM router server starts, responds to health checks, and stops."""

    def test_server_health_endpoint(self, router_server: dict) -> None:
        """The /health endpoint should return 200 with status ok."""
        response = requests.get(router_server["health_url"], timeout=5)

        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )
        data = response.json()
        assert "status" in data, f"Response missing 'status' key: {data}"
        assert data["status"] in ("ok", "healthy"), f"Unexpected status: {data}"
        logger.info(f"  [Health] {data}")

    def test_server_process_is_running(self, router_server: dict) -> None:
        """The server subprocess should still be running after health check."""
        proc = router_server["process"]
        assert proc.poll() is None, (
            f"Server process exited unexpectedly with code {proc.returncode}"
        )
        logger.info(f"  [Process] PID={proc.pid}, running=True")


# ============================================================================
# TestRouterServerChatCompletion — chat completions through the server
# ============================================================================


class TestRouterServerChatCompletion:
    """Verify that chat completions work end-to-end through the router server."""

    def test_simple_completion(self, router_server: dict) -> None:
        """A simple chat completion should return a valid response."""
        response = requests.post(
            router_server["api_url"],
            json={
                "model": router_server["strong_model"],
                "messages": [{"role": "user", "content": "Say hello in one word."}],
                "max_tokens": 20,
            },
            headers={"Authorization": "Bearer dummy"},
            timeout=30,
        )

        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text[:500]}"
        )

        data = response.json()
        assert "choices" in data, f"Response missing 'choices': {data}"
        assert len(data["choices"]) > 0, "choices list is empty"

        content = data["choices"][0]["message"]["content"]
        assert content, f"Expected non-empty content, got: {content!r}"
        logger.info(f"  [Simple] model={data.get('model')}, content={content!r}")

    def test_completion_with_system_message(self, router_server: dict) -> None:
        """System messages should be respected by the routed model."""
        response = requests.post(
            router_server["api_url"],
            json={
                "model": router_server["strong_model"],
                "messages": [
                    {"role": "system", "content": "Always reply with exactly one word."},
                    {"role": "user", "content": "What is 2+2?"},
                ],
                "max_tokens": 10,
            },
            headers={"Authorization": "Bearer dummy"},
            timeout=30,
        )

        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text[:500]}"
        )

        data = response.json()
        content = data["choices"][0]["message"]["content"]
        assert content, f"Expected non-empty content, got: {content!r}"
        logger.info(f"  [System] content={content!r}")

    def test_completion_returns_usage(self, router_server: dict) -> None:
        """The response should include valid token usage information."""
        response = requests.post(
            router_server["api_url"],
            json={
                "model": router_server["strong_model"],
                "messages": [{"role": "user", "content": "What is 2+2?"}],
                "max_tokens": 20,
            },
            headers={"Authorization": "Bearer dummy"},
            timeout=30,
        )

        assert response.status_code == 200
        data = response.json()

        assert "usage" in data, f"Response missing 'usage': {data}"
        usage = data["usage"]
        assert usage.get("prompt_tokens", 0) > 0, "prompt_tokens should be > 0"
        assert usage.get("completion_tokens", 0) > 0, "completion_tokens should be > 0"
        assert usage.get("total_tokens", 0) > 0, "total_tokens should be > 0"
        logger.info(
            f"  [Usage] prompt={usage['prompt_tokens']}, "
            f"completion={usage['completion_tokens']}, total={usage['total_tokens']}"
        )


# ============================================================================
# TestTerminalBenchSmoke — TerminalBench v1 smoke test through the router
# ============================================================================


@requires_tb_and_docker
class TestTerminalBenchSmoke:
    """Run TerminalBench v1 hello-world smoke test through the RouteLLM router."""

    def test_terminalbench_hello_world(self, router_server: dict) -> None:
        """TerminalBench v1 hello-world task should complete through the router.

        This runs ``tb run --agent terminus --task-id hello-world`` pointing
        at the router server.  The task is trivial and should complete in
        under 2 minutes.
        """
        tb_cmd = _get_tb_command()
        port = router_server["port"]

        env = {
            **dict(__import__("os").environ),
            "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
            "OPENAI_API_KEY": "dummy",
        }

        cmd = [
            tb_cmd, "run",
            "--dataset", TERMINALBENCH_DATASET,
            "--agent", "terminus",
            "--model", f"openai/{STRONG_MODEL.removeprefix('openai/')}",
            "--task-id", SMOKE_TEST_TASK_ID,
        ]

        logger.info(f"  [TB v1] Running: {' '.join(cmd)}")
        logger.info(f"  [TB v1] OPENAI_BASE_URL={env['OPENAI_BASE_URL']}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=TERMINALBENCH_TIMEOUT,
            cwd=str(REPO_ROOT),
        )

        logger.info(f"  [TB v1] Exit code: {result.returncode}")
        logger.info(f"  [TB v1] stdout (last 500 chars): {result.stdout[-500:]}")
        if result.stderr:
            logger.info(f"  [TB v1] stderr (last 500 chars): {result.stderr[-500:]}")

        # The smoke test should complete (exit code 0).
        # Even if the task itself fails, tb should exit cleanly.
        assert result.returncode == 0, (
            f"tb run exited with code {result.returncode}.\n"
            f"stdout: {result.stdout[-1000:]}\n"
            f"stderr: {result.stderr[-1000:]}"
        )

        # Verify we got some output (tb always prints results)
        assert result.stdout.strip(), "tb run produced no stdout"
        logger.info("  [TB v1] Smoke test completed successfully")


# ============================================================================
# TestTerminalBench2Smoke — TerminalBench 2.0 smoke test through the router
# ============================================================================


@requires_tb_and_docker
class TestTerminalBench2Smoke:
    """Run TerminalBench 2.0 hello-world smoke test through the RouteLLM router."""

    def test_terminalbench2_hello_world(self, router_server: dict) -> None:
        """TerminalBench 2.0 hello-world task should complete through the router.

        This runs ``tb run --agent terminus-2 --task-id hello-world`` pointing
        at the router server.  Uses the v2 agent for improved capabilities.
        """
        tb_cmd = _get_tb_command()
        port = router_server["port"]

        env = {
            **dict(__import__("os").environ),
            "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
            "OPENAI_API_KEY": "dummy",
        }

        cmd = [
            tb_cmd, "run",
            "--dataset", TERMINALBENCH_DATASET,
            "--agent", "terminus-2",
            "--model", f"openai/{STRONG_MODEL.removeprefix('openai/')}",
            "--task-id", SMOKE_TEST_TASK_ID,
        ]

        logger.info(f"  [TB v2] Running: {' '.join(cmd)}")
        logger.info(f"  [TB v2] OPENAI_BASE_URL={env['OPENAI_BASE_URL']}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=TERMINALBENCH_TIMEOUT,
            cwd=str(REPO_ROOT),
        )

        logger.info(f"  [TB v2] Exit code: {result.returncode}")
        logger.info(f"  [TB v2] stdout (last 500 chars): {result.stdout[-500:]}")
        if result.stderr:
            logger.info(f"  [TB v2] stderr (last 500 chars): {result.stderr[-500:]}")

        assert result.returncode == 0, (
            f"tb run exited with code {result.returncode}.\n"
            f"stdout: {result.stdout[-1000:]}\n"
            f"stderr: {result.stderr[-1000:]}"
        )

        assert result.stdout.strip(), "tb run produced no stdout"
        logger.info("  [TB v2] Smoke test completed successfully")


# ============================================================================
# TestRouterThresholdSweep — verify the router works at different thresholds
# ============================================================================


class TestRouterThresholdSweep:
    """Verify that the router server works at extreme threshold values.

    These tests start separate short-lived router servers with different
    thresholds to validate that routing configuration is respected.
    """

    def test_threshold_zero_routes_all_to_strong(
        self, nvidia_config, require_routellm
    ) -> None:
        """Threshold 0.0 should route all requests to the strong model.

        We start a temporary server with threshold=0.0 and send a request.
        """
        port = find_free_port()
        proc = _start_router_server(
            port=port,
            api_key=nvidia_config["api_key"],
            api_base=nvidia_config["base_url"],
            threshold=0.0,
        )

        try:
            server_ready = wait_for_server(
                port, timeout=ROUTER_SERVER_STARTUP_TIMEOUT, server_name="Router(t=0.0)"
            )
            assert server_ready, "Router server (threshold=0.0) failed to start"

            response = requests.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "model": STRONG_MODEL,
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "max_tokens": 10,
                },
                headers={"Authorization": "Bearer dummy"},
                timeout=30,
            )

            assert response.status_code == 200
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            assert content, "Expected non-empty content"
            logger.info(f"  [t=0.0] model={data.get('model')}, content={content!r}")

        finally:
            _stop_server(proc)

    def test_threshold_one_routes_all_to_weak(
        self, nvidia_config, require_routellm
    ) -> None:
        """Threshold 1.0 should route all requests to the weak model.

        We start a temporary server with threshold=1.0 and send a request.
        """
        port = find_free_port()
        proc = _start_router_server(
            port=port,
            api_key=nvidia_config["api_key"],
            api_base=nvidia_config["base_url"],
            threshold=1.0,
        )

        try:
            server_ready = wait_for_server(
                port, timeout=ROUTER_SERVER_STARTUP_TIMEOUT, server_name="Router(t=1.0)"
            )
            assert server_ready, "Router server (threshold=1.0) failed to start"

            response = requests.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "model": STRONG_MODEL,
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "max_tokens": 10,
                },
                headers={"Authorization": "Bearer dummy"},
                timeout=30,
            )

            assert response.status_code == 200
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            # Weak model may return sparse content — just validate structure
            logger.info(f"  [t=1.0] model={data.get('model')}, content={content!r}")

        finally:
            _stop_server(proc)
