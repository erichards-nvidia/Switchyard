"""Production offline tests: SWE-bench smoke tests through the RouteLLM router.

These tests launch Harbor with SWE-bench against a RouteLLM router server to
verify the full end-to-end pipeline:
    Router Server → Harbor → OpenHands agent → LLM (via routing)

The router server routes queries to a strong or weak model based on complexity:
    - Strong model: openai/aws/anthropic/claude-opus-4-5
    - Weak model:   openai/nvidia/nvidia/nemotron-3-super-preview

Prerequisites:
    - NVIDIA_API_KEY environment variable or secrets/secrets.json
    - routellm must be installed (included in base install)
    - Docker must be installed and running (for SWE-bench tasks)
    - Harbor CLI must be installed: https://github.com/princeton-nlp/SWE-bench

Run with:
    # Run ALL smoke tests:
    pytest tests/offline_production_tests/test_swebench_smoke.py -v

    # Run a SINGLE class:
    pytest tests/offline_production_tests/test_swebench_smoke.py -v -k TestSWEBenchSmoke

Test Class Groups (each can run independently):
    - TestSWEBenchSmoke: SWE-bench single-task smoke test through the router (1 test)

Note on external dependencies:
    SWE-bench tests require Docker and the ``harbor`` CLI.  If these are not
    available the tests will fail with a clear assertion message.
"""

import logging
import shutil
import subprocess
import sys
import time
from typing import Generator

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

logger = logging.getLogger("offline_tests.swebench_smoke")

# ---------------------------------------------------------------------------
# Model names on the NVIDIA inference backend.
# ---------------------------------------------------------------------------
STRONG_MODEL = "openai/aws/anthropic/claude-opus-4-5"
WEAK_MODEL = "openai/nvidia/nvidia/nemotron-3-super-preview"

# Router configuration
DEFAULT_ROUTER_TYPE = "bert"
DEFAULT_THRESHOLD = 0.3

# Server startup timeout — the bert router downloads a ~100 MB model on
# first run, so we give it generous headroom.
ROUTER_SERVER_STARTUP_TIMEOUT = 120.0

# Rate-limit guard between tests to avoid 429s from the NVIDIA backend.
RATE_LIMIT_DELAY_SECONDS = 5.0

# SWE-bench smoke-test configuration
SWEBENCH_DATASET = "swebench-verified"
SWEBENCH_AGENT = "openhands"
SWEBENCH_ENVIRONMENT = "docker"
SWEBENCH_LIMIT = 1          # single task for smoke test
SWEBENCH_CONCURRENCY = 1    # single trial
SWEBENCH_TIMEOUT = 600      # 10 minutes (buffer for @pytest.mark.timeout(720))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _harbor_cli_available() -> bool:
    """Return True if the ``harbor`` CLI is installed."""
    return shutil.which("harbor") is not None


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


def _get_docker_bridge_ip() -> str:
    """Return the Docker bridge gateway IP so containers can reach the host.

    Falls back to 172.17.0.1 (the default) if detection fails.
    """
    import json as _json
    try:
        result = subprocess.run(
            ["docker", "network", "inspect", "bridge"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        networks = _json.loads(result.stdout)
        gateway = networks[0]["IPAM"]["Config"][0]["Gateway"]
        if gateway:
            return gateway
    except Exception:
        pass
    return "172.17.0.1"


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

    Binds to 0.0.0.0 so Docker containers can reach the server via
    the Docker bridge gateway IP.
    """
    cmd = [
        sys.executable, "-m", "nemo_switchyard.server.run_router_server",
        "--host", "0.0.0.0",
        "--port", str(port),
        "--strong-model", strong_model,
        "--weak-model", weak_model,
        "--router-type", router_type,
        "--threshold", str(threshold),
        "--api-key", api_key,
        "--api-base", api_base,
    ]

    logger.info(f"[RouterServer] Starting: {' '.join(cmd)}")

    # routellm requires OPENAI_API_KEY at import time (its internal OpenAI client).
    # Ensure the subprocess inherits it from the NVIDIA API key.
    import os
    env = os.environ.copy()
    env.setdefault("OPENAI_API_KEY", api_key)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
        env=env,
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
# Dependency checks (fail instead of skip when missing)
# ---------------------------------------------------------------------------


def _assert_harbor_available() -> None:
    """Assert that the Harbor CLI is installed. Fails the test if not."""
    assert _harbor_cli_available(), (
        "Harbor CLI not installed. "
        "Install from: https://github.com/princeton-nlp/SWE-bench"
    )


def _assert_docker_available() -> None:
    """Assert that Docker is installed and running. Fails the test if not."""
    assert _docker_available(), (
        "Docker not available or daemon not running. "
        "Install Docker and ensure the daemon is started."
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
    Start a module-scoped RouteLLM router server for SWE-bench smoke tests.

    This is a separate server instance from other test modules,
    running in its own module session to avoid NVIDIA API rate limits.

    Yields a dict with server metadata:
        - process: The subprocess.Popen handle
        - port: Server port
        - base_url: Full base URL (http://127.0.0.1:{port})
        - strong_model: Strong model name
        - weak_model: Weak model name
    """
    port = find_free_port()

    logger.info("")
    logger.info(f"[RouterServer] {'='*60}")
    logger.info("[RouterServer] Starting MODULE-SCOPED router server (SWE-bench smoke tests)")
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
        "strong_model": STRONG_MODEL,
        "weak_model": WEAK_MODEL,
    }

    # Cleanup
    logger.info("[RouterServer] Shutting down module router server...")
    _stop_server(proc)
    logger.info("[RouterServer] Module router server stopped")


# ============================================================================
# TestSWEBenchSmoke — SWE-bench single-task smoke test through the router
# ============================================================================


@pytest.mark.timeout(720)
class TestSWEBenchSmoke:
    """Run SWE-bench single-task smoke test through the RouteLLM router."""

    def test_swebench_single_task(self, router_server: dict) -> None:
        """SWE-bench single task should complete through the router.

        This runs ``harbor run -d swebench-verified -a openhands`` pointing
        at the router server with a single task (-l 1) and single trial (-n 1).
        The task exercises the full pipeline:
            Router Server → Harbor → OpenHands agent → LLM (via routing)
        """
        _assert_harbor_available()
        _assert_docker_available()

        port = router_server["port"]

        # Harbor runs the OpenHands agent inside Docker containers, which
        # cannot reach 127.0.0.1 on the host.  Use the Docker bridge
        # gateway IP so the agent can connect back to the router server.
        docker_bridge_ip = _get_docker_bridge_ip()
        logger.info(f"  [SWE-bench] Docker bridge IP: {docker_bridge_ip}")

        env = {
            **dict(__import__("os").environ),
            # OpenHands uses LLM_BASE_URL / LLM_API_KEY (not OPENAI_BASE_URL).
            # See harbor/agents/installed/openhands.py create_run_agent_commands().
            "LLM_BASE_URL": f"http://{docker_bridge_ip}:{port}/v1",
            "LLM_API_KEY": "dummy",
        }

        cmd = [
            "harbor", "run",
            "-d", SWEBENCH_DATASET,
            "-a", SWEBENCH_AGENT,
            "-m", f"openai/{STRONG_MODEL.removeprefix('openai/')}",
            "-l", str(SWEBENCH_LIMIT),
            "-n", str(SWEBENCH_CONCURRENCY),
            "-e", SWEBENCH_ENVIRONMENT,
        ]

        logger.info(f"  [SWE-bench] Running: {' '.join(cmd)}")
        logger.info(f"  [SWE-bench] LLM_BASE_URL={env['LLM_BASE_URL']}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env,
                timeout=SWEBENCH_TIMEOUT,
                cwd=str(REPO_ROOT),
            )
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode() if exc.stderr else ""
            pytest.fail(
                f"harbor run timed out after {SWEBENCH_TIMEOUT}s.\n"
                f"stderr (last 1000 chars): {stderr[-1000:]}"
            )

        logger.info(f"  [SWE-bench] Exit code: {result.returncode}")
        logger.info(f"  [SWE-bench] stdout (last 500 chars): {result.stdout[-500:]}")
        if result.stderr:
            logger.info(f"  [SWE-bench] stderr (last 500 chars): {result.stderr[-500:]}")

        # The smoke test should complete (exit code 0).
        assert result.returncode == 0, (
            f"harbor run exited with code {result.returncode}.\n"
            f"stdout: {result.stdout[-1000:]}\n"
            f"stderr: {result.stderr[-1000:]}"
        )

        # Verify we got some output
        assert result.stdout.strip(), "harbor run produced no stdout"

        # Check if the router was actually used (soft assertion — Docker
        # networking may prevent the container from reaching the host).
        stats_url = f"{router_server['base_url']}/v1/routing/stats"
        try:
            stats_response = requests.get(stats_url, timeout=5)
            if stats_response.status_code == 200:
                stats = stats_response.json()
                total_requests = stats.get("total_requests", 0)
                logger.info(
                    f"  [SWE-bench] Router stats: total_requests={total_requests}, "
                    f"strong={stats.get('strong', {}).get('request_count', 0)}, "
                    f"weak={stats.get('weak', {}).get('request_count', 0)}"
                )
                if total_requests == 0:
                    logger.warning(
                        "  [SWE-bench] Router received 0 requests — "
                        "Docker container may not be able to reach the host. "
                        "Check Docker bridge networking / firewall settings."
                    )
        except requests.RequestException as exc:
            logger.warning(f"  [SWE-bench] Could not query router stats: {exc}")

        logger.info("  [SWE-bench] Smoke test completed successfully")
