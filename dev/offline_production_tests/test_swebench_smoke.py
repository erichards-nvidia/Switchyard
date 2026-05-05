# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Production offline tests: SWE-bench smoke tests through V2 RouteLLM router.

These tests launch Harbor with SWE-bench against a V2 RouteLLM router server to
verify the full end-to-end pipeline:
    Router Server (V2) → Harbor → OpenHands agent → LLM (via routing)

The router server routes queries to a strong or weak model based on complexity:
    - Strong model: aws/anthropic/bedrock-claude-opus-4-7
    - Weak model:   nvidia/nvidia/nemotron-3-super-v3

Prerequisites:
    - NVIDIA_API_KEY environment variable or secrets/secrets.json
    - Docker must be installed and running (for SWE-bench tasks)
    - Harbor CLI must be installed: https://github.com/princeton-nlp/SWE-bench

Run with:
    # Run ALL smoke tests:
    pytest dev/offline_production_tests/test_swebench_smoke.py -v

    # Run a SINGLE class:
    pytest dev/offline_production_tests/test_swebench_smoke.py -v -k TestSWEBenchSmoke

Test Class Groups (each can run independently):
    - TestSWEBenchSmoke: SWE-bench single-task smoke test through V2 router (1 test)

Note on external dependencies:
    SWE-bench tests require Docker and the ``harbor`` CLI.  If these are not
    available the tests will fail with a clear assertion message.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Generator

import pytest

from .conftest import (
    REPO_ROOT,
    find_free_port,
    get_nvidia_config,
    wait_for_server,
)

# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration

logger = logging.getLogger("offline_tests.swebench_smoke")

# ---------------------------------------------------------------------------
# Model names on the NVIDIA inference backend (V2 format)
# ---------------------------------------------------------------------------
STRONG_MODEL = "aws/anthropic/bedrock-claude-opus-4-7"
WEAK_MODEL = "nvidia/nvidia/nemotron-3-super-v3"

# Router configuration
DEFAULT_ROUTER_TYPE = "bert"
DEFAULT_THRESHOLD = 0.5

# Server startup timeout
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
    try:
        result = subprocess.run(
            ["docker", "network", "inspect", "bridge"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        networks = json.loads(result.stdout)
        gateway = networks[0]["IPAM"]["Config"][0]["Gateway"]
        if gateway:
            return gateway
    except Exception:
        pass
    return "172.17.0.1"


def _start_v2_router_server(
    port: int,
    api_key: str,
    api_base: str,
    strong_model: str = STRONG_MODEL,
    weak_model: str = WEAK_MODEL,
    threshold: float = DEFAULT_THRESHOLD,
) -> subprocess.Popen:
    """Start a V2 RouteLLM router server subprocess.

    Binds to 0.0.0.0 so Docker containers can reach the server via
    the Docker bridge gateway IP.
    """
    cmd = [
        sys.executable, "-m", "uvicorn",
        "main:app",
        "--host", "0.0.0.0",
        "--port", str(port),
    ]

    logger.info(f"[RouterServer] Starting V2 RouteLLM router: {' '.join(cmd)}")

    env = os.environ.copy()
    env["NVIDIA_API_KEY"] = api_key

    # Create a temporary script that builds and serves the V2 router
    script = f'''
import uvicorn
from switchyard.lib.backends.backend_tier import BackendFormat, BackendTier
from switchyard.lib.factories.routellm import RouteLLMConfig, RouteLLMFactory
from switchyard.lib.middleware_bundle import MiddlewareBundle
from switchyard.server.switchyard_v2_app import build_switchyard_v2_app

config = RouteLLMConfig(
    strong=BackendTier(
        model="{strong_model}",
        backend_format=BackendFormat.OPENAI,
        api_key="{api_key}",
        base_url="{api_base}",
    ),
    weak=BackendTier(
        model="{weak_model}",
        backend_format=BackendFormat.OPENAI,
        api_key="{api_key}",
        base_url="{api_base}",
    ),
    threshold={threshold},
)
switchyard = MiddlewareBundle.from_factory(RouteLLMFactory(), config).to_switchyard_v2()
app = build_switchyard_v2_app(switchyard)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port={port})
'''

    # Write script to temp file
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, dir='/tmp') as f:
        f.write(script)
        script_path = f.name

    cmd = [sys.executable, script_path]
    logger.info(f"[RouterServer] Starting: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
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
def router_server(nvidia_config) -> Generator[dict, None, None]:
    """
    Start a module-scoped V2 RouteLLM router server for SWE-bench smoke tests.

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
    logger.info("[RouterServer] Starting V2 RouteLLM router (SWE-bench smoke tests)")
    logger.info(f"[RouterServer] {'='*60}")
    logger.info(f"[RouterServer] Port: {port}")
    logger.info(f"[RouterServer] Backend: {nvidia_config['base_url']}")
    logger.info(f"[RouterServer] Strong: {STRONG_MODEL}")
    logger.info(f"[RouterServer] Weak:   {WEAK_MODEL}")
    logger.info(f"[RouterServer] Threshold: {DEFAULT_THRESHOLD}")
    logger.info(f"[RouterServer] {'='*60}")

    proc = _start_v2_router_server(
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
    logger.info("[RouterServer] Shutting down V2 router server...")
    _stop_server(proc)
    logger.info("[RouterServer] V2 router server stopped")


# ============================================================================
# TestSWEBenchSmoke — SWE-bench single-task smoke test through V2 router
# ============================================================================


@pytest.mark.timeout(720)
class TestSWEBenchSmoke:
    """Run SWE-bench single-task smoke test through the V2 RouteLLM router."""

    def test_swebench_single_task(self, router_server: dict) -> None:
        """SWE-bench single task should complete through the V2 router.

        This runs ``harbor run -d swebench-verified -a openhands`` pointing
        at the V2 router server with a single task (-l 1) and single trial (-n 1).
        The task exercises the full pipeline:
            Router Server (V2) → Harbor → OpenHands agent → LLM (via routing)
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
            **os.environ.copy(),
            # OpenHands uses LLM_BASE_URL / LLM_API_KEY (not OPENAI_BASE_URL).
            "LLM_BASE_URL": f"http://{docker_bridge_ip}:{port}/v1",
            "LLM_API_KEY": "dummy",
        }

        cmd = [
            "harbor", "run",
            "-d", SWEBENCH_DATASET,
            "-a", SWEBENCH_AGENT,
            "-m", STRONG_MODEL.replace("aws/anthropic/", "openai/"),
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

        logger.info("  [SWE-bench] Smoke test completed successfully")
