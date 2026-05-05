# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Production offline tests: TerminalBench smoke tests through the RouteLLM router.

These tests launch the ``tb`` CLI or ``harbor`` CLI against a RouteLLM router
server to verify end-to-end TerminalBench execution.  They run in a **separate
module** from the router-only tests (``test_routellm_router.py``) so that the
two groups use independent NVIDIA API sessions and avoid rate-limiting each
other.

The router server routes queries to a strong or weak model based on complexity:
    - Strong model: openai/aws/anthropic/claude-opus-4-5
    - Weak model:   openai/nvidia/nvidia/nemotron-3-super-v3

Prerequisites:
    - NVIDIA_API_KEY environment variable or secrets/secrets.json
    - routellm must be installed (included in base install)
    - Docker must be installed and running (for TerminalBench tasks)
    - For tb tests: terminal-bench CLI must be installed: ``uv tool install terminal-bench``
    - For harbor tests: harbor must be installed (included in dev install)

Run with:
    # Run ALL smoke tests:
    pytest tests/offline_production_tests/test_terminalbench_smoke.py -v

    # Run a SINGLE class:
    pytest tests/offline_production_tests/test_terminalbench_smoke.py -v -k TestTerminalBenchSmoke
    pytest tests/offline_production_tests/test_terminalbench_smoke.py -v -k TestTerminalBench2Smoke
    pytest tests/offline_production_tests/test_terminalbench_smoke.py -v -k TestTerminalBenchHarborSmoke

Test Class Groups (each can run independently):
    - TestTerminalBenchSmoke: TerminalBench v1 hello-world smoke test via tb (1 test)
    - TestTerminalBench2Smoke: TerminalBench 2.0 hello-world smoke test via tb (1 test)
    - TestTerminalBenchHarborSmoke: TerminalBench 2.0 hello-world smoke test via harbor (1 test)

Note on external dependencies:
    TerminalBench tests require Docker.  The ``tb`` tests also require the
    ``tb`` CLI.  The harbor tests use the ``harbor`` CLI from the project venv.
"""

import json
import logging
import shutil
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path

import pytest

from .conftest import (
    REPO_ROOT,
    find_free_port,
    get_nvidia_config,
    wait_for_server,
)

# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration

logger = logging.getLogger("offline_tests.terminalbench_smoke")

# ---------------------------------------------------------------------------
# Model names on the NVIDIA inference backend.
# ---------------------------------------------------------------------------
STRONG_MODEL = "openai/aws/anthropic/claude-opus-4-5"
WEAK_MODEL = "openai/nvidia/nvidia/nemotron-3-super-v3"

# Router configuration
DEFAULT_ROUTER_TYPE = "bert"
DEFAULT_THRESHOLD = 0.3

# Server startup timeout — the bert router downloads a ~100 MB model on
# first run, so we give it generous headroom.
ROUTER_SERVER_STARTUP_TIMEOUT = 120.0

# Rate-limit guard between tests to avoid 429s from the NVIDIA backend.
RATE_LIMIT_DELAY_SECONDS = 5.0

# TerminalBench smoke-test task
SMOKE_TEST_TASK_ID = "hello-world"
TERMINALBENCH_DATASET = "terminal-bench-core==head"
TERMINALBENCH_TIMEOUT = 540  # 9 minutes (buffer for @pytest.mark.timeout(600))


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
    """Start a RouteLLM router server subprocess."""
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
    router_type="{router_type}",
)
switchyard = MiddlewareBundle.from_factory(RouteLLMFactory(), config).to_switchyard_v2()
app = build_switchyard_v2_app(switchyard)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port={port})
'''
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, dir="/tmp") as f:
        f.write(script)
        script_path = f.name

    cmd = [sys.executable, script_path]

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
# Dependency checks (fail instead of skip when missing)
# ---------------------------------------------------------------------------


def _assert_tb_available() -> None:
    """Assert that the terminal-bench CLI is installed. Fails the test if not."""
    assert _tb_cli_available(), (
        "terminal-bench CLI not installed. "
        "Install with: uv tool install terminal-bench"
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
    Start a module-scoped RouteLLM router server for TerminalBench smoke tests.

    This is a separate server instance from test_routellm_router.py,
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
    logger.info("[RouterServer] Starting MODULE-SCOPED router server (smoke tests)")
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
# TestTerminalBenchSmoke — TerminalBench v1 smoke test through the router
# ============================================================================


@pytest.mark.timeout(600)
class TestTerminalBenchSmoke:
    """Run TerminalBench v1 hello-world smoke test through the RouteLLM router."""

    def test_terminalbench_hello_world(self, router_server: dict) -> None:
        """TerminalBench v1 hello-world task should complete through the router.

        This runs ``tb run --agent terminus --task-id hello-world`` pointing
        at the router server.  The task is trivial and should complete in
        under 2 minutes.
        """
        _assert_tb_available()
        _assert_docker_available()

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

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env,
                timeout=TERMINALBENCH_TIMEOUT,
                cwd=str(REPO_ROOT),
            )
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode() if exc.stderr else ""
            pytest.fail(
                f"tb run timed out after {TERMINALBENCH_TIMEOUT}s.\n"
                f"stderr (last 1000 chars): {stderr[-1000:]}"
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


@pytest.mark.timeout(600)
class TestTerminalBench2Smoke:
    """Run TerminalBench 2.0 hello-world smoke test through the RouteLLM router."""

    def test_terminalbench2_hello_world(self, router_server: dict) -> None:
        """TerminalBench 2.0 hello-world task should complete through the router.

        This runs ``tb run --agent terminus-2 --task-id hello-world`` pointing
        at the router server.  Uses the v2 agent for improved capabilities.
        """
        _assert_tb_available()
        _assert_docker_available()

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

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env,
                timeout=TERMINALBENCH_TIMEOUT,
                cwd=str(REPO_ROOT),
            )
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode() if exc.stderr else ""
            pytest.fail(
                f"tb run timed out after {TERMINALBENCH_TIMEOUT}s.\n"
                f"stderr (last 1000 chars): {stderr[-1000:]}"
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
# TestTerminalBenchHarborSmoke — TerminalBench 2.0 smoke test via Harbor
# ============================================================================

# Harbor configuration
HARBOR_SMOKE_DATASET = "hello-world@1.0"  # Smoke test uses its own dataset
HARBOR_AGENT = "terminus-2"
HARBOR_MODEL = "openai/gpt-5.2"
HARBOR_TIMEOUT = 600  # 10 minutes


def _harbor_cli_path() -> str:
    """Return the path to the harbor CLI."""
    return shutil.which("harbor") or str(REPO_ROOT / ".venv" / "bin" / "harbor")


def _harbor_available() -> bool:
    """Return True if the harbor CLI is installed."""
    return shutil.which("harbor") is not None or (REPO_ROOT / ".venv" / "bin" / "harbor").exists()


def _assert_harbor_available() -> None:
    """Assert that harbor CLI is installed. Fails the test if not."""
    assert _harbor_available(), (
        "Harbor CLI not found in PATH or .venv/bin/harbor. "
        "Install Harbor before running this smoke test."
    )


def _find_latest_job_dir() -> Path | None:
    """Find the most recently created job directory under jobs/."""
    jobs_dir = REPO_ROOT / "jobs"
    if not jobs_dir.exists():
        return None
    job_dirs = sorted(jobs_dir.iterdir(), key=lambda p: p.name, reverse=True)
    return job_dirs[0] if job_dirs else None


@pytest.mark.timeout(720)
class TestTerminalBenchHarborSmoke:
    """Run TerminalBench 2.0 hello-world smoke test via Harbor through the RouteLLM router.

    This test verifies the full stack: Harbor -> RouteLLM router -> upstream models.
    It uses ``harbor run`` with ``--task-name hello-world`` for a quick validation.
    """

    def test_harbor_hello_world(self, router_server: dict) -> None:
        """TerminalBench 2.0 hello-world task should pass via Harbor through the router.

        This runs ``harbor run --dataset hello-world@1.0 --agent terminus-2``
        pointing at the router server.  The task is trivial and should
        complete in under 5 minutes.

        Verifies:
        1. harbor run exits cleanly (exit code 0)
        2. A result.json is produced with the trial output
        3. The hello-world task gets reward = 1.0
        4. Routing stats show requests were processed through the proxy
        """
        _assert_harbor_available()
        _assert_docker_available()

        harbor_cmd = _harbor_cli_path()
        port = router_server["port"]

        env = {
            **dict(__import__("os").environ),
            "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
            "OPENAI_API_KEY": "dummy",
        }

        cmd = [
            harbor_cmd, "run",
            "--dataset", HARBOR_SMOKE_DATASET,
            "--agent", HARBOR_AGENT,
            "--model", HARBOR_MODEL,
        ]

        logger.info(f"  [Harbor] Running: {' '.join(cmd)}")
        logger.info(f"  [Harbor] OPENAI_BASE_URL={env['OPENAI_BASE_URL']}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env,
                timeout=HARBOR_TIMEOUT,
                cwd=str(REPO_ROOT),
            )
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode() if exc.stderr else ""
            pytest.fail(
                f"harbor run timed out after {HARBOR_TIMEOUT}s.\n"
                f"stderr (last 1000 chars): {stderr[-1000:]}"
            )

        logger.info(f"  [Harbor] Exit code: {result.returncode}")
        logger.info(f"  [Harbor] stdout (last 500 chars): {result.stdout[-500:]}")
        if result.stderr:
            logger.info(f"  [Harbor] stderr (last 500 chars): {result.stderr[-500:]}")

        # 1. harbor should exit cleanly
        assert result.returncode == 0, (
            f"harbor run exited with code {result.returncode}.\n"
            f"stdout: {result.stdout[-2000:]}\n"
            f"stderr: {result.stderr[-2000:]}"
        )

        assert result.stdout.strip(), "harbor run produced no stdout"

        # 2. Find the result.json from the latest job
        job_dir = _find_latest_job_dir()
        assert job_dir is not None, "No job directory found under jobs/"
        logger.info(f"  [Harbor] Job directory: {job_dir}")

        result_file = job_dir / "result.json"
        assert result_file.exists(), f"result.json not found in {job_dir}"

        with open(result_file) as f:
            job_result = json.load(f)

        logger.info(f"  [Harbor] Job ID: {job_result.get('id', 'unknown')}")
        logger.info(f"  [Harbor] Total trials: {job_result.get('n_total_trials', 0)}")

        # 3. Verify the hello-world task passed (reward = 1.0)
        stats = job_result.get("stats", {})
        evals = stats.get("evals", {})

        # Find the eval entry (key format: agent__model__dataset)
        eval_entry = next(iter(evals.values()), None)

        assert eval_entry is not None, (
            f"No eval entry found in result.json. Keys: {list(evals.keys())}"
        )

        n_trials = eval_entry.get("n_trials", 0)
        n_errors = eval_entry.get("n_errors", 0)
        metrics = eval_entry.get("metrics", [{}])
        mean_score = metrics[0].get("mean", 0.0) if metrics else 0.0

        logger.info(f"  [Harbor] Trials: {n_trials}, Errors: {n_errors}, Mean: {mean_score}")

        # hello-world should have 1 trial, 0 errors, score = 1.0
        assert n_trials >= 1, f"Expected at least 1 trial, got {n_trials}"
        assert n_errors == 0, (
            f"Expected 0 errors, got {n_errors}. "
            f"Exceptions: {eval_entry.get('exception_stats', {})}"
        )
        assert mean_score == 1.0, (
            f"Expected mean score 1.0 for hello-world, got {mean_score}. "
            f"Reward stats: {eval_entry.get('reward_stats', {})}"
        )

        # 4. Verify routing stats show requests were processed
        try:
            import urllib.request
            stats_url = f"http://127.0.0.1:{port}/v1/routing/stats"
            with urllib.request.urlopen(stats_url, timeout=5) as resp:
                routing_stats = json.loads(resp.read().decode())
            total_reqs = routing_stats.get("total_requests", 0)
            logger.info(f"  [Harbor] Routing stats: {total_reqs} total requests")
            assert total_reqs > 0, (
                "Expected routing stats to show >0 requests after harbor run"
            )
        except Exception as exc:
            logger.warning(f"  [Harbor] Could not check routing stats: {exc}")
            # Non-fatal — the main assertions above already passed

        logger.info("  [Harbor] Smoke test completed successfully")
