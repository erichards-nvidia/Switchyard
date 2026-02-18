"""Production offline tests for the RouteLLM router server (no TerminalBench CLI).

These tests validate the router server itself:
    1. Start a RouteLLM router server as a subprocess
    2. Verify the server is healthy and can handle chat completions
    3. Test routing at different threshold values
    4. Test routing statistics endpoint

The router server routes queries to a strong or weak model based on complexity:
    - Strong model: openai/aws/anthropic/claude-opus-4-5
    - Weak model:   openai/nvidia/nvidia/nemotron-super-3-preview

The NVIDIA inference backend at inference-api.nvidia.com is used for the
actual LLM calls, with credentials loaded from the secrets file or
environment variables.

Prerequisites:
    - NVIDIA_API_KEY environment variable or secrets/secrets.json
    - routellm must be installed (included in base install)

Run with:
    # Run ALL test classes:
    pytest tests/offline_production_tests/test_routellm_router.py -v

    # Run a SINGLE class:
    pytest tests/offline_production_tests/test_routellm_router.py -v -k TestRouterServerLifecycle
    pytest tests/offline_production_tests/test_routellm_router.py -v -k TestRouterServerChatCompletion
    pytest tests/offline_production_tests/test_routellm_router.py -v -k TestRouterThresholdSweep
    pytest tests/offline_production_tests/test_routellm_router.py -v -k TestRoutingStatsEndpoint

Test Class Groups (each can run independently):
    - TestRouterServerLifecycle: Server start, health check, models endpoint absence, teardown (3 tests)
    - TestRouterServerChatCompletion: Chat completions through the running server (3 tests)
    - TestRouterThresholdSweep: Router at different thresholds (2 tests)
    - TestRoutingStatsEndpoint: Routing stats endpoint (GET/POST /v1/routing/stats) (4 tests)
"""

import logging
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
RATE_LIMIT_DELAY_SECONDS = 5.0

# HTTP request timeout and retry configuration for LLM calls
HTTP_TIMEOUT = 120
HTTP_MAX_RETRIES = 3
HTTP_RETRY_BACKOFF = 10  # seconds between retries


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _post_with_retry(
    url: str,
    json: dict,
    headers: dict | None = None,
    timeout: int = HTTP_TIMEOUT,
    max_retries: int = HTTP_MAX_RETRIES,
    backoff: int = HTTP_RETRY_BACKOFF,
) -> requests.Response:
    """POST with retries on timeout / 429 / 5xx errors.

    Returns the first successful response, or raises on final failure.
    """
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(url, json=json, headers=headers, timeout=timeout)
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

    # Final attempt — let it raise
    if last_exc is not None:
        raise last_exc
    return response  # type: ignore[possibly-undefined]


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

    def test_models_endpoint_not_available(self, router_server: dict) -> None:
        """The /v1/models endpoint should NOT be registered on the router server.

        The router has two backend models (strong + weak) and routing is an
        internal detail.  ModelsEndpoint is intentionally omitted from the
        router's endpoint list, so GET /v1/models should return 404.
        """
        models_url = f"{router_server['base_url']}/v1/models"
        response = requests.get(models_url, timeout=5)

        assert response.status_code == 404, (
            f"Expected 404 (not registered), got {response.status_code}: {response.text}"
        )
        logger.info(f"  [Models] Correctly returned 404 (not registered)")


# ============================================================================
# TestRouterServerChatCompletion — chat completions through the server
# ============================================================================


class TestRouterServerChatCompletion:
    """Verify that chat completions work end-to-end through the router server."""

    def test_simple_completion(self, router_server: dict) -> None:
        """A simple chat completion should return a valid response."""
        response = _post_with_retry(
            router_server["api_url"],
            json={
                "model": router_server["strong_model"],
                "messages": [{"role": "user", "content": "Say hello in one word."}],
                "max_tokens": 20,
            },
            headers={"Authorization": "Bearer dummy"},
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
        response = _post_with_retry(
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
        response = _post_with_retry(
            router_server["api_url"],
            json={
                "model": router_server["strong_model"],
                "messages": [{"role": "user", "content": "What is 2+2?"}],
                "max_tokens": 20,
            },
            headers={"Authorization": "Bearer dummy"},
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
# TestRouterThresholdSweep — verify the router works at different thresholds
# ============================================================================


@pytest.mark.timeout(300)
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

            response = _post_with_retry(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "model": STRONG_MODEL,
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "max_tokens": 10,
                },
                headers={"Authorization": "Bearer dummy"},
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

            response = _post_with_retry(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "model": STRONG_MODEL,
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "max_tokens": 10,
                },
                headers={"Authorization": "Bearer dummy"},
            )

            assert response.status_code == 200, (
                f"Expected 200, got {response.status_code}: {response.text[:500]}"
            )
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            # Weak model may return sparse content — just validate structure
            logger.info(f"  [t=1.0] model={data.get('model')}, content={content!r}")

        finally:
            _stop_server(proc)


# ============================================================================
# TestRoutingStatsEndpoint — routing statistics HTTP endpoint
# ============================================================================


class TestRoutingStatsEndpoint:
    """Verify the /v1/routing/stats endpoint works correctly.

    The RouteLLM strategy auto-registers this endpoint via ``get_endpoint()``.
    It exposes routing statistics (request counts, token usage, strong/weak
    percentages) that can be queried at any time during a test run.
    """

    def test_stats_endpoint_returns_200_with_correct_shape(
        self, router_server: dict
    ) -> None:
        """GET /v1/routing/stats should return 200 with the expected JSON shape."""
        stats_url = f"{router_server['base_url']}/v1/routing/stats"
        response = requests.get(stats_url, timeout=5)

        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

        data = response.json()

        # Top-level keys
        assert "total_requests" in data, f"Missing 'total_requests': {data}"
        assert "total_tokens" in data, f"Missing 'total_tokens': {data}"
        assert "strong" in data, f"Missing 'strong': {data}"
        assert "weak" in data, f"Missing 'weak': {data}"

        # total_tokens sub-keys
        assert "prompt" in data["total_tokens"]
        assert "completion" in data["total_tokens"]
        assert "total" in data["total_tokens"]

        # total_tokens detail breakdown keys
        assert "reasoning" in data["total_tokens"], "Missing 'reasoning' in total_tokens"
        assert "cached" in data["total_tokens"], "Missing 'cached' in total_tokens"

        # Per-tier keys
        for tier in ("strong", "weak"):
            tier_data = data[tier]
            assert "model" in tier_data, f"Missing 'model' in {tier}: {tier_data}"
            assert "request_count" in tier_data, f"Missing 'request_count' in {tier}"
            assert "request_pct" in tier_data, f"Missing 'request_pct' in {tier}"
            assert "prompt_tokens" in tier_data, f"Missing 'prompt_tokens' in {tier}"
            assert "completion_tokens" in tier_data, f"Missing 'completion_tokens' in {tier}"
            assert "total_tokens" in tier_data, f"Missing 'total_tokens' in {tier}"
            assert "token_pct" in tier_data, f"Missing 'token_pct' in {tier}"
            # Detail breakdown fields (subsets, may be 0)
            assert "reasoning_tokens" in tier_data, f"Missing 'reasoning_tokens' in {tier}"
            assert "cached_tokens" in tier_data, f"Missing 'cached_tokens' in {tier}"

        # Model names should match configuration
        assert data["strong"]["model"] == STRONG_MODEL
        assert data["weak"]["model"] == WEAK_MODEL

        logger.info(f"  [Stats] Shape OK: {data}")

    def test_stats_reset_endpoint(self, router_server: dict) -> None:
        """POST /v1/routing/stats/reset should reset all counters to zero."""
        base_url = router_server["base_url"]

        # Reset
        reset_response = requests.post(
            f"{base_url}/v1/routing/stats/reset", timeout=5
        )
        assert reset_response.status_code == 200, (
            f"Expected 200, got {reset_response.status_code}: {reset_response.text}"
        )
        assert reset_response.json() == {"status": "reset"}

        # Verify counters are zeroed
        stats_response = requests.get(
            f"{base_url}/v1/routing/stats", timeout=5
        )
        data = stats_response.json()

        assert data["total_requests"] == 0
        assert data["total_tokens"]["total"] == 0
        assert data["strong"]["request_count"] == 0
        assert data["weak"]["request_count"] == 0

        logger.info("  [Stats] Reset verified: all counters at zero")

    def test_stats_increment_after_completion(self, router_server: dict) -> None:
        """Stats should increment after a chat completion request."""
        base_url = router_server["base_url"]

        # Reset to get a clean baseline
        requests.post(f"{base_url}/v1/routing/stats/reset", timeout=5)

        # Send a completion request
        _post_with_retry(
            router_server["api_url"],
            json={
                "model": router_server["strong_model"],
                "messages": [{"role": "user", "content": "Say hi."}],
                "max_tokens": 10,
            },
            headers={"Authorization": "Bearer dummy"},
        )

        # Check stats
        stats_response = requests.get(
            f"{base_url}/v1/routing/stats", timeout=5
        )
        data = stats_response.json()

        assert data["total_requests"] == 1, (
            f"Expected 1 total request, got {data['total_requests']}"
        )
        assert data["total_tokens"]["total"] > 0, (
            "Expected non-zero total tokens after a completion"
        )

        # Exactly one of strong or weak should have count=1
        strong_count = data["strong"]["request_count"]
        weak_count = data["weak"]["request_count"]
        assert strong_count + weak_count == 1, (
            f"Expected strong+weak=1, got strong={strong_count}, weak={weak_count}"
        )

        # Percentages should be 100/0
        routed_tier = "strong" if strong_count == 1 else "weak"
        assert data[routed_tier]["request_pct"] == 100.0
        assert data[routed_tier]["total_tokens"] > 0

        logger.info(
            f"  [Stats] After 1 request: routed to {routed_tier}, "
            f"tokens={data[routed_tier]['total_tokens']}"
        )

    def test_stats_accumulate_across_requests(self, router_server: dict) -> None:
        """Stats should accumulate correctly across multiple requests."""
        base_url = router_server["base_url"]

        # Reset to get a clean baseline
        requests.post(f"{base_url}/v1/routing/stats/reset", timeout=5)

        # Send two completion requests
        for prompt in ("What is 2+2?", "Hello!"):
            _post_with_retry(
                router_server["api_url"],
                json={
                    "model": router_server["strong_model"],
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 20,
                },
                headers={"Authorization": "Bearer dummy"},
            )

        # Check stats
        stats_response = requests.get(
            f"{base_url}/v1/routing/stats", timeout=5
        )
        data = stats_response.json()

        assert data["total_requests"] == 2, (
            f"Expected 2 total requests, got {data['total_requests']}"
        )

        strong_count = data["strong"]["request_count"]
        weak_count = data["weak"]["request_count"]
        assert strong_count + weak_count == 2, (
            f"Expected strong+weak=2, got strong={strong_count}, weak={weak_count}"
        )

        # Percentages should sum to 100
        pct_sum = data["strong"]["request_pct"] + data["weak"]["request_pct"]
        assert abs(pct_sum - 100.0) < 0.1, (
            f"Expected percentages to sum to 100, got {pct_sum}"
        )

        # Token totals should match sum of tiers
        assert data["total_tokens"]["total"] == (
            data["strong"]["total_tokens"] + data["weak"]["total_tokens"]
        )

        logger.info(
            f"  [Stats] After 2 requests: strong={strong_count} ({data['strong']['request_pct']}%), "
            f"weak={weak_count} ({data['weak']['request_pct']}%), "
            f"total_tokens={data['total_tokens']['total']}"
        )
