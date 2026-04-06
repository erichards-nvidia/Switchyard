"""Production offline tests for the GET /v1/models endpoint on a RouteLLM server.

Previously, the models endpoint proxied to the upstream backend and returned
*every* model available there.  Now it returns only the models that the
router's strategy chain actually uses — the strong model, the weak model,
and the litellm routing backend.

Prerequisites:
    - NVIDIA_API_KEY environment variable or secrets/secrets.json
    - routellm must be installed (included in base install)

Run with:
    pytest tests/offline_production_tests/test_routellm_models_endpoint.py -v
"""

import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Generator

import pytest
import requests

from tests.offline_production_tests.conftest import (
    REPO_ROOT,
    find_free_port,
    get_nvidia_config,
    wait_for_server,
)

pytestmark = pytest.mark.integration

logger = logging.getLogger("offline_tests.routellm_models")

STRONG_MODEL = "openai/aws/anthropic/claude-opus-4-5"
WEAK_MODEL = "openai/nvidia/nvidia/nemotron-3-super-preview"

DEFAULT_ROUTER_TYPE = "bert"
DEFAULT_THRESHOLD = 0.3

ROUTER_SERVER_STARTUP_TIMEOUT = 120.0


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

    env = os.environ.copy()
    env.setdefault("OPENAI_API_KEY", api_key)

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
        env=env,
    )


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nvidia_config():
    config = get_nvidia_config()
    if not config["api_key"]:
        pytest.skip(
            "NVIDIA API key not found. Set NVIDIA_API_KEY environment variable "
            "or create secrets/secrets.json"
        )
    return config


@pytest.fixture(scope="module")
def require_routellm():
    pytest.importorskip("routellm", reason="routellm is not installed")


@pytest.fixture(scope="module")
def router_server(
    nvidia_config, require_routellm
) -> Generator[dict, None, None]:
    port = find_free_port()

    logger.info("")
    logger.info(f"[RouterModels] {'='*60}")
    logger.info("[RouterModels] Starting router server for models endpoint test")
    logger.info(f"[RouterModels] Port: {port}")
    logger.info(f"[RouterModels] Strong: {STRONG_MODEL}")
    logger.info(f"[RouterModels] Weak:   {WEAK_MODEL}")
    logger.info(f"[RouterModels] {'='*60}")

    proc = _start_router_server(
        port=port,
        api_key=nvidia_config["api_key"],
        api_base=nvidia_config["base_url"],
    )

    server_ready = wait_for_server(
        port,
        timeout=ROUTER_SERVER_STARTUP_TIMEOUT,
        server_name="RouterModels",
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
    logger.info(f"[RouterModels] Server ready at {base_url}")

    yield {
        "process": proc,
        "port": port,
        "base_url": base_url,
        "strong_model": STRONG_MODEL,
        "weak_model": WEAK_MODEL,
    }

    logger.info("[RouterModels] Shutting down server...")
    _stop_server(proc)
    logger.info("[RouterModels] Server stopped")


# ============================================================================
# Tests
# ============================================================================


class TestRouteLLMModelsEndpoint:
    """Verify GET /v1/models returns only the router's configured models."""

    def test_models_endpoint_returns_200(self, router_server: dict) -> None:
        """The /v1/models endpoint should be registered and return 200."""
        response = requests.get(
            f"{router_server['base_url']}/v1/models", timeout=10
        )
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )
        body = response.json()
        assert body["object"] == "list"
        assert isinstance(body["data"], list)
        logger.info(f"  [Models] Returned {len(body['data'])} model entries")

    def test_models_only_shows_router_models(self, router_server: dict) -> None:
        """The models list should contain only models configured in the router,
        not the entire upstream catalog."""
        response = requests.get(
            f"{router_server['base_url']}/v1/models", timeout=10
        )
        data = response.json()["data"]

        model_ids = {entry["model"] for entry in data if "model" in entry}

        assert router_server["strong_model"] in model_ids, (
            f"Strong model {router_server['strong_model']!r} not in models: {model_ids}"
        )
        assert router_server["weak_model"] in model_ids, (
            f"Weak model {router_server['weak_model']!r} not in models: {model_ids}"
        )

        # The upstream NVIDIA API has hundreds of models.
        # The router should return exactly the configured strong + weak models
        # (plus dedicated backends if configured separately).
        assert len(data) <= 4, (
            f"Expected at most 4 model entries (strong + weak + possible direct backends), "
            f"got {len(data)} — the endpoint may be proxying the full upstream catalog. "
            f"Models: {model_ids}"
        )

        logger.info(f"  [Models] model_ids={model_ids}")

    def test_each_entry_has_strategy_annotation(self, router_server: dict) -> None:
        """Each model entry should include the strategy class that owns it."""
        response = requests.get(
            f"{router_server['base_url']}/v1/models", timeout=10
        )
        data = response.json()["data"]

        for entry in data:
            assert "strategy" in entry, f"Entry missing 'strategy' key: {entry}"
            assert "NemoSwitchyardRouteLLMStrategy" in entry["strategy"], (
                f"Expected RouteLLM strategy, got: {entry['strategy']}"
            )

        logger.info("  [Models] All entries annotated with strategy name")

    def test_entries_have_required_fields(self, router_server: dict) -> None:
        """Each model entry should have id, object, type, base_url, model, and role."""
        response = requests.get(
            f"{router_server['base_url']}/v1/models", timeout=10
        )
        data = response.json()["data"]

        for entry in data:
            assert "id" in entry, f"Entry missing 'id': {entry}"
            assert "object" in entry, f"Entry missing 'object': {entry}"
            assert entry["object"] == "model"
            assert "type" in entry, f"Entry missing 'type': {entry}"
            assert "base_url" in entry, f"Entry missing 'base_url': {entry}"
            assert "model" in entry, f"Entry missing 'model': {entry}"
            assert "role" in entry, f"Entry missing 'role': {entry}"
            assert entry["role"] in ("strong", "weak"), (
                f"Expected role 'strong' or 'weak', got {entry['role']!r}"
            )

        logger.info("  [Models] All entries have required fields")

    def test_models_not_proxied_from_upstream(self, router_server: dict) -> None:
        """The response should NOT contain models that exist only in the upstream
        catalog (i.e. models we did not configure as strong or weak)."""
        response = requests.get(
            f"{router_server['base_url']}/v1/models", timeout=10
        )
        data = response.json()["data"]
        model_ids = {entry.get("model") for entry in data}

        # These are popular models on the NVIDIA API that we did NOT configure.
        # If any appear, the endpoint is proxying the full upstream catalog.
        upstream_only_models = {
            "meta/llama-3.1-405b-instruct",
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "google/gemma-2-9b-it",
        }
        leaked = model_ids & upstream_only_models
        assert not leaked, (
            f"Upstream-only models leaked into /v1/models: {leaked}. "
            f"The endpoint should only list router-configured models."
        )

        logger.info("  [Models] No upstream-only models leaked")
