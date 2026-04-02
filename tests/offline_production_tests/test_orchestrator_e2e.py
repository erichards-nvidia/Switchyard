"""E2E integration tests for the orchestrator server.

These tests launch the orchestrator as an HTTP server subprocess (via
``nemo_switchyard.server.run_orchestrator_server``), send real HTTP
requests, and validate the responses — the same pattern used by
``test_routellm_router.py``.

Prerequisites:
    - NVIDIA_API_KEY environment variable or secrets/secrets.json

Run with:
    # All orchestrator E2E tests:
    pytest tests/offline_production_tests/test_orchestrator_e2e.py -v

    # A single class:
    pytest tests/offline_production_tests/test_orchestrator_e2e.py -v -k TestOrchestratorServerLifecycle
    pytest tests/offline_production_tests/test_orchestrator_e2e.py -v -k TestOrchestratorServerChatCompletion
    pytest tests/offline_production_tests/test_orchestrator_e2e.py -v -k TestOrchestratorServerStreaming
    pytest tests/offline_production_tests/test_orchestrator_e2e.py -v -k TestOrchestratorServerWithSpecialists
"""

import json
import logging
import os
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

pytestmark = pytest.mark.integration

logger = logging.getLogger("offline_tests.orchestrator_server")

ORCHESTRATOR_MODEL = "openai/openai/gpt-5.2"

SERVER_STARTUP_TIMEOUT = 120.0
RATE_LIMIT_DELAY_SECONDS = 5.0
HTTP_TIMEOUT = 120
HTTP_MAX_RETRIES = 3
HTTP_RETRY_BACKOFF = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _post_with_retry(
    url: str,
    json_body: dict,
    headers: dict | None = None,
    timeout: int = HTTP_TIMEOUT,
    max_retries: int = HTTP_MAX_RETRIES,
    backoff: int = HTTP_RETRY_BACKOFF,
) -> requests.Response:
    last_exc: Exception | None = None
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
    return response  # type: ignore[possibly-undefined]


def _start_orchestrator_server(
    port: int,
    api_key: str,
    api_base: str,
    orchestrator_model: str = ORCHESTRATOR_MODEL,
    strong_model: str | None = None,
    weak_model: str | None = None,
) -> subprocess.Popen:
    """Start an orchestrator server subprocess."""
    cmd = [
        sys.executable, "-m", "nemo_switchyard.server.run_orchestrator_server",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--orchestrator-model", orchestrator_model,
        "--api-key", api_key,
        "--api-base", api_base,
    ]
    if strong_model:
        cmd.extend(["--strong-model", strong_model])
    if weak_model:
        cmd.extend(["--weak-model", weak_model])

    logger.info(f"[OrchestratorServer] Starting: {' '.join(cmd)}")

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
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        logger.warning("[OrchestratorServer] Server did not stop gracefully, killing...")
        proc.kill()
        proc.wait()


# ---------------------------------------------------------------------------
# Rate-limit fixture
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _rate_limit_delay():
    yield
    logger.debug(f"  [RateLimit] Sleeping {RATE_LIMIT_DELAY_SECONDS}s between tests...")
    time.sleep(RATE_LIMIT_DELAY_SECONDS)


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
def orchestrator_server(nvidia_config) -> Generator[dict, None, None]:
    """Start a module-scoped orchestrator server (no specialists)."""
    port = find_free_port()

    logger.info("")
    logger.info(f"[OrchestratorServer] {'='*60}")
    logger.info("[OrchestratorServer] Starting MODULE-SCOPED orchestrator server")
    logger.info(f"[OrchestratorServer] {'='*60}")
    logger.info(f"[OrchestratorServer] Port: {port}")
    logger.info(f"[OrchestratorServer] Backend: {nvidia_config['base_url']}")
    logger.info(f"[OrchestratorServer] Model: {ORCHESTRATOR_MODEL}")
    logger.info(f"[OrchestratorServer] {'='*60}")

    proc = _start_orchestrator_server(
        port=port,
        api_key=nvidia_config["api_key"],
        api_base=nvidia_config["base_url"],
    )

    logger.info("[OrchestratorServer] Waiting for server to be ready...")
    server_ready = wait_for_server(
        port,
        timeout=SERVER_STARTUP_TIMEOUT,
        server_name="OrchestratorServer",
    )
    if not server_ready:
        _stop_server(proc)
        stdout = proc.stdout.read().decode() if proc.stdout else ""
        stderr = proc.stderr.read().decode() if proc.stderr else ""
        pytest.fail(
            f"Orchestrator server failed to start within {SERVER_STARTUP_TIMEOUT}s.\n"
            f"stdout: {stdout[:2000]}\n"
            f"stderr: {stderr[:2000]}"
        )

    base_url = f"http://127.0.0.1:{port}"
    logger.info(f"[OrchestratorServer] Server ready at {base_url}")

    yield {
        "process": proc,
        "port": port,
        "base_url": base_url,
        "health_url": f"{base_url}/health",
        "api_url": f"{base_url}/v1/chat/completions",
        "model": ORCHESTRATOR_MODEL,
    }

    logger.info("[OrchestratorServer] Shutting down module orchestrator server...")
    _stop_server(proc)
    logger.info("[OrchestratorServer] Module orchestrator server stopped")


# ============================================================================
# TestOrchestratorServerLifecycle
# ============================================================================


class TestOrchestratorServerLifecycle:
    """Verify the orchestrator server starts, responds to health checks, and stops."""

    def test_server_health_endpoint(self, orchestrator_server: dict) -> None:
        response = requests.get(orchestrator_server["health_url"], timeout=5)
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )
        data = response.json()
        assert "status" in data
        assert data["status"] in ("ok", "healthy")
        logger.info(f"  [Health] {data}")

    def test_server_process_is_running(self, orchestrator_server: dict) -> None:
        proc = orchestrator_server["process"]
        assert proc.poll() is None, (
            f"Server process exited unexpectedly with code {proc.returncode}"
        )
        logger.info(f"  [Process] PID={proc.pid}, running=True")

    def test_models_endpoint_returns_501(self, orchestrator_server: dict) -> None:
        """The orchestrator strategy does not implement list_models, so 501 is expected."""
        models_url = f"{orchestrator_server['base_url']}/v1/models"
        response = requests.get(models_url, timeout=5)
        assert response.status_code == 501, (
            f"Expected 501, got {response.status_code}: {response.text}"
        )
        logger.info("  [Models] Returned 501 (not supported) as expected")


# ============================================================================
# TestOrchestratorServerChatCompletion
# ============================================================================


class TestOrchestratorServerChatCompletion:
    """Verify chat completions work end-to-end through the orchestrator server."""

    def test_simple_completion(self, orchestrator_server: dict) -> None:
        response = _post_with_retry(
            orchestrator_server["api_url"],
            json_body={
                "model": orchestrator_server["model"],
                "messages": [{"role": "user", "content": "Say hello in one word."}],
            },
            headers={"Authorization": "Bearer dummy"},
        )
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text[:500]}"
        )
        data = response.json()
        assert "choices" in data
        assert len(data["choices"]) > 0
        content = data["choices"][0]["message"]["content"]
        assert content, f"Expected non-empty content, got: {content!r}"
        logger.info(f"  [Simple] model={data.get('model')}, content={content!r}")

    def test_completion_with_system_message(self, orchestrator_server: dict) -> None:
        response = _post_with_retry(
            orchestrator_server["api_url"],
            json_body={
                "model": orchestrator_server["model"],
                "messages": [
                    {"role": "system", "content": "Always reply with exactly one word."},
                    {"role": "user", "content": "What is 2+2?"},
                ],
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

    def test_completion_returns_usage(self, orchestrator_server: dict) -> None:
        response = _post_with_retry(
            orchestrator_server["api_url"],
            json_body={
                "model": orchestrator_server["model"],
                "messages": [{"role": "user", "content": "What is 2+2?"}],
            },
            headers={"Authorization": "Bearer dummy"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "usage" in data, f"Response missing 'usage': {data}"
        usage = data["usage"]
        assert usage.get("prompt_tokens", 0) > 0
        assert usage.get("completion_tokens", 0) > 0
        assert usage.get("total_tokens", 0) > 0
        logger.info(
            f"  [Usage] prompt={usage['prompt_tokens']}, "
            f"completion={usage['completion_tokens']}, total={usage['total_tokens']}"
        )

    def test_response_structure(self, orchestrator_server: dict) -> None:
        """Verify the Chat Completions response has all required top-level fields."""
        response = _post_with_retry(
            orchestrator_server["api_url"],
            json_body={
                "model": orchestrator_server["model"],
                "messages": [{"role": "user", "content": "Say OK."}],
            },
            headers={"Authorization": "Bearer dummy"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert data["object"] == "chat.completion"
        assert "model" in data
        assert "created" in data
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["choices"][0]["message"]["role"] == "assistant"
        logger.info(f"  [Structure] id={data['id']}, model={data['model']}")


# ============================================================================
# TestOrchestratorServerStreaming
# ============================================================================


class TestOrchestratorServerStreaming:
    """Verify SSE streaming works through the orchestrator server."""

    def test_streaming_returns_sse_chunks(self, orchestrator_server: dict) -> None:
        response = requests.post(
            orchestrator_server["api_url"],
            json={
                "model": orchestrator_server["model"],
                "messages": [{"role": "user", "content": "Say hello in one word."}],
                "stream": True,
            },
            headers={"Authorization": "Bearer dummy"},
            stream=True,
            timeout=HTTP_TIMEOUT,
        )
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text[:500]}"
        )

        chunks = []
        for line in response.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8")
            if decoded.startswith("data: ") and decoded != "data: [DONE]":
                chunk = json.loads(decoded[6:])
                chunks.append(chunk)

        assert len(chunks) >= 2, f"Expected >=2 chunks, got {len(chunks)}"

        last = chunks[-1]
        assert last["choices"][0]["finish_reason"] == "stop"

        text_parts = [
            c["choices"][0]["delta"].get("content", "")
            for c in chunks
            if c["choices"][0]["delta"].get("content")
        ]
        full_text = "".join(text_parts)
        assert len(full_text) > 0, "Concatenated stream text should be non-empty"
        logger.info(f"  [Stream] {len(chunks)} chunks, text={full_text!r}")

    def test_streaming_chunks_share_id(self, orchestrator_server: dict) -> None:
        response = requests.post(
            orchestrator_server["api_url"],
            json={
                "model": orchestrator_server["model"],
                "messages": [{"role": "user", "content": "Say OK."}],
                "stream": True,
            },
            headers={"Authorization": "Bearer dummy"},
            stream=True,
            timeout=HTTP_TIMEOUT,
        )
        assert response.status_code == 200

        ids = set()
        for line in response.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8")
            if decoded.startswith("data: ") and decoded != "data: [DONE]":
                chunk = json.loads(decoded[6:])
                ids.add(chunk["id"])

        assert len(ids) == 1, f"Expected one consistent id, got {ids}"
        logger.info(f"  [StreamIds] Consistent id: {ids.pop()}")


# ============================================================================
# TestOrchestratorServerWithSpecialists
# ============================================================================


class TestOrchestratorServerWithSpecialists:
    """Start a server with specialist models and verify completions work."""

    @pytest.fixture(scope="class")
    def specialist_server(self, nvidia_config) -> Generator[dict, None, None]:
        port = find_free_port()

        logger.info(f"[SpecialistServer] Starting with specialists on port {port}")
        proc = _start_orchestrator_server(
            port=port,
            api_key=nvidia_config["api_key"],
            api_base=nvidia_config["base_url"],
            strong_model=ORCHESTRATOR_MODEL,
            weak_model="nvidia/nvidia/nemotron-3-super-preview",
        )

        server_ready = wait_for_server(
            port, timeout=SERVER_STARTUP_TIMEOUT, server_name="SpecialistServer",
        )
        if not server_ready:
            _stop_server(proc)
            stdout = proc.stdout.read().decode() if proc.stdout else ""
            stderr = proc.stderr.read().decode() if proc.stderr else ""
            pytest.fail(
                f"Specialist orchestrator server failed to start.\n"
                f"stdout: {stdout[:2000]}\nstderr: {stderr[:2000]}"
            )

        base_url = f"http://127.0.0.1:{port}"
        logger.info(f"[SpecialistServer] Ready at {base_url}")

        yield {
            "process": proc,
            "port": port,
            "base_url": base_url,
            "api_url": f"{base_url}/v1/chat/completions",
            "model": ORCHESTRATOR_MODEL,
        }

        logger.info("[SpecialistServer] Shutting down...")
        _stop_server(proc)

    def test_completion_with_specialists(self, specialist_server: dict) -> None:
        response = _post_with_retry(
            specialist_server["api_url"],
            json_body={
                "model": specialist_server["model"],
                "messages": [
                    {"role": "user", "content": "What is 7 * 8? Reply with just the number."},
                ],
            },
            headers={"Authorization": "Bearer dummy"},
        )
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text[:500]}"
        )
        data = response.json()
        assert data["choices"][0]["message"]["content"]
        logger.info(
            f"  [Specialist] content={data['choices'][0]['message']['content']!r}"
        )

    def test_specialist_server_health(self, specialist_server: dict) -> None:
        response = requests.get(
            f"{specialist_server['base_url']}/health", timeout=5,
        )
        assert response.status_code == 200
