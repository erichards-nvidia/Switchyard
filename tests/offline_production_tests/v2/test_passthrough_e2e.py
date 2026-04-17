"""Production end-to-end smoke test for ``SwitchyardV2`` passthrough.

Exercises the real V2 production path end-to-end::

    nemo-switchyard-v2 passthrough → HTTP (127.0.0.1) → NVIDIA API → response

Unlike :mod:`tests.test_switchyard_v2_integration` — which uses FastAPI's
``TestClient`` in-process with a mocked ``acompletion`` — this test
subprocess-launches the full ``run_server_v2`` CLI entry point and hits
the real backend.  It's the V2 counterpart to the V1 subprocess tests in
the parent ``tests/offline_production_tests/`` directory.

Prerequisites:
    - ``NVIDIA_API_KEY`` env var, or ``secrets/secrets.json`` with a
      ``nvidia`` section (``api_key``, ``base_url``, ``model``)

Run with::

    pytest tests/offline_production_tests/v2/test_passthrough_e2e.py -v
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from typing import Generator

import pytest
import requests

from tests.offline_production_tests.conftest import (
    REPO_ROOT,
    find_free_port,
    get_nvidia_config,
    stop_server_subprocess,
    wait_for_server,
)

pytestmark = pytest.mark.integration

logger = logging.getLogger("offline_tests.v2.passthrough")

V2_SERVER_STARTUP_TIMEOUT = 60.0


# ---------------------------------------------------------------------------
# Server subprocess
# ---------------------------------------------------------------------------


def _start_v2_passthrough_server(
    port: int,
    api_key: str,
    base_url: str,
) -> subprocess.Popen:
    """Launch ``nemo-switchyard-v2 passthrough`` as a subprocess.

    Invoked via ``python -m nemo_switchyard.foundation.server.run_server_v2``
    (not ``.venv/bin/nemo-switchyard-v2``) so the test is independent of
    whether the editable-install script shim has been regenerated.
    """
    cmd = [
        sys.executable, "-m", "nemo_switchyard.foundation.server.run_server_v2",
        "passthrough",
        "--host", "127.0.0.1",
        "--port", str(port),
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nvidia_config() -> dict:
    config = get_nvidia_config()
    if not config["api_key"]:
        pytest.skip(
            "NVIDIA API key not found. Set NVIDIA_API_KEY or add "
            "secrets/secrets.json with a 'nvidia' section."
        )
    return config


@pytest.fixture(scope="module")
def v2_passthrough_server(nvidia_config: dict) -> Generator[dict, None, None]:
    """Start a real ``SwitchyardV2`` passthrough server on a free port."""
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


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSwitchyardV2PassthroughE2E:
    """Real HTTP → SwitchyardV2 chain → real NVIDIA API round-trip."""

    def test_say_hi_get_response_back(self, v2_passthrough_server: dict) -> None:
        """``POST /v1/chat/completions`` with "hi" round-trips successfully.

        Validates the minimum contract of the V2 passthrough chain:

        * server starts cleanly
        * the OpenAI Chat Completions inbound surface is wired up
        * the backend forwards the request to NVIDIA and returns a well-formed
          ``chat.completion`` response
        * non-empty assistant text comes back (in ``content`` for
          non-reasoning models, or ``reasoning_content`` for reasoning
          models that still had tokens left in their thinking phase)

        ``max_tokens`` is deliberately generous to accommodate *reasoning*
        models (e.g. Qwen 3.5 / GPT-5 series) that spend the first several
        hundred tokens on internal ``reasoning_content`` before emitting
        user-visible ``content``.
        """
        response = requests.post(
            f"{v2_passthrough_server['base_url']}/v1/chat/completions",
            json={
                "model": v2_passthrough_server["model"],
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2048,
            },
            timeout=60,
        )
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

        body = response.json()
        assert body["object"] == "chat.completion", (
            f"Expected OpenAI chat.completion object, got: {body}"
        )
        assert "choices" in body and len(body["choices"]) >= 1, (
            f"No choices in response: {body}"
        )

        choice = body["choices"][0]
        message = choice["message"]
        assert message["role"] == "assistant"

        # Accept either user-visible ``content`` (non-reasoning models)
        # or ``reasoning_content`` (reasoning models whose output was
        # truncated mid-thinking).  Both prove the chain faithfully
        # carried the backend response back to the client — which is
        # what the passthrough smoke test is meant to verify.
        content = message.get("content")
        reasoning = message.get("reasoning_content")
        assert content or reasoning, (
            f"No assistant text in either 'content' or 'reasoning_content' "
            f"(finish_reason={choice.get('finish_reason')!r}): {body}"
        )

        logger.info(f"  [V2] finish_reason:       {choice.get('finish_reason')!r}")
        if content:
            logger.info(f"  [V2] content[:100]:      {content[:100]!r}")
        if reasoning:
            logger.info(f"  [V2] reasoning[:100]:    {reasoning[:100]!r}")

    def test_say_hi_streaming(self, v2_passthrough_server: dict) -> None:
        """``POST /v1/chat/completions`` with ``stream: true`` returns SSE frames.

        Validates the same-format V2 streaming contract end-to-end:

        * server accepts ``stream: true`` and responds with
          ``Content-Type: text/event-stream``
        * at least one ``data: {...}`` frame carries a well-formed
          ``chat.completion.chunk`` payload
        * the stream terminates with ``data: [DONE]``
        * at least one delta has non-empty text (``content`` for
          standard models, ``reasoning`` for reasoning models that
          emit thinking tokens before giving up mid-stream)

        ``max_tokens`` is intentionally generous for the same reason as
        the non-streaming test above — reasoning models burn the first
        several hundred tokens on internal thought.
        """
        response = requests.post(
            f"{v2_passthrough_server['base_url']}/v1/chat/completions",
            json={
                "model": v2_passthrough_server["model"],
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2048,
                "stream": True,
            },
            timeout=60,
            stream=True,
        )
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )
        assert response.headers.get("content-type", "").startswith(
            "text/event-stream"
        ), (
            f"Expected text/event-stream, got "
            f"{response.headers.get('content-type')!r}"
        )

        # Collect raw SSE ``data:`` payloads so we can spot the [DONE]
        # terminator and parse chunk bodies.
        data_payloads: list[str] = []
        for raw in response.iter_lines(decode_unicode=True):
            if raw is None:
                continue
            line = raw.strip()
            if line.startswith("data: "):
                data_payloads.append(line[len("data: "):])

        assert data_payloads, "expected at least one SSE data frame"
        assert data_payloads[-1] == "[DONE]", (
            f"expected stream to end with [DONE], got "
            f"{data_payloads[-1]!r} (full tail={data_payloads[-3:]!r})"
        )

        # Parse every non-terminator frame and confirm they look like
        # chat.completion.chunk objects, then confirm at least one delta
        # produced visible text or reasoning tokens.
        chunk_payloads = [json.loads(p) for p in data_payloads[:-1]]
        assert all(
            p.get("object") == "chat.completion.chunk" for p in chunk_payloads
        ), "unexpected object type in one or more SSE frames"

        saw_text = False
        for chunk in chunk_payloads:
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning"):
                    saw_text = True
                    break
            if saw_text:
                break

        assert saw_text, (
            "no delta carried visible content or reasoning tokens; "
            f"first 3 chunks={chunk_payloads[:3]!r}"
        )

        logger.info(
            "  [V2] streamed %d chunk frames + [DONE]", len(chunk_payloads),
        )
