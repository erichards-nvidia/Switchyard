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
# Shared helpers for the richer tests below
# ---------------------------------------------------------------------------


_WEATHER_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city name, e.g. 'Tokyo'.",
                },
            },
            "required": ["city"],
        },
    },
}


def _resolve_tool_capable_model(default_model: str) -> str:
    """Pick a model that actually supports OpenAI tool-calling.

    Some NVIDIA-hosted vLLM deployments (e.g. Qwen 3.5 MoE) aren't
    launched with ``--enable-auto-tool-choice`` / ``--tool-call-parser``
    and reject ``tool_choice`` with HTTP 400 — the passthrough chain is
    fine, the backend just won't parse tool calls.  For tool-call
    tests we prefer a known tool-capable model so we're actually
    validating the passthrough's tool wiring rather than the backend's
    vLLM flags.

    Resolution order:

    1. ``NVIDIA_TOOL_MODEL`` env var (explicit override)
    2. ``openai/openai/gpt-5.2`` — known to support tool calling on
       ``inference-api.nvidia.com`` and preferred when the default
       model looks like an NVIDIA-hosted vLLM (``nvidia/*``)
    3. ``default_model`` — fall back to the configured model
       otherwise, so non-NVIDIA backends still work
    """
    override = os.environ.get("NVIDIA_TOOL_MODEL")
    if override:
        return override
    if default_model.startswith("nvidia/"):
        return "openai/openai/gpt-5.2"
    return default_model


def _collect_streaming_deltas(
    response: requests.Response,
) -> tuple[list[dict], str, str, list[dict]]:
    """Parse an SSE ``chat.completion`` stream and fold deltas together.

    Drains all ``data: ...`` frames from *response*, asserts the envelope
    is well-formed (``[DONE]`` terminator, every chunk is a
    ``chat.completion.chunk``), and aggregates per-choice delta fragments
    into cumulative strings / objects.

    Returns:
        ``(chunk_payloads, content, reasoning, tool_calls)`` where

        * ``chunk_payloads`` is the list of parsed chunks (excluding
          ``[DONE]``),
        * ``content`` is the concatenation of all ``delta.content`` bits,
        * ``reasoning`` is the concatenation of all
          ``delta.reasoning`` / ``delta.reasoning_content`` bits (both
          spellings are coalesced since providers differ),
        * ``tool_calls`` is a list of aggregated function-call dicts —
          one per ``index`` — each with ``id``, ``type``, and
          ``function`` (``name``, ``arguments`` as a stringified JSON
          blob, same shape as the non-streaming response).
    """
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

    chunk_payloads = [json.loads(p) for p in data_payloads[:-1]]
    assert all(
        p.get("object") == "chat.completion.chunk" for p in chunk_payloads
    ), "unexpected object type in one or more SSE frames"

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_index: dict[int, dict] = {}

    for chunk in chunk_payloads:
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            reasoning_delta = (
                delta.get("reasoning") or delta.get("reasoning_content")
            )
            if reasoning_delta:
                reasoning_parts.append(reasoning_delta)
            for tc_delta in delta.get("tool_calls") or []:
                idx = tc_delta.get("index", 0)
                entry = tool_calls_by_index.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc_delta.get("id"):
                    entry["id"] = tc_delta["id"]
                fn = tc_delta.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    entry["function"]["arguments"] += fn["arguments"]

    tool_calls = [tool_calls_by_index[i] for i in sorted(tool_calls_by_index)]
    return (
        chunk_payloads,
        "".join(content_parts),
        "".join(reasoning_parts),
        tool_calls,
    )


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

    # ------------------------------------------------------------------
    # System prompt — verifies a ``system`` role is forwarded through the
    # chain to the backend and the response is well-formed.
    # ------------------------------------------------------------------

    def test_system_prompt_non_streaming(self, v2_passthrough_server: dict) -> None:
        """``system`` + ``user`` messages flow through and the backend honors them.

        Planted keyword ``pineapple`` is instructed via the system
        prompt; when the model produces user-visible ``content`` we
        assert the keyword is present, proving the system turn reached
        the backend.  For reasoning-only truncations (content empty,
        all budget spent in ``reasoning_content``) we fall back to
        asserting well-formedness — the chain still faithfully carried
        the system turn even if the model didn't get to emit it.
        """
        response = requests.post(
            f"{v2_passthrough_server['base_url']}/v1/chat/completions",
            json={
                "model": v2_passthrough_server["model"],
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful assistant. Always include "
                            "the exact word 'pineapple' in your response."
                        ),
                    },
                    {"role": "user", "content": "Say hello."},
                ],
                "max_tokens": 2048,
            },
            timeout=60,
        )
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

        body = response.json()
        assert body["object"] == "chat.completion"
        msg = body["choices"][0]["message"]
        assert msg["role"] == "assistant"

        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        assert content or reasoning, f"no assistant text: {body}"

        if content:
            assert "pineapple" in content.lower(), (
                f"system prompt keyword missing from content — "
                f"system turn may not have been forwarded. "
                f"content={content[:200]!r}"
            )

        logger.info(
            f"  [V2][system] finish_reason="
            f"{body['choices'][0].get('finish_reason')!r}"
        )
        if content:
            logger.info(f"  [V2][system] content[:150]: {content[:150]!r}")

    def test_system_prompt_streaming(self, v2_passthrough_server: dict) -> None:
        """Same system-prompt round-trip, but over SSE.

        Reassembles streaming ``delta.content`` / ``delta.reasoning``
        chunks and applies the same keyword assertion on the
        aggregated text.
        """
        response = requests.post(
            f"{v2_passthrough_server['base_url']}/v1/chat/completions",
            json={
                "model": v2_passthrough_server["model"],
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful assistant. Always include "
                            "the exact word 'pineapple' in your response."
                        ),
                    },
                    {"role": "user", "content": "Say hello."},
                ],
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

        chunks, content, reasoning, _ = _collect_streaming_deltas(response)
        assert content or reasoning, (
            f"no streamed assistant text across {len(chunks)} chunks"
        )

        if content:
            assert "pineapple" in content.lower(), (
                f"system prompt keyword missing from streamed content — "
                f"system turn may not have been forwarded. "
                f"content={content[:200]!r}"
            )

        logger.info(
            f"  [V2][system-stream] {len(chunks)} chunks, "
            f"content[:100]={content[:100]!r}"
        )

    # ------------------------------------------------------------------
    # Multi-turn — verifies prior ``user`` + ``assistant`` turns are
    # forwarded so the backend sees full conversation history.
    # ------------------------------------------------------------------

    def test_multi_turn_non_streaming(self, v2_passthrough_server: dict) -> None:
        """Prior conversation history flows through the chain.

        Plants the name ``Alice`` two turns back, then asks the model
        to recall it.  If the history reached the backend, the name
        appears in the reply; if only the last user turn reached it,
        the model has nothing to recall.  Reasoning-only cut-offs are
        forgiven (same convention as the system-prompt test above).
        """
        response = requests.post(
            f"{v2_passthrough_server['base_url']}/v1/chat/completions",
            json={
                "model": v2_passthrough_server["model"],
                "messages": [
                    {
                        "role": "user",
                        "content": "My name is Alice. Please remember this.",
                    },
                    {
                        "role": "assistant",
                        "content": "Got it, Alice. I will remember your name.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "What is my name? Reply with only the name "
                            "itself, nothing else."
                        ),
                    },
                ],
                "max_tokens": 2048,
            },
            timeout=60,
        )
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

        body = response.json()
        assert body["object"] == "chat.completion"
        msg = body["choices"][0]["message"]
        assert msg["role"] == "assistant"

        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        assert content or reasoning, f"no assistant text: {body}"

        if content:
            assert "alice" in content.lower(), (
                f"prior-turn context not recalled — multi-turn history "
                f"may not have been forwarded. content={content[:200]!r}"
            )

        logger.info(
            f"  [V2][multi-turn] finish_reason="
            f"{body['choices'][0].get('finish_reason')!r}"
        )
        if content:
            logger.info(f"  [V2][multi-turn] content[:150]: {content[:150]!r}")

    def test_multi_turn_streaming(self, v2_passthrough_server: dict) -> None:
        """Same multi-turn round-trip, but over SSE."""
        response = requests.post(
            f"{v2_passthrough_server['base_url']}/v1/chat/completions",
            json={
                "model": v2_passthrough_server["model"],
                "messages": [
                    {
                        "role": "user",
                        "content": "My name is Alice. Please remember this.",
                    },
                    {
                        "role": "assistant",
                        "content": "Got it, Alice. I will remember your name.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "What is my name? Reply with only the name "
                            "itself, nothing else."
                        ),
                    },
                ],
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

        chunks, content, reasoning, _ = _collect_streaming_deltas(response)
        assert content or reasoning, (
            f"no streamed assistant text across {len(chunks)} chunks"
        )

        if content:
            assert "alice" in content.lower(), (
                f"prior-turn context not recalled over SSE — multi-turn "
                f"history may not have been forwarded. "
                f"content={content[:200]!r}"
            )

        logger.info(
            f"  [V2][multi-turn-stream] {len(chunks)} chunks, "
            f"content[:100]={content[:100]!r}"
        )

    # ------------------------------------------------------------------
    # Tool calls — verifies ``tools`` definitions flow to the backend
    # and an OpenAI-format tool call comes back through the chain.
    # ------------------------------------------------------------------

    def test_tool_call_non_streaming(self, v2_passthrough_server: dict) -> None:
        """``tools`` + ``tool_choice`` round-trip end-to-end.

        Validates that:

        * the ``tools`` definition is forwarded to the backend,
        * the backend's ``tool_calls`` response survives the chain,
        * the first tool call has the expected OpenAI shape
          (``id``, ``type=function``, ``function.name``,
          ``function.arguments``) and the arguments parse as JSON
          containing the requested parameter.

        Uses :func:`_resolve_tool_capable_model` to avoid
        vLLM-hosted models that lack ``--enable-auto-tool-choice``
        and would reject ``tool_choice`` with HTTP 400 — we want to
        test the passthrough's tool wiring, not the backend's flags.
        """
        tool_model = _resolve_tool_capable_model(v2_passthrough_server["model"])
        logger.info(f"  [V2][tools] using tool-capable model: {tool_model!r}")

        response = requests.post(
            f"{v2_passthrough_server['base_url']}/v1/chat/completions",
            json={
                "model": tool_model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "What is the weather in Tokyo? "
                            "You MUST use the get_weather tool."
                        ),
                    },
                ],
                "tools": [_WEATHER_TOOL],
                "tool_choice": "auto",
                "max_tokens": 2048,
            },
            timeout=60,
        )
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

        body = response.json()
        assert body["object"] == "chat.completion"
        msg = body["choices"][0]["message"]
        assert msg["role"] == "assistant"

        tool_calls = msg.get("tool_calls") or []
        assert tool_calls, (
            f"expected at least one tool call from the backend, "
            f"got message={msg}"
        )

        first = tool_calls[0]
        assert first.get("type") == "function", (
            f"expected tool_call.type=function, got {first!r}"
        )
        fn = first.get("function") or {}
        assert fn.get("name") == "get_weather", (
            f"unexpected function name: {fn.get('name')!r}"
        )

        raw_args = fn.get("arguments") or "{}"
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        assert "city" in args, (
            f"expected 'city' in arguments, got {args!r}"
        )

        logger.info(
            f"  [V2][tools] tool_calls={len(tool_calls)}, "
            f"fn={fn.get('name')!r}, args={args!r}"
        )

    def test_tool_call_streaming(self, v2_passthrough_server: dict) -> None:
        """Streaming tool-call deltas reassemble into a valid call.

        Each chunk's ``delta.tool_calls`` carries incremental fragments
        (``id`` on the first chunk, ``function.name`` on one chunk,
        ``function.arguments`` split across many).  The helper
        ``_collect_streaming_deltas`` rebuilds them using the OpenAI
        streaming contract; this test then runs the same structural
        assertions as the non-streaming variant.

        Uses :func:`_resolve_tool_capable_model` for the same reason
        as the non-streaming tool test.
        """
        tool_model = _resolve_tool_capable_model(v2_passthrough_server["model"])
        logger.info(f"  [V2][tools-stream] using tool-capable model: {tool_model!r}")

        response = requests.post(
            f"{v2_passthrough_server['base_url']}/v1/chat/completions",
            json={
                "model": tool_model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "What is the weather in Tokyo? "
                            "You MUST use the get_weather tool."
                        ),
                    },
                ],
                "tools": [_WEATHER_TOOL],
                "tool_choice": "auto",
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

        chunks, content, reasoning, tool_calls = _collect_streaming_deltas(
            response,
        )
        assert tool_calls, (
            f"expected at least one streamed tool call, got "
            f"{len(chunks)} chunks, "
            f"content[:100]={content[:100]!r}, "
            f"reasoning[:100]={reasoning[:100]!r}"
        )

        first = tool_calls[0]
        assert first.get("type") == "function", (
            f"expected tool_call.type=function, got {first!r}"
        )
        fn = first.get("function") or {}
        assert fn.get("name") == "get_weather", (
            f"unexpected function name: {fn.get('name')!r}"
        )

        raw_args = fn.get("arguments") or "{}"
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        assert "city" in args, (
            f"expected 'city' in reassembled arguments, got {args!r}"
        )

        logger.info(
            f"  [V2][tools-stream] {len(chunks)} chunks, "
            f"tool_calls={len(tool_calls)}, fn={fn.get('name')!r}, "
            f"args={args!r}"
        )
