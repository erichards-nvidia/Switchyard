"""E2E integration tests for the LangGraph orchestrator server (V2).

Launches the unified CLI with ``orchestrator --engine langgraph`` as a
subprocess, sends real HTTP requests, and validates the responses.

The LangGraph path is served by V2 ``build_endpoints`` — which
intentionally omits ``GET /health`` and ``GET /v1/models`` until they
become version-agnostic.  Tests in this file assert that behaviour
(404 on those paths) rather than expecting the V1 endpoints.

Companion to ``test_orchestrator_e2e.py`` (Agents SDK).  The two files
share the ``post_with_retry`` / ``stop_server_subprocess`` helpers from
``conftest.py``.

Prerequisites:
    - NVIDIA_API_KEY environment variable or secrets/secrets.json
    - ``langgraph`` optional extra installed

Run with::

    # All LangGraph e2e tests
    pytest tests/offline_production_tests/test_langgraph_orchestrator_e2e.py -v

    # A single class
    pytest tests/offline_production_tests/test_langgraph_orchestrator_e2e.py \\
        -v -k TestLangGraphServerLifecycle
"""

from __future__ import annotations

import json
import logging
from collections.abc import Generator

import pytest
import requests

from tests.offline_production_tests.conftest import (
    HTTP_TIMEOUT,
    SERVER_STARTUP_TIMEOUT,
    SwitchyardDummyHarness,
    find_free_port,
    get_nvidia_config,
    post_with_retry,
    stop_server_subprocess,
    wait_for_server,
)
from tests.offline_production_tests.langgraph_helpers import (
    skip_if_no_langgraph,
    start_langgraph_orchestrator_server,
)

pytestmark = [pytest.mark.integration, skip_if_no_langgraph]

logger = logging.getLogger("offline_tests.langgraph_orchestrator_server")

ORCHESTRATOR_MODEL = "openai/openai/gpt-5.2"


# ---------------------------------------------------------------------------
# Rate-limit fixture — applied to every test in this module
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _rate_limit_delay(rate_limit_between_tests):
    """Opt-in shared rate-limit delay (defined in conftest.py)."""
    yield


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
def langgraph_orchestrator_server(nvidia_config) -> Generator[dict, None, None]:
    """Start a module-scoped LangGraph orchestrator server (single_agent preset)."""
    port = find_free_port()

    logger.info("")
    logger.info(f"[LGOrchestratorServer] {'='*60}")
    logger.info("[LGOrchestratorServer] Starting MODULE-SCOPED LangGraph orchestrator server")
    logger.info(f"[LGOrchestratorServer] {'='*60}")
    logger.info(f"[LGOrchestratorServer] Port: {port}")
    logger.info(f"[LGOrchestratorServer] Backend: {nvidia_config['base_url']}")
    logger.info(f"[LGOrchestratorServer] Model: {ORCHESTRATOR_MODEL}")
    logger.info(f"[LGOrchestratorServer] {'='*60}")

    proc = start_langgraph_orchestrator_server(
        port=port,
        api_key=nvidia_config["api_key"],
        api_base=nvidia_config["base_url"],
        preset="single_agent",
        orchestrator_model=ORCHESTRATOR_MODEL,
    )

    server_ready = wait_for_server(
        port,
        timeout=SERVER_STARTUP_TIMEOUT,
        server_name="LGOrchestratorServer",
    )
    if not server_ready:
        stop_server_subprocess(proc)
        stdout = proc.stdout.read().decode() if proc.stdout else ""
        stderr = proc.stderr.read().decode() if proc.stderr else ""
        pytest.fail(
            f"LangGraph orchestrator server failed to start within {SERVER_STARTUP_TIMEOUT}s.\n"
            f"stdout: {stdout[:2000]}\n"
            f"stderr: {stderr[:2000]}"
        )

    base_url = f"http://127.0.0.1:{port}"
    logger.info(f"[LGOrchestratorServer] Server ready at {base_url}")

    yield {
        "process": proc,
        "port": port,
        "base_url": base_url,
        "health_url": f"{base_url}/health",
        "api_url": f"{base_url}/v1/chat/completions",
        "stats_url": f"{base_url}/v1/routing/stats",
        "stats_reset_url": f"{base_url}/v1/routing/stats/reset",
        "model": ORCHESTRATOR_MODEL,
    }

    logger.info("[LGOrchestratorServer] Shutting down module LangGraph orchestrator server...")
    stop_server_subprocess(proc)
    logger.info("[LGOrchestratorServer] Module LangGraph orchestrator server stopped")


# ============================================================================
# TestLangGraphServerLifecycle
# ============================================================================


class TestLangGraphServerLifecycle:
    """Verify the LangGraph V2 server boots, stops, and exposes the V2 endpoint set.

    V2 ``build_endpoints`` omits ``/health`` and ``/v1/models`` (see
    :mod:`nemo_switchyard.server.endpoint_sets`), so those paths return
    404 on the LangGraph server.  The stats + chat endpoints are still
    registered via the backend's ``get_endpoint()`` contribution and
    the V2 OpenAI Chat endpoint, respectively.
    """

    def test_server_process_is_running(self, langgraph_orchestrator_server: dict) -> None:
        proc = langgraph_orchestrator_server["process"]
        assert proc.poll() is None, (
            f"Server process exited unexpectedly with code {proc.returncode}"
        )
        logger.info(f"  [Process] PID={proc.pid}, running=True")

    def test_health_endpoint_is_404_on_v2(self, langgraph_orchestrator_server: dict) -> None:
        """V2 intentionally omits ``/health`` — expect 404 until it's version-agnostic."""
        response = requests.get(langgraph_orchestrator_server["health_url"], timeout=5)
        assert response.status_code == 404, (
            f"V2 should not register /health; got {response.status_code}: "
            f"{response.text[:200]}"
        )

    def test_models_endpoint_is_404_on_v2(self, langgraph_orchestrator_server: dict) -> None:
        """V2 intentionally omits ``/v1/models`` — expect 404 until it's version-agnostic."""
        models_url = f"{langgraph_orchestrator_server['base_url']}/v1/models"
        response = requests.get(models_url, timeout=5)
        assert response.status_code == 404, (
            f"V2 should not register /v1/models; got {response.status_code}: "
            f"{response.text[:200]}"
        )


# ============================================================================
# TestLangGraphServerChatCompletion
# ============================================================================


class TestLangGraphServerChatCompletion:
    """Verify chat completions work end-to-end through the LangGraph server."""

    def test_simple_completion(self, langgraph_orchestrator_server: dict) -> None:
        response = post_with_retry(
            langgraph_orchestrator_server["api_url"],
            json_body={
                "model": langgraph_orchestrator_server["model"],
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

    def test_completion_with_system_message(
        self, langgraph_orchestrator_server: dict,
    ) -> None:
        response = post_with_retry(
            langgraph_orchestrator_server["api_url"],
            json_body={
                "model": langgraph_orchestrator_server["model"],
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

    def test_completion_returns_usage(self, langgraph_orchestrator_server: dict) -> None:
        response = post_with_retry(
            langgraph_orchestrator_server["api_url"],
            json_body={
                "model": langgraph_orchestrator_server["model"],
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

    def test_response_structure(self, langgraph_orchestrator_server: dict) -> None:
        """Response must contain id/object/model/created/finish_reason."""
        response = post_with_retry(
            langgraph_orchestrator_server["api_url"],
            json_body={
                "model": langgraph_orchestrator_server["model"],
                "messages": [{"role": "user", "content": "Say OK."}],
            },
            headers={"Authorization": "Bearer dummy"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert data["id"].startswith("chatcmpl-lg-"), (
            f"LangGraph ids are prefixed with chatcmpl-lg-, got: {data['id']}"
        )
        assert data["object"] == "chat.completion"
        assert "model" in data
        assert "created" in data
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["choices"][0]["message"]["role"] == "assistant"
        logger.info(f"  [Structure] id={data['id']}, model={data['model']}")


# ============================================================================
# TestLangGraphServerStreaming
# ============================================================================


class TestLangGraphServerStreaming:
    """Verify SSE streaming works through the LangGraph server."""

    def test_streaming_returns_sse_chunks(
        self, langgraph_orchestrator_server: dict,
    ) -> None:
        response = requests.post(
            langgraph_orchestrator_server["api_url"],
            json={
                "model": langgraph_orchestrator_server["model"],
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
                chunks.append(json.loads(decoded[6:]))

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

    def test_streaming_chunks_share_id(
        self, langgraph_orchestrator_server: dict,
    ) -> None:
        response = requests.post(
            langgraph_orchestrator_server["api_url"],
            json={
                "model": langgraph_orchestrator_server["model"],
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
        seen_id = next(iter(ids))
        assert seen_id.startswith("chatcmpl-lg-"), (
            f"LangGraph stream ids must be prefixed chatcmpl-lg-, got {seen_id}"
        )
        logger.info(f"  [StreamIds] Consistent id: {seen_id}")


# ============================================================================
# TestLangGraphServerExternalToolLoop
# ============================================================================


class TestLangGraphServerExternalToolLoop:
    """Full agentic loop through the HTTP server — the LangGraph headline feature.

    ``SwitchyardDummyHarness.chat_with_tools`` drives the interrupt/resume
    round trips: the server returns ``tool_calls`` (finish_reason ==
    ``tool_calls``), the harness executes the tool and sends the result
    back, the server resumes the graph via ``Command(resume=...)``, and
    the final response comes back with ``finish_reason="stop"``.
    """

    def _make_harness(self, server: dict) -> SwitchyardDummyHarness:
        """Build a harness pointed at the module-scoped server."""
        return SwitchyardDummyHarness(
            base_url=server["base_url"],
            model=server["model"],
        )

    def test_external_tool_call_returns_tool_calls_finish_reason(
        self, langgraph_orchestrator_server: dict,
    ) -> None:
        """First turn must return finish_reason='tool_calls' with a valid call."""
        response = post_with_retry(
            langgraph_orchestrator_server["api_url"],
            json_body={
                "model": langgraph_orchestrator_server["model"],
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "What's the weather in Tokyo right now? "
                            "You MUST call the get_weather tool to answer."
                        ),
                    },
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Return the current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                            },
                            "required": ["city"],
                        },
                    },
                }],
                "tool_choice": "auto",
            },
            headers={"Authorization": "Bearer dummy"},
        )
        assert response.status_code == 200
        data = response.json()
        choice = data["choices"][0]
        assert choice["finish_reason"] == "tool_calls", (
            f"Expected tool_calls finish_reason, got: {choice['finish_reason']}"
        )
        tool_calls = choice["message"].get("tool_calls") or []
        assert len(tool_calls) >= 1
        tc = tool_calls[0]
        assert tc["function"]["name"] == "get_weather"
        args = json.loads(tc["function"]["arguments"])
        assert "city" in args
        logger.info(
            f"  [ToolCall] name={tc['function']['name']}, args={args}"
        )

    def test_full_agentic_loop_via_harness(
        self, langgraph_orchestrator_server: dict,
    ) -> None:
        """A weather tool answer round-trip: interrupt, resume, final text."""
        harness = self._make_harness(langgraph_orchestrator_server)
        harness.register_tool(
            name="get_weather",
            description="Get the current weather for a city.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            handler=lambda args: json.dumps({
                "city": args.get("city"),
                "temp_c": 22,
                "conditions": "partly cloudy",
            }),
        )
        result = harness.chat_with_tools(
            "What's the weather in Tokyo? You must call the get_weather tool.",
            tool_choice="auto",
            max_turns=4,
        )
        assert len(result["turns"]) >= 2, (
            f"Expected >=2 turns (tool call + final answer), got {len(result['turns'])}: "
            f"{result['turns']}"
        )
        assert result["turns"][0]["tool_calls"], "First turn should have tool calls"
        assert result["turns"][-1]["tool_calls"] is None, (
            "Final turn should be a plain text response"
        )
        content = result["content"].lower()
        assert "22" in content or "tokyo" in content or "cloud" in content, (
            f"Expected final content to reference the tool result, got: {content}"
        )
        logger.info(f"  [AgenticLoop] turns={len(result['turns'])}, final={content[:100]!r}")

    def test_multiple_parallel_tool_calls(
        self, langgraph_orchestrator_server: dict,
    ) -> None:
        """If the model emits multiple tool calls in one turn, the loop handles them."""
        harness = self._make_harness(langgraph_orchestrator_server)
        harness.register_tool(
            name="get_weather",
            description="Get the weather for a city.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            handler=lambda args: json.dumps({
                "city": args.get("city"),
                "temp_c": 20,
                "conditions": "sunny",
            }),
        )
        result = harness.chat_with_tools(
            "Fetch the weather for both Tokyo and Paris by calling get_weather "
            "for each city. Then summarise both in one sentence.",
            tool_choice="auto",
            max_turns=6,
        )
        all_calls = []
        for turn in result["turns"]:
            if turn.get("tool_calls"):
                all_calls.extend(turn["tool_calls"])
        assert len(all_calls) >= 2, (
            f"Expected at least 2 get_weather calls (Tokyo + Paris), got {len(all_calls)}"
        )
        logger.info(
            f"  [ParallelTools] calls={len(all_calls)}, "
            f"cities={[json.loads(tc['function']['arguments']).get('city') for tc in all_calls]}"
        )


# ============================================================================
# TestLangGraphServerStatsEndpoint
# ============================================================================


class TestLangGraphServerStatsEndpoint:
    """Verify /v1/routing/stats reports per-model usage after real traffic."""

    def test_routing_stats_after_requests(
        self, langgraph_orchestrator_server: dict,
    ) -> None:
        # Reset first so this test is order-independent.
        requests.post(langgraph_orchestrator_server["stats_reset_url"], timeout=5)

        # Make a couple of real calls so stats accumulate.
        for _ in range(2):
            resp = post_with_retry(
                langgraph_orchestrator_server["api_url"],
                json_body={
                    "model": langgraph_orchestrator_server["model"],
                    "messages": [{"role": "user", "content": "Say OK."}],
                },
                headers={"Authorization": "Bearer dummy"},
            )
            assert resp.status_code == 200

        stats_resp = requests.get(langgraph_orchestrator_server["stats_url"], timeout=5)
        assert stats_resp.status_code == 200, stats_resp.text
        stats = stats_resp.json()
        assert stats["total_requests"] >= 2
        # Total tokens should be positive (real LLM calls produced usage).
        totals = stats.get("total_tokens", {})
        assert totals.get("total", 0) > 0, f"Stats missing token totals: {stats}"
        assert stats["models"], f"Expected at least one model bucket, got: {stats}"
        logger.info(
            f"  [Stats] total_requests={stats['total_requests']}, "
            f"total_tokens={totals.get('total', 0)}, "
            f"models={list(stats['models'].keys())}"
        )

    def test_routing_stats_reset(self, langgraph_orchestrator_server: dict) -> None:
        # Generate a bit of traffic first.
        post_with_retry(
            langgraph_orchestrator_server["api_url"],
            json_body={
                "model": langgraph_orchestrator_server["model"],
                "messages": [{"role": "user", "content": "Hi."}],
            },
            headers={"Authorization": "Bearer dummy"},
        )
        reset_resp = requests.post(
            langgraph_orchestrator_server["stats_reset_url"], timeout=5,
        )
        assert reset_resp.status_code in (200, 204), reset_resp.text
        stats_resp = requests.get(langgraph_orchestrator_server["stats_url"], timeout=5)
        stats = stats_resp.json()
        assert stats["total_requests"] == 0
        assert stats["models"] == {}


# ============================================================================
# TestLangGraphServerPresets
# ============================================================================


class TestLangGraphServerPresets:
    """Boot one subprocess per preset and confirm each answers a trivial prompt.

    Class-scoped rather than module-scoped so we don't pay the startup
    cost in the shared ``langgraph_orchestrator_server`` fixture above.
    """

    @pytest.fixture(scope="class", params=[
        "single_agent", "coder", "evaluator_optimizer", "plan_execution",
    ])
    def preset_server(self, request, nvidia_config) -> Generator[dict, None, None]:
        preset = request.param
        port = find_free_port()
        logger.info(f"[PresetServer:{preset}] Starting on port {port}")
        proc = start_langgraph_orchestrator_server(
            port=port,
            api_key=nvidia_config["api_key"],
            api_base=nvidia_config["base_url"],
            preset=preset,
            orchestrator_model=ORCHESTRATOR_MODEL,
        )
        server_ready = wait_for_server(
            port, timeout=SERVER_STARTUP_TIMEOUT, server_name=f"Preset:{preset}",
        )
        if not server_ready:
            stop_server_subprocess(proc)
            stdout = proc.stdout.read().decode() if proc.stdout else ""
            stderr = proc.stderr.read().decode() if proc.stderr else ""
            pytest.fail(
                f"LangGraph preset {preset!r} server failed to start.\n"
                f"stdout: {stdout[:1500]}\nstderr: {stderr[:1500]}"
            )
        base_url = f"http://127.0.0.1:{port}"
        yield {
            "process": proc,
            "port": port,
            "preset": preset,
            "base_url": base_url,
            "api_url": f"{base_url}/v1/chat/completions",
            "health_url": f"{base_url}/health",
            "model": ORCHESTRATOR_MODEL,
        }
        logger.info(f"[PresetServer:{preset}] Shutting down")
        stop_server_subprocess(proc)

    def test_preset_server_is_running(self, preset_server: dict) -> None:
        """V2 omits ``/health``; probe liveness via the process handle instead."""
        proc = preset_server["process"]
        assert proc.poll() is None, (
            f"Preset {preset_server['preset']!r} server exited early "
            f"with code {proc.returncode}"
        )

    def test_preset_simple_completion(self, preset_server: dict) -> None:
        resp = post_with_retry(
            preset_server["api_url"],
            json_body={
                "model": preset_server["model"],
                "messages": [
                    {"role": "user", "content": "Say OK."},
                ],
            },
            headers={"Authorization": "Bearer dummy"},
        )
        assert resp.status_code == 200, (
            f"Preset {preset_server['preset']!r} simple call failed: "
            f"{resp.status_code}, {resp.text[:500]}"
        )
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        assert content, (
            f"Preset {preset_server['preset']!r} returned empty content: {data}"
        )
        logger.info(
            f"  [Preset:{preset_server['preset']}] content={content[:80]!r}"
        )
