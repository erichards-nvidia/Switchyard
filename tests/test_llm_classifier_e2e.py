# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Production offline e2e test for the LLM classifier routing chain.

Exercises the full classifier-driven deterministic routing path with
the real production code paths wired together:

    inbound HTTP request
       -> Switchyard chain
           LLMClassifierRequestProcessor    (real OpenAILLMClient -> openai SDK -> httpx)
           SignalTierSelectorRequestProcessor
       -> DeterministicRoutingLLMBackend
           -> per-tier Rust OpenAI backend           (real reqwest -> loopback HTTP)
       -> TranslationEngine
       -> outbound HTTP response

Classifier/planner HTTPS calls are intercepted by ``respx``. Backend tier
calls go through local loopback HTTP servers because Rust reqwest bypasses
``respx``. The test stays offline while still exercising the real classifier
client, tier mapping, and per-tier backend dispatch.
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast

import httpx
import pytest
import respx

from switchyard.experimental.plan_executor import (
    PlanningConfig,
    PlanningRequestProcessor,
)
from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.switchyard import Switchyard
from switchyard.router import (
    DeterministicRoutingLLMBackend,
    LLMClassifierConfig,
    LLMClassifierRequestProcessor,
    SignalTierSelectorConfig,
    SignalTierSelectorRequestProcessor,
)
from switchyard.server.switchyard_app import build_switchyard_app
from switchyard_rust.translation import TranslationEngine

# Three distinct upstream URLs — one per role in the chain — so each
# respx route is unambiguous.  If routing misfires and the wrong tier
# is hit, the test fails because the expected route was not called.
_CLASSIFIER_BASE = "https://classifier.test/v1"
_CLASSIFIER_URL = f"{_CLASSIFIER_BASE}/chat/completions"

_PLANNER_BASE = "https://planner.test/v1"
_PLANNER_URL = f"{_PLANNER_BASE}/chat/completions"

_CLASSIFIER_MODEL = "router-classifier-llm"
_PLANNER_MODEL = "router-planner-llm"
_SIMPLE_MODEL = "tier/simple-model"
_COMPLEX_MODEL = "tier/complex-model"


def _classifier_payload(content: str) -> dict[str, object]:
    """An OpenAI Chat Completion JSON body whose content is the classifier output."""
    return {
        "id": "chatcmpl-classifier",
        "object": "chat.completion",
        "created": 1700000000,
        "model": _CLASSIFIER_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }


def _signals_json(**overrides: object) -> str:
    payload: dict[str, object] = {
        "task_type": "debugging",
        "complexity": "complex",
        "reasoning_depth": "multi_step",
        "tool_planning_required": False,
        "precision_requirement": "high",
        "context_dependency": "conversation",
        "structured_output_risk": "low",
        "recommended_tier": "complex",
        "confidence": 0.88,
        "reason_code": "debugging",
        "abstain": False,
    }
    payload.update(overrides)
    return json.dumps(payload)


def _planner_payload(content: str) -> dict[str, object]:
    """An OpenAI Chat Completion JSON body whose content is the planner output."""
    return {
        "id": "chatcmpl-planner",
        "object": "chat.completion",
        "created": 1700000003,
        "model": _PLANNER_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16},
    }


def _plan_json(**overrides: object) -> str:
    payload: dict[str, object] = {
        "task_summary": "Debug the traceback and propose a focused fix.",
        "steps": [
            {
                "id": "1",
                "title": "Inspect the traceback and failing path",
                "kind": "inspect",
                "details": "Identify the component and likely regression surface.",
            },
            {
                "id": "2",
                "title": "Patch the narrow failure",
                "kind": "edit",
                "details": "Keep the change scoped to the failing behavior.",
            },
            {
                "id": "3",
                "title": "Run focused regression tests",
                "kind": "test",
                "details": "Verify the failing path and nearby edge cases.",
            },
        ],
        "risks": ["The traceback may be a symptom of upstream request mutation."],
        "test_strategy": ["Run the focused failing test before broad validation."],
        "confidence": 0.82,
    }
    payload.update(overrides)
    return json.dumps(payload)


def _backend_payload(*, content: str, model: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-backend",
        "object": "chat.completion",
        "created": 1700000001,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
    }


def _stream_chunk(*, content: str = "", finish: str | None = None) -> dict[str, object]:
    delta: dict[str, object] = {}
    if content:
        delta["content"] = content
    return {
        "id": "chatcmpl-backend-stream",
        "object": "chat.completion.chunk",
        "created": 1700000002,
        "model": _COMPLEX_MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _sse_body(chunks: list[dict[str, object]]) -> bytes:
    return (
        "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    ).encode("utf-8")


class _OpenAICompatStub:
    def __init__(self) -> None:
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._requests: list[dict[str, object]] = []
        self._responses: list[tuple[int, bytes, str]] = []

    def __enter__(self) -> _OpenAICompatStub:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("content-length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                with owner._lock:
                    owner._requests.append({"path": self.path, "body": body})
                    if owner._responses:
                        status, content, content_type = owner._responses.pop(0)
                    else:
                        status = 500
                        content = b'{"error":{"message":"no stub response queued"}}'
                        content_type = "application/json"

                self.send_response(status)
                self.send_header("content-type", content_type)
                self.send_header("content-length", str(len(content)))
                self.send_header("connection", "close")
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, _format: str, *args: object) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("stub server is not running")
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    @property
    def requests(self) -> list[dict[str, object]]:
        with self._lock:
            return list(self._requests)

    @property
    def called(self) -> bool:
        return bool(self.requests)

    def respond_json(self, body: dict[str, object], *, status: int = 200) -> None:
        content = json.dumps(body).encode("utf-8")
        with self._lock:
            self._responses.append((status, content, "application/json"))

    def respond_sse(self, body: bytes) -> None:
        with self._lock:
            self._responses.append((200, body, "text/event-stream"))


@dataclass(frozen=True)
class _ClassifierHarness:
    client: httpx.AsyncClient
    simple: _OpenAICompatStub
    complex: _OpenAICompatStub


def _last_body(stub: _OpenAICompatStub) -> dict[str, object]:
    return cast(dict[str, object], stub.requests[-1]["body"])


# ---------------------------------------------------------------------------
# Fixture — assembles the full classifier-driven chain by hand.
# ---------------------------------------------------------------------------


def _build_switchyard(*, simple_base_url: str, complex_base_url: str) -> Switchyard:
    """Hand-assemble the experimental classifier routing chain.

    There's no recipe for this yet (the module is under
    ``switchyard.experimental``), so we wire it the same way a downstream
    integrator would: classifier -> tier selector -> deterministic
    backend with one Rust OpenAI backend per tier.
    """
    classifier = LLMClassifierRequestProcessor(
        LLMClassifierConfig(
            model=_CLASSIFIER_MODEL,
            api_key="classifier-key-not-validated",
            base_url=_CLASSIFIER_BASE,
        ),
    )
    tier_selector = SignalTierSelectorRequestProcessor(
        SignalTierSelectorConfig(default_tier="simple"),
    )
    backend = DeterministicRoutingLLMBackend.from_tiers(
        tiers={
            "simple": LlmTarget(
                model=_SIMPLE_MODEL,
                format=BackendFormat.OPENAI,
                api_key="simple-key",
                base_url=simple_base_url,
            ),
            "complex": LlmTarget(
                model=_COMPLEX_MODEL,
                format=BackendFormat.OPENAI,
                api_key="complex-key",
                base_url=complex_base_url,
            ),
        },
        default_tier="simple",
    )
    return Switchyard(
        request_processors=[classifier, tier_selector],
        backend=backend,
        translator=TranslationEngine(),
    )


def _build_switchyard_with_planner(
    *, simple_base_url: str, complex_base_url: str,
) -> Switchyard:
    """Classifier routing chain plus plan-enrichment processor."""
    classifier = LLMClassifierRequestProcessor(
        LLMClassifierConfig(
            model=_CLASSIFIER_MODEL,
            api_key="classifier-key-not-validated",
            base_url=_CLASSIFIER_BASE,
        ),
    )
    tier_selector = SignalTierSelectorRequestProcessor(
        SignalTierSelectorConfig(default_tier="simple"),
    )
    planner = PlanningRequestProcessor(
        PlanningConfig(
            model=_PLANNER_MODEL,
            api_key="planner-key-not-validated",
            base_url=_PLANNER_BASE,
            inject_plan=True,
        ),
    )
    backend = DeterministicRoutingLLMBackend.from_tiers(
        tiers={
            "simple": LlmTarget(
                model=_SIMPLE_MODEL,
                format=BackendFormat.OPENAI,
                api_key="simple-key",
                base_url=simple_base_url,
            ),
            "complex": LlmTarget(
                model=_COMPLEX_MODEL,
                format=BackendFormat.OPENAI,
                api_key="complex-key",
                base_url=complex_base_url,
            ),
        },
        default_tier="simple",
    )
    return Switchyard(
        request_processors=[classifier, tier_selector, planner],
        backend=backend,
        translator=TranslationEngine(),
    )


@pytest.fixture
async def classifier_harness() -> AsyncIterator[_ClassifierHarness]:
    """ASGI-transport client wired through the full classifier chain."""
    with _OpenAICompatStub() as simple, _OpenAICompatStub() as complex:
        app = build_switchyard_app(
            _build_switchyard(
                simple_base_url=simple.base_url,
                complex_base_url=complex.base_url,
            )
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            yield _ClassifierHarness(client=client, simple=simple, complex=complex)


@pytest.fixture
async def classifier_planner_harness() -> AsyncIterator[_ClassifierHarness]:
    """ASGI-transport client wired through classifier, selector, planner, backend."""
    with _OpenAICompatStub() as simple, _OpenAICompatStub() as complex:
        app = build_switchyard_app(
            _build_switchyard_with_planner(
                simple_base_url=simple.base_url,
                complex_base_url=complex.base_url,
            )
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            yield _ClassifierHarness(client=client, simple=simple, complex=complex)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLLMClassifierE2E:
    """Production offline e2e — classifier picks a tier, backend serves it."""

    @respx.mock
    async def test_classifier_picks_complex_tier(
        self, classifier_harness: _ClassifierHarness,
    ) -> None:
        """High-confidence ``complex`` signals route to the complex backend."""
        classifier_route = respx.post(_CLASSIFIER_URL).mock(
            return_value=httpx.Response(
                200, json=_classifier_payload(_signals_json()),
            )
        )
        classifier_harness.complex.respond_json(
            _backend_payload(content="complex-reply", model=_COMPLEX_MODEL)
        )
        classifier_harness.simple.respond_json(
            _backend_payload(content="simple-reply", model=_SIMPLE_MODEL)
        )

        resp = await classifier_harness.client.post(
            "/v1/chat/completions",
            json={
                "model": "client-requested-model",
                "messages": [{"role": "user", "content": "debug this traceback please"}],
            },
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["choices"][0]["message"]["content"] == "complex-reply"

        # The classifier ran, and the routing reached the complex tier
        # (not the simple one).
        assert classifier_route.called
        assert classifier_harness.complex.called
        assert not classifier_harness.simple.called

        # The classifier saw the inbound request body in its user turn.
        classifier_req = json.loads(classifier_route.calls.last.request.content)
        messages = classifier_req["messages"]
        assert messages[0]["role"] == "system"
        assert "routing classifier" in messages[0]["content"].lower()
        assert messages[1]["role"] == "user"
        assert "debug this traceback" in messages[1]["content"]
        # Classifier defaults to strict Structured Outputs: response_format
        # carries the pydantic schema with strict: true.
        rf = classifier_req.get("response_format")
        assert rf is not None and rf["type"] == "json_schema"
        assert rf["json_schema"]["name"] == "RouteSignals"
        assert rf["json_schema"]["strict"] is True
        sent_schema = rf["json_schema"]["schema"]
        assert sent_schema["type"] == "object"
        assert sent_schema["additionalProperties"] is False
        # Strict mode requires every property in `required`, even ones with defaults.
        assert set(sent_schema["required"]) == set(sent_schema["properties"].keys())

        # The downstream backend got the tier-specific model name, not
        # the client's requested model.
        backend_req = _last_body(classifier_harness.complex)
        assert backend_req["model"] == _COMPLEX_MODEL

    @respx.mock
    async def test_classifier_picks_simple_tier(
        self, classifier_harness: _ClassifierHarness,
    ) -> None:
        """``recommended_tier: simple`` routes to the simple backend."""
        respx.post(_CLASSIFIER_URL).mock(
            return_value=httpx.Response(
                200,
                json=_classifier_payload(
                    _signals_json(
                        task_type="chat",
                        complexity="simple",
                        reasoning_depth="none",
                        precision_requirement="low",
                        recommended_tier="simple",
                        confidence=0.95,
                        reason_code="simple_qa",
                    ),
                ),
            )
        )
        classifier_harness.complex.respond_json(
            _backend_payload(content="complex-reply", model=_COMPLEX_MODEL)
        )
        classifier_harness.simple.respond_json(
            _backend_payload(content="simple-reply", model=_SIMPLE_MODEL)
        )

        resp = await classifier_harness.client.post(
            "/v1/chat/completions",
            json={
                "model": "client-requested-model",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["choices"][0]["message"]["content"] == "simple-reply"
        assert classifier_harness.simple.called
        assert not classifier_harness.complex.called

    @respx.mock
    async def test_classifier_abstain_falls_back_to_default_tier(
        self, classifier_harness: _ClassifierHarness,
    ) -> None:
        """``abstain: true`` bypasses ``recommended_tier`` and uses the default."""
        respx.post(_CLASSIFIER_URL).mock(
            return_value=httpx.Response(
                200,
                json=_classifier_payload(
                    _signals_json(
                        # Even though recommended_tier is complex, abstain=True
                        # should force the tier selector to its default ("simple").
                        recommended_tier="complex",
                        abstain=True,
                        confidence=0.1,
                        reason_code="ambiguous",
                    ),
                ),
            )
        )
        classifier_harness.complex.respond_json(
            _backend_payload(content="complex-reply", model=_COMPLEX_MODEL)
        )
        classifier_harness.simple.respond_json(
            _backend_payload(content="simple-reply", model=_SIMPLE_MODEL)
        )

        resp = await classifier_harness.client.post(
            "/v1/chat/completions",
            json={
                "model": "client-requested-model",
                "messages": [{"role": "user", "content": "??"}],
            },
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["choices"][0]["message"]["content"] == "simple-reply"
        assert classifier_harness.simple.called
        assert not classifier_harness.complex.called

    @respx.mock
    async def test_classifier_failure_fails_open_to_default_tier(
        self, classifier_harness: _ClassifierHarness,
    ) -> None:
        """A classifier 500 stamps abstain signals and routes to the default tier.

        ``fail_open=True`` is the configured default for
        :class:`LLMClassifierConfig`, so a broken classifier upstream
        must not break inference — it falls through to the default tier
        with abstain semantics.
        """
        classifier_route = respx.post(_CLASSIFIER_URL).mock(
            return_value=httpx.Response(500, json={"error": "boom"}),
        )
        classifier_harness.complex.respond_json(
            _backend_payload(content="complex-reply", model=_COMPLEX_MODEL)
        )
        classifier_harness.simple.respond_json(
            _backend_payload(content="simple-reply", model=_SIMPLE_MODEL)
        )

        resp = await classifier_harness.client.post(
            "/v1/chat/completions",
            json={
                "model": "client-requested-model",
                "messages": [{"role": "user", "content": "anything"}],
            },
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["choices"][0]["message"]["content"] == "simple-reply"
        # Classifier was attempted (and failed) at least once.
        assert classifier_route.called
        assert classifier_harness.simple.called
        assert not classifier_harness.complex.called

    @respx.mock
    async def test_classifier_picks_complex_tier_streaming(
        self, classifier_harness: _ClassifierHarness,
    ) -> None:
        """Streaming path: classifier -> complex tier -> SSE chunks back."""
        respx.post(_CLASSIFIER_URL).mock(
            return_value=httpx.Response(
                200, json=_classifier_payload(_signals_json()),
            )
        )
        chunks = [
            _stream_chunk(content="foo"),
            _stream_chunk(content="bar"),
            _stream_chunk(finish="stop"),
        ]
        classifier_harness.complex.respond_sse(_sse_body(chunks))
        classifier_harness.simple.respond_json(
            _backend_payload(content="should-not-fire", model=_SIMPLE_MODEL)
        )

        resp = await classifier_harness.client.post(
            "/v1/chat/completions",
            json={
                "model": "client-requested-model",
                "messages": [{"role": "user", "content": "debug stream"}],
                "stream": True,
            },
        )

        assert resp.status_code == 200, resp.text
        assert "text/event-stream" in resp.headers["content-type"]
        assert classifier_harness.complex.called
        assert not classifier_harness.simple.called

        data_frames = [
            line[6:]
            for line in resp.text.split("\n")
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert data_frames, "expected at least one outbound SSE data frame"
        decoded = [json.loads(line) for line in data_frames]
        joined = "".join(
            c["choices"][0]["delta"].get("content", "")
            for c in decoded
            if c.get("choices")
        )
        assert joined == "foobar"


class TestLLMClassifierPlannerE2E:
    """Production offline e2e — classifier routes, planner enriches, backend serves."""

    @respx.mock
    async def test_planner_injects_plan_before_backend_dispatch(
        self, classifier_planner_harness: _ClassifierHarness,
    ) -> None:
        """Planner runs as an independent feature and injects plan into backend prompt."""
        classifier_route = respx.post(_CLASSIFIER_URL).mock(
            return_value=httpx.Response(
                200,
                json=_classifier_payload(
                    _signals_json(
                        task_type="coding",
                        complexity="complex",
                        reasoning_depth="multi_step",
                        recommended_tier="complex",
                        confidence=0.92,
                        reason_code="coding_complex",
                    ),
                ),
            )
        )
        planner_route = respx.post(_PLANNER_URL).mock(
            return_value=httpx.Response(
                200,
                json=_planner_payload(_plan_json()),
            )
        )
        classifier_planner_harness.complex.respond_json(
            _backend_payload(content="planned-complex-reply", model=_COMPLEX_MODEL)
        )
        classifier_planner_harness.simple.respond_json(
            _backend_payload(content="simple-reply", model=_SIMPLE_MODEL)
        )

        resp = await classifier_planner_harness.client.post(
            "/v1/chat/completions",
            json={
                "model": "client-requested-model",
                "messages": [
                    {
                        "role": "user",
                        "content": "Please debug this traceback and implement the fix.",
                    }
                ],
            },
        )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["choices"][0]["message"]["content"] == "planned-complex-reply"

        assert classifier_route.called
        assert planner_route.called
        assert classifier_planner_harness.complex.called
        assert not classifier_planner_harness.simple.called

        planner_req = json.loads(planner_route.calls.last.request.content)
        assert planner_req["model"] == _PLANNER_MODEL
        assert planner_req.get("response_format") == {"type": "json_object"}
        assert "planning model" in planner_req["messages"][0]["content"].lower()
        assert "Please debug this traceback" in planner_req["messages"][1]["content"]
        assert '"signals"' not in planner_req["messages"][1]["content"]

        backend_req = _last_body(classifier_planner_harness.complex)
        assert backend_req["model"] == _COMPLEX_MODEL
        messages = backend_req["messages"]
        assert messages[0]["role"] == "system"
        assert "Use this precomputed execution plan" in messages[0]["content"]
        assert "Inspect the traceback and failing path" in messages[0]["content"]
        assert messages[1]["role"] == "user"
        assert "Please debug this traceback" in messages[1]["content"]
