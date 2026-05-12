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
           -> per-tier OpenAILLMBackend     (real openai SDK -> httpx)
       -> DefaultResponseTranslator
       -> outbound HTTP response

All HTTPS calls are intercepted by ``respx`` so the test stays offline
while still exercising the real classifier client (response_format,
system/user message shape), the real tier-mapping logic, and the real
per-tier backend dispatch.  Each tier's backend points at a distinct
upstream URL so we can prove which one was actually called.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from switchyard.experimental.deterministic_routing import (
    DeterministicRoutingLLMBackend,
    LLMClassifierConfig,
    LLMClassifierRequestProcessor,
    PlanningConfig,
    PlanningRequestProcessor,
    SignalTierSelectorConfig,
    SignalTierSelectorRequestProcessor,
)
from switchyard.lib.backends.backend_tier import BackendFormat, BackendTier
from switchyard.lib.switchyard import Switchyard
from switchyard.lib.translators.default_response_translator import (
    DefaultResponseTranslator,
)
from switchyard.server.switchyard_app import build_switchyard_app

# Three distinct upstream URLs — one per role in the chain — so each
# respx route is unambiguous.  If routing misfires and the wrong tier
# is hit, the test fails because the expected route was not called.
_CLASSIFIER_BASE = "https://classifier.test/v1"
_CLASSIFIER_URL = f"{_CLASSIFIER_BASE}/chat/completions"

_PLANNER_BASE = "https://planner.test/v1"
_PLANNER_URL = f"{_PLANNER_BASE}/chat/completions"

_SIMPLE_BASE = "https://simple-backend.test/v1"
_SIMPLE_URL = f"{_SIMPLE_BASE}/chat/completions"

_COMPLEX_BASE = "https://complex-backend.test/v1"
_COMPLEX_URL = f"{_COMPLEX_BASE}/chat/completions"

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


# ---------------------------------------------------------------------------
# Fixture — assembles the full classifier-driven chain by hand.
# ---------------------------------------------------------------------------


def _build_switchyard() -> Switchyard:
    """Hand-assemble the experimental classifier routing chain.

    There's no recipe for this yet (the module is under
    ``switchyard.experimental``), so we wire it the same way a downstream
    integrator would: classifier -> tier selector -> deterministic
    backend with one OpenAILLMBackend per tier.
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
            "simple": BackendTier(
                model=_SIMPLE_MODEL,
                backend_format=BackendFormat.OPENAI,
                api_key="simple-key",
                base_url=_SIMPLE_BASE,
            ),
            "complex": BackendTier(
                model=_COMPLEX_MODEL,
                backend_format=BackendFormat.OPENAI,
                api_key="complex-key",
                base_url=_COMPLEX_BASE,
            ),
        },
        default_tier="simple",
    )
    return Switchyard(
        request_processors=[classifier, tier_selector],
        backend=backend,
        translator=DefaultResponseTranslator(),
    )


def _build_switchyard_with_planner() -> Switchyard:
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
            "simple": BackendTier(
                model=_SIMPLE_MODEL,
                backend_format=BackendFormat.OPENAI,
                api_key="simple-key",
                base_url=_SIMPLE_BASE,
            ),
            "complex": BackendTier(
                model=_COMPLEX_MODEL,
                backend_format=BackendFormat.OPENAI,
                api_key="complex-key",
                base_url=_COMPLEX_BASE,
            ),
        },
        default_tier="simple",
    )
    return Switchyard(
        request_processors=[classifier, tier_selector, planner],
        backend=backend,
        translator=DefaultResponseTranslator(),
    )


@pytest.fixture
async def classifier_client() -> AsyncIterator[httpx.AsyncClient]:
    """ASGI-transport client wired through the full classifier chain."""
    app = build_switchyard_app(_build_switchyard())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        yield client


@pytest.fixture
async def classifier_planner_client() -> AsyncIterator[httpx.AsyncClient]:
    """ASGI-transport client wired through classifier, selector, planner, backend."""
    app = build_switchyard_app(_build_switchyard_with_planner())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        yield client


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLLMClassifierE2E:
    """Production offline e2e — classifier picks a tier, backend serves it."""

    @respx.mock
    async def test_classifier_picks_complex_tier(
        self, classifier_client: httpx.AsyncClient
    ) -> None:
        """High-confidence ``complex`` signals route to the complex backend."""
        classifier_route = respx.post(_CLASSIFIER_URL).mock(
            return_value=httpx.Response(
                200, json=_classifier_payload(_signals_json()),
            )
        )
        complex_route = respx.post(_COMPLEX_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="complex-reply", model=_COMPLEX_MODEL),
            )
        )
        simple_route = respx.post(_SIMPLE_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="simple-reply", model=_SIMPLE_MODEL),
            )
        )

        resp = await classifier_client.post(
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
        assert complex_route.called
        assert not simple_route.called

        # The classifier saw the inbound request body in its user turn.
        classifier_req = json.loads(classifier_route.calls.last.request.content)
        messages = classifier_req["messages"]
        assert messages[0]["role"] == "system"
        assert "routing classifier" in messages[0]["content"].lower()
        assert messages[1]["role"] == "user"
        assert "debug this traceback" in messages[1]["content"]
        assert classifier_req.get("response_format") == {"type": "json_object"}

        # The downstream backend got the tier-specific model name, not
        # the client's requested model.
        backend_req = json.loads(complex_route.calls.last.request.content)
        assert backend_req["model"] == _COMPLEX_MODEL

    @respx.mock
    async def test_classifier_picks_simple_tier(
        self, classifier_client: httpx.AsyncClient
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
        complex_route = respx.post(_COMPLEX_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="complex-reply", model=_COMPLEX_MODEL),
            )
        )
        simple_route = respx.post(_SIMPLE_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="simple-reply", model=_SIMPLE_MODEL),
            )
        )

        resp = await classifier_client.post(
            "/v1/chat/completions",
            json={
                "model": "client-requested-model",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["choices"][0]["message"]["content"] == "simple-reply"
        assert simple_route.called
        assert not complex_route.called

    @respx.mock
    async def test_classifier_abstain_falls_back_to_default_tier(
        self, classifier_client: httpx.AsyncClient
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
        complex_route = respx.post(_COMPLEX_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="complex-reply", model=_COMPLEX_MODEL),
            )
        )
        simple_route = respx.post(_SIMPLE_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="simple-reply", model=_SIMPLE_MODEL),
            )
        )

        resp = await classifier_client.post(
            "/v1/chat/completions",
            json={
                "model": "client-requested-model",
                "messages": [{"role": "user", "content": "??"}],
            },
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["choices"][0]["message"]["content"] == "simple-reply"
        assert simple_route.called
        assert not complex_route.called

    @respx.mock
    async def test_classifier_failure_fails_open_to_default_tier(
        self, classifier_client: httpx.AsyncClient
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
        complex_route = respx.post(_COMPLEX_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="complex-reply", model=_COMPLEX_MODEL),
            )
        )
        simple_route = respx.post(_SIMPLE_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="simple-reply", model=_SIMPLE_MODEL),
            )
        )

        resp = await classifier_client.post(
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
        assert simple_route.called
        assert not complex_route.called

    @respx.mock
    async def test_classifier_picks_complex_tier_streaming(
        self, classifier_client: httpx.AsyncClient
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
        complex_route = respx.post(_COMPLEX_URL).mock(
            return_value=httpx.Response(
                200,
                content=_sse_body(chunks),
                headers={"content-type": "text/event-stream"},
            )
        )
        simple_route = respx.post(_SIMPLE_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="should-not-fire", model=_SIMPLE_MODEL),
            )
        )

        resp = await classifier_client.post(
            "/v1/chat/completions",
            json={
                "model": "client-requested-model",
                "messages": [{"role": "user", "content": "debug stream"}],
                "stream": True,
            },
        )

        assert resp.status_code == 200, resp.text
        assert "text/event-stream" in resp.headers["content-type"]
        assert complex_route.called
        assert not simple_route.called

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
        self, classifier_planner_client: httpx.AsyncClient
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
        complex_route = respx.post(_COMPLEX_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="planned-complex-reply", model=_COMPLEX_MODEL),
            )
        )
        simple_route = respx.post(_SIMPLE_URL).mock(
            return_value=httpx.Response(
                200, json=_backend_payload(content="simple-reply", model=_SIMPLE_MODEL),
            )
        )

        resp = await classifier_planner_client.post(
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
        assert complex_route.called
        assert not simple_route.called

        planner_req = json.loads(planner_route.calls.last.request.content)
        assert planner_req["model"] == _PLANNER_MODEL
        assert planner_req.get("response_format") == {"type": "json_object"}
        assert "planning model" in planner_req["messages"][0]["content"].lower()
        assert "Please debug this traceback" in planner_req["messages"][1]["content"]
        assert '"signals"' not in planner_req["messages"][1]["content"]

        backend_req = json.loads(complex_route.calls.last.request.content)
        assert backend_req["model"] == _COMPLEX_MODEL
        messages = backend_req["messages"]
        assert messages[0]["role"] == "system"
        assert "Use this precomputed execution plan" in messages[0]["content"]
        assert "Inspect the traceback and failing path" in messages[0]["content"]
        assert messages[1]["role"] == "user"
        assert "Please debug this traceback" in messages[1]["content"]
