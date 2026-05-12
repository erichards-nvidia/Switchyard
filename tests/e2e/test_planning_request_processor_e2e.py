# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-backend e2e tests for the experimental planner / executor pattern.

Mirrors :mod:`tests.test_planning_request_processor` (which mocks the
planner via a fake client) and :mod:`tests.test_llm_classifier_e2e`
(which mocks all HTTPS via ``respx``), but with no mocking — every
call hits NVIDIA Inference Hub::

    inbound ChatRequest
       -> PlanningRequestProcessor          -> real planner LLM call
       -> OpenAILLMBackend                  -> real downstream LLM call
                                               (request has planner system
                                                prompt injected)
       -> CompletionChatResponse

A second class also exercises the full classifier+planner chain::

    inbound ChatRequest
       -> LLMClassifierRequestProcessor     -> real classifier LLM call
       -> SignalTierSelectorRequestProcessor
       -> PlanningRequestProcessor          -> real planner LLM call
       -> DeterministicRoutingLLMBackend
           -> per-tier OpenAILLMBackend     -> real tier LLM call
                                               (request has planner system
                                                prompt injected)
       -> CompletionChatResponse

Sibling pattern to :mod:`tests.e2e.test_llm_classifier_e2e`:
in-process — drive the processors + backend manually rather than via
``Switchyard.call()`` so we get back the typed
:class:`CompletionChatResponse` and can inspect both the post-injection
request body and the response.

Because the planner LLM's output is non-deterministic, tests do not
assert specific plan content.  They assert:

* the planner ran (typed :class:`ExecutionPlan` stamped on ctx)
* the rendered plan text was injected into the outbound request body
* the downstream backend produced a well-formed response

Prerequisites:
    - ``NVIDIA_API_KEY`` env var (skips otherwise).

Run with::

    NVIDIA_API_KEY=nvapi-... uv run pytest \
        tests/e2e/test_planning_request_processor_e2e.py -v
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from switchyard.experimental.deterministic_routing import (
    CTX_DETERMINISTIC_EXECUTION_PLAN,
    CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT,
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
    CTX_DETERMINISTIC_ROUTING_TIER,
    CTX_DETERMINISTIC_TIER_DECISION,
    DeterministicRoutingLLMBackend,
    ExecutionPlan,
    LLMClassifierConfig,
    LLMClassifierRequestProcessor,
    PlanningConfig,
    PlanningRequestProcessor,
    PlanningTriggerMode,
    RouteSignals,
    SignalTierSelectorConfig,
    SignalTierSelectorRequestProcessor,
    TierSelectionDecision,
)
from switchyard.lib.backends import OpenAILLMBackend
from switchyard.lib.backends.backend_tier import BackendFormat, BackendTier
from switchyard.lib.chat_request import OpenAIChatRequest
from switchyard.lib.chat_request.base import ChatRequest
from switchyard.lib.chat_response import CompletionChatResponse
from switchyard.lib.chat_response.base import ChatResponse
from switchyard.lib.llm_client import OpenAILLMClient
from switchyard.lib.proxy_context import (
    CTX_PROXY_ACTUAL_MODEL,
    ProxyContext,
)
from switchyard.lib.roles import LLMBackend, RequestProcessor

from .conftest import get_nvidia_config

# Two real LLM calls per planner-only test (planner + downstream); three
# per full-chain test (classifier + planner + tier).  120s is enough
# headroom for the slowest case under typical Inference Hub load while
# still failing fast if anything hangs.
pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(120),
]

logger = logging.getLogger("e2e.planning_request_processor")

HTTP_TIMEOUT_S = 60.0

_nvidia = get_nvidia_config()
_skip_reason = "NVIDIA_API_KEY not set"

NVIDIA_BASE_URL = _nvidia["base_url"]

# Same model name for the planner and the downstream backend.  These
# tests validate end-to-end wiring of the planner / executor pattern,
# not relative planner-vs-executor capability.  Using one model also
# lets us pin a model known to support
# ``response_format={"type": "json_object"}`` on NVIDIA Inference Hub
# (required by :class:`OpenAIChatPlannerClient`).
PLANNER_MODEL = _nvidia["model"]
BACKEND_MODEL = _nvidia["model"]

# Tier labels for the combined classifier+planner test — mirrors the
# four ``RouteTier`` values so whichever tier the live classifier picks
# resolves to a valid backend (see ``test_llm_classifier_e2e``).
TIER_LABELS = ("simple", "medium", "complex", "reasoning")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chat_request(
    *,
    user_message: str,
    model: str = "placeholder-rewritten-by-router",
    **body_overrides: Any,
) -> OpenAIChatRequest:
    """Build an :class:`OpenAIChatRequest` for the e2e chain.

    The default ``model`` is a placeholder because the classifier+planner
    chain routes through :class:`DeterministicRoutingLLMBackend`, which
    rewrites the model per tier.  The planner-only chain uses a plain
    :class:`OpenAILLMBackend` with no rewrite, so its caller must pass
    ``model=BACKEND_MODEL`` explicitly.
    """
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": user_message}],
        "max_tokens": 1024,
    }
    body.update(body_overrides)
    return OpenAIChatRequest(body)  # type: ignore[arg-type]


def _build_planner_only_chain(
    *,
    trigger_mode: PlanningTriggerMode = PlanningTriggerMode.ALWAYS,
    inject_plan: bool = True,
    fail_open: bool = True,
    planner_base_url: str = NVIDIA_BASE_URL,
    planner_api_key: str | None = None,
    planner_timeout_s: float = HTTP_TIMEOUT_S,
) -> tuple[list[RequestProcessor], LLMBackend]:
    """Build (processors, backend) for the planner-only chain."""
    planner = PlanningRequestProcessor(
        PlanningConfig(
            model=PLANNER_MODEL,
            api_key=planner_api_key or _nvidia["api_key"],
            base_url=planner_base_url,
            timeout_s=planner_timeout_s,
            trigger_mode=trigger_mode,
            inject_plan=inject_plan,
            fail_open=fail_open,
        ),
    )
    backend = OpenAILLMBackend(
        OpenAILLMClient(
            api_key=_nvidia["api_key"],
            base_url=NVIDIA_BASE_URL,
            timeout=HTTP_TIMEOUT_S,
        ),
    )
    return [planner], backend


def _build_classifier_planner_chain() -> tuple[
    list[RequestProcessor], DeterministicRoutingLLMBackend
]:
    """Build (processors, backend) for the classifier + planner chain.

    Order mirrors ``_build_switchyard_with_planner`` in the offline
    classifier test: classifier -> tier selector -> planner -> tier
    backend.  Putting planner *after* the tier selector keeps signal
    stamping (which the planner doesn't read in the MVP) independent
    of plan generation.
    """
    classifier = LLMClassifierRequestProcessor(
        LLMClassifierConfig(
            model=PLANNER_MODEL,
            api_key=_nvidia["api_key"],
            base_url=NVIDIA_BASE_URL,
            timeout_s=HTTP_TIMEOUT_S,
        ),
    )
    tier_selector = SignalTierSelectorRequestProcessor(
        SignalTierSelectorConfig(default_tier="simple"),
    )
    planner = PlanningRequestProcessor(
        PlanningConfig(
            model=PLANNER_MODEL,
            api_key=_nvidia["api_key"],
            base_url=NVIDIA_BASE_URL,
            timeout_s=HTTP_TIMEOUT_S,
            inject_plan=True,
        ),
    )
    backend = DeterministicRoutingLLMBackend.from_tiers(
        tiers={
            label: BackendTier(
                model=BACKEND_MODEL,
                backend_format=BackendFormat.OPENAI,
                api_key=_nvidia["api_key"],
                base_url=NVIDIA_BASE_URL,
                timeout=HTTP_TIMEOUT_S,
            )
            for label in TIER_LABELS
        },
        default_tier="simple",
    )
    return [classifier, tier_selector, planner], backend


async def _call_through_chain(
    processors: list[RequestProcessor],
    backend: LLMBackend,
    request: ChatRequest,
) -> tuple[ProxyContext, ChatResponse]:
    """Run a request through processors + backend in-process.

    Skips the response translator on purpose: returning the typed
    :class:`CompletionChatResponse` keeps assertions clean.
    """
    ctx = ProxyContext()
    for proc in processors:
        request = await proc.process(ctx, request)
    response = await backend.call(ctx, request)
    return ctx, response


def _assistant_text(response: CompletionChatResponse) -> tuple[str, str]:
    choice = response.body.choices[0]
    content = choice.message.content or ""
    extra = getattr(choice.message, "model_extra", None) or {}
    reasoning = str(extra.get("reasoning_content") or extra.get("reasoning") or "")
    return content, reasoning


# ---------------------------------------------------------------------------
# Tests — planner only
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestPlanningRequestProcessorLiveE2E:
    """Real planner LLM + real downstream backend via NVIDIA Inference Hub."""

    async def test_planner_generates_and_injects_plan(self) -> None:
        """Planner runs, stamps a typed plan, and injects it into the request.

        Verifies the planner / executor contract end-to-end:

        * a typed :class:`ExecutionPlan` is stamped on
          ``ctx.metadata[CTX_DETERMINISTIC_EXECUTION_PLAN]`` with at
          least one well-formed step
        * the rendered plan text on
          ``ctx.metadata[CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT]``
          matches what was prepended as a ``system`` message on the
          outbound request
        * the downstream backend, which sees the injected prompt,
          returns a non-empty assistant turn
        """
        processors, backend = _build_planner_only_chain()
        request = _chat_request(
            user_message=(
                "I have a flaky pytest that fails ~1 in 10 runs with a "
                "stale-cache error.  Outline how you'd narrow down "
                "whether the cache is per-process or shared, then "
                "suggest one focused diagnostic."
            ),
            model=BACKEND_MODEL,
        )

        ctx, response = await _call_through_chain(processors, backend, request)

        assert isinstance(response, CompletionChatResponse), type(response)

        plan = ctx.metadata.get(CTX_DETERMINISTIC_EXECUTION_PLAN)
        assert isinstance(plan, ExecutionPlan), (
            f"planner did not stamp ExecutionPlan; metadata keys: "
            f"{list(ctx.metadata.keys())}"
        )
        assert plan.task_summary.strip(), "ExecutionPlan.task_summary was empty"
        assert plan.steps, "ExecutionPlan.steps was empty"
        # Pydantic enforces 0 <= confidence <= 1 at parse time; re-assert
        # as a guard against future schema drift.
        assert 0.0 <= plan.confidence <= 1.0

        plan_text = ctx.metadata.get(CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT)
        assert isinstance(plan_text, str) and plan_text, (
            "planner did not stamp rendered plan text"
        )

        # Plan text was injected as the new first system message on the
        # OpenAI Chat request that reached the backend.
        messages = request.body["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == plan_text
        assert "Use this precomputed execution plan" in messages[0]["content"]
        # Original user turn is preserved after the injected system turn.
        assert messages[1]["role"] == "user"
        assert "flaky pytest" in messages[1]["content"]

        content, reasoning = _assistant_text(response)
        assert content or reasoning, (
            f"expected non-empty assistant text from live backend; "
            f"finish_reason={response.body.choices[0].finish_reason!r}"
        )

        logger.info(
            "  [planner-e2e][inject] steps=%d confidence=%.2f "
            "task_summary[:80]=%r content[:80]=%r",
            len(plan.steps), plan.confidence,
            plan.task_summary[:80], content[:80],
        )

    async def test_planner_disabled_leaves_request_untouched(self) -> None:
        """``trigger_mode=DISABLED`` skips the planner call entirely.

        No plan is stamped on ctx, no system turn is prepended, and the
        downstream backend still answers the original user message.
        Sanity check that the disabled path doesn't accidentally inject
        a stale plan or burn a planner call.
        """
        processors, backend = _build_planner_only_chain(
            trigger_mode=PlanningTriggerMode.DISABLED,
        )
        request = _chat_request(
            user_message="Reply with the single word: ok",
            model=BACKEND_MODEL,
        )

        ctx, response = await _call_through_chain(processors, backend, request)

        assert isinstance(response, CompletionChatResponse), type(response)

        assert CTX_DETERMINISTIC_EXECUTION_PLAN not in ctx.metadata
        assert CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT not in ctx.metadata

        # No system turn was injected — the original user turn is still
        # the only message on the outbound request.
        messages = request.body["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"

        content, reasoning = _assistant_text(response)
        assert content or reasoning, (
            f"expected non-empty assistant text from live backend; "
            f"finish_reason={response.body.choices[0].finish_reason!r}"
        )

        logger.info(
            "  [planner-e2e][disabled] content[:80]=%r",
            content[:80],
        )

    async def test_planner_failure_fails_open_to_backend(self) -> None:
        """A broken planner upstream must not break downstream inference.

        Points the planner at an unresolvable host while keeping the
        downstream backend live.  ``fail_open=True`` is the configured
        default for :class:`PlanningConfig`, so a planner failure
        should leave the request unmodified and still return real
        content from the live backend.
        """
        # Short planner timeout so we don't burn the whole pytest-timeout
        # budget waiting for the bogus URL to fail.
        processors, backend = _build_planner_only_chain(
            planner_base_url="https://planner-does-not-exist.invalid/v1",
            planner_api_key="not-used",
            planner_timeout_s=5.0,
        )
        request = _chat_request(
            user_message="Reply with the single word: ok",
            model=BACKEND_MODEL,
        )

        ctx, response = await _call_through_chain(processors, backend, request)

        assert isinstance(response, CompletionChatResponse), type(response)

        assert CTX_DETERMINISTIC_EXECUTION_PLAN not in ctx.metadata
        assert CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT not in ctx.metadata

        # Request body wasn't mutated — no injected system turn.
        messages = request.body["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"

        content, reasoning = _assistant_text(response)
        assert content or reasoning, (
            f"expected non-empty assistant text from live backend after "
            f"planner failure; finish_reason="
            f"{response.body.choices[0].finish_reason!r}"
        )

        logger.info(
            "  [planner-e2e][fail-open] content[:80]=%r",
            content[:80],
        )


# ---------------------------------------------------------------------------
# Tests — classifier + planner + tier backend
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestLLMClassifierPlannerLiveE2E:
    """Full chain: real classifier + real planner + real tier backend."""

    async def test_classifier_planner_chain_routes_plans_and_serves(self) -> None:
        """End-to-end: classifier picks a tier, planner enriches, backend answers.

        Asserts that:

        * the classifier stamped :class:`RouteSignals` and the tier
          selector stamped a :class:`TierSelectionDecision`
        * the planner stamped a typed :class:`ExecutionPlan` and
          rendered plan text on ctx
        * the rendered plan text was prepended as a ``system`` turn on
          the request the backend received
        * the tier backend rewrote the model name to ``BACKEND_MODEL``
        * the live backend produced non-empty assistant text
        """
        processors, backend = _build_classifier_planner_chain()
        request = _chat_request(
            user_message=(
                "Please walk me through how you'd debug a slow Postgres "
                "query that only regresses under concurrent load.  Then "
                "propose one focused experiment that would isolate "
                "lock contention from plan-cache pollution."
            ),
        )

        ctx, response = await _call_through_chain(processors, backend, request)

        assert isinstance(response, CompletionChatResponse), type(response)

        signals = ctx.metadata.get(CTX_DETERMINISTIC_ROUTE_SIGNALS)
        assert isinstance(signals, RouteSignals), (
            f"classifier did not stamp RouteSignals; metadata keys: "
            f"{list(ctx.metadata.keys())}"
        )

        decision = ctx.metadata.get(CTX_DETERMINISTIC_TIER_DECISION)
        assert isinstance(decision, TierSelectionDecision)
        tier = ctx.metadata.get(CTX_DETERMINISTIC_ROUTING_TIER)
        assert tier in set(TIER_LABELS), f"unexpected tier picked: {tier!r}"
        assert decision.tier == tier

        plan = ctx.metadata.get(CTX_DETERMINISTIC_EXECUTION_PLAN)
        assert isinstance(plan, ExecutionPlan), (
            f"planner did not stamp ExecutionPlan; metadata keys: "
            f"{list(ctx.metadata.keys())}"
        )
        assert plan.steps, "ExecutionPlan.steps was empty"

        plan_text = ctx.metadata.get(CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT)
        assert isinstance(plan_text, str) and plan_text

        messages = request.body["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == plan_text
        assert "Use this precomputed execution plan" in messages[0]["content"]
        assert messages[1]["role"] == "user"
        assert "slow Postgres query" in messages[1]["content"]

        actual_model = ctx.metadata.get(CTX_PROXY_ACTUAL_MODEL)
        assert actual_model == BACKEND_MODEL, (
            f"unexpected actual model: {actual_model!r}"
        )

        content, reasoning = _assistant_text(response)
        assert content or reasoning, (
            f"expected non-empty assistant text from live backend; "
            f"finish_reason={response.body.choices[0].finish_reason!r}"
        )

        logger.info(
            "  [classifier+planner-e2e] tier=%s task=%s recommended=%s "
            "confidence=%.2f plan_steps=%d plan_confidence=%.2f "
            "content[:80]=%r",
            tier,
            signals.task_type.value, signals.recommended_tier.value,
            signals.confidence,
            len(plan.steps), plan.confidence,
            content[:80],
        )
