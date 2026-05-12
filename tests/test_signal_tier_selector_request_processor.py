# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for mapping LLM classifier signals to deterministic backend tiers."""

from __future__ import annotations

from typing import Any, cast

from switchyard.experimental.deterministic_routing import (
    CTX_DETERMINISTIC_ROUTING_TIER,
    DeterministicRoutingLLMBackend,
)
from switchyard.experimental.deterministic_routing.llm_classifier import (
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
    CTX_DETERMINISTIC_TIER_DECISION,
    Complexity,
    ContextDependency,
    PrecisionRequirement,
    ReasonCode,
    ReasoningDepth,
    RiskLevel,
    RouteSignals,
    RouteTier,
    SignalTierSelectorConfig,
    SignalTierSelectorRequestProcessor,
    TierSelectionDecision,
)
from switchyard.lib.chat_request.base import ChatRequestType
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.chat_response.base import ChatResponse, ChatResponseType
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import LLMBackend


class _StubResponse(ChatResponse):
    @property
    def response_type(self) -> ChatResponseType:
        return ChatResponseType.COMPLETION


class _RecordingBackend(LLMBackend):
    def __init__(self) -> None:
        self.models: list[str] = []

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return list(ChatRequestType)

    async def call(self, ctx: ProxyContext, request: Any) -> ChatResponse:
        self.models.append(request.body["model"])
        return _StubResponse()


def _request() -> OpenAIChatRequest:
    return OpenAIChatRequest(cast(Any, {
        "model": "client-model",
        "messages": [{"role": "user", "content": "hello"}],
    }))


def _signals(
    *,
    recommended_tier: RouteTier = RouteTier.COMPLEX,
    confidence: float = 0.9,
    abstain: bool = False,
) -> RouteSignals:
    return RouteSignals(
        task_type="coding",
        complexity=Complexity.COMPLEX,
        reasoning_depth=ReasoningDepth.MULTI_STEP,
        tool_planning_required=False,
        precision_requirement=PrecisionRequirement.HIGH,
        context_dependency=ContextDependency.CONVERSATION,
        structured_output_risk=RiskLevel.LOW,
        recommended_tier=recommended_tier,
        confidence=confidence,
        reason_code=ReasonCode.CODING_COMPLEX,
        abstain=abstain,
    )


async def test_signal_tier_selector_maps_signals_to_backend_tier() -> None:
    processor = SignalTierSelectorRequestProcessor(
        SignalTierSelectorConfig(
            tier_mapping={
                RouteTier.SIMPLE: "weak",
                RouteTier.MEDIUM: "weak",
                RouteTier.COMPLEX: "strong",
                RouteTier.REASONING: "strong",
            },
            default_tier="weak",
            min_confidence=0.5,
        ),
    )
    ctx = ProxyContext(metadata={
        CTX_DETERMINISTIC_ROUTE_SIGNALS: _signals(),
    })
    req = _request()

    returned = await processor.process(ctx, req)

    assert returned is req
    assert req.body["model"] == "client-model"
    assert ctx.metadata[CTX_DETERMINISTIC_ROUTING_TIER] == "strong"
    decision = ctx.metadata[CTX_DETERMINISTIC_TIER_DECISION]
    assert isinstance(decision, TierSelectionDecision)
    assert decision.tier == "strong"
    assert decision.source == "recommended_tier"


async def test_signal_tier_selector_defaults_on_low_confidence() -> None:
    processor = SignalTierSelectorRequestProcessor(
        SignalTierSelectorConfig(
            tier_mapping={
                RouteTier.SIMPLE: "weak",
                RouteTier.MEDIUM: "weak",
                RouteTier.COMPLEX: "strong",
                RouteTier.REASONING: "strong",
            },
            default_tier="weak",
            min_confidence=0.8,
        ),
    )
    ctx = ProxyContext(metadata={
        CTX_DETERMINISTIC_ROUTE_SIGNALS: _signals(confidence=0.2),
    })

    await processor.process(ctx, _request())

    assert ctx.metadata[CTX_DETERMINISTIC_ROUTING_TIER] == "weak"
    decision = ctx.metadata[CTX_DETERMINISTIC_TIER_DECISION]
    assert isinstance(decision, TierSelectionDecision)
    assert decision.source == "low_confidence"


async def test_signal_tier_selector_defaults_on_abstain() -> None:
    processor = SignalTierSelectorRequestProcessor(
        SignalTierSelectorConfig(
            tier_mapping={
                RouteTier.SIMPLE: "weak",
                RouteTier.MEDIUM: "weak",
                RouteTier.COMPLEX: "strong",
                RouteTier.REASONING: "strong",
            },
            default_tier="weak",
        ),
    )
    ctx = ProxyContext(metadata={
        CTX_DETERMINISTIC_ROUTE_SIGNALS: _signals(abstain=True),
    })

    await processor.process(ctx, _request())

    assert ctx.metadata[CTX_DETERMINISTIC_ROUTING_TIER] == "weak"
    decision = ctx.metadata[CTX_DETERMINISTIC_TIER_DECISION]
    assert isinstance(decision, TierSelectionDecision)
    assert decision.source == "abstain"


async def test_signal_tier_selector_accepts_dict_signals() -> None:
    processor = SignalTierSelectorRequestProcessor(
        SignalTierSelectorConfig(
            tier_mapping={
                RouteTier.SIMPLE: "weak",
                RouteTier.MEDIUM: "weak",
                RouteTier.COMPLEX: "strong",
                RouteTier.REASONING: "strong",
            },
            default_tier="weak",
        ),
    )
    ctx = ProxyContext(metadata={
        CTX_DETERMINISTIC_ROUTE_SIGNALS: _signals().model_dump(mode="json"),
    })

    await processor.process(ctx, _request())

    assert ctx.metadata[CTX_DETERMINISTIC_ROUTING_TIER] == "strong"


async def test_selector_to_backend_handoff_dispatches_selected_tier() -> None:
    strong_backend = _RecordingBackend()
    weak_backend = _RecordingBackend()
    selector = SignalTierSelectorRequestProcessor(
        SignalTierSelectorConfig(
            tier_mapping={
                RouteTier.SIMPLE: "weak",
                RouteTier.MEDIUM: "weak",
                RouteTier.COMPLEX: "strong",
                RouteTier.REASONING: "strong",
            },
            default_tier="weak",
        ),
    )
    router = DeterministicRoutingLLMBackend(
        tiers={
            "strong": (strong_backend, "strong-model"),
            "weak": (weak_backend, "weak-model"),
        },
        default_tier="weak",
    )
    ctx = ProxyContext(metadata={
        CTX_DETERMINISTIC_ROUTE_SIGNALS: _signals(),
    })
    req = _request()

    await selector.process(ctx, req)
    await router.call(ctx, req)

    assert strong_backend.models == ["strong-model"]
    assert weak_backend.models == []
    assert req.body["model"] == "strong-model"
