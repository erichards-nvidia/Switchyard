# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for ``rules_routing_recipe``.

Closes the SWITCH-377 POC: feeds three representative prompts (code,
reasoning, simple) through the full chain
(``DimensionCollector → RulesScoringClassifier → RulesTierSelector →
EchoBackend``) and asserts the selected tier + model for each.
"""

from __future__ import annotations

from typing import cast

import pytest
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from switchyard.experimental.rules_routing import (
    ModelPricing,
    RoutingConfig,
    ScoringConfig,
    Tier,
    TierConfig,
    rules_routing_recipe,
)
from switchyard.experimental.rules_routing.rules_tier_selector import (
    CTX_ROUTING_DECISION,
)
from switchyard.lib.chat_request.base import ChatRequestType
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.chat_response.base import ChatResponse
from switchyard.lib.chat_response.openai_chat import CompletionChatResponse
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import LLMBackend


class _RecordingEchoBackend(LLMBackend):
    """Stub backend that records the model field of every received request.

    Mirrors the shape used by ``tests/test_infra.py``'s EchoBackend so
    the response object survives the translator without complaint.
    """

    def __init__(self) -> None:
        self.requested_models: list[str] = []

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.OPENAI_CHAT]

    async def call(
        self,
        ctx: ProxyContext,  # noqa: ARG002
        request: OpenAIChatRequest,
    ) -> ChatResponse:
        model = request.body.get("model", "?")
        self.requested_models.append(model)
        return CompletionChatResponse(
            ChatCompletion(
                id="chatcmpl-test",
                object="chat.completion",
                created=1_700_000_000,
                model=model,
                choices=[
                    Choice(
                        index=0,
                        message=ChatCompletionMessage(
                            role="assistant",
                            content="echo",
                        ),
                        finish_reason="stop",
                    ),
                ],
                usage=CompletionUsage(
                    prompt_tokens=1,
                    completion_tokens=1,
                    total_tokens=2,
                ),
            ),
        )


def _config() -> RoutingConfig:
    """A POC routing config that wires every tier to a distinct model."""
    return RoutingConfig(
        scoring=ScoringConfig(
            token_count_short=10,
            token_count_long=100,
            code_keywords=("function", "class", "async", "import", "def"),
            reasoning_keywords=("prove", "theorem", "derive", "step by step"),
            confidence_threshold=0.55,  # POC: be permissive so tiers fire
        ),
        tiers={
            Tier.SIMPLE: TierConfig(primary="cheap-model"),
            Tier.MEDIUM: TierConfig(primary="mid-model"),
            Tier.COMPLEX: TierConfig(primary="strong-model"),
            Tier.REASONING: TierConfig(primary="reasoner-model"),
        },
        model_pricing={
            "cheap-model": ModelPricing(input_price=0.10, output_price=0.40),
            "mid-model": ModelPricing(input_price=0.60, output_price=3.00),
            "strong-model": ModelPricing(input_price=2.0, output_price=12.0),
            "reasoner-model": ModelPricing(input_price=0.2, output_price=0.5),
            "anthropic/claude-opus-4.7": ModelPricing(
                input_price=5.0,
                output_price=25.0,
            ),
        },
    )


def _request(prompt: str, *, max_tokens: int = 256) -> OpenAIChatRequest:
    return OpenAIChatRequest(
        cast(
            "dict",
            {
                "model": "user-requested-model",
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
        ),
    )


# -- recipe construction ----------------------------------------


def test_recipe_rejects_neither_backend_nor_tier() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        rules_routing_recipe(_config())


def test_recipe_rejects_both_backend_and_tier() -> None:
    from switchyard.lib.backends.backend_tier import BackendTier

    with pytest.raises(ValueError, match="exactly one"):
        rules_routing_recipe(
            _config(),
            backend=_RecordingEchoBackend(),
            backend_tier=BackendTier(
                api_key="x",
                base_url="https://example.com/v1",
            ),
        )


def test_recipe_wires_three_processors_in_order() -> None:
    backend = _RecordingEchoBackend()
    switchyard = rules_routing_recipe(_config(), backend=backend)

    # Switchyard keeps its pipeline private; the public ``processors``
    # property on RequestPipeline exposes the ordered tuple.
    names = [
        type(p).__name__
        for p in switchyard._request_pipeline.processors  # noqa: SLF001
    ]
    assert names == [
        "DimensionCollector",
        "RulesScoringClassifier",
        "RulesTierSelector",
    ]


# -- end-to-end: one request per tier ----------------------------


async def test_e2e_simple_prompt_routes_to_cheap_model() -> None:
    backend = _RecordingEchoBackend()
    switchyard = rules_routing_recipe(_config(), backend=backend)
    ctx = ProxyContext()

    # Short prompt with no code or reasoning keywords → SIMPLE tier.
    await switchyard.call(_request("hi"), ctx=ctx)

    decision = ctx.metadata[CTX_ROUTING_DECISION]
    assert decision.tier is Tier.SIMPLE
    assert decision.model == "cheap-model"
    assert backend.requested_models == ["cheap-model"]


async def test_e2e_reasoning_prompt_elevates_above_simple() -> None:
    # The "2+ reasoning markers → force REASONING" override lands in
    # SWITCH-379; the POC alone classifies organically off the weighted
    # sum. With ``reasoningMarkers`` weight 0.18, even a high-confidence
    # reasoning prompt lands in MEDIUM unless other dimensions also
    # contribute. This test verifies the *signal* fires + the tier
    # elevates above SIMPLE — exact-tier assertions come once overrides
    # are wired.
    backend = _RecordingEchoBackend()
    switchyard = rules_routing_recipe(_config(), backend=backend)
    ctx = ProxyContext()

    prompt = (
        "please prove the following theorem step by step using formal logic. "
        "show the derivation in detail."
    )
    await switchyard.call(_request(prompt), ctx=ctx)

    decision = ctx.metadata[CTX_ROUTING_DECISION]
    assert decision.tier is not Tier.SIMPLE
    assert any("reasoning" in s for s in decision.signals)
    assert backend.requested_models == [decision.model]


async def test_e2e_long_code_prompt_elevates_above_simple() -> None:
    # The POC ships 3 of the 14 dimension scorers, so the weighted-sum
    # ceiling is ~0.33 (codePresence=0.15 + reasoningMarkers=0.18 +
    # tokenCount=0.08). Reaching COMPLEX (>= 0.3) or REASONING (>= 0.5)
    # consistently requires the remaining 12 scorers (SWITCH-378) or
    # the "2+ reasoning markers" override (SWITCH-379). For the POC,
    # verify code signals elevate the tier above SIMPLE and the
    # selector dispatches accordingly.
    backend = _RecordingEchoBackend()
    switchyard = rules_routing_recipe(_config(), backend=backend)
    ctx = ProxyContext()

    prompt = (
        "write a python function called process_request "
        + "that uses async / await with a class wrapping import logic, "
        + "and ensure the function handles errors via def cleanup. "
    ) * 3
    await switchyard.call(_request(prompt), ctx=ctx)

    decision = ctx.metadata[CTX_ROUTING_DECISION]
    assert decision.tier is not Tier.SIMPLE
    assert any("code" in s for s in decision.signals)
    assert backend.requested_models == [decision.model]


# -- routing decision shape --------------------------------------


async def test_e2e_decision_carries_cost_and_savings() -> None:
    backend = _RecordingEchoBackend()
    switchyard = rules_routing_recipe(_config(), backend=backend)
    ctx = ProxyContext()
    await switchyard.call(_request("hi"), ctx=ctx)

    decision = ctx.metadata[CTX_ROUTING_DECISION]
    assert decision.cost_estimate >= 0.0
    assert decision.baseline_cost > 0.0
    # Cheap model is much cheaper than Opus baseline → big savings.
    assert decision.savings > 0.5


async def test_e2e_decision_carries_signals_and_reasoning() -> None:
    backend = _RecordingEchoBackend()
    switchyard = rules_routing_recipe(_config(), backend=backend)
    ctx = ProxyContext()
    await switchyard.call(
        _request("please prove the theorem step by step"),
        ctx=ctx,
    )

    decision = ctx.metadata[CTX_ROUTING_DECISION]
    assert "score=" in decision.reasoning
    assert any("reasoning" in s for s in decision.signals)


# -- example config smoke ---------------------------------------


def test_example_config_loads() -> None:
    # Importing the example must work + produce a valid RoutingConfig.
    from examples.rules_routing.poc_config import poc_routing_config

    cfg = poc_routing_config()
    assert isinstance(cfg, RoutingConfig)
    assert set(cfg.tiers) == set(Tier)
    assert cfg.baseline_model == "anthropic/claude-opus-4.7"
