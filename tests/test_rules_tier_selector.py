# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for :class:`RulesTierSelector`."""

from __future__ import annotations

from typing import cast

import pytest

from switchyard.experimental.rules_routing.config import (
    ModelPricing,
    OverridesConfig,
    RoutingConfig,
    ScoringResult,
    Tier,
    TierConfig,
)
from switchyard.experimental.rules_routing.dimension_collector import (
    CTX_INPUT_TOKEN_ESTIMATE,
)
from switchyard.experimental.rules_routing.rules_scoring_classifier import (
    CTX_SCORING_RESULT,
)
from switchyard.experimental.rules_routing.rules_tier_selector import (
    CTX_ROUTING_DECISION,
    RulesTierSelector,
    select_tier,
)
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.proxy_context import CTX_PROXY_ACTUAL_MODEL, ProxyContext


def _config(**overrides: object) -> RoutingConfig:
    """Routing config with four tiers and pricing for the test models."""
    defaults: dict[str, object] = {
        "tiers": {
            Tier.SIMPLE: TierConfig(primary="cheap-model"),
            Tier.MEDIUM: TierConfig(primary="mid-model"),
            Tier.COMPLEX: TierConfig(primary="strong-model"),
            Tier.REASONING: TierConfig(primary="reasoner-model"),
        },
        "model_pricing": {
            "cheap-model": ModelPricing(input_price=0.10, output_price=0.40),
            "mid-model": ModelPricing(input_price=0.60, output_price=3.00),
            "strong-model": ModelPricing(input_price=2.00, output_price=12.00),
            "reasoner-model": ModelPricing(input_price=0.20, output_price=0.50),
            "anthropic/claude-opus-4.7": ModelPricing(
                input_price=5.00,
                output_price=25.00,
            ),
        },
    }
    defaults.update(overrides)
    return RoutingConfig(**defaults)  # type: ignore[arg-type]


def _scoring(
    *,
    tier: Tier | None,
    score: float = 0.0,
    confidence: float = 0.9,
    signals: tuple[str, ...] = (),
) -> ScoringResult:
    return ScoringResult(
        score=score,
        tier=tier,
        confidence=confidence,
        signals=signals,
    )


def _request(model: str = "gpt-4o", max_tokens: int = 256) -> OpenAIChatRequest:
    return OpenAIChatRequest(
        cast(
            "dict",
            {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ),
    )


# -- select_tier (pure function) ----------------------------------


def test_select_tier_maps_simple_to_cheap_model() -> None:
    decision = select_tier(
        _scoring(tier=Tier.SIMPLE),
        _config(),
        input_tokens=100,
        max_output_tokens=256,
    )
    assert decision.tier is Tier.SIMPLE
    assert decision.model == "cheap-model"
    assert decision.method == "rules"


def test_select_tier_maps_reasoning_to_reasoner_model() -> None:
    decision = select_tier(
        _scoring(tier=Tier.REASONING),
        _config(),
        input_tokens=100,
        max_output_tokens=256,
    )
    assert decision.tier is Tier.REASONING
    assert decision.model == "reasoner-model"


def test_ambiguous_tier_falls_back_to_default() -> None:
    cfg = _config(
        overrides=OverridesConfig(ambiguous_default_tier=Tier.MEDIUM),
    )
    decision = select_tier(
        _scoring(tier=None, confidence=0.4),
        cfg,
        input_tokens=100,
        max_output_tokens=256,
    )
    assert decision.tier is Tier.MEDIUM
    assert decision.model == "mid-model"
    # Reasoning string surfaces the ambiguity for debugging.
    assert "ambiguous" in decision.reasoning.lower()


# -- cost + savings ---------------------------------------------


def test_cost_is_zero_when_no_pricing_for_chosen_model() -> None:
    cfg = _config(model_pricing={})  # baseline + chosen both unpriced
    decision = select_tier(
        _scoring(tier=Tier.SIMPLE),
        cfg,
        input_tokens=1_000_000,
        max_output_tokens=1_000_000,
    )
    assert decision.cost_estimate == 0.0
    # Baseline still computed from the hardcoded Opus fallback.
    assert decision.baseline_cost == pytest.approx(5.0 + 25.0)


def test_baseline_falls_back_to_hardcoded_opus_pricing() -> None:
    # No ``model_pricing`` for the baseline model → use the
    # ClawRouter-matching $5/$25 per 1M tokens fallback.
    cfg = _config(
        model_pricing={
            "cheap-model": ModelPricing(input_price=0.10, output_price=0.40),
        },
    )
    decision = select_tier(
        _scoring(tier=Tier.SIMPLE),
        cfg,
        input_tokens=1_000_000,
        max_output_tokens=1_000_000,
    )
    # baseline = 5 + 25 = 30; cost = 0.10 + 0.40 = 0.50
    # savings = (30 - 0.5) / 30 = 0.9833
    assert decision.baseline_cost == pytest.approx(30.0)
    assert decision.cost_estimate == pytest.approx(0.5)
    assert decision.savings == pytest.approx((30.0 - 0.5) / 30.0)


def test_savings_clamped_to_zero_when_chosen_costlier_than_baseline() -> None:
    # Configure a baseline cheaper than the chosen model. The savings
    # field is documented as [0, 1] — verify we don't emit negatives.
    cfg = _config(
        model_pricing={
            "strong-model": ModelPricing(input_price=20.0, output_price=100.0),
            "anthropic/claude-opus-4.7": ModelPricing(
                input_price=0.01,
                output_price=0.01,
            ),
        },
    )
    decision = select_tier(
        _scoring(tier=Tier.COMPLEX),
        cfg,
        input_tokens=1_000_000,
        max_output_tokens=1_000_000,
    )
    assert decision.savings == 0.0


def test_flat_price_overrides_token_based_cost() -> None:
    cfg = _config(
        model_pricing={
            "cheap-model": ModelPricing(
                input_price=99.0,
                output_price=99.0,
                flat_price=0.001,
            ),
            "anthropic/claude-opus-4.7": ModelPricing(
                input_price=5.0,
                output_price=25.0,
            ),
        },
    )
    decision = select_tier(
        _scoring(tier=Tier.SIMPLE),
        cfg,
        input_tokens=1_000_000,
        max_output_tokens=1_000_000,
    )
    assert decision.cost_estimate == pytest.approx(0.001)


# -- signals + reasoning string ---------------------------------


def test_reasoning_contains_score_and_signals() -> None:
    decision = select_tier(
        _scoring(
            tier=Tier.COMPLEX,
            score=0.42,
            signals=("code (function)", "reasoning (prove)"),
        ),
        _config(),
        input_tokens=100,
        max_output_tokens=256,
    )
    assert "score=0.42" in decision.reasoning
    assert "code (function)" in decision.reasoning
    assert "reasoning (prove)" in decision.reasoning


def test_signals_passed_through_to_decision() -> None:
    decision = select_tier(
        _scoring(tier=Tier.MEDIUM, signals=("technical (kubernetes)",)),
        _config(),
        input_tokens=100,
        max_output_tokens=256,
    )
    assert decision.signals == ("technical (kubernetes)",)


# -- RulesTierSelector (the RequestProcessor) -------------------


async def test_selector_writes_routing_decision_to_metadata() -> None:
    ctx = ProxyContext()
    ctx.metadata[CTX_SCORING_RESULT] = _scoring(tier=Tier.SIMPLE)
    ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] = 200

    await RulesTierSelector(_config()).process(ctx, _request())

    decision = ctx.metadata[CTX_ROUTING_DECISION]
    assert decision.model == "cheap-model"
    assert decision.tier is Tier.SIMPLE


async def test_selector_rewrites_request_model_field() -> None:
    ctx = ProxyContext()
    ctx.metadata[CTX_SCORING_RESULT] = _scoring(tier=Tier.COMPLEX)
    ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] = 200

    request = _request(model="user-asked-for-this")
    await RulesTierSelector(_config()).process(ctx, request)

    # Backend dispatch reads body["model"] → must reflect the chosen tier.
    assert request.body["model"] == "strong-model"


async def test_selector_stamps_actual_model_for_stats_consumers() -> None:
    ctx = ProxyContext()
    ctx.metadata[CTX_SCORING_RESULT] = _scoring(tier=Tier.MEDIUM)
    ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] = 200

    await RulesTierSelector(_config()).process(ctx, _request())

    # Random-routing uses this same key — keeps stats consumers
    # provider-agnostic across routing strategies.
    assert ctx.metadata[CTX_PROXY_ACTUAL_MODEL] == "mid-model"


async def test_selector_handles_missing_scoring_result() -> None:
    # Defensive: classifier wasn't wired. Selector must still produce
    # a decision (the configured default tier) rather than crashing.
    ctx = ProxyContext()
    cfg = _config(
        overrides=OverridesConfig(ambiguous_default_tier=Tier.MEDIUM),
    )
    await RulesTierSelector(cfg).process(ctx, _request())

    decision = ctx.metadata[CTX_ROUTING_DECISION]
    assert decision.tier is Tier.MEDIUM
    assert decision.model == "mid-model"


async def test_selector_uses_request_max_tokens_for_cost() -> None:
    ctx = ProxyContext()
    ctx.metadata[CTX_SCORING_RESULT] = _scoring(tier=Tier.SIMPLE)
    ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] = 1_000_000

    # max_tokens=1M makes output cost dominate.
    await RulesTierSelector(_config()).process(
        ctx, _request(max_tokens=1_000_000),
    )
    decision = ctx.metadata[CTX_ROUTING_DECISION]
    # cheap-model output_price=0.40 → output cost = 0.40
    # plus input cost (1M × 0.10) = 0.10. Total 0.50.
    assert decision.cost_estimate == pytest.approx(0.5)


async def test_selector_default_max_output_when_request_lacks_field() -> None:
    request = OpenAIChatRequest(
        cast(
            "dict",
            {
                "model": "x",
                "messages": [{"role": "user", "content": "hi"}],
            },
        ),
    )
    ctx = ProxyContext()
    ctx.metadata[CTX_SCORING_RESULT] = _scoring(tier=Tier.SIMPLE)
    ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] = 0

    await RulesTierSelector(_config()).process(ctx, request)
    decision = ctx.metadata[CTX_ROUTING_DECISION]
    # Default budget is 512 output tokens; cheap-model output_price = $0.40/M.
    expected = (512 / 1_000_000) * 0.40
    assert decision.cost_estimate == pytest.approx(expected)


async def test_selector_returns_request_unchanged_object_identity() -> None:
    ctx = ProxyContext()
    ctx.metadata[CTX_SCORING_RESULT] = _scoring(tier=Tier.SIMPLE)
    ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] = 100

    request = _request()
    out = await RulesTierSelector(_config()).process(ctx, request)
    assert out is request  # same instance — only body["model"] mutated
