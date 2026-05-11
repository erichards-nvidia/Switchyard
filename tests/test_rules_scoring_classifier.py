# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for :class:`RulesScoringClassifier`."""

from __future__ import annotations

import math
from typing import cast

import pytest

from switchyard.experimental.rules_routing.config import (
    DimensionScore,
    ScoringConfig,
    ScoringResult,
    Tier,
)
from switchyard.experimental.rules_routing.dimension_collector import CTX_DIMENSIONS
from switchyard.experimental.rules_routing.rules_scoring_classifier import (
    CTX_SCORING_RESULT,
    RulesScoringClassifier,
    classify_dimensions,
)
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.proxy_context import ProxyContext


def _config(**overrides: object) -> ScoringConfig:
    """Minimal scoring config — only the fields tested override defaults."""
    return ScoringConfig(**overrides)  # type: ignore[arg-type]


def _stub_request() -> OpenAIChatRequest:
    return OpenAIChatRequest(
        cast(
            "dict",
            {"model": "x", "messages": [{"role": "user", "content": "hi"}]},
        ),
    )


# -- weighted_sum aggregation ------------------------------------


def test_classify_empty_dimensions_is_ambiguous_at_zero() -> None:
    # No dimensions → weighted_score = 0 — distance to either
    # surrounding boundary is 0 → sigmoid(0)=0.5 → below the default
    # 0.7 threshold → ambiguous.
    result = classify_dimensions((), _config())
    assert result.score == 0.0
    assert result.tier is None
    assert result.confidence == pytest.approx(0.5)


def test_classify_unknown_dimension_name_contributes_zero() -> None:
    dimensions = (DimensionScore(name="not_a_real_dim", score=1.0),)
    result = classify_dimensions(dimensions, _config())
    assert result.score == 0.0


def test_classify_known_dimension_uses_default_weight() -> None:
    # tokenCount weight is 0.08 in the default config.
    dimensions = (DimensionScore(name="tokenCount", score=1.0),)
    result = classify_dimensions(dimensions, _config())
    assert result.score == pytest.approx(0.08)


def test_classify_signals_aggregated_from_dimensions() -> None:
    dimensions = (
        DimensionScore(name="codePresence", score=0.5, signal="code (function)"),
        DimensionScore(name="tokenCount", score=0.0, signal=None),
        DimensionScore(name="reasoningMarkers", score=0.7, signal="reasoning (prove)"),
    )
    result = classify_dimensions(dimensions, _config())
    # Order preserved; None signals filtered out.
    assert result.signals == ("code (function)", "reasoning (prove)")


# -- tier boundary classification --------------------------------


def test_classify_simple_tier_negative_score() -> None:
    # weighted_score = -1.0 × 0.18 = -0.18 → below simple_medium=0 → SIMPLE.
    # Distance from boundary = 0.18; with steepness=12 confidence is ~0.917.
    dimensions = (DimensionScore(name="reasoningMarkers", score=-1.0),)
    result = classify_dimensions(dimensions, _config())
    assert result.tier is Tier.SIMPLE
    assert result.confidence > 0.7


def test_classify_medium_tier_low_positive_score() -> None:
    # weighted_score = 1.0 × 0.18 = 0.18 → above simple_medium=0,
    # below medium_complex=0.3 → MEDIUM. Distance = min(0.18, 0.12) = 0.12;
    # sigmoid(12·0.12) ≈ 0.814 > 0.7.
    dimensions = (DimensionScore(name="reasoningMarkers", score=1.0),)
    result = classify_dimensions(dimensions, _config())
    assert result.tier is Tier.MEDIUM
    assert result.confidence > 0.7


def test_classify_complex_tier_mid_score() -> None:
    # Construct dimensions whose weighted sum lands solidly in [0.3, 0.5).
    # codePresence(1.0, w=0.15) + reasoningMarkers(1.0, w=0.18) +
    # multiStepPatterns(1.0, w=0.12) = 0.45 → COMPLEX.
    # Distance from boundaries = min(0.15, 0.05) = 0.05; sigmoid(0.6)
    # ≈ 0.645 < 0.7 → ambiguous at the default threshold. Lower the
    # threshold to confirm boundary mapping itself is correct.
    dimensions = (
        DimensionScore(name="codePresence", score=1.0),
        DimensionScore(name="reasoningMarkers", score=1.0),
        DimensionScore(name="multiStepPatterns", score=1.0),
    )
    result = classify_dimensions(
        dimensions,
        _config(confidence_threshold=0.5),
    )
    assert result.tier is Tier.COMPLEX
    assert 0.30 <= result.score < 0.50


def test_classify_reasoning_tier_high_score() -> None:
    # Pile signals to clear the 0.5 boundary by a clean margin.
    dimensions = (
        DimensionScore(name="reasoningMarkers", score=1.0),  # 0.18
        DimensionScore(name="codePresence", score=1.0),  # 0.15
        DimensionScore(name="multiStepPatterns", score=1.0),  # 0.12
        DimensionScore(name="technicalTerms", score=1.0),  # 0.10
        DimensionScore(name="constraintCount", score=1.0),  # 0.04
    )
    result = classify_dimensions(dimensions, _config())
    # weighted_score = 0.59 → above complex_reasoning=0.5 → REASONING.
    # distance = 0.09; sigmoid(1.08) ≈ 0.747 > 0.7.
    assert result.tier is Tier.REASONING
    assert result.confidence > 0.7


def test_classify_at_exact_boundary_is_ambiguous() -> None:
    # weighted_score lands EXACTLY at simple_medium=0 → sigmoid(0)=0.5
    # → below 0.7 threshold → tier=None.
    dimensions = (DimensionScore(name="tokenCount", score=0.0),)
    result = classify_dimensions(dimensions, _config())
    assert result.tier is None
    assert result.confidence == pytest.approx(0.5)


# -- sigmoid confidence calibration ------------------------------


def test_confidence_at_zero_distance_is_half() -> None:
    # Empty dimensions → distance 0 → sigmoid(0)=0.5 exactly.
    result = classify_dimensions((), _config())
    assert result.confidence == pytest.approx(0.5)


def test_confidence_grows_monotonically_with_distance() -> None:
    # Larger weighted scores far past simple_medium should give higher
    # confidence — verify monotonicity by stepping the input.
    confidences: list[float] = []
    for score in (-0.05, -0.1, -0.2, -0.4):
        # reasoningMarkers weight = 0.18.  score input chosen so the
        # weighted_score lands at the expected negative value.
        dimensions = (
            DimensionScore(name="reasoningMarkers", score=score / 0.18),
        )
        result = classify_dimensions(dimensions, _config())
        confidences.append(result.confidence)
    assert confidences == sorted(confidences)


def test_confidence_steepness_knob_affects_calibration() -> None:
    # Same distance, different steepness → different confidence.
    dimensions = (DimensionScore(name="reasoningMarkers", score=-1.0),)
    flat = classify_dimensions(dimensions, _config(confidence_steepness=1.0))
    steep = classify_dimensions(dimensions, _config(confidence_steepness=24.0))
    # Same negative weighted score (=-0.18), but the steeper sigmoid
    # produces higher confidence at the same distance.
    assert steep.confidence > flat.confidence
    # Steepness 24 at distance 0.18 → sigmoid(4.32) ≈ 0.987 — well
    # into the saturated regime, far above the flat steepness=1 curve.
    assert steep.confidence > 0.95


def test_confidence_threshold_marks_ambiguous() -> None:
    # Set the threshold above what sigmoid can produce at this
    # distance → result MUST be tier=None even though the boundary
    # classification would otherwise pick MEDIUM.
    dimensions = (DimensionScore(name="reasoningMarkers", score=1.0),)
    result = classify_dimensions(
        dimensions,
        _config(confidence_threshold=0.95),
    )
    assert result.tier is None


# -- RulesScoringClassifier (the RequestProcessor) ---------------


async def test_classifier_writes_scoring_result_to_metadata() -> None:
    ctx = ProxyContext()
    ctx.metadata[CTX_DIMENSIONS] = (
        DimensionScore(name="reasoningMarkers", score=-1.0),
    )
    await RulesScoringClassifier(_config()).process(ctx, _stub_request())
    result: ScoringResult = ctx.metadata[CTX_SCORING_RESULT]
    assert result.tier is Tier.SIMPLE


async def test_classifier_returns_request_unchanged() -> None:
    ctx = ProxyContext()
    ctx.metadata[CTX_DIMENSIONS] = ()
    request = _stub_request()
    out = await RulesScoringClassifier(_config()).process(ctx, request)
    assert out is request


async def test_classifier_handles_missing_dimensions_metadata() -> None:
    # If the collector wasn't wired in, classifier still has to behave —
    # treat missing dimensions as empty and produce an AMBIGUOUS result.
    ctx = ProxyContext()
    await RulesScoringClassifier(_config()).process(ctx, _stub_request())
    result: ScoringResult = ctx.metadata[CTX_SCORING_RESULT]
    assert result.tier is None
    assert result.score == 0.0


async def test_classifier_does_not_mutate_dimensions() -> None:
    # The dimensions tuple in metadata MUST be intact afterwards —
    # observability and downstream stages still need to inspect it.
    ctx = ProxyContext()
    dimensions = (
        DimensionScore(name="codePresence", score=0.5, signal="code (function)"),
    )
    ctx.metadata[CTX_DIMENSIONS] = dimensions
    await RulesScoringClassifier(_config()).process(ctx, _stub_request())
    assert ctx.metadata[CTX_DIMENSIONS] == dimensions


# -- math sanity (extra paranoia) --------------------------------


def test_sigmoid_matches_clawrouter_formula() -> None:
    # Hand-verify against the upstream formula:
    # calibrate_confidence(distance, steepness) = 1/(1+exp(-steepness·distance))
    distance = 0.05
    steepness = 12.0
    expected = 1.0 / (1.0 + math.exp(-steepness * distance))
    dimensions = (
        DimensionScore(name="reasoningMarkers", score=-distance / 0.18),
    )
    result = classify_dimensions(
        dimensions,
        _config(confidence_steepness=steepness, confidence_threshold=0.5),
    )
    assert result.confidence == pytest.approx(expected, rel=1e-6)
