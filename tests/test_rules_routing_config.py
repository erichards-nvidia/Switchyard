# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the rules-routing config schema."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from switchyard.experimental.rules_routing import (
    DimensionScore,
    ModelPricing,
    OverridesConfig,
    Promotion,
    RoutingConfig,
    RoutingDecision,
    ScoringConfig,
    ScoringResult,
    Tier,
    TierConfig,
)


def _full_tier_configs(primary: str = "model-x") -> dict[Tier, TierConfig]:
    """Minimal valid ``tiers`` mapping — every tier present."""
    return {t: TierConfig(primary=primary) for t in Tier}


# -- Tier ---------------------------------------------------------------


def test_tier_rank_is_monotonic() -> None:
    assert Tier.SIMPLE.rank() < Tier.MEDIUM.rank()
    assert Tier.MEDIUM.rank() < Tier.COMPLEX.rank()
    assert Tier.COMPLEX.rank() < Tier.REASONING.rank()


def test_tier_values_are_string_enums() -> None:
    # Useful so a TOML/JSON config can write "SIMPLE" directly.
    assert Tier("SIMPLE") is Tier.SIMPLE
    assert Tier.SIMPLE.value == "SIMPLE"


# -- DimensionScore ----------------------------------------------------


def test_dimension_score_round_trip() -> None:
    d = DimensionScore(name="codePresence", score=0.5, signal="code (def, class)")
    assert d.name == "codePresence"
    assert d.score == 0.5
    assert d.signal == "code (def, class)"


def test_dimension_score_signal_optional() -> None:
    d = DimensionScore(name="tokenCount", score=0.0)
    assert d.signal is None


def test_dimension_score_is_frozen() -> None:
    d = DimensionScore(name="codePresence", score=0.5)
    with pytest.raises(ValidationError):
        d.score = 0.9  # type: ignore[misc]


# -- TierConfig --------------------------------------------------------


def test_tier_config_requires_non_empty_primary() -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        TierConfig(primary="")


def test_tier_config_fallback_defaults_empty() -> None:
    tc = TierConfig(primary="m")
    assert tc.fallback == ()


# -- ModelPricing ------------------------------------------------------


def test_model_pricing_rejects_negative() -> None:
    with pytest.raises(ValidationError):
        ModelPricing(input_price=-1.0, output_price=0.0)
    with pytest.raises(ValidationError):
        ModelPricing(input_price=0.0, output_price=-0.1)


def test_model_pricing_flat_overrides_token_prices() -> None:
    p = ModelPricing(input_price=1.0, output_price=2.0, flat_price=0.001)
    assert p.flat_price == 0.001


# -- ScoringConfig -----------------------------------------------------


def test_scoring_config_defaults_load() -> None:
    cfg = ScoringConfig()
    # Sanity check that the default weights cover the 15 dimensions
    # ClawRouter's config.ts ships with (blog post says 14; the code
    # has 15 including ``negationComplexity``).
    assert set(cfg.dimension_weights.keys()) >= {
        "reasoningMarkers",
        "codePresence",
        "multiStepPatterns",
        "technicalTerms",
        "tokenCount",
        "creativeMarkers",
        "questionComplexity",
        "agenticTask",
        "constraintCount",
        "imperativeVerbs",
        "outputFormat",
        "simpleIndicators",
        "referenceComplexity",
        "negationComplexity",
        "domainSpecificity",
    }


def test_scoring_config_weights_are_non_negative() -> None:
    # Upstream weights are tuning knobs, not a probability distribution —
    # they sum to ~0.94, not 1.0. Just enforce each weight is sane.
    cfg = ScoringConfig()
    assert all(w >= 0 for w in cfg.dimension_weights.values())
    assert all(w < 1.0 for w in cfg.dimension_weights.values())


def test_scoring_config_rejects_unordered_boundaries() -> None:
    with pytest.raises(ValidationError, match="boundaries"):
        ScoringConfig(
            tier_simple_medium=0.5,
            tier_medium_complex=0.3,
            tier_complex_reasoning=0.0,
        )


def test_scoring_config_confidence_threshold_clamped() -> None:
    with pytest.raises(ValidationError):
        ScoringConfig(confidence_threshold=0.49)
    with pytest.raises(ValidationError):
        ScoringConfig(confidence_threshold=1.01)


# -- ScoringResult -----------------------------------------------------


def test_scoring_result_ambiguous_tier_is_none() -> None:
    r = ScoringResult(score=0.05, tier=None, confidence=0.55)
    assert r.tier is None
    assert r.signals == ()


def test_scoring_result_clamps_confidence() -> None:
    with pytest.raises(ValidationError):
        ScoringResult(score=0.0, tier=Tier.SIMPLE, confidence=1.5)


# -- Promotion ---------------------------------------------------------


def test_promotion_round_trip() -> None:
    promo = Promotion(
        name="GLM-5 Launch",
        start_date="2026-06-01",
        end_date="2026-06-15",
        tier_overrides={Tier.COMPLEX: TierConfig(primary="glm-5", fallback=("opus",))},
        profiles=("auto",),
    )
    assert promo.tier_overrides[Tier.COMPLEX].primary == "glm-5"
    assert promo.profiles == ("auto",)


# -- RoutingConfig -----------------------------------------------------


def test_routing_config_requires_all_tiers() -> None:
    incomplete = {Tier.SIMPLE: TierConfig(primary="m")}
    with pytest.raises(ValidationError, match="missing tier configs"):
        RoutingConfig(tiers=incomplete)


def test_routing_config_eco_tiers_optional() -> None:
    cfg = RoutingConfig(tiers=_full_tier_configs())
    assert cfg.eco_tiers is None
    assert cfg.premium_tiers is None
    assert cfg.agentic_tiers is None


def test_routing_config_eco_tiers_must_be_complete_when_set() -> None:
    with pytest.raises(ValidationError, match="eco_tiers.*missing"):
        RoutingConfig(
            tiers=_full_tier_configs(),
            eco_tiers={Tier.SIMPLE: TierConfig(primary="cheap-model")},
        )


def test_routing_config_default_baseline_is_opus() -> None:
    cfg = RoutingConfig(tiers=_full_tier_configs())
    assert cfg.baseline_model == "anthropic/claude-opus-4.7"


def test_routing_config_is_frozen() -> None:
    cfg = RoutingConfig(tiers=_full_tier_configs())
    with pytest.raises(ValidationError):
        cfg.baseline_model = "another-model"  # type: ignore[misc]


# -- RoutingDecision ---------------------------------------------------


def test_routing_decision_minimal() -> None:
    d = RoutingDecision(model="m", tier=Tier.SIMPLE, confidence=0.9)
    assert d.method == "rules"
    assert d.savings == 0.0
    assert d.signals == ()


def test_routing_decision_savings_bounds() -> None:
    with pytest.raises(ValidationError):
        RoutingDecision(model="m", tier=Tier.SIMPLE, confidence=0.9, savings=1.1)
    with pytest.raises(ValidationError):
        RoutingDecision(model="m", tier=Tier.SIMPLE, confidence=0.9, savings=-0.1)


def test_routing_decision_profile_literal() -> None:
    d = RoutingDecision(
        model="m",
        tier=Tier.SIMPLE,
        confidence=0.9,
        profile="auto",
    )
    assert d.profile == "auto"


# -- OverridesConfig ---------------------------------------------------


def test_overrides_defaults_to_medium() -> None:
    o = OverridesConfig()
    assert o.ambiguous_default_tier is Tier.MEDIUM
    assert o.structured_output_min_tier is Tier.MEDIUM
    assert o.agentic_mode is None
