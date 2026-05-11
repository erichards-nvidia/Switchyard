# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Config schema for the rules-routing factory.

Direct port of the TypeScript types in ``ClawRouter/src/router/types.ts``
(MIT licensed, https://github.com/BlockRunAI/ClawRouter). Naming follows
Python conventions (``snake_case`` fields); the semantics are identical so
test fixtures can be shared with the upstream test suite.

The module deliberately has no file IO. Loading from TOML/YAML/JSON lands
in the MR that wires the factory; this MR only establishes the data
shapes plus their validation.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Tier(str, Enum):
    """Four classification tiers.

    ``REASONING`` is distinct from ``COMPLEX`` because reasoning tasks
    select different models (o-series, gemini-pro) than general complex
    tasks. Ordering matters: ``Tier.rank()`` is used by override predicates
    that "upgrade to at least tier X".
    """

    SIMPLE = "SIMPLE"
    MEDIUM = "MEDIUM"
    COMPLEX = "COMPLEX"
    REASONING = "REASONING"

    def rank(self) -> int:
        """Monotonic rank for ``upgrade-to-at-least`` overrides."""
        return _TIER_RANK[self]


_TIER_RANK: dict[Tier, int] = {
    Tier.SIMPLE: 0,
    Tier.MEDIUM: 1,
    Tier.COMPLEX: 2,
    Tier.REASONING: 3,
}


RoutingMethod = Literal["rules", "llm"]
"""How the routing decision was made. ``"rules"`` for the weighted-score
classifier; ``"llm"`` reserved for the learned-classifier fallback tracked
under SWITCH-383."""


Profile = Literal["auto", "eco", "premium", "agentic"]
"""Named routing profile that selects a ``tier_configs`` set."""


class DimensionScore(BaseModel):
    """One scorer's output: name + score + optional human-readable signal.

    Scores are roughly in ``[-1, 1]``; specific scorers narrow that range
    (e.g. ``simpleIndicators`` is negative-only, ``codePresence`` is
    non-negative). The classifier multiplies ``score`` by the dimension's
    weight from :class:`ScoringConfig.dimension_weights` and sums.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    score: float
    signal: str | None = None


class ScoringResult(BaseModel):
    """Aggregate output of the rules classifier.

    ``tier`` is ``None`` when the weighted score lands inside the
    ambiguity zone (sigmoid confidence below ``confidence_threshold``).
    Callers map ``None`` → ``OverridesConfig.ambiguous_default_tier``.
    """

    model_config = ConfigDict(frozen=True)

    score: float
    tier: Tier | None
    confidence: float = Field(ge=0.0, le=1.0)
    signals: tuple[str, ...] = ()
    agentic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    dimensions: tuple[DimensionScore, ...] = ()


class TierConfig(BaseModel):
    """Primary model + ordered fallback chain for one tier.

    Mirrors ClawRouter's ``TierConfig``. The selector picks ``primary``
    on the happy path; the fallback chain is walked on retryable upstream
    errors (rate limits, 5xx). Each entry is a fully-qualified model id
    (e.g. ``"anthropic/claude-opus-4.7"``).
    """

    model_config = ConfigDict(frozen=True)

    primary: str
    fallback: tuple[str, ...] = ()

    @field_validator("primary")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("TierConfig.primary must be a non-empty string")
        return v


class ModelPricing(BaseModel):
    """Per-million-token pricing for a model.

    Mirrors ClawRouter's ``ModelPricing``. ``flat_price`` (when set)
    overrides token-based pricing — used for promo / fixed-fee deals.
    """

    model_config = ConfigDict(frozen=True)

    input_price: float = Field(ge=0.0)
    output_price: float = Field(ge=0.0)
    flat_price: float | None = Field(default=None, ge=0.0)


class ScoringConfig(BaseModel):
    """Weights + boundaries + keyword lists for the dimension scorers.

    The 14 dimension names appearing in ``dimension_weights`` must match
    the names the scorers emit (see :class:`DimensionScore.name`). Unknown
    keys are silently ignored at score time so adding a new scorer
    doesn't break existing configs.
    """

    model_config = ConfigDict(frozen=True)

    # Token-count thresholds. Below ``short`` → score -1.0 (looks SIMPLE);
    # above ``long`` → score +1.0 (looks COMPLEX); in-between → 0.
    token_count_short: int = 50
    token_count_long: int = 500

    # Keyword sets per scorer. Lower-cased at config-load time by the
    # scorer; left case-preserved here so configs are readable.
    code_keywords: tuple[str, ...] = ()
    reasoning_keywords: tuple[str, ...] = ()
    simple_keywords: tuple[str, ...] = ()
    technical_keywords: tuple[str, ...] = ()
    creative_keywords: tuple[str, ...] = ()
    imperative_verbs: tuple[str, ...] = ()
    constraint_indicators: tuple[str, ...] = ()
    output_format_keywords: tuple[str, ...] = ()
    reference_keywords: tuple[str, ...] = ()
    negation_keywords: tuple[str, ...] = ()
    domain_specific_keywords: tuple[str, ...] = ()
    agentic_task_keywords: tuple[str, ...] = ()

    # Weighted-sum weights. Defaults match ClawRouter's tuned values from
    # ``src/router/config.ts`` exactly. Note: the upstream defaults sum to
    # ~0.94, not 1.0 — weights are tuning knobs, not a probability
    # distribution. (The blog post claims 14 dimensions; the code has 15
    # including ``negationComplexity``.)
    dimension_weights: Mapping[str, float] = Field(
        default_factory=lambda: {
            "reasoningMarkers": 0.18,
            "codePresence": 0.15,
            "multiStepPatterns": 0.12,
            "technicalTerms": 0.10,
            "tokenCount": 0.08,
            "creativeMarkers": 0.05,
            "questionComplexity": 0.05,
            "agenticTask": 0.04,
            "constraintCount": 0.04,
            "imperativeVerbs": 0.03,
            "outputFormat": 0.03,
            "simpleIndicators": 0.02,
            "referenceComplexity": 0.02,
            "negationComplexity": 0.01,
            "domainSpecificity": 0.02,
        },
    )

    # Boundaries on the weighted score that partition tiers. Default
    # values are ClawRouter's tuned cuts.
    tier_simple_medium: float = 0.0
    tier_medium_complex: float = 0.3
    tier_complex_reasoning: float = 0.5

    # Sigmoid confidence calibration: confidence = 1 / (1 + exp(-k·d))
    # where d is the distance from the nearest boundary. Below the
    # threshold the result is treated as ambiguous (tier=None).
    confidence_steepness: float = 12.0
    confidence_threshold: float = Field(default=0.7, ge=0.5, le=1.0)

    @model_validator(mode="after")
    def _boundaries_monotonic(self) -> ScoringConfig:
        if not (
            self.tier_simple_medium
            < self.tier_medium_complex
            < self.tier_complex_reasoning
        ):
            raise ValueError(
                "tier boundaries must satisfy "
                "simple_medium < medium_complex < complex_reasoning, got "
                f"{self.tier_simple_medium} < {self.tier_medium_complex} < "
                f"{self.tier_complex_reasoning}",
            )
        return self


class OverridesConfig(BaseModel):
    """Hard rules layered on top of the classifier output.

    Mirrors ClawRouter's ``OverridesConfig`` plus Switchyard additions
    (``model_pin``, ``tenant_overrides``) which the MR adding the
    classifier will exercise.
    """

    model_config = ConfigDict(frozen=True)

    max_tokens_force_complex: int = 50_000
    structured_output_min_tier: Tier = Tier.MEDIUM
    ambiguous_default_tier: Tier = Tier.MEDIUM
    # ``None`` = auto-detect via agentic_score and presence of tools.
    agentic_mode: bool | None = None


class Promotion(BaseModel):
    """Time-windowed overlay of tier configs.

    Mirrors ClawRouter's ``Promotion``. Active when
    ``start_date <= now < end_date``. ``tier_overrides`` is shallow-merged
    onto the active tier configs at route time (per-request) so a
    promotion can start mid-traffic without a config reload.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    start_date: str  # ISO 8601, e.g. "2026-04-01"
    end_date: str  # ISO 8601 (exclusive)
    tier_overrides: Mapping[Tier, TierConfig]
    profiles: tuple[Profile, ...] | None = None


class RoutingConfig(BaseModel):
    """Root rules-routing config — full inventory of knobs for the chain.

    One ``RoutingConfig`` instance is the unit of hot-reload: the loader
    parses a TOML/YAML/JSON file into this model, validates, and the
    classifier + selector swap to the new instance atomically.
    """

    model_config = ConfigDict(frozen=True)

    version: str = "1"
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    overrides: OverridesConfig = Field(default_factory=OverridesConfig)
    tiers: Mapping[Tier, TierConfig]
    # Profile-specific tier configs. ``None`` for a profile means "fall
    # back to ``tiers``" (matches ClawRouter semantics).
    eco_tiers: Mapping[Tier, TierConfig] | None = None
    premium_tiers: Mapping[Tier, TierConfig] | None = None
    agentic_tiers: Mapping[Tier, TierConfig] | None = None
    promotions: tuple[Promotion, ...] = ()
    # Per-model pricing for cost/savings reporting. Lookups are case-
    # sensitive on the model id.
    model_pricing: Mapping[str, ModelPricing] = Field(default_factory=dict)
    # Baseline model for savings calculation. Cost is reported as
    # ``savings = max(0, (baseline_cost - cost) / baseline_cost)``.
    baseline_model: str = "anthropic/claude-opus-4.7"

    @model_validator(mode="after")
    def _all_tiers_present(self) -> RoutingConfig:
        required = set(Tier)
        for label, configs in (
            ("tiers", self.tiers),
            ("eco_tiers", self.eco_tiers),
            ("premium_tiers", self.premium_tiers),
            ("agentic_tiers", self.agentic_tiers),
        ):
            if configs is None:
                continue
            missing = required - set(configs.keys())
            if missing:
                raise ValueError(
                    f"{label} is missing tier configs for "
                    f"{sorted(t.value for t in missing)!r}",
                )
        return self


class RoutingDecision(BaseModel):
    """Public output of a routing decision.

    Mirrors ClawRouter's ``RoutingDecision``. Lands in
    ``ProxyContext.metadata['routing_decision']`` per the SWITCH-334
    routing-metadata schema.
    """

    model_config = ConfigDict(frozen=True)

    model: str
    tier: Tier
    confidence: float = Field(ge=0.0, le=1.0)
    method: RoutingMethod = "rules"
    reasoning: str = ""
    signals: tuple[str, ...] = ()
    cost_estimate: float = 0.0
    baseline_cost: float = 0.0
    savings: float = Field(default=0.0, ge=0.0, le=1.0)
    agentic_score: float | None = None
    profile: Profile | None = None
