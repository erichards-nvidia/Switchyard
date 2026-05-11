# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Weighted-scoring tier classifier for rules-routing.

Port of ``classifyByRules`` aggregation logic from
``ClawRouter/src/router/rules.ts`` (MIT). Reads the dimension bag
populated by :class:`DimensionCollector`, computes a weighted score,
maps it to a tier via configurable boundaries, and calibrates
confidence with a sigmoid of distance-from-nearest-boundary.

This MR adds the **classifier core**:

* weighted-sum aggregation
* boundary-based tier mapping (``SIMPLE / MEDIUM / COMPLEX / REASONING``)
* sigmoid confidence calibration
* ambiguity fallback (``tier=None`` below ``confidence_threshold``)

Override predicates (``2+ reasoning keywords → REASONING``,
``max_tokens_force_complex``, structured-output upgrade, model-pin,
tenant-tier override) land in MR 5 alongside the selector — they're a
single ordered chain on top of the classifier output, so wiring them
in one place keeps the precedence rules together.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from switchyard.experimental.rules_routing.config import (
    DimensionScore,
    ScoringConfig,
    ScoringResult,
    Tier,
)
from switchyard.experimental.rules_routing.dimension_collector import CTX_DIMENSIONS
from switchyard.lib.roles import RequestProcessor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from switchyard.lib.chat_request.base import ChatRequest
    from switchyard.lib.proxy_context import ProxyContext

log = logging.getLogger(__name__)


CTX_SCORING_RESULT = "scoring_result"
"""``ProxyContext.metadata`` key for the classifier output
(:class:`ScoringResult`). Downstream consumers — the tier selector
(MR 5) and the observability surface — import this constant so the
string only lives in one place.
"""


class RulesScoringClassifier(RequestProcessor):
    """Classify a request into a tier given the collected dimensions.

    Reads ``ctx.metadata[CTX_DIMENSIONS]`` (populated by
    :class:`DimensionCollector`), writes
    ``ctx.metadata[CTX_SCORING_RESULT]``, leaves the request itself
    untouched.

    Stateless beyond its config — the classifier holds no per-request
    state, so a single instance is safe to share across the chain.
    """

    def __init__(self, config: ScoringConfig) -> None:
        self._config = config

    async def process(
        self,
        ctx: ProxyContext,
        request: ChatRequest,
    ) -> ChatRequest:
        dimensions: Sequence[DimensionScore] = ctx.metadata.get(CTX_DIMENSIONS, ())
        result = classify_dimensions(dimensions, self._config)
        ctx.metadata[CTX_SCORING_RESULT] = result

        log.debug(
            "RulesScoringClassifier: tier=%s score=%.3f confidence=%.3f signals=%s",
            result.tier.value if result.tier is not None else "AMBIGUOUS",
            result.score,
            result.confidence,
            list(result.signals),
        )
        return request


def classify_dimensions(
    dimensions: Sequence[DimensionScore],
    config: ScoringConfig,
) -> ScoringResult:
    """Run the weighted-scoring classifier on a dimension bag.

    Pure function so callers (the processor above, perf tests, or
    future evaluators) can reuse it without spinning up a chain.
    Mirrors ClawRouter's ``classifyByRules`` aggregation half exactly
    (the scoring half is in
    :mod:`switchyard.experimental.rules_routing.scorers`).
    """
    weights = config.dimension_weights

    # Weighted sum. Unknown dimension names contribute zero — that
    # lets newer collectors add scorers without breaking old configs.
    weighted_score = sum(d.score * weights.get(d.name, 0.0) for d in dimensions)

    # Surface human-readable signals from the dimensions that fired.
    signals = tuple(d.signal for d in dimensions if d.signal is not None)

    tier, distance = _tier_and_distance(weighted_score, config)
    confidence = _sigmoid(distance, config.confidence_steepness)

    if confidence < config.confidence_threshold:
        # Ambiguous — caller maps to ``OverridesConfig.ambiguous_default_tier``.
        return ScoringResult(
            score=weighted_score,
            tier=None,
            confidence=confidence,
            signals=signals,
            dimensions=tuple(dimensions),
        )

    return ScoringResult(
        score=weighted_score,
        tier=tier,
        confidence=confidence,
        signals=signals,
        dimensions=tuple(dimensions),
    )


def _tier_and_distance(
    weighted_score: float,
    config: ScoringConfig,
) -> tuple[Tier, float]:
    """Map a weighted score to ``(tier, distance_from_nearest_boundary)``.

    Distance is always non-negative; ``0.0`` exactly at a boundary
    (the sigmoid then yields ``0.5`` confidence, well below the
    default ``0.7`` threshold, so boundary scores always classify
    as ambiguous).
    """
    simple_medium = config.tier_simple_medium
    medium_complex = config.tier_medium_complex
    complex_reasoning = config.tier_complex_reasoning

    if weighted_score < simple_medium:
        return Tier.SIMPLE, simple_medium - weighted_score
    if weighted_score < medium_complex:
        return (
            Tier.MEDIUM,
            min(weighted_score - simple_medium, medium_complex - weighted_score),
        )
    if weighted_score < complex_reasoning:
        return (
            Tier.COMPLEX,
            min(weighted_score - medium_complex, complex_reasoning - weighted_score),
        )
    return Tier.REASONING, weighted_score - complex_reasoning


def _sigmoid(distance: float, steepness: float) -> float:
    """Sigmoid confidence calibration.

    Maps distance from tier boundary to ``[0.5, 1.0]``. ``distance=0``
    yields ``0.5``; the steepness knob controls how quickly confidence
    grows away from the boundary. Mirrors ``calibrateConfidence`` in
    ``rules.ts``.
    """
    return 1.0 / (1.0 + math.exp(-steepness * distance))
