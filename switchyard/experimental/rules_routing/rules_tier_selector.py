# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tier selector for rules-routing.

Reads the :class:`ScoringResult` produced by
:class:`RulesScoringClassifier`, maps the tier to a primary model via
the configured :class:`TierConfig`, computes cost / savings against the
configured baseline model, and stamps a :class:`RoutingDecision` into
``ctx.metadata``.

Port of the happy-path of ``selectModel`` in
``ClawRouter/src/router/selector.ts`` (MIT). The POC scope is
primary-only (no fallback-chain filtering, no profile auto-switching);
those land in the full implementation tracked under SWITCH-379.

Override predicates (``2+ reasoning markers → REASONING``,
``max_tokens_force_complex``, structured-output upgrade, model-pin,
tenant-tier override) are also deferred to SWITCH-379 — they form a
single ordered chain that wraps the classifier output and want to
land in one place so precedence stays explicit.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from switchyard.experimental.rules_routing.config import (
    ModelPricing,
    RoutingConfig,
    RoutingDecision,
    ScoringResult,
    Tier,
)
from switchyard.experimental.rules_routing.dimension_collector import (
    CTX_INPUT_TOKEN_ESTIMATE,
)
from switchyard.experimental.rules_routing.rules_scoring_classifier import (
    CTX_SCORING_RESULT,
)
from switchyard.lib.proxy_context import CTX_PROXY_ACTUAL_MODEL
from switchyard.lib.roles import RequestProcessor

if TYPE_CHECKING:
    from switchyard.lib.chat_request.base import ChatRequest
    from switchyard.lib.proxy_context import ProxyContext

log = logging.getLogger(__name__)


CTX_ROUTING_DECISION = "routing_decision"
"""``ProxyContext.metadata`` key for the final :class:`RoutingDecision`."""


# Fallback baseline if ``RoutingConfig.baseline_model`` isn't in
# ``model_pricing``. Matches ClawRouter's hardcoded fallback in
# ``selector.ts`` — Claude Opus 4.7 list price.
_FALLBACK_BASELINE_INPUT_PER_M = 5.0
_FALLBACK_BASELINE_OUTPUT_PER_M = 25.0

# Default per-request output budget when the request doesn't carry one.
# Conservative — biases cost / savings estimates toward the upper bound
# rather than under-reporting.
_DEFAULT_MAX_OUTPUT_TOKENS = 512


class RulesTierSelector(RequestProcessor):
    """Map a scored tier to a model + cost-aware ``RoutingDecision``.

    Reads ``ctx.metadata[CTX_SCORING_RESULT]`` (from
    :class:`RulesScoringClassifier`), writes
    ``ctx.metadata[CTX_ROUTING_DECISION]``, and rewrites
    ``request.body["model"]`` so the downstream backend dispatches to
    the selected model.

    Stateless beyond its config.
    """

    def __init__(self, config: RoutingConfig) -> None:
        self._config = config

    async def process(
        self,
        ctx: ProxyContext,
        request: ChatRequest,
    ) -> ChatRequest:
        scoring_result: ScoringResult | None = ctx.metadata.get(CTX_SCORING_RESULT)
        if scoring_result is None:
            # Defensive: classifier wasn't wired. Synthesize an
            # ambiguous result so selection still produces SOMETHING
            # (the configured default tier) rather than crashing.
            scoring_result = ScoringResult(
                score=0.0,
                tier=None,
                confidence=0.0,
            )

        input_tokens: int = ctx.metadata.get(CTX_INPUT_TOKEN_ESTIMATE, 0)
        max_output_tokens = _extract_max_output_tokens(request)

        decision = select_tier(
            scoring_result,
            self._config,
            input_tokens=input_tokens,
            max_output_tokens=max_output_tokens,
        )

        ctx.metadata[CTX_ROUTING_DECISION] = decision
        ctx.metadata[CTX_PROXY_ACTUAL_MODEL] = decision.model

        # Rewrite the request's model field so the downstream backend
        # dispatches to the chosen model. Every concrete ChatRequest
        # exposes ``body`` via its provider TypedDict; the abstract
        # base doesn't declare it.
        request.body["model"] = decision.model  # type: ignore[attr-defined]

        log.debug(
            "RulesTierSelector: tier=%s model=%s cost=%.6f baseline=%.6f savings=%.1f%%",
            decision.tier.value,
            decision.model,
            decision.cost_estimate,
            decision.baseline_cost,
            decision.savings * 100,
        )
        return request


def select_tier(
    scoring_result: ScoringResult,
    config: RoutingConfig,
    *,
    input_tokens: int,
    max_output_tokens: int,
) -> RoutingDecision:
    """Build a :class:`RoutingDecision` from a scoring result.

    Pure function for direct use by tests and future evaluators.

    Tier resolution:

    1. ``scoring_result.tier`` if not ``None``.
    2. ``OverridesConfig.ambiguous_default_tier`` when ambiguous.
    """
    tier = scoring_result.tier or config.overrides.ambiguous_default_tier
    tier_config = config.tiers[tier]
    model = tier_config.primary

    cost_estimate = _compute_cost(
        model,
        input_tokens=input_tokens,
        max_output_tokens=max_output_tokens,
        pricing=config.model_pricing.get(model),
    )
    baseline_cost = _compute_baseline_cost(
        baseline_model=config.baseline_model,
        input_tokens=input_tokens,
        max_output_tokens=max_output_tokens,
        pricing=config.model_pricing.get(config.baseline_model),
    )

    savings = 0.0
    if baseline_cost > 0:
        savings = max(0.0, (baseline_cost - cost_estimate) / baseline_cost)
        # Clamp to RoutingDecision's [0, 1] bound — a cheaper baseline
        # would otherwise yield negative savings.
        savings = min(savings, 1.0)

    reasoning = _format_reasoning(scoring_result, tier)

    return RoutingDecision(
        model=model,
        tier=tier,
        confidence=scoring_result.confidence,
        method="rules",
        reasoning=reasoning,
        signals=scoring_result.signals,
        cost_estimate=cost_estimate,
        baseline_cost=baseline_cost,
        savings=savings,
        agentic_score=scoring_result.agentic_score or None,
    )


def _compute_cost(
    model: str,  # noqa: ARG001  # accepted for future per-model heuristics
    *,
    input_tokens: int,
    max_output_tokens: int,
    pricing: ModelPricing | None,
) -> float:
    """Token-based cost; respects ``flat_price`` when set."""
    if pricing is None:
        return 0.0
    if pricing.flat_price is not None:
        return pricing.flat_price
    input_cost = (input_tokens / 1_000_000) * pricing.input_price
    output_cost = (max_output_tokens / 1_000_000) * pricing.output_price
    return input_cost + output_cost


def _compute_baseline_cost(
    *,
    baseline_model: str,  # noqa: ARG001  # kept for trace / future override paths
    input_tokens: int,
    max_output_tokens: int,
    pricing: ModelPricing | None,
) -> float:
    """Same shape as :func:`_compute_cost` but falls back to the
    hardcoded Claude Opus 4.7 list price when no pricing is configured.
    Matches the ``BASELINE_INPUT_PRICE`` / ``BASELINE_OUTPUT_PRICE``
    fallback in ``ClawRouter/src/router/selector.ts``."""
    if pricing is None:
        input_cost = (input_tokens / 1_000_000) * _FALLBACK_BASELINE_INPUT_PER_M
        output_cost = (max_output_tokens / 1_000_000) * _FALLBACK_BASELINE_OUTPUT_PER_M
        return input_cost + output_cost
    if pricing.flat_price is not None:
        return pricing.flat_price
    input_cost = (input_tokens / 1_000_000) * pricing.input_price
    output_cost = (max_output_tokens / 1_000_000) * pricing.output_price
    return input_cost + output_cost


def _format_reasoning(scoring_result: ScoringResult, tier: Tier) -> str:
    """Build the ClawRouter-style ``score=… | signal1, signal2`` string."""
    parts = [f"score={scoring_result.score:.2f}"]
    if scoring_result.signals:
        parts.append(", ".join(scoring_result.signals))
    if scoring_result.tier is None:
        parts.append(f"ambiguous -> default: {tier.value}")
    return " | ".join(parts)


def _extract_max_output_tokens(request: ChatRequest) -> int:
    """Best-effort lookup of the request's output-token budget.

    Each ChatRequest subclass stashes the SDK's TypedDict on ``body``.
    The keys differ by format but are stable within each one:

    * OpenAI Chat: ``max_tokens`` or ``max_completion_tokens``
    * Anthropic Messages: ``max_tokens`` (required)
    * OpenAI Responses: ``max_output_tokens``

    Returns :data:`_DEFAULT_MAX_OUTPUT_TOKENS` if none are present —
    saves callers from having to special-case missing budgets.
    """
    body: Any = getattr(request, "body", None)
    if body is None:
        return _DEFAULT_MAX_OUTPUT_TOKENS
    for key in ("max_output_tokens", "max_completion_tokens", "max_tokens"):
        value = body.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return _DEFAULT_MAX_OUTPUT_TOKENS
