# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request processor that maps LLM classifier signals to a backend tier."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from switchyard.experimental.deterministic_routing.deterministic_routing_llm_backend import (
    CTX_DETERMINISTIC_ROUTING_TIER,
)
from switchyard.experimental.deterministic_routing.llm_classifier.signals import (
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
    RouteSignals,
    RouteTier,
)
from switchyard.lib.chat_request.base import ChatRequest
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import RequestProcessor

log = logging.getLogger(__name__)

#: ``ProxyContext.metadata`` key for the deterministic tier selector decision.
CTX_DETERMINISTIC_TIER_DECISION = "_deterministic_tier_decision"

DecisionSource = Literal[
    "recommended_tier",
    "low_confidence",
    "abstain",
    "missing_signals",
    "unknown_recommended_tier",
]


class TierSelectionDecision(BaseModel):
    """Audit record for one signal-to-tier decision."""

    model_config = ConfigDict(frozen=True)

    tier: str
    source: DecisionSource
    reason: str
    recommended_tier: RouteTier | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class SignalTierSelectorConfig(BaseModel):
    """Policy for mapping :class:`RouteSignals` to backend tier labels.

    ``tier_mapping`` translates abstract classifier tiers such as
    ``RouteTier.SIMPLE`` into concrete backend labels configured on
    :class:`DeterministicRoutingLLMBackend`.
    """

    model_config = ConfigDict(frozen=True)

    tier_mapping: Mapping[RouteTier, str] = Field(
        default_factory=lambda: {
            RouteTier.SIMPLE: "simple",
            RouteTier.MEDIUM: "medium",
            RouteTier.COMPLEX: "complex",
            RouteTier.REASONING: "reasoning",
        },
    )
    default_tier: str = Field(default="medium", min_length=1)
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("tier_mapping")
    @classmethod
    def _tier_mapping_values_non_empty(
        cls,
        value: Mapping[RouteTier, str],
    ) -> Mapping[RouteTier, str]:
        if not value:
            raise ValueError("tier_mapping must not be empty")
        empty = [tier.value for tier, label in value.items() if not label]
        if empty:
            raise ValueError(f"tier_mapping has empty labels for {empty}")
        return value

    @model_validator(mode="after")
    def _default_tier_known(self) -> SignalTierSelectorConfig:
        if self.default_tier not in set(self.tier_mapping.values()):
            raise ValueError(
                f"default_tier {self.default_tier!r} must be one of "
                f"tier_mapping values {sorted(set(self.tier_mapping.values()))}",
            )
        return self


class SignalTierSelectorRequestProcessor(RequestProcessor):
    """Convert stamped :class:`RouteSignals` into a deterministic backend tier.

    This processor performs no LLM calls and does not mutate the request body.
    It only writes ``CTX_DETERMINISTIC_ROUTING_TIER`` for
    :class:`DeterministicRoutingLLMBackend`; the backend remains responsible
    for rewriting ``request.body["model"]`` to the selected model.
    """

    def __init__(self, config: SignalTierSelectorConfig | None = None) -> None:
        self._config = config or SignalTierSelectorConfig()

    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        signals = _read_signals(ctx)
        decision = self._select(signals)

        ctx.metadata[CTX_DETERMINISTIC_ROUTING_TIER] = decision.tier
        ctx.metadata[CTX_DETERMINISTIC_TIER_DECISION] = decision

        log.debug(
            "SignalTierSelectorRequestProcessor: tier=%s source=%s reason=%s",
            decision.tier,
            decision.source,
            decision.reason,
        )
        return request

    def _select(self, signals: RouteSignals | None) -> TierSelectionDecision:
        if signals is None:
            return self._default_decision(
                source="missing_signals",
                reason="no RouteSignals found on ProxyContext metadata",
            )

        if signals.abstain:
            return self._default_decision(
                source="abstain",
                reason="classifier abstained",
                signals=signals,
            )

        if signals.confidence < self._config.min_confidence:
            return self._default_decision(
                source="low_confidence",
                reason=(
                    f"classifier confidence {signals.confidence:.3f} "
                    f"< min_confidence {self._config.min_confidence:.3f}"
                ),
                signals=signals,
            )

        tier = self._config.tier_mapping.get(signals.recommended_tier)
        if tier is None:
            return self._default_decision(
                source="unknown_recommended_tier",
                reason=f"no backend tier mapped for {signals.recommended_tier.value!r}",
                signals=signals,
            )

        return TierSelectionDecision(
            tier=tier,
            source="recommended_tier",
            reason=f"mapped recommended_tier {signals.recommended_tier.value!r}",
            recommended_tier=signals.recommended_tier,
            confidence=signals.confidence,
        )

    def _default_decision(
        self,
        *,
        source: DecisionSource,
        reason: str,
        signals: RouteSignals | None = None,
    ) -> TierSelectionDecision:
        return TierSelectionDecision(
            tier=self._config.default_tier,
            source=source,
            reason=reason,
            recommended_tier=signals.recommended_tier if signals else None,
            confidence=signals.confidence if signals else None,
        )


def _read_signals(ctx: ProxyContext) -> RouteSignals | None:
    raw = ctx.metadata.get(CTX_DETERMINISTIC_ROUTE_SIGNALS)
    if isinstance(raw, RouteSignals):
        return raw
    if isinstance(raw, Mapping):
        return RouteSignals.model_validate(dict(raw))
    return None


__all__ = [
    "CTX_DETERMINISTIC_TIER_DECISION",
    "SignalTierSelectorConfig",
    "SignalTierSelectorRequestProcessor",
    "TierSelectionDecision",
]
