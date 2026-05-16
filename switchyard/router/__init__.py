# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable router namespace.

Houses three independent kinds of router-related primitives:

* :mod:`switchyard.router.llm_classifier` — LLM-classifier-based
  deterministic routing.  Graduated from
  ``switchyard.experimental.deterministic_routing`` after end-to-end
  validation on TB Lite (see ``.agents/skills/tb-lite-llm-classifier``).
  Symbols are re-exported at the top of this module for backwards
  compatibility with the original graduation surface.

* :class:`TurnBasedRouterRequestProcessor` — cadenced strong/weak
  dispatch based on turn position.  Deterministic alternative to
  random routing: same long-run traffic split, but predictable
  cadence (turn 1 always strong, then a Bresenham schedule
  approximating the configured strong fraction).  See
  :class:`TurnBasedRoutingConfig`.

* :mod:`switchyard.router.plan_executor` — LLM-backed planner /
  executor.  A request-augmentation primitive that injects a typed
  execution plan into the downstream prompt; orthogonal to
  classifier-based tier selection but composable with it.  Import
  planner symbols explicitly from the subpackage
  (``from switchyard.router.plan_executor import ...``).

The classifier and turn-based routers stamp the same
:data:`CTX_DETERMINISTIC_ROUTING_TIER` key and dispatch through
:class:`DeterministicRoutingLLMBackend`; the planner is a separate
concern that sits beside whichever tier-picker you wire.
"""

from switchyard.router.anthropic_cache_breakpoint_backend import (
    AnthropicCacheBreakpointBackend,
)
from switchyard.router.deterministic_routing_llm_backend import (
    CTX_DETERMINISTIC_ROUTING_TIER,
    DeterministicRoutingLLMBackend,
)
from switchyard.router.fixed_tier_request_processor import (
    FixedTierRequestProcessor,
)
from switchyard.router.llm_classifier import (
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
    CTX_DETERMINISTIC_TIER_DECISION,
    ChannelKind,
    CodeModificationScope,
    CodingAgentRouteDecision,
    CodingAgentTurnType,
    Complexity,
    ContextDependency,
    LLMClassifierConfig,
    LLMClassifierError,
    LLMClassifierPresets,
    LLMClassifierProfile,
    LLMClassifierRequestProcessor,
    MemoryDependency,
    OpenClawRouteDecision,
    OpenClawTurnType,
    PrecisionRequirement,
    ReasonCode,
    ReasoningDepth,
    RiskLevel,
    RouteDecision,
    RouteSignals,
    RouteTier,
    SignalTierSelectorConfig,
    SignalTierSelectorRequestProcessor,
    TaskType,
    TierSelectionDecision,
)
from switchyard.router.turn_based_router_request_processor import (
    CTX_TURN_BASED_TURN,
    TurnBasedRouterRequestProcessor,
    TurnBasedRoutingConfig,
)

__all__ = [
    "AnthropicCacheBreakpointBackend",
    "CTX_DETERMINISTIC_ROUTE_SIGNALS",
    "CTX_DETERMINISTIC_ROUTING_TIER",
    "CTX_DETERMINISTIC_TIER_DECISION",
    "CTX_TURN_BASED_TURN",
    "ChannelKind",
    "CodeModificationScope",
    "CodingAgentRouteDecision",
    "CodingAgentTurnType",
    "Complexity",
    "ContextDependency",
    "DeterministicRoutingLLMBackend",
    "FixedTierRequestProcessor",
    "LLMClassifierConfig",
    "LLMClassifierError",
    "LLMClassifierPresets",
    "LLMClassifierProfile",
    "LLMClassifierRequestProcessor",
    "MemoryDependency",
    "OpenClawRouteDecision",
    "OpenClawTurnType",
    "PrecisionRequirement",
    "ReasonCode",
    "ReasoningDepth",
    "RiskLevel",
    "RouteDecision",
    "RouteSignals",
    "RouteTier",
    "SignalTierSelectorConfig",
    "SignalTierSelectorRequestProcessor",
    "TaskType",
    "TierSelectionDecision",
    "TurnBasedRouterRequestProcessor",
    "TurnBasedRoutingConfig",
]
