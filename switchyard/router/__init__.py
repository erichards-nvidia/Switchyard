# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable router namespace.

LLM-classifier-based deterministic routing primitives.  Graduated from
``switchyard.experimental.deterministic_routing`` after end-to-end
validation on TB Lite (see ``.agents/skills/tb-lite-llm-classifier``).

The :mod:`switchyard.experimental.plan_executor` sibling stays under
``experimental`` until its own validation lands.
"""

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

__all__ = [
    "CTX_DETERMINISTIC_ROUTE_SIGNALS",
    "CTX_DETERMINISTIC_ROUTING_TIER",
    "CTX_DETERMINISTIC_TIER_DECISION",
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
]
