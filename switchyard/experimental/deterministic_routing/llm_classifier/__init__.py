# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM classifier signal types for experimental deterministic routing."""

from switchyard.experimental.deterministic_routing.llm_classifier.request_processor import (
    DEFAULT_CLASSIFIER_SYSTEM_PROMPT,
    LLMClassifierClient,
    LLMClassifierConfig,
    LLMClassifierError,
    LLMClassifierRequestProcessor,
    OpenAIChatLLMClassifierClient,
    parse_route_signals,
)
from switchyard.experimental.deterministic_routing.llm_classifier.signals import (
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
    Complexity,
    ContextDependency,
    PrecisionRequirement,
    ReasonCode,
    ReasoningDepth,
    RiskLevel,
    RouteSignals,
    RouteTier,
    TaskType,
)
from switchyard.experimental.deterministic_routing.llm_classifier.tier_selector_request_processor import (
    CTX_DETERMINISTIC_TIER_DECISION,
    SignalTierSelectorConfig,
    SignalTierSelectorRequestProcessor,
    TierSelectionDecision,
)

__all__ = [
    "CTX_DETERMINISTIC_ROUTE_SIGNALS",
    "CTX_DETERMINISTIC_TIER_DECISION",
    "Complexity",
    "ContextDependency",
    "DEFAULT_CLASSIFIER_SYSTEM_PROMPT",
    "LLMClassifierClient",
    "LLMClassifierConfig",
    "LLMClassifierError",
    "LLMClassifierRequestProcessor",
    "OpenAIChatLLMClassifierClient",
    "PrecisionRequirement",
    "ReasonCode",
    "ReasoningDepth",
    "RiskLevel",
    "RouteSignals",
    "RouteTier",
    "SignalTierSelectorConfig",
    "SignalTierSelectorRequestProcessor",
    "TaskType",
    "TierSelectionDecision",
    "parse_route_signals",
]
