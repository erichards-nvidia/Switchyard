# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental deterministic routing primitives."""

from switchyard.experimental.deterministic_routing.deterministic_routing_llm_backend import (
    CTX_DETERMINISTIC_ROUTING_TIER,
    DeterministicRoutingLLMBackend,
)
from switchyard.experimental.deterministic_routing.llm_classifier import (
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
    CTX_DETERMINISTIC_TIER_DECISION,
    Complexity,
    ContextDependency,
    LLMClassifierConfig,
    LLMClassifierError,
    LLMClassifierRequestProcessor,
    PrecisionRequirement,
    ReasonCode,
    ReasoningDepth,
    RiskLevel,
    RouteSignals,
    RouteTier,
    SignalTierSelectorConfig,
    SignalTierSelectorRequestProcessor,
    TaskType,
    TierSelectionDecision,
)
from switchyard.experimental.deterministic_routing.plan_executor import (
    CTX_DETERMINISTIC_EXECUTION_PLAN,
    CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT,
    ExecutionPlan,
    PlanningConfig,
    PlanningError,
    PlanningRequestProcessor,
    PlanningTriggerMode,
    PlanStep,
    PlanStepKind,
    render_execution_plan,
)

__all__ = [
    "CTX_DETERMINISTIC_EXECUTION_PLAN",
    "CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT",
    "CTX_DETERMINISTIC_ROUTE_SIGNALS",
    "CTX_DETERMINISTIC_ROUTING_TIER",
    "CTX_DETERMINISTIC_TIER_DECISION",
    "Complexity",
    "ContextDependency",
    "DeterministicRoutingLLMBackend",
    "LLMClassifierConfig",
    "LLMClassifierError",
    "LLMClassifierRequestProcessor",
    "ExecutionPlan",
    "PlanStep",
    "PlanStepKind",
    "PlanningConfig",
    "PlanningError",
    "PlanningRequestProcessor",
    "PlanningTriggerMode",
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
    "render_execution_plan",
]
