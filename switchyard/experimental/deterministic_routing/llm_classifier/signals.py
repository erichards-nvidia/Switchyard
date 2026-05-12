# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed signal vocabulary for LLM classifier routing."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

#: ``ProxyContext.metadata`` key for the latest semantic route signal record.
CTX_DETERMINISTIC_ROUTE_SIGNALS = "_deterministic_route_signals"


class TaskType(str, Enum):
    """Coarse task family inferred from the incoming LLM request."""

    CHAT = "chat"
    SUMMARIZATION = "summarization"
    EXTRACTION = "extraction"
    TRANSLATION = "translation"
    CODING = "coding"
    DEBUGGING = "debugging"
    MATH = "math"
    PLANNING = "planning"
    CREATIVE_WRITING = "creative_writing"
    AGENTIC_TASK = "agentic_task"
    RESEARCH = "research"
    DATA_ANALYSIS = "data_analysis"
    OTHER = "other"


class Complexity(str, Enum):
    """Estimated capability tier needed to answer well."""

    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"
    REASONING = "reasoning"


class ReasoningDepth(str, Enum):
    """How much multi-step reasoning the request appears to require."""

    NONE = "none"
    LIGHT = "light"
    MULTI_STEP = "multi_step"
    DEEP = "deep"


class PrecisionRequirement(str, Enum):
    """How costly small correctness errors are likely to be."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ContextDependency(str, Enum):
    """How much surrounding context the final model likely needs."""

    LATEST_MESSAGE = "latest_message"
    CONVERSATION = "conversation"
    EXTERNAL_CONTEXT = "external_context"


class RiskLevel(str, Enum):
    """Small ordinal risk scale for policy-relevant routing signals."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RouteTier(str, Enum):
    """Advisory abstract tier before policy maps it to a concrete model."""

    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"
    REASONING = "reasoning"


class ReasonCode(str, Enum):
    """Stable, operator-friendly reason code for the extracted signal set."""

    SIMPLE_QA = "simple_qa"
    SUMMARIZATION = "summarization"
    EXTRACTION = "extraction"
    TRANSLATION = "translation"
    CODING_SIMPLE = "coding_simple"
    CODING_COMPLEX = "coding_complex"
    DEBUGGING = "debugging"
    MATH_REASONING = "math_reasoning"
    TOOL_AGENTIC = "tool_agentic"
    LONG_CONTEXT = "long_context"
    STRUCTURED_OUTPUT = "structured_output"
    CREATIVE_GENERATION = "creative_generation"
    RESEARCH_SYNTHESIS = "research_synthesis"
    AMBIGUOUS = "ambiguous"
    OTHER = "other"


class RouteSignals(BaseModel):
    """Minimal semantic signal record produced by an LLM routing classifier.

    The final route picker should treat ``recommended_tier`` as advisory and
    combine it with deterministic policy: hard capability constraints, operator
    profile, budget, fallbacks, and confidence/abstain handling.
    """

    model_config = ConfigDict(frozen=True)

    task_type: TaskType
    complexity: Complexity
    reasoning_depth: ReasoningDepth
    tool_planning_required: bool
    precision_requirement: PrecisionRequirement
    context_dependency: ContextDependency
    structured_output_risk: RiskLevel
    recommended_tier: RouteTier
    confidence: float = Field(ge=0.0, le=1.0)
    reason_code: ReasonCode
    abstain: bool = False


__all__ = [
    "CTX_DETERMINISTIC_ROUTE_SIGNALS",
    "Complexity",
    "ContextDependency",
    "PrecisionRequirement",
    "ReasonCode",
    "ReasoningDepth",
    "RiskLevel",
    "RouteSignals",
    "RouteTier",
    "TaskType",
]
