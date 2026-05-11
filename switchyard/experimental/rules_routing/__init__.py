# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rules-routing factory and config schema.

Ports ClawRouter's weighted-scoring router to Switchyard. This sub-package
holds the pydantic config types in :mod:`config` plus, in later MRs, the
:class:`RulesRoutingFactory` that wires the chain together.

See `SWITCH-369 <https://linear.app/nvidia/issue/SWITCH-369/>`_ for the
overall design and `SWITCH-377 <https://linear.app/nvidia/issue/SWITCH-377/>`_
for the POC scope this module is being built under.
"""

from switchyard.experimental.rules_routing.config import (
    DimensionScore,
    ModelPricing,
    OverridesConfig,
    Profile,
    Promotion,
    RoutingConfig,
    RoutingDecision,
    RoutingMethod,
    ScoringConfig,
    ScoringResult,
    Tier,
    TierConfig,
)
from switchyard.experimental.rules_routing.recipe import rules_routing_recipe
from switchyard.experimental.rules_routing.scorers import (
    score_agentic_task,
    score_code_presence,
    score_constraint_count,
    score_creative_markers,
    score_domain_specificity,
    score_imperative_verbs,
    score_keyword_match,
    score_multi_step_patterns,
    score_negation_complexity,
    score_output_format,
    score_question_complexity,
    score_reasoning_markers,
    score_reference_complexity,
    score_simple_indicators,
    score_technical_terms,
    score_token_count,
)

__all__ = [
    "DimensionScore",
    "ModelPricing",
    "OverridesConfig",
    "Profile",
    "Promotion",
    "RoutingConfig",
    "RoutingDecision",
    "RoutingMethod",
    "ScoringConfig",
    "ScoringResult",
    "Tier",
    "TierConfig",
    "rules_routing_recipe",
    "score_agentic_task",
    "score_code_presence",
    "score_constraint_count",
    "score_creative_markers",
    "score_domain_specificity",
    "score_imperative_verbs",
    "score_keyword_match",
    "score_multi_step_patterns",
    "score_negation_complexity",
    "score_output_format",
    "score_question_complexity",
    "score_reasoning_markers",
    "score_reference_complexity",
    "score_simple_indicators",
    "score_technical_terms",
    "score_token_count",
]
