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
]
