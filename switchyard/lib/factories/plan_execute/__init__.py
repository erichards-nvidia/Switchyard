# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan-execute routing — strong planner + weak executor pairing.

Built on the four-role chain. Calls a planner LLM per request via
:class:`PlanningRequestProcessor`, which may prefill an
:class:`ExecutionPlan` as an ``assistant`` turn at the end of the
executor's request body. The executor (a single Rust-native backend)
then continues from the plan.

Configuration is a single :class:`PlanExecuteConfig` value with two
:class:`LlmTarget` entries (``planner`` + ``executor``). The
:class:`PlanExecutePresets` class provides validated shipping bundles
(currently :meth:`PlanExecutePresets.coding_agent_default`).

Token usage and latency for both the planner and the executor land in
a shared :class:`StatsAccumulator` (when ``enable_stats=True``).
"""

from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.factories.plan_execute.config import PlanExecuteConfig
from switchyard.lib.factories.plan_execute.factory import PlanExecuteFactory
from switchyard.lib.factories.plan_execute.plan_execute_presets import (
    PlanExecutePresets,
)

__all__ = [
    "BackendFormat",
    "LlmTarget",
    "PlanExecuteConfig",
    "PlanExecuteFactory",
    "PlanExecutePresets",
]
