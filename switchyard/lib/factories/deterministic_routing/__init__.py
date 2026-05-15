# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic (LLM-classifier) routing — usage case.

Built on the four-role chain. Calls a classifier LLM per request,
collapses the four abstract :class:`RouteTier` values into the two
concrete labels (``"strong"`` / ``"weak"``) per the chosen profile, and
dispatches to the matching tier backend.

Configuration is a single :class:`DeterministicRoutingConfig` value with
two tier :class:`LlmTarget` entries plus a third ``classifier``
:class:`LlmTarget`. The :class:`DeterministicRoutingPresets` class
provides validated shipping bundles (currently
:meth:`DeterministicRoutingPresets.coding_agent_default`).

Token usage and latency for both tier backends and the classifier
itself land in a shared :class:`StatsAccumulator` (when
``enable_stats=True``).
"""

from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.factories.deterministic_routing.config import (
    DeterministicRoutingConfig,
    ProfileName,
)
from switchyard.lib.factories.deterministic_routing.deterministic_routing_presets import (
    DeterministicRoutingPresets,
)
from switchyard.lib.factories.deterministic_routing.factory import (
    DeterministicRoutingFactory,
)

__all__ = [
    "BackendFormat",
    "DeterministicRoutingConfig",
    "DeterministicRoutingFactory",
    "DeterministicRoutingPresets",
    "LlmTarget",
    "ProfileName",
]
