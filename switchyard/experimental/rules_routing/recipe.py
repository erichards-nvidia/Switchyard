# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone recipe for the experimental rules-routing chain.

This is the POC entry point. It lives under
``switchyard.experimental.rules_routing`` — NOT on
:class:`SwitchyardRecipes` — because the recipe surface is unstable
until the POC closes and the team signs off on promotion (see
``switchyard.experimental`` policy).

Chain shape::

    DimensionCollector
      ↓
    RulesScoringClassifier
      ↓
    RulesTierSelector       (rewrites ``request.body["model"]``)
      ↓
    backend (caller-supplied)
      ↓
    DefaultResponseTranslator

The selector pushes its decision through ``request.body["model"]`` so
any model-aware backend (passthrough, multi-tier, OSS-router) ends up
dispatching to the chosen model. Exactly one of ``backend`` or
``backend_tier`` must be supplied; passing a :class:`BackendTier` is
the production path (``MultiLLMBackend.build_backend``), passing a
pre-built ``LLMBackend`` is the test / advanced path.

Override predicates (model-pin, tenant-tier, structured-output upgrade,
max-tokens-force-COMPLEX, 2+ reasoning markers), fallback-chain
filtering, profile auto-switching, time-windowed promotions, and stats
wiring all land in SWITCH-379 — out of scope for the POC.

Example::

    from switchyard.lib.backends.backend_tier import BackendTier
    from switchyard.experimental.rules_routing import (
        ModelPricing, RoutingConfig, Tier, TierConfig,
        rules_routing_recipe,
    )

    config = RoutingConfig(
        tiers={
            Tier.SIMPLE: TierConfig(primary="nvidia/nvidia/Nemotron-3-Nano-30B-A3B"),
            Tier.MEDIUM: TierConfig(primary="nvidia/moonshotai/kimi-k2.5"),
            Tier.COMPLEX: TierConfig(primary="anthropic/claude-opus-4.7"),
            Tier.REASONING: TierConfig(primary="anthropic/claude-opus-4.7"),
        },
        model_pricing={
            "nvidia/nvidia/Nemotron-3-Nano-30B-A3B": ModelPricing(
                input_price=0.10, output_price=0.40,
            ),
            "anthropic/claude-opus-4.7": ModelPricing(
                input_price=5.0, output_price=25.0,
            ),
        },
    )
    switchyard = rules_routing_recipe(
        config,
        backend_tier=BackendTier(
            api_key=nvidia_api_key,
            base_url="https://integrate.api.nvidia.com/v1",
        ),
    )
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from switchyard.experimental.rules_routing.config import RoutingConfig
from switchyard.experimental.rules_routing.dimension_collector import (
    DimensionCollector,
)
from switchyard.experimental.rules_routing.rules_scoring_classifier import (
    RulesScoringClassifier,
)
from switchyard.experimental.rules_routing.rules_tier_selector import (
    RulesTierSelector,
)
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.lib.switchyard import Switchyard
from switchyard.lib.translators.default_response_translator import (
    DefaultResponseTranslator,
)

if TYPE_CHECKING:
    from switchyard.lib.backends.backend_tier import BackendTier
    from switchyard.lib.roles import LLMBackend


def rules_routing_recipe(
    config: RoutingConfig,
    *,
    backend: LLMBackend | None = None,
    backend_tier: BackendTier | None = None,
    extra_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> Switchyard:
    """Build a :class:`Switchyard` wired for rules-based routing.

    See the module docstring for the chain shape and example usage.
    """
    if (backend is None) == (backend_tier is None):
        raise ValueError(
            "rules_routing_recipe() requires exactly one of "
            "``backend`` or ``backend_tier``",
        )

    resolved_backend: LLMBackend
    if backend is not None:
        resolved_backend = backend
    else:
        # Local import: avoids pulling provider SDKs into module load
        # for users who only need the typed config (e.g. tests).
        from switchyard.lib.backends.multi_llm_backend import MultiLLMBackend

        assert backend_tier is not None  # narrowed by the XOR above
        resolved_backend = MultiLLMBackend.build_backend(backend_tier)

    request_processors: list[RequestProcessor] = [
        DimensionCollector(config.scoring),
        RulesScoringClassifier(config.scoring),
        RulesTierSelector(config),
        *extra_request_processors,
    ]

    return Switchyard(
        request_processors=request_processors,
        backend=resolved_backend,
        response_processors=list(extra_response_processors) or None,
        translator=DefaultResponseTranslator(),
    )
