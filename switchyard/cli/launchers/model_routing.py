# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared launcher helpers for client-selected model routing.

Two layers compose the launcher's model-name dispatch:

* :func:`build_passthrough_registry` — the **discovery layer**. Given a set of
  tiers, registers each tier's configured model as a direct passthrough and
  hydrates additional entries from each tier's ``GET /v1/models`` catalog.
* :func:`register_random_routing_policy` — the **routing-policy layer**. Adds a
  virtual model id to an existing registry whose chain dispatches via the
  random-routing weighted coin.

:func:`build_random_routing_registry` composes the two for the random-routing
launcher path.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from typing import TypeAlias

from switchyard.cli.command_utils import discover_models
from switchyard.lib.backends.backend_tier import BackendFormat, BackendTier
from switchyard.lib.backends.llm_backend_tuning import LLMBackendTuning
from switchyard.lib.factories.random_routing import (
    RandomRoutingConfig,
)
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.recipes import SwitchyardRecipes
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.lib.switchyard import Switchyard

logger = logging.getLogger(__name__)

SwitchyardApp: TypeAlias = Switchyard | MiddlewareRegistry


def random_routing_virtual_model_id(config: RandomRoutingConfig) -> str:
    """Stable model id representing this random-routing pair.

    Launcher clients route by the request ``model`` field. Using the strong
    model name for the random chain makes the client picker ambiguous because
    "strong" actually means "random". This virtual id gives the routed pair its
    own model identity while leaving the real strong/weak ids available for
    direct model overrides.
    """
    fingerprint = hashlib.sha1(
        "\0".join((
            config.strong.model,
            config.weak.model,
            f"{config.strong_probability:.12g}",
        )).encode("utf-8"),
    ).hexdigest()[:8]
    return f"switchyard-default-random-{fingerprint}"


def build_random_routing_switchyard(
    config: RandomRoutingConfig,
    stats: StatsAccumulator,
    *,
    pre_routing_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> Switchyard:
    """Build the primary random-routing chain used by launchers."""
    return SwitchyardRecipes.random_routing_recipe(
        config,
        stats_accumulator=stats,
        pre_routing_request_processors=pre_routing_request_processors,
        extra_response_processors=extra_response_processors,
    )


def build_tier_passthrough_switchyard(
    tier: BackendTier,
    stats: StatsAccumulator,
    *,
    enable_stats: bool = True,
    extra_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> Switchyard:
    """Build a single-tier chain for an explicitly selected model."""
    return SwitchyardRecipes.backend_tier_recipe(
        tier,
        enable_stats=enable_stats,
        stats_accumulator=stats,
        extra_request_processors=extra_request_processors,
        extra_response_processors=extra_response_processors,
    )


def build_passthrough_registry(
    tiers: Sequence[BackendTier],
    stats: StatsAccumulator,
    *,
    enable_stats: bool = True,
    discovery_disabled: bool = False,
    pre_routing_request_processors: Sequence[RequestProcessor] = (),
    extra_response_processors: Sequence[ResponseProcessor] = (),
) -> MiddlewareRegistry:
    """Build a registry of passthrough chains for *tiers* and their catalogs.

    For each tier this:

    1. Registers the tier's configured model as a direct passthrough.
    2. If discovery is enabled and the tier has both a ``base_url`` and
       ``api_key``, fetches the tier's ``GET /v1/models`` catalog and
       registers each remaining model as a passthrough that reuses the tier's
       connectivity. Discovered models use :class:`BackendFormat.AUTO` and a
       fresh :class:`LLMBackendTuning` so per-tier reasoning knobs do not leak
       onto unrelated discovered models.

    Catalog fetches are deduped by ``(base_url, api_key)`` so two tiers that
    share an endpoint hit it once. Entries already in the registry (including
    a tier's configured model) are never overwritten by a later discovered
    duplicate.
    """
    registry = MiddlewareRegistry()
    catalog_cache: dict[tuple[str, str], list[str]] = {}

    def _register_passthrough(
        tier: BackendTier,
        *,
        source: str,
        description: str,
    ) -> None:
        registry.register(
            tier.model,
            build_tier_passthrough_switchyard(
                tier,
                stats,
                enable_stats=enable_stats,
                extra_request_processors=pre_routing_request_processors,
                extra_response_processors=extra_response_processors,
            ),
            metadata={
                "description": description,
                "switchyard": {"recipe": "passthrough", "source": source},
            },
        )

    # Pass 1: register every tier's configured model so the picker always
    # surfaces them first, regardless of where they fall in catalog order.
    for tier in tiers:
        if tier.model and tier.model not in registry.registered_models():
            _register_passthrough(
                tier,
                source="configured",
                description=f"Direct Switchyard route to {tier.model}.",
            )

    # Pass 2: hydrate from each tier's GET /v1/models catalog.
    for tier in tiers:
        if discovery_disabled or not tier.base_url or not tier.api_key:
            continue

        cache_key = (tier.base_url, tier.api_key)
        if cache_key not in catalog_cache:
            catalog_cache[cache_key] = discover_models(
                tier.base_url, tier.api_key, disabled=False,
            )

        for model_id in catalog_cache[cache_key]:
            if not model_id or model_id in registry.registered_models():
                continue
            _register_passthrough(
                BackendTier(
                    model=model_id,
                    backend_format=BackendFormat.AUTO,
                    api_key=tier.api_key,
                    base_url=tier.base_url,
                    timeout=tier.timeout,
                    tuning=LLMBackendTuning(),
                ),
                source="discovered",
                description=(
                    f"Direct Switchyard passthrough to discovered model "
                    f"{model_id}."
                ),
            )

    return registry


def register_random_routing_policy(
    registry: MiddlewareRegistry,
    config: RandomRoutingConfig,
    *,
    random_routing_switchyard: Switchyard,
    routing_model: str | None = None,
) -> str:
    """Layer a random-routing policy on top of a passthrough registry.

    Returns the virtual model id under which the policy was registered. Strong
    and weak models registered separately by :func:`build_passthrough_registry`
    remain available as direct overrides via the client's model picker.
    """
    virtual_model = routing_model or random_routing_virtual_model_id(config)
    registry.register(
        virtual_model,
        random_routing_switchyard,
        metadata={
            "display_name": "Switchyard random routing",
            "description": (
                "Random routes "
                f"{config.strong.model} (strong) and {config.weak.model} (weak), "
                f"p_strong={config.strong_probability:.2f}."
            ),
            "switchyard": {
                "recipe": "random_routing",
                "strong_model": config.strong.model,
                "weak_model": config.weak.model,
                "strong_probability": config.strong_probability,
            },
        },
    )
    return virtual_model


def build_random_routing_registry(
    config: RandomRoutingConfig,
    stats: StatsAccumulator,
    *,
    random_routing_switchyard: Switchyard,
    routing_model: str | None = None,
    discovery_disabled: bool = False,
    extra_response_processors: Sequence[ResponseProcessor] = (),
    pre_routing_request_processors: Sequence[RequestProcessor] = (),
) -> MiddlewareRegistry:
    """Compose the discovery and random-routing-policy layers.

    First builds a passthrough registry for the strong and weak tiers (plus
    everything advertised by their ``GET /v1/models`` catalogs), then layers
    the random-routing virtual model on top.
    """
    registry = build_passthrough_registry(
        (config.strong, config.weak),
        stats,
        enable_stats=config.enable_stats,
        discovery_disabled=discovery_disabled,
        pre_routing_request_processors=pre_routing_request_processors,
        extra_response_processors=extra_response_processors,
    )
    register_random_routing_policy(
        registry,
        config,
        random_routing_switchyard=random_routing_switchyard,
        routing_model=routing_model,
    )
    return registry


__all__ = [
    "SwitchyardApp",
    "build_passthrough_registry",
    "build_random_routing_registry",
    "build_random_routing_switchyard",
    "build_tier_passthrough_switchyard",
    "random_routing_virtual_model_id",
    "register_random_routing_policy",
]
