# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build V2 routing configs from persisted launcher routes."""

from __future__ import annotations

from dataclasses import dataclass

from switchyard.cli.config.user_config import LaunchRouteConfig
from switchyard.lib.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    BackendTier,
    RandomRoutingConfig,
)


@dataclass(frozen=True)
class LaunchTierConnectivity:
    """Resolved endpoint credentials for one launch route tier."""

    api_key: str | None
    base_url: str


def _parse_reasoning_effort(value: str | None) -> ReasoningEffort | None:
    if not value or value == "none":
        return None
    return ReasoningEffort(value)


def require_route_model(route: LaunchRouteConfig, *, target: str) -> str:
    """Return the primary model or fail with a launch-specific message."""

    if route.model:
        return route.model
    raise SystemExit(
        f"launch {target}: requires a configured model. Run "
        f"`nemo-switchyard configure --target {target}` or pass --model."
    )


def build_random_routing_config(
    route: LaunchRouteConfig,
    *,
    primary: LaunchTierConnectivity,
    weak: LaunchTierConnectivity,
    timeout: float | None,
) -> RandomRoutingConfig:
    """Build the first-pass random route: primary model vs weaker model."""

    if not route.model:
        raise SystemExit("random routing requires a primary model.")
    if not route.weak_model:
        raise SystemExit(
            "random routing requires a weak model. Pass --weak-model or "
            "reconfigure this launcher."
        )

    strong_tuning = LLMBackendTuning(
        reasoning_effort=_parse_reasoning_effort(route.reasoning_effort),
    )
    # Weak models are more likely to reject explicit reasoning controls, so
    # default the weak tier to passthrough unless the config says otherwise.
    weak_tuning = LLMBackendTuning(
        reasoning_effort=_parse_reasoning_effort(route.weak_reasoning_effort),
    )
    return RandomRoutingConfig(
        strong=BackendTier(
            model=route.model,
            backend_format=BackendFormat.AUTO,
            api_key=primary.api_key,
            base_url=primary.base_url,
            timeout=timeout,
            tuning=strong_tuning,
        ),
        weak=BackendTier(
            model=route.weak_model,
            backend_format=BackendFormat.AUTO,
            api_key=weak.api_key,
            base_url=weak.base_url,
            timeout=timeout,
            tuning=weak_tuning,
        ),
        strong_probability=route.strong_probability,
    )


__all__ = [
    "LaunchTierConnectivity",
    "build_random_routing_config",
    "require_route_model",
]
