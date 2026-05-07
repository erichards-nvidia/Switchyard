# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from switchyard.cli.config.user_config import LaunchRouteConfig
from switchyard.cli.launchers.model_routing import build_passthrough_registry
from switchyard.cli.routing.route_builder import (
    LaunchTierConnectivity,
    build_random_routing_config,
)
from switchyard.lib.backends.llm_backend_tuning import ReasoningEffort
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    BackendTier,
    RandomRoutingConfig,
)
from switchyard.lib.stats_accumulator import StatsAccumulator


def _connectivity() -> LaunchTierConnectivity:
    return LaunchTierConnectivity(
        api_key="sk-test",
        base_url="https://inference-api.nvidia.com/v1",
    )


def test_random_launch_routes_use_auto_backend_format_for_both_tiers() -> None:
    route = LaunchRouteConfig(
        type="random",
        model="strong-model",
        weak_model="weak-model",
        reasoning_effort="low",
    )

    config = build_random_routing_config(
        route,
        primary=_connectivity(),
        weak=_connectivity(),
        timeout=None,
    )

    assert config.strong.backend_format is BackendFormat.AUTO
    assert config.strong.tuning.reasoning_effort is ReasoningEffort.LOW
    assert config.weak.backend_format is BackendFormat.AUTO


def test_passthrough_registry_dedupes_endpoints_and_registers_discovered_models(
    monkeypatch,
) -> None:
    calls: list[tuple[str, str, bool]] = []

    def fake_discover_models(base_url: str, api_key: str, *, disabled: bool) -> list[str]:
        calls.append((base_url, api_key, disabled))
        if base_url == "https://primary.example/v1":
            return ["primary/extra", "shared/model"]
        return ["weak/extra", "shared/model"]

    monkeypatch.setattr(
        "switchyard.cli.launchers.model_routing.discover_models",
        fake_discover_models,
    )

    config = RandomRoutingConfig(
        strong=BackendTier(
            model="strong/model",
            backend_format=BackendFormat.AUTO,
            api_key="primary-key",
            base_url="https://primary.example/v1",
        ),
        weak=BackendTier(
            model="weak/model",
            backend_format=BackendFormat.AUTO,
            api_key="weak-key",
            base_url="https://weak.example/v1",
        ),
    )

    registry = build_passthrough_registry(
        (config.strong, config.weak),
        StatsAccumulator(),
    )

    # Each (base_url, api_key) pair is fetched exactly once.
    assert calls == [
        ("https://primary.example/v1", "primary-key", False),
        ("https://weak.example/v1", "weak-key", False),
    ]
    # Configured tier models register before discovered models; identical
    # discovered ids across tiers register against the first tier that saw them.
    assert registry.registered_models() == [
        "strong/model",
        "weak/model",
        "primary/extra",
        "shared/model",
        "weak/extra",
    ]


def test_passthrough_registry_skips_discovery_when_disabled(monkeypatch) -> None:
    def boom(*_, **__) -> list[str]:
        raise AssertionError("discover_models should not be called when disabled")

    monkeypatch.setattr(
        "switchyard.cli.launchers.model_routing.discover_models",
        boom,
    )

    config = RandomRoutingConfig(
        strong=BackendTier(
            model="strong/model",
            backend_format=BackendFormat.AUTO,
            api_key="primary-key",
            base_url="https://primary.example/v1",
        ),
        weak=BackendTier(
            model="weak/model",
            backend_format=BackendFormat.AUTO,
            api_key="weak-key",
            base_url="https://weak.example/v1",
        ),
    )

    registry = build_passthrough_registry(
        (config.strong, config.weak),
        StatsAccumulator(),
        discovery_disabled=True,
    )

    # Only the configured tier models register; discovery never runs.
    assert registry.registered_models() == ["strong/model", "weak/model"]
