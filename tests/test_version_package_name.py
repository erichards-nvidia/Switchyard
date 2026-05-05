# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for version lookups after the package rename."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from unittest.mock import patch


def _mock_version(name: str) -> str:
    """Simulate an environment that only has ``switchyard`` installed."""
    if name == "switchyard":
        return "1.0.0"
    raise PackageNotFoundError(name)


def test_intake_payload_builder_version_uses_switchyard_package() -> None:
    from switchyard.lib.processors import intake_payload_builder

    intake_payload_builder._switchyard_version.cache_clear()
    with patch(
        "switchyard.lib.processors.intake_payload_builder.version",
        side_effect=_mock_version,
    ):
        result = intake_payload_builder._switchyard_version()

    assert result == "1.0.0"


def test_intake_payload_builder_version_fallback_is_unknown() -> None:
    from switchyard.lib.processors import intake_payload_builder

    intake_payload_builder._switchyard_version.cache_clear()
    with patch(
        "switchyard.lib.processors.intake_payload_builder.version",
        side_effect=PackageNotFoundError("switchyard"),
    ):
        result = intake_payload_builder._switchyard_version()

    assert result == "unknown"


def test_random_routing_stats_config_uses_switchyard_package() -> None:
    from switchyard.lib.backends.random_routing_llm_backend import RandomRoutingLLMBackend
    from switchyard.lib.factories.random_routing import BackendTier, RandomRoutingConfig

    config = RandomRoutingConfig(
        strong=BackendTier(model="strong", api_key="sk-strong"),
        weak=BackendTier(model="weak"),
    )
    backend = object.__new__(RandomRoutingLLMBackend)
    backend._config = config
    backend._preset = config.preset

    with patch(
        "switchyard.lib.backends.random_routing_llm_backend.version",
        side_effect=_mock_version,
    ):
        config = backend._server_config_dict()

    assert config["switchyard_version"] == "1.0.0"
