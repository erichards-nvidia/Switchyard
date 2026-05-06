# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``RouteLLMConfig`` validation and legacy coercion."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from switchyard.lib.backends.backend_tier import (
    BackendFormat,
    BackendTier,
)
from switchyard.lib.factories.routellm.factory import RouteLLMConfig


def _tier(model: str = "gpt-4o-mini") -> BackendTier:
    return BackendTier(model=model)


class TestRouteLLMConfigBasics:
    def test_defaults(self):
        cfg = RouteLLMConfig(strong=_tier("gpt-4"), weak=_tier("gpt-4o-mini"))
        assert cfg.threshold == 0.5
        assert cfg.router_type == "mf"
        assert cfg.classifier_model is None
        assert cfg.enable_stats is True

    def test_frozen(self):
        cfg = RouteLLMConfig(strong=_tier("gpt-4"), weak=_tier("gpt-4o-mini"))
        with pytest.raises(ValidationError):
            cfg.threshold = 0.9  # type: ignore[misc]

    def test_threshold_range_low(self):
        with pytest.raises(ValidationError, match="threshold"):
            RouteLLMConfig(strong=_tier("a"), weak=_tier("b"), threshold=-0.1)

    def test_threshold_range_high(self):
        with pytest.raises(ValidationError, match="threshold"):
            RouteLLMConfig(strong=_tier("a"), weak=_tier("b"), threshold=1.5)

    def test_threshold_zero_and_one_allowed(self):
        # Boundary values stay valid — extreme thresholds are useful for
        # forcing one tier in tests.
        RouteLLMConfig(strong=_tier("a"), weak=_tier("b"), threshold=0.0)
        RouteLLMConfig(strong=_tier("a"), weak=_tier("b"), threshold=1.0)

    def test_empty_model_rejected(self):
        with pytest.raises(ValidationError, match="non-empty"):
            RouteLLMConfig(strong=BackendTier(model=""), weak=_tier("b"))

    def test_tier_format_preserved(self):
        cfg = RouteLLMConfig(
            strong=BackendTier(model="claude", backend_format=BackendFormat.ANTHROPIC),
            weak=BackendTier(model="gpt-4o-mini", backend_format=BackendFormat.OPENAI),
        )
        assert cfg.strong.backend_format is BackendFormat.ANTHROPIC
        assert cfg.weak.backend_format is BackendFormat.OPENAI


class TestRouteLLMLegacyCoercion:
    """Legacy ``routellm_config`` carried bare ``strong_model`` / ``weak_model`` strings."""

    def test_legacy_strings_coerced(self):
        cfg = RouteLLMConfig(  # type: ignore[arg-type]
            **{"strong_model": "gpt-4", "weak_model": "gpt-4o-mini", "threshold": 0.3},
        )
        assert cfg.strong.model == "gpt-4"
        assert cfg.weak.model == "gpt-4o-mini"
        assert cfg.threshold == 0.3

    def test_legacy_default_format_matches_backend_tier_default(self):
        # Without an explicit backend_format on a legacy payload, the
        # tier picks BackendTier's own default (OPENAI) — same as a
        # bare BackendTier(model=...) construction.
        cfg = RouteLLMConfig(  # type: ignore[arg-type]
            **{"strong_model": "gpt-4", "weak_model": "gpt-4o-mini"},
        )
        assert cfg.strong.backend_format is BackendFormat.OPENAI
        assert cfg.weak.backend_format is BackendFormat.OPENAI

    def test_modern_payload_unchanged(self):
        # Modern callers pass typed BackendTier dicts; the legacy
        # validator is a no-op for them.
        cfg = RouteLLMConfig(
            strong=BackendTier(model="x", backend_format=BackendFormat.ANTHROPIC),
            weak=_tier("y"),
        )
        assert cfg.strong.backend_format is BackendFormat.ANTHROPIC

    def test_mixed_strong_str_weak_tier_rejected(self):
        # If one legacy field and one typed field collide on the same
        # slot, we don't try to merge — Pydantic just rejects.
        with pytest.raises(ValidationError):
            RouteLLMConfig(  # type: ignore[arg-type]
                **{
                    "strong_model": "x",
                    "strong": _tier("y"),  # both set on `strong`
                    "weak_model": "z",
                },
            )
