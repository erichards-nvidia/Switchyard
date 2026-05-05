# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``BackendFormat``, ``BackendTier`` and ``RandomRoutingConfig``."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from switchyard.lib.backends.backend_tier import (
    BackendFormat,
    BackendTier,
)
from switchyard.lib.factories.random_routing import RandomRoutingConfig

# ---------------------------------------------------------------------------
# BackendFormat enum
# ---------------------------------------------------------------------------


class TestBackendFormat:
    def test_auto_value(self):
        assert BackendFormat.AUTO.value == "auto"

    def test_openai_value(self):
        assert BackendFormat.OPENAI.value == "openai"

    def test_anthropic_value(self):
        assert BackendFormat.ANTHROPIC.value == "anthropic"

    def test_is_str_enum(self):
        # str inheritance lets callers round-trip through JSON/YAML
        # without explicit coercion.
        assert isinstance(BackendFormat.OPENAI, str)

    def test_equals_string(self):
        assert BackendFormat.AUTO == "auto"
        assert BackendFormat.OPENAI == "openai"
        assert BackendFormat.ANTHROPIC == "anthropic"

    def test_constructible_from_string(self):
        assert BackendFormat("auto") is BackendFormat.AUTO
        assert BackendFormat("openai") is BackendFormat.OPENAI
        assert BackendFormat("anthropic") is BackendFormat.ANTHROPIC

    def test_unknown_value_rejected(self):
        with pytest.raises(ValueError):
            BackendFormat("bedrock")


# ---------------------------------------------------------------------------
# BackendTier
# ---------------------------------------------------------------------------


class TestTierConstruction:
    def test_minimal_construction(self):
        tier = BackendTier(model="m")
        assert tier.model == "m"
        assert tier.backend_format is BackendFormat.OPENAI  # default
        assert tier.api_key is None
        assert tier.base_url is None
        assert tier.timeout is None

    def test_all_fields(self):
        tier = BackendTier(
            model="claude-opus-4-6",
            backend_format=BackendFormat.ANTHROPIC,
            api_key="sk-ant-xxx",
            base_url="https://api.anthropic.com",
            timeout=30.0,
        )
        assert tier.model == "claude-opus-4-6"
        assert tier.backend_format is BackendFormat.ANTHROPIC
        assert tier.api_key == "sk-ant-xxx"
        assert tier.base_url == "https://api.anthropic.com"
        assert tier.timeout == 30.0


class TestTierValidation:
    def test_empty_model_allowed(self):
        # BackendTier allows empty model (used by PassthroughFactory which has no model).
        # RandomRoutingFactory validates that model is non-empty via RandomRoutingConfig.
        tier = BackendTier(model="")
        assert tier.model == ""


class TestTierFrozenSemantics:
    def test_model_is_immutable(self):
        tier = BackendTier(model="m")
        with pytest.raises(ValidationError):
            tier.model = "other"  # type: ignore[misc]

    def test_backend_format_is_immutable(self):
        tier = BackendTier(model="m")
        with pytest.raises(ValidationError):
            tier.backend_format = BackendFormat.ANTHROPIC  # type: ignore[misc]

    def test_equality_by_fields(self):
        t1 = BackendTier(
            model="m", backend_format=BackendFormat.OPENAI, api_key="k",
        )
        t2 = BackendTier(
            model="m", backend_format=BackendFormat.OPENAI, api_key="k",
        )
        assert t1 == t2

    def test_inequality_on_format_difference(self):
        t1 = BackendTier(model="m", backend_format=BackendFormat.OPENAI)
        t2 = BackendTier(model="m", backend_format=BackendFormat.ANTHROPIC)
        assert t1 != t2


# ---------------------------------------------------------------------------
# RandomRoutingConfig
# ---------------------------------------------------------------------------


def _tier(model: str = "m") -> BackendTier:
    return BackendTier(model=model)


class TestConfigConstruction:
    def test_minimal_construction(self):
        cfg = RandomRoutingConfig(
            strong=_tier("s"), weak=_tier("w"),
        )
        assert cfg.strong.model == "s"
        assert cfg.weak.model == "w"
        assert cfg.strong_probability == 0.5  # default

    def test_custom_probability(self):
        cfg = RandomRoutingConfig(
            strong=_tier("s"), weak=_tier("w"), strong_probability=0.7,
        )
        assert cfg.strong_probability == 0.7


class TestConfigValidation:
    @pytest.mark.parametrize("p", [-0.1, -1.0, 1.1, 2.0, float("inf")])
    def test_out_of_range_probability_rejected(self, p: float):
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            RandomRoutingConfig(
                strong=_tier(), weak=_tier(), strong_probability=p,
            )

    @pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_valid_probability_accepted(self, p: float):
        cfg = RandomRoutingConfig(
            strong=_tier(), weak=_tier(), strong_probability=p,
        )
        assert cfg.strong_probability == p


class TestConfigFrozenSemantics:
    def test_strong_is_immutable(self):
        cfg = RandomRoutingConfig(strong=_tier("a"), weak=_tier("b"))
        with pytest.raises(ValidationError):
            cfg.strong = _tier("other")  # type: ignore[misc]

    def test_strong_probability_is_immutable(self):
        cfg = RandomRoutingConfig(strong=_tier(), weak=_tier())
        with pytest.raises(ValidationError):
            cfg.strong_probability = 0.9  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Tier tuning field
# ---------------------------------------------------------------------------


class TestTierTuningField:
    def test_default_tuning_is_empty(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        tier = BackendTier(model="m")
        assert tier.tuning == LLMBackendTuning()
        assert tier.tuning.max_output_tokens is None
        assert tier.tuning.reasoning_effort is None

    def test_explicit_tuning_preserved(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        tuning = LLMBackendTuning(
            max_output_tokens=16000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        tier = BackendTier(model="m", tuning=tuning)
        assert tier.tuning is tuning

    def test_tuning_is_immutable(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
        )

        tier = BackendTier(model="m")
        with pytest.raises(ValidationError):
            tier.tuning = LLMBackendTuning(max_output_tokens=100)  # type: ignore[misc]

    def test_tuning_participates_in_equality(self):
        from switchyard.lib.backends.llm_backend_tuning import (
            LLMBackendTuning,
            ReasoningEffort,
        )

        t1 = BackendTier(
            model="m",
            tuning=LLMBackendTuning(reasoning_effort=ReasoningEffort.LOW),
        )
        t2 = BackendTier(
            model="m",
            tuning=LLMBackendTuning(reasoning_effort=ReasoningEffort.LOW),
        )
        t3 = BackendTier(
            model="m",
            tuning=LLMBackendTuning(reasoning_effort=ReasoningEffort.HIGH),
        )
        assert t1 == t2
        assert t1 != t3
