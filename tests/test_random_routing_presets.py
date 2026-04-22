"""Unit tests for :class:`RandomRoutingPresets`.

Covers three concerns:

- **Contract**: each shipping preset returns a valid
  :class:`RandomRoutingConfig` with the documented model pair and
  tuning; defaults cover connectivity / bias tunables; strict
  keyword-only API rejects unknown kwargs.
- **Dispatch**: :meth:`RandomRoutingPresets.get` resolves valid ids,
  rejects unknown ids with a helpful message, and stays in sync with
  :attr:`RandomRoutingPresets.RECIPES`.
- **Propagation**: ``api_key`` / ``base_url`` / ``strong_probability``
  reach both tiers on every preset.
"""

from __future__ import annotations

import pytest

from nemo_switchyard.foundation.infra.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.usage_cases.random_routing import (
    BackendFormat,
    RandomRoutingConfig,
    RandomRoutingPresets,
)

# Keep the canonical model strings here (instead of import-reusing
# module-private constants) so tests catch *accidental* model-string
# edits in ``random_routing_presets.py`` — the tests should fail
# loudly if anyone silently swaps the weak tier from Nemotron to
# something else.
_MODEL_OPUS_4_6 = "openai/aws/anthropic/bedrock-claude-opus-4-6"
_MODEL_GPT_5_2 = "openai/openai/openai/gpt-5.2"
_MODEL_NEMOTRON_SUPER_V3 = "openai/nvidia/nvidia/nemotron-3-super-v3"
_MODEL_KIMI_K2_5 = "openai/nvidia/moonshotai/kimi-k2.5"

_INFERENCE_HUB = "https://inference-api.nvidia.com/v1"


# ---------------------------------------------------------------------------
# RECIPES registry integrity
# ---------------------------------------------------------------------------


class TestRecipesRegistry:
    """``RECIPES`` is in sync with the ``@staticmethod`` factory set."""

    def test_recipes_list_matches_staticmethods(self):
        # Every name in ``RECIPES`` resolves to a callable factory on the
        # class.  Inverse — every factory is in ``RECIPES`` — also holds
        # so operators can't call a preset that's missing from the CLI's
        # ``--preset`` choices list.
        for name in RandomRoutingPresets.RECIPES:
            factory = getattr(RandomRoutingPresets, name, None)
            assert callable(factory), f"{name} is not a callable factory"

    def test_recipes_contents(self):
        assert set(RandomRoutingPresets.RECIPES) == {
            "opus_nemotron_super",
            "gpt5_nemotron_super",
            "opus_kimi",
        }


# ---------------------------------------------------------------------------
# get() dispatch
# ---------------------------------------------------------------------------


class TestGetDispatch:
    @pytest.mark.parametrize(
        "recipe_id",
        ["opus_nemotron_super", "gpt5_nemotron_super", "opus_kimi"],
    )
    def test_known_recipe_returns_factory(self, recipe_id):
        factory = RandomRoutingPresets.get(recipe_id)
        # Factory takes only kwargs; a bare invocation should produce a
        # valid config with documented defaults.
        config = factory()
        assert isinstance(config, RandomRoutingConfig)

    def test_unknown_recipe_lists_available(self):
        with pytest.raises(ValueError) as exc_info:
            RandomRoutingPresets.get("does_not_exist")
        msg = str(exc_info.value)
        # Error must name the offender and enumerate valid options so
        # the caller can fix a typo without opening source.
        assert "does_not_exist" in msg
        for name in RandomRoutingPresets.RECIPES:
            assert name in msg


# ---------------------------------------------------------------------------
# opus_nemotron_super
# ---------------------------------------------------------------------------


class TestOpusNemotronSuperContract:
    """The flagship pair — Opus 4.6 strong, Nemotron-3 Super v3 weak."""

    def test_default_config(self):
        config = RandomRoutingPresets.opus_nemotron_super()
        assert config.strong.model == _MODEL_OPUS_4_6
        assert config.weak.model == _MODEL_NEMOTRON_SUPER_V3
        assert config.strong.backend_format is BackendFormat.OPENAI
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.strong_probability == 0.5
        # Defaults: no creds injected, base_url points at Inference Hub.
        assert config.strong.api_key is None
        assert config.strong.base_url == _INFERENCE_HUB
        assert config.weak.api_key is None
        assert config.weak.base_url == _INFERENCE_HUB

    def test_default_tuning_high_reasoning_128k_budget(self):
        config = RandomRoutingPresets.opus_nemotron_super()
        expected = LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        assert config.strong.tuning == expected
        assert config.weak.tuning == expected

    def test_credential_overrides_reach_both_tiers(self):
        config = RandomRoutingPresets.opus_nemotron_super(
            api_key="sk-test",
            base_url="https://custom.example/v1",
        )
        assert config.strong.api_key == "sk-test"
        assert config.strong.base_url == "https://custom.example/v1"
        assert config.weak.api_key == "sk-test"
        assert config.weak.base_url == "https://custom.example/v1"

    def test_strong_probability_override(self):
        config = RandomRoutingPresets.opus_nemotron_super(strong_probability=0.3)
        assert config.strong_probability == 0.3

    def test_invalid_probability_rejected(self):
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            RandomRoutingPresets.opus_nemotron_super(strong_probability=1.5)


# ---------------------------------------------------------------------------
# gpt5_nemotron_super
# ---------------------------------------------------------------------------


class TestGpt5NemotronSuperContract:
    """GPT-5.2 strong + Nemotron-3 Super v3 weak (matches default_routellm_recipe)."""

    def test_default_config(self):
        config = RandomRoutingPresets.gpt5_nemotron_super()
        assert config.strong.model == _MODEL_GPT_5_2
        assert config.weak.model == _MODEL_NEMOTRON_SUPER_V3
        assert config.strong.backend_format is BackendFormat.OPENAI
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.strong_probability == 0.5
        assert config.strong.base_url == _INFERENCE_HUB
        assert config.weak.base_url == _INFERENCE_HUB

    def test_default_tuning_high_reasoning_128k_budget(self):
        config = RandomRoutingPresets.gpt5_nemotron_super()
        expected = LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        assert config.strong.tuning == expected
        assert config.weak.tuning == expected

    def test_credential_overrides_reach_both_tiers(self):
        config = RandomRoutingPresets.gpt5_nemotron_super(
            api_key="sk-test",
            base_url="https://custom.example/v1",
        )
        assert config.strong.api_key == "sk-test"
        assert config.weak.api_key == "sk-test"


# ---------------------------------------------------------------------------
# opus_kimi
# ---------------------------------------------------------------------------


class TestOpusKimiContract:
    """Opus 4.6 strong + Kimi K2.5 weak — weak tier explicitly non-reasoning."""

    def test_default_config(self):
        config = RandomRoutingPresets.opus_kimi()
        assert config.strong.model == _MODEL_OPUS_4_6
        assert config.weak.model == _MODEL_KIMI_K2_5
        assert config.strong.backend_format is BackendFormat.OPENAI
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.strong_probability == 0.5

    def test_strong_tuning_high_reasoning(self):
        config = RandomRoutingPresets.opus_kimi()
        assert config.strong.tuning == LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )

    def test_weak_tuning_disabled_reasoning(self):
        """Kimi is non-reasoning; weak tier must explicitly strip thinking."""
        config = RandomRoutingPresets.opus_kimi()
        assert config.weak.tuning == LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.DISABLED,
        )

    def test_credential_overrides_reach_both_tiers(self):
        config = RandomRoutingPresets.opus_kimi(
            api_key="sk-test",
            base_url="https://custom.example/v1",
        )
        assert config.strong.api_key == "sk-test"
        assert config.weak.api_key == "sk-test"


# ---------------------------------------------------------------------------
# Strictness — presets reject model/tuning overrides
# ---------------------------------------------------------------------------


class TestStrictness:
    """Presets expose only (api_key, base_url, strong_probability).

    Attempts to override the fixed model pair or tuning must fail at
    the Python level — Python's TypeError on unexpected kwargs is the
    enforcement mechanism, so these tests pin the surface area.
    """

    @pytest.mark.parametrize(
        "recipe_id",
        ["opus_nemotron_super", "gpt5_nemotron_super", "opus_kimi"],
    )
    @pytest.mark.parametrize(
        "forbidden_kwarg",
        [
            "strong_model",
            "weak_model",
            "strong_backend_format",
            "weak_backend_format",
            "strong_tuning",
            "weak_tuning",
            "strong_max_output_tokens",
            "weak_reasoning_effort",
        ],
    )
    def test_preset_rejects_unknown_kwarg(self, recipe_id, forbidden_kwarg):
        factory = RandomRoutingPresets.get(recipe_id)
        with pytest.raises(TypeError):
            factory(**{forbidden_kwarg: "anything"})

    @pytest.mark.parametrize(
        "recipe_id",
        ["opus_nemotron_super", "gpt5_nemotron_super", "opus_kimi"],
    )
    def test_preset_rejects_positional_args(self, recipe_id):
        factory = RandomRoutingPresets.get(recipe_id)
        with pytest.raises(TypeError):
            factory("sk-test")  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Public API surface
# ---------------------------------------------------------------------------


def test_public_api_exposes_random_routing_presets():
    """``RandomRoutingPresets`` is importable from the top-level package."""
    from nemo_switchyard import RandomRoutingPresets as _Presets

    assert _Presets is RandomRoutingPresets
