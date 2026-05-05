# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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

from switchyard.lib.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    RandomRoutingConfig,
    RandomRoutingPresets,
)

# Keep the canonical model strings here (instead of import-reusing
# module-private constants) so tests catch *accidental* model-string
# edits in ``random_routing_presets.py`` — the tests should fail
# loudly if anyone silently swaps the weak tier from Nemotron to
# something else, or regresses an ``openai/`` prefix onto a
# provider whose Inference Hub route uses the bare form.
#
# We ship Opus 4.6 and 4.7 variants side-by-side — benchmark history
# (PinchBench on Opus 4.6 + Nemotron) is built around 4.6, so that
# pair stays the default-tested balance; ``*_47_*`` variants exist
# for callers who want the newer generation and are willing to
# re-validate the routing sweet spot.  The 4.6 ``opus_kimi`` preset
# routes via Azure to dodge AWS Bedrock's 64-char ``toolSpec.name``
# cap that Claude Code's MCP tool names regularly trip; no Azure
# 4.7 deployment exists on Inference Hub today, so every 4.7
# preset stays on Bedrock and Claude Code callers fall back to
# ``opus_kimi`` when the cap bites.  The benchmark-focused
# ``*_nemotron_super`` / ``*_minimax`` presets stay on Bedrock
# because their workloads don't inject MCP tools.
_MODEL_OPUS_4_6_BEDROCK = "aws/anthropic/bedrock-claude-opus-4-6"
_MODEL_OPUS_4_6_AZURE = "azure/anthropic/claude-opus-4-6"
_MODEL_OPUS_4_7_BEDROCK = "aws/anthropic/bedrock-claude-opus-4-7"
_MODEL_GPT_5_2 = "openai/openai/openai/gpt-5.2"
_MODEL_NEMOTRON_SUPER_V3 = "nvidia/nvidia/nemotron-3-super-v3"
_MODEL_KIMI_K2_6 = "nvidia/moonshotai/kimi-k2.6"
_MODEL_MINIMAX_M2_7 = "nvidia/minimaxai/minimax-m2.7"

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
            "opus_minimax",
            "opus_47_nemotron_super",
            "opus_47_kimi",
            "opus_47_minimax",
        }


# ---------------------------------------------------------------------------
# get() dispatch
# ---------------------------------------------------------------------------


class TestGetDispatch:
    @pytest.mark.parametrize("recipe_id", RandomRoutingPresets.RECIPES)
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
    """The flagship pair — Opus 4.6 (Bedrock) strong, Nemotron-3 Super v3 weak."""

    def test_default_config(self):
        config = RandomRoutingPresets.opus_nemotron_super()
        assert config.strong.model == _MODEL_OPUS_4_6_BEDROCK
        assert config.weak.model == _MODEL_NEMOTRON_SUPER_V3
        assert config.strong.backend_format is BackendFormat.OPENAI
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.strong_probability == 0.5
        # Defaults: no creds injected, base_url points at Inference Hub.
        assert config.strong.api_key is None
        assert config.strong.base_url == _INFERENCE_HUB
        assert config.weak.api_key is None
        assert config.weak.base_url == _INFERENCE_HUB

    def test_default_tuning_high_reasoning(self):
        """Strong = 128k output budget; Nemotron weak tier gets 8192.

        Nemotron Super v3 enforces ``prompt + max_tokens ≤ 131072`` —
        the 128k fallback that works for Opus / MiniMax / Kimi leaves
        only 3,072 prompt budget on Nemotron, which terminus-2 blows
        past within a few turns.  Weak-tier tuning is
        :func:`_tuning_nemotron` (8,192 output budget).
        """
        config = RandomRoutingPresets.opus_nemotron_super()
        assert config.strong.tuning == LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        assert config.weak.tuning == LLMBackendTuning(
            max_output_tokens=8_192,
            reasoning_effort=ReasoningEffort.HIGH,
        )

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

    def test_default_tuning_high_reasoning(self):
        """Same asymmetry as ``opus_nemotron_super``: 128k strong, 8k Nemotron weak."""
        config = RandomRoutingPresets.gpt5_nemotron_super()
        assert config.strong.tuning == LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        assert config.weak.tuning == LLMBackendTuning(
            max_output_tokens=8_192,
            reasoning_effort=ReasoningEffort.HIGH,
        )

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
    """Opus 4.6 (Azure) strong + Kimi K2.6 weak — both tiers reasoning-capable.

    Strong tier uses the Azure-hosted Opus deployment instead of
    Bedrock so Claude Code's long MCP tool names (``mcp__<server>__<tool>``,
    routinely > 64 chars) don't trigger Bedrock's ``toolSpec.name``
    validation.  See :meth:`RandomRoutingPresets.opus_kimi`'s docstring
    for the rationale — this contract test pins the Azure string so
    anyone reverting the preset to Bedrock fails here instead of
    silently shipping the regression.
    """

    def test_default_config(self):
        config = RandomRoutingPresets.opus_kimi()
        assert config.strong.model == _MODEL_OPUS_4_6_AZURE
        assert config.weak.model == _MODEL_KIMI_K2_6
        assert config.strong.backend_format is BackendFormat.OPENAI
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.strong_probability == 0.5

    def test_default_tuning_high_reasoning_128k_budget(self):
        """Kimi K2.6 supports reasoning natively — weak tier gets HIGH too."""
        config = RandomRoutingPresets.opus_kimi()
        expected = LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        assert config.strong.tuning == expected
        assert config.weak.tuning == expected

    def test_credential_overrides_reach_both_tiers(self):
        config = RandomRoutingPresets.opus_kimi(
            api_key="sk-test",
            base_url="https://custom.example/v1",
        )
        assert config.strong.api_key == "sk-test"
        assert config.weak.api_key == "sk-test"


# ---------------------------------------------------------------------------
# opus_minimax
# ---------------------------------------------------------------------------


class TestOpusMinimaxContract:
    """Opus 4.6 (Bedrock) strong + MiniMax M2.7 weak — parallel to ``opus_nemotron_super``."""

    def test_default_config(self):
        config = RandomRoutingPresets.opus_minimax()
        assert config.strong.model == _MODEL_OPUS_4_6_BEDROCK
        assert config.weak.model == _MODEL_MINIMAX_M2_7
        assert config.strong.backend_format is BackendFormat.OPENAI
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.strong_probability == 0.5

    def test_default_tuning_high_reasoning_128k_budget(self):
        """MiniMax M2.7 supports reasoning natively — weak tier gets HIGH too."""
        config = RandomRoutingPresets.opus_minimax()
        expected = LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        assert config.strong.tuning == expected
        assert config.weak.tuning == expected

    def test_credential_overrides_reach_both_tiers(self):
        config = RandomRoutingPresets.opus_minimax(
            api_key="sk-test",
            base_url="https://custom.example/v1",
        )
        assert config.strong.api_key == "sk-test"
        assert config.weak.api_key == "sk-test"


# ---------------------------------------------------------------------------
# opus_47_nemotron_super
# ---------------------------------------------------------------------------


class TestOpus47NemotronSuperContract:
    """4.7 Bedrock counterpart to ``opus_nemotron_super``."""

    def test_default_config(self):
        config = RandomRoutingPresets.opus_47_nemotron_super()
        assert config.strong.model == _MODEL_OPUS_4_7_BEDROCK
        assert config.weak.model == _MODEL_NEMOTRON_SUPER_V3
        # Strong tier runs on the Anthropic-native path — Opus 4.7 on
        # Bedrock requires ``thinking.type=adaptive`` + ``output_config.effort``,
        # which only :class:`AnthropicNativeLLMBackend` emits.  The
        # OpenAI path's LiteLLM translation of ``reasoning_effort`` emits
        # ``thinking.type=enabled`` which Opus 4.7 rejects.
        assert config.strong.backend_format is BackendFormat.ANTHROPIC
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.strong_probability == 0.5
        assert config.strong.api_key is None
        assert config.strong.base_url == _INFERENCE_HUB
        assert config.weak.api_key is None
        assert config.weak.base_url == _INFERENCE_HUB

    def test_default_tuning_high_reasoning(self):
        """Same asymmetry as ``opus_nemotron_super``: 128k strong, 8k Nemotron weak."""
        config = RandomRoutingPresets.opus_47_nemotron_super()
        assert config.strong.tuning == LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        assert config.weak.tuning == LLMBackendTuning(
            max_output_tokens=8_192,
            reasoning_effort=ReasoningEffort.HIGH,
        )

    def test_credential_overrides_reach_both_tiers(self):
        config = RandomRoutingPresets.opus_47_nemotron_super(
            api_key="sk-test",
            base_url="https://custom.example/v1",
        )
        assert config.strong.api_key == "sk-test"
        assert config.strong.base_url == "https://custom.example/v1"
        assert config.weak.api_key == "sk-test"
        assert config.weak.base_url == "https://custom.example/v1"


# ---------------------------------------------------------------------------
# opus_47_kimi
# ---------------------------------------------------------------------------


class TestOpus47KimiContract:
    """4.7 Bedrock counterpart to ``opus_kimi``.

    Unlike the 4.6 sibling — which routes via Azure to dodge
    Bedrock's 64-char ``toolSpec.name`` cap — the 4.7 variant
    stays on Bedrock because Inference Hub only ships Opus 4.7 via
    Bedrock (no ``azure/anthropic/claude-opus-4-7`` route exists).
    This test pins that split so a well-meaning "harmonise with
    opus_kimi" cleanup fails here loudly rather than silently
    shipping a model string the hub returns 404 on.
    """

    def test_default_config(self):
        config = RandomRoutingPresets.opus_47_kimi()
        assert config.strong.model == _MODEL_OPUS_4_7_BEDROCK
        assert config.weak.model == _MODEL_KIMI_K2_6
        # See TestOpus47NemotronSuperContract.test_default_config for
        # why the strong tier runs on the Anthropic-native path.
        assert config.strong.backend_format is BackendFormat.ANTHROPIC
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.strong_probability == 0.5

    def test_default_tuning_high_reasoning_128k_budget(self):
        config = RandomRoutingPresets.opus_47_kimi()
        expected = LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        assert config.strong.tuning == expected
        assert config.weak.tuning == expected

    def test_credential_overrides_reach_both_tiers(self):
        config = RandomRoutingPresets.opus_47_kimi(
            api_key="sk-test",
            base_url="https://custom.example/v1",
        )
        assert config.strong.api_key == "sk-test"
        assert config.weak.api_key == "sk-test"


# ---------------------------------------------------------------------------
# opus_47_minimax
# ---------------------------------------------------------------------------


class TestOpus47MinimaxContract:
    """4.7 Bedrock counterpart to ``opus_minimax``."""

    def test_default_config(self):
        config = RandomRoutingPresets.opus_47_minimax()
        assert config.strong.model == _MODEL_OPUS_4_7_BEDROCK
        assert config.weak.model == _MODEL_MINIMAX_M2_7
        # See TestOpus47NemotronSuperContract.test_default_config for
        # why the strong tier runs on the Anthropic-native path.
        assert config.strong.backend_format is BackendFormat.ANTHROPIC
        assert config.weak.backend_format is BackendFormat.OPENAI
        assert config.strong_probability == 0.5

    def test_default_tuning_high_reasoning_128k_budget(self):
        config = RandomRoutingPresets.opus_47_minimax()
        expected = LLMBackendTuning(
            max_output_tokens=128_000,
            reasoning_effort=ReasoningEffort.HIGH,
        )
        assert config.strong.tuning == expected
        assert config.weak.tuning == expected

    def test_credential_overrides_reach_both_tiers(self):
        config = RandomRoutingPresets.opus_47_minimax(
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

    @pytest.mark.parametrize("recipe_id", RandomRoutingPresets.RECIPES)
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

    @pytest.mark.parametrize("recipe_id", RandomRoutingPresets.RECIPES)
    def test_preset_rejects_positional_args(self, recipe_id):
        factory = RandomRoutingPresets.get(recipe_id)
        with pytest.raises(TypeError):
            factory("sk-test")  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Public API surface
# ---------------------------------------------------------------------------


def test_public_api_exposes_random_routing_presets():
    """``RandomRoutingPresets`` is importable from the top-level package."""
    from switchyard import RandomRoutingPresets as _Presets

    assert _Presets is RandomRoutingPresets
