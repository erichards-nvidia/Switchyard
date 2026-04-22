"""Named :class:`RandomRoutingConfig` presets keyed by model pair.

Each preset encodes an opinionated strong/weak model pair plus its
canonical tuning (``max_output_tokens`` + ``reasoning_effort``).  A
preset name describes *which two models* — not *which workload* — so
the same pair can back Claude Code, PinchBench, SWE-bench, or any
other router-driven benchmark without name collision.

Shape mirrors
:class:`nemo_switchyard.deprecated.agents_sdk.recipes.OrchestratorRecipeFactory`:

- :attr:`RECIPES` — the canonical list of preset ids, suitable for
  ``argparse(choices=...)`` on the CLI.
- :meth:`get` — classmethod returning the factory for a given id,
  raising :class:`ValueError` with the full allowed list on a miss.
- One :func:`staticmethod` per preset returning a fully-specified
  :class:`RandomRoutingConfig`.

**Strict API** — presets fix the model pair and the per-tier
:class:`LLMBackendTuning`.  Callers may only adjust connectivity
(``api_key``, ``base_url``) and the coin bias (``strong_probability``).
Need a different model or different ``reasoning_effort``?  Drop back
to :class:`RandomRoutingConfig` and build it directly.  Rationale: a
preset's whole point is "this specific pair is the one we ship" —
every model override reopens that decision, so we force the explicit
path instead.

Migration note — V1's
:meth:`nemo_switchyard.core.recipes.NemoSwitchyardRecipes.claude_code_recipe`
took ``threshold`` (higher = more weak traffic).  V2 uses
``strong_probability`` with the intuitive polarity (higher = more
strong).  To port a V1 config:
``strong_probability = 1.0 - v1_threshold``.

Example::

    from nemo_switchyard import RandomRoutingPresets, SwitchyardV2Recipes

    config = RandomRoutingPresets.opus_nemotron_super(
        api_key=nvidia_api_key,
        strong_probability=0.3,
    )
    switchyard = SwitchyardV2Recipes.random_routing_recipe(config)
"""

from __future__ import annotations

from typing import Protocol, cast

from nemo_switchyard.foundation.infra.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_config import (
    BackendFormat,
    RandomRoutingConfig,
    RandomRoutingTier,
)


class RandomRoutingPresetFactory(Protocol):
    """Callable shape every :class:`RandomRoutingPresets` factory implements.

    Pinning the signature as a :class:`Protocol` does two jobs at once:
    gives :meth:`RandomRoutingPresets.get` a type-precise return
    annotation (no ``Callable[..., ...]`` Any-escape hatch), and
    documents the preset contract in one place — every new preset must
    accept exactly these keyword-only arguments.
    """

    def __call__(
        self,
        *,
        api_key: str | None = ...,
        base_url: str = ...,
        strong_probability: float = ...,
    ) -> RandomRoutingConfig: ...

# All shipping presets route through NVIDIA Inference Hub's
# OpenAI-compatible endpoint — callers override with ``base_url=``
# when pointing at a different gateway.
_INFERENCE_HUB_BASE_URL = "https://inference-api.nvidia.com/v1"

# Canonical model strings.  The triple-``openai/`` prefix pattern is
# what Inference Hub's OpenAI-compatible endpoint expects for
# first-party routing; see ``nemo_switchyard/core/cost_estimator.py``
# for the pricing registry keyed on these exact strings.
_MODEL_OPUS_4_6 = "openai/aws/anthropic/bedrock-claude-opus-4-6"
_MODEL_GPT_5_2 = "openai/openai/openai/gpt-5.2"
_MODEL_NEMOTRON_SUPER_V3 = "openai/nvidia/nvidia/nemotron-3-super-v3"
_MODEL_KIMI_K2_5 = "openai/nvidia/moonshotai/kimi-k2.5"

# Canonical per-tier output budget.  Matches
# ``nemo-switchyard-v2 random-routing`` CLI defaults.  Servers clamp
# to the model's real ceiling so oversizing is safe; undersizing
# silently truncates long completions mid-generation.
_DEFAULT_MAX_OUTPUT_TOKENS = 128_000


def _tuning_reasoning_high() -> LLMBackendTuning:
    """Standard tuning for reasoning-capable models.

    Single helper shared across presets so the canonical "high reasoning,
    128k output budget" choice lives in exactly one place.  When we add
    a preset that needs different defaults, that preset inlines its own
    :class:`LLMBackendTuning` construction instead of adding parameters
    to this helper (keeps each preset's invariants readable inline).
    """
    return LLMBackendTuning(
        max_output_tokens=_DEFAULT_MAX_OUTPUT_TOKENS,
        reasoning_effort=ReasoningEffort.HIGH,
    )


class RandomRoutingPresets:
    """Factory of pre-built :class:`RandomRoutingConfig`s keyed by model pair.

    Each preset is a named strong+weak pair with fixed per-tier tuning.
    Callers vary only the per-deployment knobs (``api_key``,
    ``base_url``, ``strong_probability``); the model identities and
    reasoning/output budgets are part of the preset's identity.

    Example::

        config = RandomRoutingPresets.opus_nemotron_super(
            api_key="...",
            strong_probability=0.5,
        )

        # Dispatch by id (CLI / config-driven workflows):
        factory = RandomRoutingPresets.get("opus_nemotron_super")
        config = factory(api_key="...", strong_probability=0.5)
    """

    #: Canonical preset ids.  Kept as a class attribute so CLI parsers
    #: can use ``argparse(choices=RandomRoutingPresets.RECIPES)`` and
    #: help text auto-lists the available presets.
    RECIPES: list[str] = [
        "opus_nemotron_super",
        "gpt5_nemotron_super",
        "opus_kimi",
    ]

    @classmethod
    def get(cls, recipe_id: str) -> RandomRoutingPresetFactory:
        """Return the factory method for *recipe_id*.

        Raises:
            ValueError: If *recipe_id* is not in :attr:`RECIPES`.  The
                error lists every allowed name so mistyped ids
                self-document their fix.
        """
        if recipe_id not in cls.RECIPES:
            raise ValueError(
                f"Unknown random-routing preset {recipe_id!r}. "
                f"Available: {cls.RECIPES}"
            )
        # Every RECIPES entry names a ``@staticmethod`` on this class,
        # so ``getattr`` resolves to the factory callable.  ``cast``
        # narrows the :class:`Any` that ``getattr`` produces back to
        # the shared :class:`RandomRoutingPresetFactory` signature —
        # all presets implement it (verified by
        # :class:`TestStrictness`'s kwargs-only tests).
        return cast(RandomRoutingPresetFactory, getattr(cls, recipe_id))

    # ------------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------------

    @staticmethod
    def opus_nemotron_super(
        *,
        api_key: str | None = None,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        strong_probability: float = 0.5,
    ) -> RandomRoutingConfig:
        """Claude Opus 4.6 (strong) + Nemotron-3 Super v3 (weak).

        The flagship Inference Hub pair — strong-signal reasoning from
        Opus for multi-step work, cheap reasoning from Nemotron for
        straightforward calls.  Matches V1's
        :meth:`NemoSwitchyardRecipes.claude_code_recipe` defaults at
        50/50 split.  PinchBench: 90.0% top accuracy vs 88.7%
        all-strong — indistinguishable from direct Opus, ~5x cheaper.

        Tuning: both tiers use :attr:`ReasoningEffort.HIGH` with a
        128k ``max_output_tokens`` fallback.  Coding-heavy workloads
        benefit from extra thinking tokens; Nemotron handles ``high``
        natively so there's no translation loss on the weak tier.
        """
        return RandomRoutingConfig(
            strong=RandomRoutingTier(
                model=_MODEL_OPUS_4_6,
                backend_format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                tuning=_tuning_reasoning_high(),
            ),
            weak=RandomRoutingTier(
                model=_MODEL_NEMOTRON_SUPER_V3,
                backend_format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                tuning=_tuning_reasoning_high(),
            ),
            strong_probability=strong_probability,
        )

    @staticmethod
    def gpt5_nemotron_super(
        *,
        api_key: str | None = None,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        strong_probability: float = 0.5,
    ) -> RandomRoutingConfig:
        """GPT-5.2 (strong) + Nemotron-3 Super v3 (weak).

        Same weak tier as :meth:`opus_nemotron_super` but swaps Opus
        for GPT-5.2 on the strong side.  Matches the default
        strong+weak pair in V1's
        :meth:`NemoSwitchyardRecipes.default_routellm_recipe` and the
        CLI example in ``nemo-switchyard-v2 random-routing``'s
        docstring.

        Tuning: both tiers use :attr:`ReasoningEffort.HIGH` with a
        128k ``max_output_tokens`` fallback.
        """
        return RandomRoutingConfig(
            strong=RandomRoutingTier(
                model=_MODEL_GPT_5_2,
                backend_format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                tuning=_tuning_reasoning_high(),
            ),
            weak=RandomRoutingTier(
                model=_MODEL_NEMOTRON_SUPER_V3,
                backend_format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                tuning=_tuning_reasoning_high(),
            ),
            strong_probability=strong_probability,
        )

    @staticmethod
    def opus_kimi(
        *,
        api_key: str | None = None,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        strong_probability: float = 0.5,
    ) -> RandomRoutingConfig:
        """Claude Opus 4.6 (strong) + Moonshot Kimi K2.5 (weak).

        Opus on the strong side paired with Kimi K2.5 (non-reasoning)
        on the weak side — the latency-focused alternative to
        :meth:`opus_nemotron_super`.  Kimi hits ``/v1/chat/completions``
        without a thinking pass so weak-picked calls finish in a
        single round trip, trading some quality for faster time-to-first-token
        on easy prompts.

        Tuning: strong uses :attr:`ReasoningEffort.HIGH` (Opus natively
        supports the full reasoning range); weak uses
        :attr:`ReasoningEffort.DISABLED` so any ``reasoning_effort``
        the client sent is explicitly stripped before hitting Kimi
        (not just dropped silently).  Both tiers keep the 128k
        ``max_output_tokens`` fallback.
        """
        return RandomRoutingConfig(
            strong=RandomRoutingTier(
                model=_MODEL_OPUS_4_6,
                backend_format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                tuning=_tuning_reasoning_high(),
            ),
            weak=RandomRoutingTier(
                model=_MODEL_KIMI_K2_5,
                backend_format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                tuning=LLMBackendTuning(
                    max_output_tokens=_DEFAULT_MAX_OUTPUT_TOKENS,
                    reasoning_effort=ReasoningEffort.DISABLED,
                ),
            ),
            strong_probability=strong_probability,
        )
