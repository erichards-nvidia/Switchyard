# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named :class:`RandomRoutingConfig` presets keyed by model pair.

Each preset encodes an opinionated strong/weak model pair with explicit
backend formats.  A
preset name describes *which two models* — not *which workload* — so
the same pair can back Claude Code, PinchBench, SWE-bench, or any
other router-driven benchmark without name collision.

Shape mirrors
:class:`switchyard.deprecated.agents_sdk.recipes.OrchestratorRecipeFactory`:

- :attr:`RECIPES` — the canonical list of preset ids, suitable for
  ``argparse(choices=...)`` on the CLI.
- :meth:`get` — classmethod returning the factory for a given id,
  raising :class:`ValueError` with the full allowed list on a miss.
- One :func:`staticmethod` per preset returning a fully-specified
  :class:`RandomRoutingConfig`.

**Strict API** — presets fix the model pair. Callers may only adjust
connectivity (``api_key``, ``base_url``) and the coin bias
(``strong_probability``). Need a different model? Drop back to
:class:`RandomRoutingConfig` and build it directly. Rationale: a
preset's whole point is "this specific pair is the one we ship" —
every model override reopens that decision, so we force the explicit
path instead.

``strong_probability`` controls routing — higher value = more
strong-tier traffic.

Example::

    from switchyard import RandomRoutingPresets, SwitchyardRecipes

    config = RandomRoutingPresets.opus_nemotron_super(
        api_key=nvidia_api_key,
        strong_probability=0.3,
    )
    switchyard = SwitchyardRecipes.random_routing_recipe(config)
"""

from __future__ import annotations

from typing import Protocol, cast

from switchyard.lib.backends.llm_target import (
    BackendFormat,
    LlmTarget,
)
from switchyard.lib.factories.random_routing.factory import (
    RandomRoutingConfig,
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

# Canonical Inference Hub model strings.  Anthropic / Moonshot /
# MiniMax / Nemotron models are routed without the legacy ``openai/``
# prefix — the Inference Hub gateway accepts the
# ``<cloud>/<org>/<model>`` form directly for these providers, and our
# API key is provisioned only for that "default-models" group.  Using
# the ``openai/<...>`` prefix on a Nemotron / MiniMax / Kimi model
# triggers ``key_model_access_denied`` (verified 2026-04-27 against
# ``openai/nvidia/nvidia/nemotron-3-super-v3``).  GPT-5.2 still carries
# the prefix because OpenAI-native model strings on the hub are
# routed through a different access group.  ``core/cost_estimator.py``
# keys cover both forms for back-compat.
# Bedrock-hosted Claude Opus.  Used by every shipping preset except
# :meth:`opus_kimi` (which routes via Azure to dodge Bedrock's
# ``toolSpec.name`` cap — see the Azure constant below).  Bedrock is
# where pricing entries in ``core/cost_estimator.py`` live and where
# most Inference Hub benchmark tooling expects Opus to land.
#
# 4.6 vs 4.7 split — we ship both versions as parallel presets rather
# than replacing 4.6 with 4.7 because PinchBench / SWE-bench
# runs are built around 4.6 (see :meth:`opus_nemotron_super`'s
# docstring); ``*_47_*`` variants exist for callers who want the
# newer generation at the cost of re-validating the routing sweet
# spot.  Drop the 4.6 constants + presets once 4.7 benchmark history
# catches up.
_MODEL_OPUS_4_6_BEDROCK = "aws/anthropic/bedrock-claude-opus-4-6"
_MODEL_OPUS_4_7_BEDROCK = "aws/anthropic/bedrock-claude-opus-4-7"
# Azure-hosted Claude Opus 4.6, used by :meth:`opus_kimi`.  AWS
# Bedrock caps ``toolSpec.name`` at 64 characters; Claude Code
# auto-injects MCP tool names (``mcp__<server>__<tool>``) that
# routinely breach that limit, producing ``BedrockException`` 400s
# mid-session.  The Azure passthrough on NVIDIA Inference Hub
# doesn't enforce that cap, so routing Opus via Azure keeps
# ``opus_kimi`` usable as the default Claude Code preset without a
# tool-name rewriter in the chain.  **No Azure 4.7 exists today** —
# Inference Hub only ships 4.7 via Bedrock, so the ``opus_47_kimi``
# preset stays on Bedrock and callers hitting the MCP cap have to
# fall back to ``opus_kimi`` (4.6 Azure) for Claude Code workloads.
# Pricing matches Bedrock Opus 4.6 (see ``core/cost_estimator.py``).
_MODEL_OPUS_4_6_AZURE = "azure/anthropic/claude-opus-4-6"
_MODEL_GPT_5_2 = "openai/openai/openai/gpt-5.2"
_MODEL_GPT_5_5 = "openai/openai/openai/gpt-5.5"
_MODEL_NEMOTRON_SUPER_V3 = "nvidia/nvidia/nemotron-3-super-v3"
_MODEL_KIMI_K2_6 = "nvidia/moonshotai/kimi-k2.6"
_MODEL_MINIMAX_M2_7 = "nvidia/minimaxai/minimax-m2.7"

class RandomRoutingPresets:
    """Factory of pre-built :class:`RandomRoutingConfig`s keyed by model pair.

    Each preset is a named strong+weak pair.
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
    #: help text auto-lists the available presets.  Presets are named
    #: by their model pair (not by workload) so the same pair can
    #: back Claude Code, PinchBench, SWE-bench, etc. without
    #: workload-specific aliases.
    RECIPES: list[str] = [
        "opus_nemotron_super",
        "gpt5_nemotron_super",
        "opus_kimi",
        "opus_minimax",
        "opus_47_nemotron_super",
        "opus_47_kimi",
        "opus_47_minimax",
        "opus_47_gpt55",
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
        straightforward calls. This is the native Rust-backed upgrade
        of the legacy Claude Code random-routing pair at a 50/50 split.
        PinchBench on the original Opus 4.6 + Nemotron pair
        showed balanced routing matching all-strong accuracy, which is
        why this preset stays on 4.6 rather than chasing the latest
        point release.
        """
        return RandomRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_OPUS_4_6_BEDROCK,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_NEMOTRON_SUPER_V3,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            strong_probability=strong_probability,
            fallback_target_on_evict="strong",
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
        for GPT-5.2 on the strong side. Matches the default
        strong+weak pair used by the RouteLLM/random-routing CLI
        examples.
        """
        return RandomRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_GPT_5_2,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_NEMOTRON_SUPER_V3,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            strong_probability=strong_probability,
            fallback_target_on_evict="strong",
        )

    @staticmethod
    def opus_kimi(
        *,
        api_key: str | None = None,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        strong_probability: float = 0.5,
    ) -> RandomRoutingConfig:
        """Claude Opus 4.6 via Azure (strong) + Moonshot Kimi K2.6 (weak).

        Moonshot-weak-tier alternative to :meth:`opus_nemotron_super`
        — useful when Kimi's training mix better matches your
        workload's prompt style or language coverage than Nemotron's.

        Strong-tier model routes through the **Azure** Anthropic
        deployment (``azure/anthropic/claude-opus-4-6``) rather than
        AWS Bedrock.  AWS Bedrock caps ``toolSpec.name`` at 64
        characters, and Claude Code's MCP bridge auto-injects tool
        names shaped like ``mcp__<server>__<tool>`` that routinely
        exceed that limit (e.g. `plugin-microsoft-docs` ships
        ``mcp__plugin_microsoft_docs_microsoft_learn__microsoft_code_sample_search``
        at 72 characters).  Azure's passthrough doesn't enforce the
        64-char cap, so the preset stays usable as the default
        Claude Code pair without a request-side tool-name rewriter.
        The sister presets (``opus_nemotron_super``, ``opus_minimax``)
        stay on Bedrock/4.7 because their typical workloads (PinchBench,
        SWE-bench) don't hit Claude Code's MCP tool-name path.
        """
        return RandomRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_OPUS_4_6_AZURE,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_KIMI_K2_6,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            strong_probability=strong_probability,
            fallback_target_on_evict="strong",
        )

    @staticmethod
    def opus_minimax(
        *,
        api_key: str | None = None,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        strong_probability: float = 0.5,
    ) -> RandomRoutingConfig:
        """Claude Opus 4.6 (strong) + MiniMax M2.7 (weak).

        Same Opus 4.6 strong tier as :meth:`opus_nemotron_super`;
        swaps Nemotron for MiniMax M2.7 on the weak side.  Use when
        MiniMax has better coverage for your workload's languages or
        prompt styles, or when you want to compare two reasoning-
        capable weak tiers side-by-side at the same split.  Unlike
        :meth:`opus_kimi` the strong tier stays on AWS Bedrock —
        benchmark workloads on this pair don't bump into the
        ``toolSpec.name`` length cap that motivates the Azure split
        for Claude Code.
        """
        return RandomRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_OPUS_4_6_BEDROCK,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_MINIMAX_M2_7,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            strong_probability=strong_probability,
            fallback_target_on_evict="strong",
        )

    # ------------------------------------------------------------------
    # Opus 4.7 variants
    # ------------------------------------------------------------------
    #
    # Parallel to the 4.6 presets above — same weak tiers, same
    # Bedrock/Azure split rationale, only the strong-tier version
    # changes.  Kept as separate factories (not a ``version=`` kwarg
    # on the 4.6 presets) because each preset's whole point is
    # "this specific pair is the one we ship"; parameterising the
    # version would reopen that decision on every call.

    @staticmethod
    def opus_47_nemotron_super(
        *,
        api_key: str | None = None,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        strong_probability: float = 0.5,
    ) -> RandomRoutingConfig:
        """Claude Opus 4.7 (strong) + Nemotron-3 Super v3 (weak).

        4.7-on-Bedrock counterpart to :meth:`opus_nemotron_super`.
        Pick this when you want the newer Opus generation and are
        willing to re-validate the routing sweet spot — PinchBench /
        SWE-bench balance numbers on this pair are less established
        than the 4.6 variant, which is why we still ship both.

        Strong tier uses :attr:`BackendFormat.ANTHROPIC` — Opus 4.7
        on Bedrock rejects ``thinking: {type: "enabled"}`` (the
        shape LiteLLM emits when it sees ``reasoning_effort`` on the
        Chat Completions path) and requires ``thinking.type=adaptive``
        + ``output_config.effort``.  :class:`AnthropicNativeBackend`
        writes exactly that shape, so we hit Inference Hub's
        ``/v1/messages`` endpoint for Opus 4.7 while Nemotron stays
        on the OpenAI Chat Completions path.
        """
        return RandomRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_OPUS_4_7_BEDROCK,
                format=BackendFormat.ANTHROPIC,
                api_key=api_key,
                base_url=base_url,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_NEMOTRON_SUPER_V3,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            strong_probability=strong_probability,
            fallback_target_on_evict="strong",
        )

    @staticmethod
    def opus_47_kimi(
        *,
        api_key: str | None = None,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        strong_probability: float = 0.5,
    ) -> RandomRoutingConfig:
        """Claude Opus 4.7 via Bedrock (strong) + Moonshot Kimi K2.6 (weak).

        4.7 counterpart to :meth:`opus_kimi` — same weak tier, same
        split knob, but strong-tier hosting is **Bedrock** rather
        than Azure because Inference Hub only ships Opus 4.7 on
        Bedrock today; no ``azure/anthropic/claude-opus-4-7`` route
        exists.

        Claude Code caveat: because Bedrock still enforces the
        64-character ``toolSpec.name`` cap (Claude Code's MCP bridge
        auto-injects tool names like
        ``mcp__<server>__<tool>`` that routinely exceed 64 chars),
        this preset will hit ``BedrockException`` 400s on long MCP
        tool names that :meth:`opus_kimi` dodges via the Azure
        route.  For Claude Code traffic with third-party MCP
        servers attached, prefer :meth:`opus_kimi` (4.6 Azure)
        until Inference Hub exposes an Azure 4.7 deployment.  The
        benchmark-focused workloads this preset is typically used
        for (PinchBench, SWE-bench) don't inject MCP tools, so the
        cap doesn't bite there.

        Strong tier uses :attr:`BackendFormat.ANTHROPIC` — Opus 4.7
        on Bedrock rejects ``thinking: {type: "enabled"}`` (the
        shape LiteLLM emits when it sees ``reasoning_effort`` on the
        Chat Completions path) and requires ``thinking.type=adaptive``
        + ``output_config.effort``.  :class:`AnthropicNativeBackend`
        writes exactly that shape, so we hit Inference Hub's
        ``/v1/messages`` endpoint for Opus 4.7 while Kimi stays on
        the OpenAI Chat Completions path.
        """
        return RandomRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_OPUS_4_7_BEDROCK,
                format=BackendFormat.ANTHROPIC,
                api_key=api_key,
                base_url=base_url,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_KIMI_K2_6,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            strong_probability=strong_probability,
            fallback_target_on_evict="strong",
        )

    @staticmethod
    def opus_47_minimax(
        *,
        api_key: str | None = None,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        strong_probability: float = 0.5,
    ) -> RandomRoutingConfig:
        """Claude Opus 4.7 (strong) + MiniMax M2.7 (weak).

        4.7-on-Bedrock counterpart to :meth:`opus_minimax`.  Stays
        on AWS Bedrock because benchmark workloads on this pair
        (PinchBench, SWE-bench) don't inject MCP tool names via
        Claude Code, so Bedrock's 64-char ``toolSpec.name`` cap
        doesn't bite.  Use when you want to compare Opus 4.7's
        routing balance against the 4.6 baseline on MiniMax-weak
        traffic.

        Strong tier uses :attr:`BackendFormat.ANTHROPIC` — Opus 4.7
        on Bedrock rejects ``thinking: {type: "enabled"}`` (the
        shape LiteLLM emits when it sees ``reasoning_effort`` on the
        Chat Completions path) and requires ``thinking.type=adaptive``
        + ``output_config.effort``.  :class:`AnthropicNativeBackend`
        writes exactly that shape, so we hit Inference Hub's
        ``/v1/messages`` Anthropic-compatible endpoint for Opus 4.7
        while the weak tier keeps the OpenAI Chat Completions path.
        """
        return RandomRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_OPUS_4_7_BEDROCK,
                format=BackendFormat.ANTHROPIC,
                api_key=api_key,
                base_url=base_url,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_MINIMAX_M2_7,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            strong_probability=strong_probability,
            fallback_target_on_evict="strong",
        )

    @staticmethod
    def opus_47_gpt55(
        *,
        api_key: str | None = None,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        strong_probability: float = 0.5,
    ) -> RandomRoutingConfig:
        """Claude Opus 4.7 (strong) + GPT-5.5 (weak).

        Cross-provider 4.7 pair — Anthropic Opus on the strong side,
        OpenAI GPT-5.5 on the weak side.  Useful when you want a
        weak tier that shares a training lineage with the strong-tier
        baselines GPT-5.x runs are compared against, instead of a
        Nemotron / Kimi / MiniMax weak tier.

        Strong tier uses :attr:`BackendFormat.ANTHROPIC` for the same
        reason as the other ``opus_47_*`` presets: Opus 4.7 on
        Bedrock rejects ``thinking: {type: "enabled"}`` (the shape
        LiteLLM emits when it sees ``reasoning_effort`` on the Chat
        Completions path) and requires ``thinking.type=adaptive`` +
        ``output_config.effort``, which :class:`AnthropicNativeBackend`
        writes.  GPT-5.5 stays on the OpenAI Chat Completions path.

        Claude Code caveat: same as :meth:`opus_47_kimi` and
        :meth:`opus_47_minimax` — Bedrock's 64-char ``toolSpec.name``
        cap still applies, so this preset will hit ``BedrockException``
        400s on long MCP tool names.  Prefer :meth:`opus_kimi` (4.6
        Azure) for Claude Code traffic with third-party MCP servers
        attached.
        """
        return RandomRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_OPUS_4_7_BEDROCK,
                format=BackendFormat.ANTHROPIC,
                api_key=api_key,
                base_url=base_url,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_GPT_5_5,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
            ),
            strong_probability=strong_probability,
            fallback_target_on_evict="strong",
        )
