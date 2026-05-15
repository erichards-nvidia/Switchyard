# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named :class:`DeterministicRoutingConfig` presets keyed by shipping bundle.

Each preset bundles a validated strong/weak/classifier trio plus the
matching profile.  Callers vary only the per-deployment knobs (``api_key``,
``base_url``).

The shipping default :meth:`DeterministicRoutingPresets.coding_agent_default`
is the trio validated end-to-end on the 100-task
``openthoughts-tblite@2.0`` Terminal-Bench sweep at 2026-05 — 88.0%
classifier solve vs 84.9% force-strong at ~−25% cost vs all-strong (see
``.agents/skills/tb-lite-llm-classifier/SKILL.md``). Use this for any
coding-agent launcher (Claude Code, Codex, Cursor) unless you have a
strong reason to deviate.

Example::

    from switchyard import DeterministicRoutingPresets, SwitchyardRecipes

    config = DeterministicRoutingPresets.coding_agent_default(
        api_key=nvidia_api_key,
    )
    switchyard = SwitchyardRecipes.deterministic_routing_recipe(config)
"""

from __future__ import annotations

from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.factories.deterministic_routing.config import (
    DeterministicRoutingConfig,
)

# All shipping presets route through NVIDIA Inference Hub's
# OpenAI-compatible endpoint by default; callers override with
# ``base_url=`` when pointing at a different gateway.
_INFERENCE_HUB_BASE_URL = "https://inference-api.nvidia.com/v1"

# Strong tier — Claude Opus 4.6 on **Azure** (not Bedrock).
#
# Why Azure rather than the newer 4.7 on Bedrock:
# AWS Bedrock caps ``toolSpec.name`` at 64 characters. Claude Code's MCP
# bridge auto-injects tool names shaped like ``mcp__<server>__<tool>``
# that routinely exceed that limit (e.g.
# ``mcp__plugin_microsoft_docs_microsoft_learn__microsoft_code_sample_search``
# at 72 chars), producing ``BedrockException`` 400s on every tool-bearing
# request. Azure's passthrough doesn't enforce the cap, so this is the
# only safe strong tier for the launcher path where Claude Code is the
# client. This mirrors what ``RandomRoutingPresets.opus_kimi`` does for
# exactly the same reason. **No Azure 4.7 exists on Inference Hub today**
# — it ships only via Bedrock — so we stay on 4.6 Azure for the launcher
# default and accept that TB-Lite benchmark numbers were measured against
# 4.7 Bedrock (benchmark has no MCP tools, so it's unaffected by the cap).
_MODEL_OPUS_4_6_AZURE = "azure/anthropic/claude-opus-4-6"

# Weak tier — DeepSeek V4 Pro benchmarking-gateway variant. The ``evals-``
# prefix routes through Hub's benchmarking gateway which bypasses the
# 6-min proxy timeout; same per-token pricing and same weights as the
# non-evals variant.
_MODEL_DEEPSEEK_V4_PRO_EVALS = "nvidia/deepseek-ai/evals-deepseek-v4-pro"

# Classifier — cheap fast LLM (1M context, ~98% cache-hit discount).
_MODEL_DEEPSEEK_V4_FLASH = "nvidia/deepseek-ai/deepseek-v4-flash"


class DeterministicRoutingPresets:
    """Factory of pre-built :class:`DeterministicRoutingConfig` bundles."""

    @staticmethod
    def coding_agent_default(
        *,
        api_key: str,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        timeout_secs: float | None = 600.0,
    ) -> DeterministicRoutingConfig:
        """The coding-agent-launcher default trio.

        Strong: Claude Opus 4.6 on Azure (not Bedrock — see comment on
        ``_MODEL_OPUS_4_6_AZURE`` for the MCP-tool-name-cap rationale).
        Weak: DeepSeek V4 Pro (benchmarking-gateway variant).
        Classifier: DeepSeek V4 Flash.
        Profile: ``coding_agent`` (SIMPLE+MEDIUM→weak, COMPLEX/REASONING→strong,
        with tool-planning escalation and high-confidence LLM alignment).

        Use for any coding-agent launcher (Claude Code, Codex, Cursor).
        """
        return DeterministicRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_OPUS_4_6_AZURE,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                timeout_secs=timeout_secs,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_DEEPSEEK_V4_PRO_EVALS,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                timeout_secs=timeout_secs,
            ),
            classifier=LlmTarget(
                id="classifier",
                model=_MODEL_DEEPSEEK_V4_FLASH,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                timeout_secs=30.0,
            ),
            profile_name="coding_agent",
            classifier_min_confidence=0.0,
            classifier_fail_open=True,
            classifier_recent_turn_window=4,
            classifier_timeout_s=30.0,
            preset="coding_agent_default",
        )


__all__ = ["DeterministicRoutingPresets"]
