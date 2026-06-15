# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named :class:`DeterministicRoutingConfig` presets keyed by shipping bundle.

Each preset bundles a validated strong/weak/classifier trio plus the
matching profile.  Callers vary only the per-deployment knobs (``api_key``,
``base_url``).

The shipping default :meth:`DeterministicRoutingPresets.coding_agent_default`
is the trio validated end-to-end on the 100-task
``openthoughts-tblite@2.0`` Terminal-Bench sweep at 2026-05 — 88.0%
classifier solve vs 84.9% force-strong at ~−25% cost vs all-strong. Use
this for any coding-agent launcher (Claude Code, Codex, Cursor) unless you
have a strong reason to deviate.

Example::

    from switchyard import (
        DeterministicRoutingPresets,
        DeterministicRoutingProfileConfig,
        ProfileSwitchyard,
    )

    config = DeterministicRoutingPresets.coding_agent_default(
        api_key=nvidia_api_key,
    )
    switchyard = ProfileSwitchyard(
        DeterministicRoutingProfileConfig.from_config(config).build()
    )
"""

from __future__ import annotations

from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.profiles.deterministic_routing_config import (
    DeterministicRoutingConfig,
)

# All shipping presets route through NVIDIA Inference Hub's
# OpenAI-compatible endpoint by default; callers override with
# ``base_url=`` when pointing at a different gateway.
_INFERENCE_HUB_BASE_URL = "https://inference-api.nvidia.com/v1"

# Strong tier — Claude Opus 4.7 on AWS Bedrock.
#
# Inference Hub only ships Opus 4.7 via Bedrock today; no
# ``azure/anthropic/claude-opus-4-7`` route exists. Bedrock enforces a
# 64-character ``toolSpec.name`` cap, and Claude Code's MCP bridge
# auto-injects tool names like
# ``mcp__plugin_microsoft_docs_microsoft_learn__microsoft_code_sample_search``
# (72 chars) which exceed that limit and produce ``BedrockException``
# 400s on tool-bearing requests. **Known issue**: real Claude Code
# sessions with long MCP tool names will hit this until a request-side
# tool-name rewriter lands in the chain. If you need a strong tier that
# is safe for Claude Code + MCP today, swap back to
# ``azure/anthropic/claude-opus-4-6`` via ``--model`` or a
# routing-profile YAML.
_MODEL_OPUS_4_7_BEDROCK = "aws/anthropic/bedrock-claude-opus-4-7"

# Weak tier — Nemotron-3 Super v3. The validated coding-agent pair on
# Inference Hub (matches ``RandomRoutingPresets.opus_nemotron_super``).
_MODEL_NEMOTRON_3_SUPER_V3 = "nvidia/nvidia/nemotron-3-super-v3"

# Classifier — cheap fast LLM (Gemini 3.5 Flash on Vertex; fast + low-cost).
_MODEL_GEMINI_3_5_FLASH = "gcp/google/gemini-3.5-flash"


class DeterministicRoutingPresets:
    """Builder of pre-built :class:`DeterministicRoutingConfig` bundles."""

    @staticmethod
    def coding_agent_default(
        *,
        api_key: str,
        base_url: str = _INFERENCE_HUB_BASE_URL,
        timeout_secs: float | None = 600.0,
    ) -> DeterministicRoutingConfig:
        """The coding-agent-launcher default trio.

        Strong: Claude Opus 4.7 on AWS Bedrock (see
        ``_MODEL_OPUS_4_7_BEDROCK`` for the known MCP-tool-name-cap risk
        on Claude Code sessions with long MCP tool names).
        Weak: Nemotron-3 Super v3.
        Classifier: Gemini 3.5 Flash.
        Profile: ``coding_agent`` (SIMPLE+MEDIUM→weak, COMPLEX/REASONING→strong,
        with tool-planning escalation and high-confidence LLM alignment).

        Use for any coding-agent launcher (Claude Code, Codex, Cursor).
        """
        return DeterministicRoutingConfig(
            strong=LlmTarget(
                id="strong",
                model=_MODEL_OPUS_4_7_BEDROCK,
                # ANTHROPIC: /v1/messages forwards cache_control (prompt caching).
                format=BackendFormat.ANTHROPIC,
                api_key=api_key,
                base_url=base_url,
                timeout_secs=timeout_secs,
            ),
            weak=LlmTarget(
                id="weak",
                model=_MODEL_NEMOTRON_3_SUPER_V3,
                format=BackendFormat.OPENAI,
                api_key=api_key,
                base_url=base_url,
                timeout_secs=timeout_secs,
            ),
            classifier=LlmTarget(
                id="classifier",
                model=_MODEL_GEMINI_3_5_FLASH,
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
            fallback_target_on_evict="strong",
            preset="coding_agent_default",
        )


__all__ = ["DeterministicRoutingPresets"]
