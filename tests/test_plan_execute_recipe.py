# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``SwitchyardRecipes.plan_execute_recipe``."""

from __future__ import annotations

from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.factories.plan_execute import (
    PlanExecuteConfig,
    PlanExecutePresets,
)
from switchyard.lib.factories.plan_execute.factory import _ExecutorStatsTargetProcessor
from switchyard.lib.processors.plan_execute import PlanningRequestProcessor
from switchyard.lib.processors.stats_request_processor import StatsRequestProcessor
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.recipes import SwitchyardRecipes
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.lib.switchyard import Switchyard
from switchyard_rust.core import ChatRequest, ChatResponse
from switchyard_rust.translation import TranslationEngine


def _config(
    *,
    enable_stats: bool = True,
    planner_model: str = "azure/anthropic/claude-opus-4-6",
) -> PlanExecuteConfig:
    return PlanExecuteConfig(
        planner=LlmTarget(
            id="planner",
            model=planner_model,
            format=BackendFormat.OPENAI,
            api_key="sk-test",
            base_url="https://example.invalid/v1",
        ),
        executor=LlmTarget(
            id="executor",
            model="nvidia/nvidia/nemotron-3-super-v3",
            format=BackendFormat.OPENAI,
            api_key="sk-test",
            base_url="https://example.invalid/v1",
        ),
        cadence_n=2,
        enable_stats=enable_stats,
    fallback_target_on_evict="planner")


def _planner_config(switchyard: Switchyard) -> object:
    """Pull the built :class:`PlanningConfig` out of the wired planner."""
    planner = next(
        c for c in switchyard.iter_components()
        if isinstance(c, PlanningRequestProcessor)
    )
    return planner._config


class _NoopRequestProcessor(RequestProcessor):
    async def process(self, _ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        return request


class _NoopResponseProcessor(ResponseProcessor):
    async def process(self, _ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        return response


class TestRecipeStructure:
    def test_returns_switchyard(self) -> None:
        switchyard = SwitchyardRecipes.plan_execute_recipe(_config())
        assert isinstance(switchyard, Switchyard)

    def test_planner_processor_present(self) -> None:
        switchyard = SwitchyardRecipes.plan_execute_recipe(_config())
        planners = [
            c for c in switchyard.iter_components()
            if isinstance(c, PlanningRequestProcessor)
        ]
        assert len(planners) == 1

    def test_translator_present(self) -> None:
        switchyard = SwitchyardRecipes.plan_execute_recipe(_config())
        translators = [
            c for c in switchyard.iter_components()
            if isinstance(c, TranslationEngine)
        ]
        assert len(translators) == 1

    def test_planner_runs_after_stats(self) -> None:
        switchyard = SwitchyardRecipes.plan_execute_recipe(_config())
        components = list(switchyard.iter_components())
        stats_idx = next(
            idx for idx, c in enumerate(components)
            if isinstance(c, StatsRequestProcessor)
        )
        planner_idx = next(
            idx for idx, c in enumerate(components)
            if isinstance(c, PlanningRequestProcessor)
        )
        assert stats_idx < planner_idx

    def test_executor_stats_marker_runs_before_planner(self) -> None:
        switchyard = SwitchyardRecipes.plan_execute_recipe(_config())
        components = list(switchyard.iter_components())
        marker_idx = next(
            idx for idx, c in enumerate(components)
            if isinstance(c, _ExecutorStatsTargetProcessor)
        )
        planner_idx = next(
            idx for idx, c in enumerate(components)
            if isinstance(c, PlanningRequestProcessor)
        )
        assert marker_idx < planner_idx

    def test_stats_processors_wired_when_enabled(self) -> None:
        switchyard = SwitchyardRecipes.plan_execute_recipe(_config())
        components = list(switchyard.iter_components())
        assert any(isinstance(c, StatsRequestProcessor) for c in components)
        assert any(isinstance(c, StatsResponseProcessor) for c in components)
        assert any(isinstance(c, _ExecutorStatsTargetProcessor) for c in components)

    def test_stats_processors_absent_when_disabled(self) -> None:
        switchyard = SwitchyardRecipes.plan_execute_recipe(
            _config(enable_stats=False),
        )
        components = list(switchyard.iter_components())
        assert not any(isinstance(c, StatsRequestProcessor) for c in components)
        assert not any(isinstance(c, StatsResponseProcessor) for c in components)
        assert not any(isinstance(c, _ExecutorStatsTargetProcessor) for c in components)

    def test_extra_processors_are_wired(self) -> None:
        request_processor = _NoopRequestProcessor()
        response_processor = _NoopResponseProcessor()
        switchyard = SwitchyardRecipes.plan_execute_recipe(
            _config(),
            extra_request_processors=[request_processor],
            extra_response_processors=[response_processor],
        )
        components = list(switchyard.iter_components())
        assert request_processor in components
        assert response_processor in components

    def test_pre_routing_runs_before_planner(self) -> None:
        pre = _NoopRequestProcessor()
        switchyard = SwitchyardRecipes.plan_execute_recipe(
            _config(),
            pre_routing_request_processors=[pre],
        )
        components = list(switchyard.iter_components())
        pre_idx = components.index(pre)
        planner_idx = next(
            idx for idx, c in enumerate(components)
            if isinstance(c, PlanningRequestProcessor)
        )
        assert pre_idx < planner_idx

    async def test_executor_stats_marker_stamps_executor_tier(self) -> None:
        marker = _ExecutorStatsTargetProcessor("executor-target")
        stats = StatsAccumulator()
        response_processor = StatsResponseProcessor(stats)
        ctx = ProxyContext()
        request = ChatRequest.openai_chat({
            "model": "client-route",
            "messages": [{"role": "user", "content": "hi"}],
        })

        await marker.process(ctx, request)
        ctx.selected_model = "nvidia/nvidia/nemotron-3-super-v3"
        await response_processor.process(
            ctx,
            ChatResponse.openai_completion({
                "model": "nvidia/nvidia/nemotron-3-super-v3",
                "usage": {"prompt_tokens": 3, "completion_tokens": 5},
            }),
        )

        snapshot = await stats.snapshot()
        assert ctx.selected_target == "executor-target"
        assert snapshot["tiers"]["executor"]["model"] == "nvidia/nvidia/nemotron-3-super-v3"
        assert snapshot["tiers"]["executor"]["prompt_tokens"] == 3
        assert snapshot["tiers"]["executor"]["completion_tokens"] == 5


class TestPlannerParamCompatibility:
    """Anthropic-family planners must drop ``temperature`` (Bedrock Claude
    4.7 400s on it) but *keep* ``response_format={"type": "json_object"}``:
    LiteLLM turns it into a forced tool call, and the planner reads the JSON
    back from ``tool_calls`` (see ``_completion_content``)."""

    def test_anthropic_planner_drops_temperature_keeps_response_format(self) -> None:
        switchyard = SwitchyardRecipes.plan_execute_recipe(
            _config(planner_model="aws/anthropic/bedrock-claude-opus-4-7"),
        )
        config = _planner_config(switchyard)
        assert config.temperature is None
        assert config.response_format == {"type": "json_object"}

    def test_non_anthropic_planner_keeps_defaults(self) -> None:
        switchyard = SwitchyardRecipes.plan_execute_recipe(
            _config(planner_model="nvidia/deepseek/v4-pro"),
        )
        config = _planner_config(switchyard)
        assert config.temperature == 0.0
        assert config.response_format == {"type": "json_object"}


class TestCodingAgentDefaultPreset:
    """Pins the validated planner+executor pairing on the shipping default."""

    def test_planner_is_strong_model(self) -> None:
        preset = PlanExecutePresets.coding_agent_default(api_key="sk-test")
        # Strong planner per commit ca5fcd8a — Azure Opus (not Bedrock to
        # avoid MCP tool-name-cap collisions through the launcher).
        assert preset.planner.model == "azure/anthropic/claude-opus-4-6"

    def test_executor_is_weak_model(self) -> None:
        preset = PlanExecutePresets.coding_agent_default(api_key="sk-test")
        # Weak executor — Nemotron, the model commit ce3316d8 added
        # tool/assistant content normalization for in the plan_execute.
        assert preset.executor.model == "nvidia/nvidia/nemotron-3-super-v3"

    def test_cadence_n_validated_default(self) -> None:
        preset = PlanExecutePresets.coding_agent_default(api_key="sk-test")
        # Validated cadence per commit c9339748: 2 beat both 1 (too noisy)
        # and 4 (too sparse) on the TB-Lite Nemotron-Nano sweep.
        assert preset.cadence_n == 2

    def test_preset_label_stamped(self) -> None:
        preset = PlanExecutePresets.coding_agent_default(api_key="sk-test")
        assert preset.preset == "coding_agent_default"

    def test_credentials_propagate_to_both_tiers(self) -> None:
        preset = PlanExecutePresets.coding_agent_default(
            api_key="sk-secret",
            base_url="https://custom.invalid/v1",
        )
        assert preset.planner.endpoint.api_key == "sk-secret"
        assert preset.executor.endpoint.api_key == "sk-secret"
        assert preset.planner.endpoint.base_url == "https://custom.invalid/v1"
        assert preset.executor.endpoint.base_url == "https://custom.invalid/v1"
