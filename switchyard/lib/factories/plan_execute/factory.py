# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan-execute :class:`MiddlewareFactory`.

Builds the strong-planner + weak-executor chain as a first-class factory
so the launcher CLI, ``switchyard serve`` routing profiles, and
standalone embedders share one chain shape.

Chain shape::

    [StatsRequestProcessor?, ReasoningEffortNormalizer, *pre_routing,
     PlanningRequestProcessor]
        → executor LLMBackend (+ StatsLlmBackend if enabled)
        → [StatsResponseProcessor?]
        → TranslationEngine

The planner LLM call happens inside :class:`PlanningRequestProcessor` —
it's a separate HTTP client wired to ``config.planner``. The executor
backend is a standard single-tier Rust-native backend keyed off
``config.executor``.

Importing this module registers ``PlanExecuteFactory`` under the name
``"plan_execute"`` in the process-wide registry.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from pydantic import BaseModel

from switchyard.lib.factories.plan_execute.config import PlanExecuteConfig
from switchyard.lib.middleware_bundle import MiddlewareBundle
from switchyard.lib.processors.plan_execute import (
    PlanningConfig,
    PlanningRequestProcessor,
    is_anthropic_model,
)
from switchyard.lib.processors.reasoning_effort_normalizer import (
    ReasoningEffortNormalizer,
)
from switchyard.lib.processors.stats_request_processor import (
    StatsRequestProcessor,
)
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.registry import BaseMiddlewareFactory, register
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
)
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard_rust.components import set_stats_route_label
from switchyard_rust.core import ChatRequest
from switchyard_rust.translation import TranslationEngine

_EXECUTOR_STATS_TARGET = "executor"


class _ExecutorStatsTargetProcessor(RequestProcessor):
    """Stamp the executor target so stats tier rollups stay route-local."""

    def __init__(self, target_id: str) -> None:
        self._target_id = target_id

    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        ctx.selected_target = self._target_id
        set_stats_route_label(ctx, _EXECUTOR_STATS_TARGET)
        return request


class PlanExecuteFactory(BaseMiddlewareFactory[PlanExecuteConfig]):
    """Unified plan-execute factory.

    Builds a complete bundle with request pipeline (planner), backend
    (executor + optional stats wrapper), response pipeline (stats), and
    translator.

    Bundle shape:
    | Slot              | PlanExecuteFactory |
    |-------------------| ------------------ |
    | request_pipeline  | [Stats, ReasoningEffortNormalizer, *pre_routing, Planner] |
    | backend           | executor LLMBackend (+ StatsLlmBackend if enabled) |
    | response_pipeline | [StatsResponseProcessor] |
    | translator        | TranslationEngine |
    """

    name: ClassVar[str] = "plan_execute"
    config_class: ClassVar[type[BaseModel]] = PlanExecuteConfig

    def __init__(
        self,
        *,
        stats_accumulator: StatsAccumulator | None = None,
        pre_routing_request_processors: Sequence[RequestProcessor] = (),
    ) -> None:
        self._shared_stats_accumulator = stats_accumulator
        self._pre_routing_request_processors = tuple(pre_routing_request_processors)

    def validate(self, raw: Any) -> PlanExecuteConfig:
        if isinstance(raw, PlanExecuteConfig):
            return raw
        if isinstance(raw, BaseModel):
            return PlanExecuteConfig(**raw.model_dump())
        if isinstance(raw, dict):
            return PlanExecuteConfig(**raw)
        raise TypeError(
            f"PlanExecuteFactory.validate() expected dict or "
            f"PlanExecuteConfig, got {type(raw).__name__}"
        )

    def _stats_accumulator(self, config: PlanExecuteConfig) -> StatsAccumulator:
        if self._shared_stats_accumulator is not None:
            return self._shared_stats_accumulator
        cache: dict[int, StatsAccumulator] = self.__dict__.setdefault(
            "_accumulator_cache", {},
        )
        return cache.setdefault(id(config), StatsAccumulator())

    # ------------------------------------------------------------------
    # Part-builders
    # ------------------------------------------------------------------

    def build_request_pipeline(
        self, config: PlanExecuteConfig,
    ) -> RequestPipeline:
        processors: list[RequestProcessor] = []
        if config.enable_stats:
            processors.append(StatsRequestProcessor())
        # Normalize unsupported ``reasoning_effort`` values (Claude Code's
        # ``/effort xhigh`` setting in particular) before they reach the
        # planner or executor. Same placement as the deterministic factory.
        processors.append(ReasoningEffortNormalizer())
        processors.extend(self._pre_routing_request_processors)

        stats = self._stats_accumulator(config) if config.enable_stats else None
        planner_endpoint = config.planner.endpoint
        # Anthropic-family planners (e.g. Bedrock Claude 4.7) 400 on
        # ``temperature`` ("deprecated for this model"), so drop it. We keep
        # ``response_format={"type": "json_object"}`` (the PlanningConfig
        # default): Anthropic-via-LiteLLM has no native ``response_format``,
        # so LiteLLM coerces it into a *forced tool call* and the planner
        # JSON arrives in ``tool_calls`` rather than ``content`` — the forced
        # call makes JSON validity a hard guarantee instead of a system-prompt
        # hope. ``OpenAIChatPlannerClient`` reads the tool-call arguments when
        # ``content`` is empty. See the matching PlanningConfig field
        # docstrings for the empirical history.
        is_anthropic_planner = is_anthropic_model(config.planner.model)
        planner_processor = PlanningRequestProcessor(
            PlanningConfig(
                model=config.planner.model,
                api_key=planner_endpoint.api_key,
                base_url=planner_endpoint.base_url,
                timeout_s=planner_endpoint.timeout_secs,
                disable_reasoning=config.disable_reasoning,
                cadence_n=config.cadence_n,
                fail_open=config.fail_open,
                temperature=None if is_anthropic_planner else 0.0,
            ),
            stats_accumulator=stats,
        )
        if config.enable_stats:
            processors.append(_ExecutorStatsTargetProcessor(config.executor.id))
        processors.append(planner_processor)
        return RequestPipeline(processors)

    def build_response_pipeline(
        self, config: PlanExecuteConfig,
    ) -> ResponsePipeline:
        processors: list[ResponseProcessor] = []
        if config.enable_stats:
            processors.append(StatsResponseProcessor(self._stats_accumulator(config)))
        return ResponsePipeline(processors)

    def build_backend(self, config: PlanExecuteConfig) -> LLMBackend:
        # Lazy-imported so the slim-install gate (no Rust core / no
        # provider SDKs) still gets through module load on ``--help``.
        from switchyard.lib.backends.multi_llm_backend import build_native_backend
        from switchyard.lib.backends.stats_llm_backend import StatsLlmBackend

        executor_backend: LLMBackend = build_native_backend(config.executor)
        if config.enable_stats:
            executor_backend = StatsLlmBackend(
                executor_backend, self._stats_accumulator(config),
            )
        return executor_backend

    def build_translator(
        self, config: PlanExecuteConfig,  # noqa: ARG002
    ) -> TranslationEngine:
        return TranslationEngine()


def _bundle_from_config(config: PlanExecuteConfig) -> MiddlewareBundle:
    """Convenience for :meth:`SwitchyardRecipes.plan_execute_recipe`."""
    return MiddlewareBundle.from_factory(PlanExecuteFactory(), config)


register(PlanExecuteFactory())
