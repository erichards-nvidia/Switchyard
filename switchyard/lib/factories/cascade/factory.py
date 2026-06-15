# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cascade :class:`MiddlewareFactory` — signal-driven sibling of ``random_routing``."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel

from switchyard.lib.backends.multi_llm_backend import build_multi_llm_backend
from switchyard.lib.factories.cascade.config import CascadeConfig, ClassifierConfig
from switchyard.lib.processors.cascade import CascadeDecisionLog, TierClassifier
from switchyard.lib.processors.cascade_request_processor import (
    BUILTIN_PICKERS,
    CascadeRequestProcessor,
    TierPicker,
)
from switchyard.lib.processors.reasoning_hint import model_accepts_reasoning_hint
from switchyard.lib.processors.stats_request_processor import StatsRequestProcessor
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.registry import BaseMiddlewareFactory, register
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
)
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard_rust.components import DimensionCollector
from switchyard_rust.translation import TranslationEngine

if TYPE_CHECKING:
    from switchyard.lib.backends.llm_target import LlmTarget


class CascadeFactory(BaseMiddlewareFactory[CascadeConfig]):
    """Builds a signal-driven cascade routing bundle from a :class:`CascadeConfig`."""

    name: ClassVar[str] = "cascade"
    config_class: ClassVar[type[BaseModel]] = CascadeConfig

    def __init__(
        self,
        *,
        stats_accumulator: StatsAccumulator | None = None,
        pre_routing_request_processors: Sequence[RequestProcessor] = (),
    ) -> None:
        self._shared_stats_accumulator = stats_accumulator
        self._pre_routing_request_processors = tuple(pre_routing_request_processors)

    def validate(self, raw: Any) -> CascadeConfig:
        if isinstance(raw, CascadeConfig):
            return raw
        if isinstance(raw, BaseModel):
            return CascadeConfig(**raw.model_dump())
        if isinstance(raw, dict):
            return CascadeConfig(**raw)
        raise TypeError(
            f"CascadeFactory.validate() expected dict or CascadeConfig, got "
            f"{type(raw).__name__}"
        )

    def _stats_accumulator(self, config: CascadeConfig) -> StatsAccumulator:
        if self._shared_stats_accumulator is not None:
            return self._shared_stats_accumulator
        cache: dict[int, StatsAccumulator] = self.__dict__.setdefault(
            "_accumulator_cache", {},
        )
        return cache.setdefault(id(config), StatsAccumulator())

    def build_request_pipeline(self, config: CascadeConfig) -> RequestPipeline:
        processors: list[RequestProcessor] = []
        if config.enable_stats:
            processors.append(StatsRequestProcessor())
        processors.extend(self._pre_routing_request_processors)
        processors.append(DimensionCollector(recent_window=config.signal_recent_window))
        # The picker and the processor share a single decision log so the
        # snapshot returned from CascadeRequestProcessor.decision_stats()
        # matches what the picker recorded.
        decision_log = CascadeDecisionLog()
        stats_acc = self._stats_accumulator(config) if config.enable_stats else None
        processors.append(
            CascadeRequestProcessor(
                targets=self._tier_targets(config),
                picker=_build_tier_picker(config, decision_log, stats_accumulator=stats_acc),
                decision_log=decision_log,
            )
        )
        return RequestPipeline(processors)

    def build_response_pipeline(self, config: CascadeConfig) -> ResponsePipeline:
        processors: list[ResponseProcessor] = []
        if config.enable_stats:
            processors.append(StatsResponseProcessor(self._stats_accumulator(config)))
        return ResponsePipeline(processors)

    def build_backend(self, config: CascadeConfig) -> LLMBackend:
        inner: LLMBackend = build_multi_llm_backend(self._tier_targets(config))
        if config.enable_stats:
            from switchyard.lib.backends.stats_llm_backend import StatsLlmBackend

            return StatsLlmBackend(inner, self._stats_accumulator(config))
        return inner

    def build_translator(self, config: CascadeConfig) -> TranslationEngine:  # noqa: ARG002
        return TranslationEngine()

    @staticmethod
    def _tier_targets(config: CascadeConfig) -> tuple[LlmTarget, LlmTarget]:
        """Return the targets in picker-index order: ``(weak, strong)``."""
        return (config.weak, config.strong)


def _build_tier_picker(
    config: CascadeConfig,
    decision_log: CascadeDecisionLog,
    stats_accumulator: StatsAccumulator | None = None,
) -> TierPicker:
    """Resolve ``config.picker`` to a callable pre-bound with knobs + the shared decision log."""
    picker_fn = BUILTIN_PICKERS.get(config.picker)
    if picker_fn is None:
        allowed = ", ".join(sorted(BUILTIN_PICKERS))
        raise ValueError(f"unknown picker {config.picker!r}; allowed: {allowed}")
    classifier = _build_classifier(config.classifier, stats_accumulator=stats_accumulator)
    return functools.partial(
        picker_fn,
        confidence_threshold=config.confidence_threshold,
        classifier=classifier,
        decision_log=decision_log,
    )


def _build_classifier(
    config: ClassifierConfig | None,
    stats_accumulator: StatsAccumulator | None = None,
) -> TierClassifier | None:
    if config is None:
        return None
    return TierClassifier(
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        timeout_secs=config.timeout_secs,
        recent_turn_window=config.recent_turn_window,
        disable_reasoning=model_accepts_reasoning_hint(config.model),
        stats_accumulator=stats_accumulator,
    )


# Importing this module registers `CascadeFactory` under "cascade".
register(CascadeFactory())
