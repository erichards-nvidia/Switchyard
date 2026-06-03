# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``RouteLLMFactory`` — validate, part-builders, registry."""

from __future__ import annotations

import pytest

from switchyard.lib.backends.llm_target import BackendFormat, LlmTarget
from switchyard.lib.factories.routellm.factory import (
    RouteLLMConfig,
    RouteLLMFactory,
)
from switchyard.lib.processors.routellm_request_processor import (
    RouteLLMRequestProcessor,
)
from switchyard.lib.processors.stats_request_processor import (
    StatsRequestProcessor,
)
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.registry import lookup
from switchyard_rust.components import MultiLlmBackend, StatsLlmBackend
from switchyard_rust.translation import TranslationEngine


def _config(*, enable_stats: bool = True) -> RouteLLMConfig:
    return RouteLLMConfig(
        strong=LlmTarget(
            model="strong-model",
            format=BackendFormat.OPENAI,
            api_key="test-strong",
        ),
        weak=LlmTarget(
            model="weak-model",
            format=BackendFormat.OPENAI,
            api_key="test-weak",
        ),
        enable_stats=enable_stats,
    fallback_target_on_evict="strong")


class TestRegistryRegistration:
    def test_lookup_by_name(self):
        # The factory registers itself on import; importing the module
        # ensures the side effect has run.
        from switchyard.lib.factories.routellm import factory as routellm  # noqa: F401

        factory = lookup("routellm")
        assert isinstance(factory, RouteLLMFactory)
        assert factory.name == "routellm"
        assert factory.config_class is RouteLLMConfig


class TestValidate:
    def test_dict(self):
        factory = RouteLLMFactory()
        cfg = factory.validate({
            "strong": {"model": "a"},
            "weak": {"model": "b"},
            "threshold": 0.4,
            "fallback_target_on_evict": "strong",
        })
        assert isinstance(cfg, RouteLLMConfig)
        assert cfg.threshold == 0.4

    def test_already_validated(self):
        factory = RouteLLMFactory()
        cfg_in = _config()
        cfg_out = factory.validate(cfg_in)
        assert cfg_out is cfg_in

    def test_legacy_dict(self):
        factory = RouteLLMFactory()
        cfg = factory.validate(
            {
                "strong_model": "x",
                "weak_model": "y",
                "threshold": 0.2,
                "fallback_target_on_evict": "strong",
            },
        )
        assert cfg.strong.model == "x"
        assert cfg.weak.model == "y"

    def test_rejects_garbage(self):
        factory = RouteLLMFactory()
        with pytest.raises(TypeError):
            factory.validate("not a dict")  # type: ignore[arg-type]


class TestPartBuilders:
    def test_request_pipeline_with_stats(self):
        factory = RouteLLMFactory()
        pipeline = factory.build_request_pipeline(_config(enable_stats=True))
        kinds = [type(p) for p in pipeline.processors]
        assert kinds == [StatsRequestProcessor, RouteLLMRequestProcessor]

    def test_request_pipeline_without_stats(self):
        factory = RouteLLMFactory()
        pipeline = factory.build_request_pipeline(_config(enable_stats=False))
        kinds = [type(p) for p in pipeline.processors]
        assert kinds == [RouteLLMRequestProcessor]

    def test_response_pipeline_with_stats(self):
        factory = RouteLLMFactory()
        pipeline = factory.build_response_pipeline(_config(enable_stats=True))
        kinds = [type(p) for p in pipeline.processors]
        assert kinds == [StatsResponseProcessor]

    def test_response_pipeline_without_stats(self):
        factory = RouteLLMFactory()
        pipeline = factory.build_response_pipeline(_config(enable_stats=False))
        assert list(pipeline.processors) == []

    def test_backend_with_stats_wraps_in_stats_backend(self):
        factory = RouteLLMFactory()
        backend = factory.build_backend(_config(enable_stats=True))
        assert isinstance(backend, StatsLlmBackend)

    def test_backend_without_stats_is_multi_llm_directly(self):
        factory = RouteLLMFactory()
        backend = factory.build_backend(_config(enable_stats=False))
        assert isinstance(backend, MultiLlmBackend)

    def test_translator_is_default(self):
        factory = RouteLLMFactory()
        translator = factory.build_translator(_config())
        assert isinstance(translator, TranslationEngine)


class TestStatsAccumulatorSharing:
    def test_response_processor_and_backend_share_accumulator(self):
        # Token counts and latency must land in the same bucket.
        factory = RouteLLMFactory()
        cfg = _config(enable_stats=True)
        response_pipeline = factory.build_response_pipeline(cfg)
        backend = factory.build_backend(cfg)
        assert isinstance(backend, StatsLlmBackend)
        assert isinstance(response_pipeline.processors[0], StatsResponseProcessor)
        assert response_pipeline.processors[0].accumulator.snapshot_sync() == (
            backend.accumulator.snapshot_sync()
        )

    def test_separate_configs_get_separate_accumulators(self):
        factory = RouteLLMFactory()
        cfg_a = _config()
        cfg_b = _config()
        backend_a = factory.build_backend(cfg_a)
        backend_b = factory.build_backend(cfg_b)
        assert isinstance(backend_a, StatsLlmBackend)
        assert isinstance(backend_b, StatsLlmBackend)
        assert backend_a.accumulator is not backend_b.accumulator
