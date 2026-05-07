# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``SwitchyardRecipes.random_routing_recipe``."""

from __future__ import annotations

import random
from collections import Counter
from unittest.mock import AsyncMock, patch

import pytest
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from pydantic import ValidationError

from switchyard.lib.chat_request import OpenAIChatRequest
from switchyard.lib.chat_request.base import ChatRequest
from switchyard.lib.chat_response.base import ChatResponse
from switchyard.lib.factories.random_routing import (
    BackendFormat,
    BackendTier,
    RandomRoutingConfig,
    RandomRoutingLLMBackend,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.recipes import SwitchyardRecipes
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.lib.switchyard import Switchyard
from switchyard.lib.translators.default_response_translator import (
    DefaultResponseTranslator,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_completion(*, model: str) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=1700000000,
        model=model,
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="hi"),
                finish_reason="stop",
            ),
        ],
    )


def _openai_config(
    *,
    strong_model: str = "strong-m",
    weak_model: str = "weak-m",
    strong_probability: float = 0.5,
    api_key: str = "sk-test",
    base_url: str = "https://example.invalid/v1",
    enable_stats: bool = True,
) -> RandomRoutingConfig:
    return RandomRoutingConfig(
        strong=BackendTier(
            model=strong_model,
            backend_format=BackendFormat.OPENAI,
            api_key=api_key,
            base_url=base_url,
        ),
        weak=BackendTier(
            model=weak_model,
            backend_format=BackendFormat.OPENAI,
            api_key=api_key,
            base_url=base_url,
        ),
        strong_probability=strong_probability,
        enable_stats=enable_stats,
    )


class _NoopRequestProcessor(RequestProcessor):
    async def process(self, _ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        return request


class _NoopResponseProcessor(ResponseProcessor):
    async def process(self, _ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        return response


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


class TestRecipeStructure:
    def test_returns_switchyard(self):
        switchyard = SwitchyardRecipes.random_routing_recipe(
            _openai_config(),
        )
        assert isinstance(switchyard, Switchyard)

    def test_backend_is_random_routing(self):
        config = _openai_config(enable_stats=False)
        switchyard = SwitchyardRecipes.random_routing_recipe(config)
        backends = [
            c for c in switchyard.iter_components()
            if isinstance(c, RandomRoutingLLMBackend)
        ]
        assert len(backends) == 1

    def test_default_response_translator(self):
        switchyard = SwitchyardRecipes.random_routing_recipe(
            _openai_config(),
        )
        translators = [
            c for c in switchyard.iter_components()
            if isinstance(c, DefaultResponseTranslator)
        ]
        assert len(translators) == 1

    def test_config_propagated_to_backend(self):
        config = _openai_config(
            strong_model="s-123", weak_model="w-456", strong_probability=0.7,
            enable_stats=False,
        )
        switchyard = SwitchyardRecipes.random_routing_recipe(config)
        rr_backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, RandomRoutingLLMBackend)
        )
        # Equality, not identity — the factory path projects through
        # ``RandomRoutingFactoryConfig`` (Pydantic shim) and rebuilds a
        # fresh dataclass before handing it to the backend. Equal
        # field-for-field; not the same object.
        assert rr_backend._config == config
        assert rr_backend._config.strong_probability == 0.7

    def test_rng_passed_through(self):
        """Pre-built RNG is converted to rng_seed and used via factory path.

        The deprecated rng parameter is converted to an rng_seed so the
        factory path (with stats processors) is used instead of the old
        direct backend construction path.
        """
        rng = random.Random(123)
        switchyard = SwitchyardRecipes.random_routing_recipe(
            _openai_config(enable_stats=False), rng=rng,
        )
        # Just verify the recipe still works with the deprecated rng parameter.
        # The actual routing is tested in the processor/factory tests.
        backends = [
            c for c in switchyard.iter_components()
            if isinstance(c, RandomRoutingLLMBackend)
        ]
        assert len(backends) == 1

    def test_preset_forwarded_to_backend(self):
        """Preset name reaches the backend so ``_server_config`` records it.

        ``preset`` is a config field now (unified from the previous
        recipe-kwarg). Guards the wiring between the CLI / config
        constructor and the backend's ``self._preset`` for
        ``get_routing_stats`` to emit.
        """
        config = _openai_config(enable_stats=False).model_copy(update={"preset": "opus_47_minimax"})
        switchyard = SwitchyardRecipes.random_routing_recipe(config)
        rr_backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, RandomRoutingLLMBackend)
        )
        assert rr_backend._preset == "opus_47_minimax"

    def test_preset_defaults_to_none(self):
        """No ``preset`` on config → backend records ``None``."""
        switchyard = SwitchyardRecipes.random_routing_recipe(_openai_config(enable_stats=False))
        rr_backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, RandomRoutingLLMBackend)
        )
        assert rr_backend._preset is None

    def test_extra_processors_are_wired(self):
        request_processor = _NoopRequestProcessor()
        response_processor = _NoopResponseProcessor()
        switchyard = SwitchyardRecipes.random_routing_recipe(
            _openai_config(),
            extra_request_processors=[request_processor],
            extra_response_processors=[response_processor],
        )

        components = list(switchyard.iter_components())
        assert request_processor in components
        assert response_processor in components

    def test_pre_routing_processors_run_before_router(self):
        from switchyard.lib.processors.random_routing_request_processor import (
            RandomRoutingRequestProcessor,
        )
        from switchyard.lib.processors.stats_request_processor import (
            StatsRequestProcessor,
        )

        request_processor = _NoopRequestProcessor()
        switchyard = SwitchyardRecipes.random_routing_recipe(
            _openai_config(),
            pre_routing_request_processors=[request_processor],
        )

        components = list(switchyard.iter_components())
        stats_index = next(
            index
            for index, component in enumerate(components)
            if isinstance(component, StatsRequestProcessor)
        )
        pre_routing_index = components.index(request_processor)
        router_index = next(
            index
            for index, component in enumerate(components)
            if isinstance(component, RandomRoutingRequestProcessor)
        )

        assert stats_index < pre_routing_index < router_index

    def test_uses_supplied_stats_accumulator(self):
        from switchyard.lib.backends.stats_llm_backend import StatsLLMBackend
        from switchyard.lib.processors.stats_response_processor_accumulator import (
            StatsResponseProcessor,
        )

        stats = StatsAccumulator()
        switchyard = SwitchyardRecipes.random_routing_recipe(
            _openai_config(),
            stats_accumulator=stats,
        )

        backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, StatsLLMBackend)
        )
        response_processor = next(
            c for c in switchyard.iter_components()
            if isinstance(c, StatsResponseProcessor)
        )

        assert backend._accumulator is stats
        assert response_processor._accumulator is stats

    def test_backend_tier_recipe_builds_single_tier_chain(self):
        from switchyard.lib.backends.openai_llm_backend import OpenAILLMBackend
        from switchyard.lib.backends.stats_llm_backend import StatsLLMBackend
        from switchyard.lib.processors.stats_response_processor_accumulator import (
            StatsResponseProcessor,
        )

        stats = StatsAccumulator()
        switchyard = SwitchyardRecipes.backend_tier_recipe(
            BackendTier(
                model="single-m",
                backend_format=BackendFormat.OPENAI,
                api_key="sk-test",
                base_url="https://example.invalid/v1",
            ),
            stats_accumulator=stats,
        )

        backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, StatsLLMBackend)
        )
        response_processor = next(
            c for c in switchyard.iter_components()
            if isinstance(c, StatsResponseProcessor)
        )

        assert isinstance(backend._inner, OpenAILLMBackend)
        assert backend._accumulator is stats
        assert response_processor._accumulator is stats


# ---------------------------------------------------------------------------
# Validation passthrough (all validation lives on the config dataclass)
# ---------------------------------------------------------------------------


class TestRecipeValidation:
    def test_invalid_probability_rejected_at_config_construction(self):
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            _openai_config(strong_probability=1.5)

    def test_empty_model_rejected_at_config_construction(self):
        # BackendTier itself allows empty model (it's a generic tier config),
        # but RandomRoutingConfig rejects it via field validator.
        with pytest.raises(ValidationError, match="non-empty"):
            RandomRoutingConfig(
                strong=BackendTier(model=""),
                weak=BackendTier(model="w"),
            )


# ---------------------------------------------------------------------------
# End-to-end smoke test
# ---------------------------------------------------------------------------


class TestRecipeEndToEnd:
    async def test_fifty_requests_hit_both_tiers(self):
        """Fire 50 requests; both tier model names should land in acompletion."""
        config = _openai_config(
            strong_model="strong-m", weak_model="weak-m",
            strong_probability=0.5,
            enable_stats=False,
        )
        switchyard = SwitchyardRecipes.random_routing_recipe(
            config, rng=random.Random(42),
        )
        rr_backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, RandomRoutingLLMBackend)
        )

        # Patch each tier's inner OpenAI client.  Two independent tiers
        # → two independent client instances (no shared-client magic in
        # the config-driven recipe).
        strong_client = rr_backend._strong_backend._client  # type: ignore[attr-defined]
        weak_client = rr_backend._weak_backend._client  # type: ignore[attr-defined]

        async def _fake_acompletion(**kwargs):
            return _make_completion(model=kwargs["model"])

        with patch.object(
            strong_client, "acompletion",
            new=AsyncMock(side_effect=_fake_acompletion),
        ) as mock_strong, patch.object(
            weak_client, "acompletion",
            new=AsyncMock(side_effect=_fake_acompletion),
        ) as mock_weak:
            for _ in range(50):
                request = OpenAIChatRequest({
                    "model": "client-sent",
                    "messages": [{"role": "user", "content": "hi"}],
                })  # type: ignore[arg-type]
                await switchyard.call(request)

        strong_models = [
            call.kwargs["model"] for call in mock_strong.call_args_list
        ]
        weak_models = [
            call.kwargs["model"] for call in mock_weak.call_args_list
        ]
        # Each tier's client must have only ever seen its own model.
        assert set(strong_models) <= {"strong-m"}
        assert set(weak_models) <= {"weak-m"}
        # Both tiers must have been used at least once at p=0.5 with seed=42.
        assert len(strong_models) > 0
        assert len(weak_models) > 0
        counts = Counter(strong_models + weak_models)
        assert sum(counts.values()) == 50
