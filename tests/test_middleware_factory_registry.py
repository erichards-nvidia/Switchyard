# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the :class:`MiddlewareFactory` registry and built-in factories."""

from __future__ import annotations

from typing import Any, ClassVar
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from switchyard.lib.factories.passthrough.factory import (
    PassthroughConfig,
    PassthroughFactory,
)
from switchyard.lib.middleware_bundle import MiddlewareBundle
from switchyard.lib.processors.stats_request_processor import (
    StatsRequestProcessor,
)
from switchyard.lib.processors.stats_response_processor_accumulator import (
    StatsResponseProcessor,
)
from switchyard.lib.recipes import SwitchyardRecipes
from switchyard.lib.registry import (
    BaseMiddlewareFactory,
    MiddlewareFactory,
    clear_switchyards,
    discover,
    lookup,
    lookup_switchyard,
    register,
    register_switchyard,
    registered_models,
    registered_names,
    set_default_switchyard,
    unregister,
    unregister_switchyard,
)
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline

# ---------------------------------------------------------------------------
# Fixture factory used to exercise the registry without polluting the
# globally-registered set across tests.
# ---------------------------------------------------------------------------

class _FixtureConfig(BaseModel):
    label: str = "default"


class _FixtureFactory(BaseMiddlewareFactory[_FixtureConfig]):
    """Pure-middleware fixture — no backend / no translator.

    Inherits ``return None`` defaults for ``build_backend`` /
    ``build_translator`` from :class:`BaseMiddlewareFactory`, modeling
    the NMP IGW path: hosts that own their own backend and only consume
    the pipelines.
    """

    name: ClassVar[str] = "test-fixture"
    config_class: ClassVar[type[BaseModel]] = _FixtureConfig

    def __init__(self) -> None:
        self.request_calls = 0
        self.response_calls = 0

    def validate(self, raw: Any) -> _FixtureConfig:
        if isinstance(raw, _FixtureConfig):
            return raw
        return _FixtureConfig(**(raw or {}))

    def build_request_pipeline(self, config: _FixtureConfig) -> RequestPipeline:  # noqa: ARG002
        self.request_calls += 1
        return RequestPipeline([])

    def build_response_pipeline(self, config: _FixtureConfig) -> ResponsePipeline:  # noqa: ARG002
        self.response_calls += 1
        return ResponsePipeline([])


# ---------------------------------------------------------------------------
# Registry-level tests
# ---------------------------------------------------------------------------

def test_passthrough_factory_auto_registered_on_import() -> None:
    # Importing ``switchyard.foundation.infra`` should pull in the
    # ``factories`` package and register every built-in factory.
    assert "passthrough" in registered_names()


def test_register_then_lookup_round_trips() -> None:
    fixture = _FixtureFactory()
    register(fixture)
    try:
        assert lookup("test-fixture") is fixture
    finally:
        unregister("test-fixture")


def test_register_duplicate_name_raises() -> None:
    register(_FixtureFactory())
    try:
        with pytest.raises(ValueError, match="already registered"):
            register(_FixtureFactory())
    finally:
        unregister("test-fixture")


def test_register_replace_overwrites() -> None:
    first = _FixtureFactory()
    second = _FixtureFactory()
    register(first)
    try:
        register(second, replace=True)
        assert lookup("test-fixture") is second
    finally:
        unregister("test-fixture")


def test_lookup_missing_lists_available_names() -> None:
    with pytest.raises(KeyError) as exc_info:
        lookup("nope-this-does-not-exist")
    assert "passthrough" in str(exc_info.value)


def test_register_rejects_non_factory() -> None:
    class NotAFactory:
        pass

    with pytest.raises(TypeError, match="MiddlewareFactory"):
        register(NotAFactory())  # type: ignore[arg-type]


def test_factory_satisfies_protocol() -> None:
    # ``MiddlewareFactory`` is ``runtime_checkable`` so this is a real
    # structural check, not a typing hint.
    assert isinstance(PassthroughFactory(), MiddlewareFactory)


def test_discover_loads_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    """Discovery follows the ``switchyard.middlewares`` entry-point group.

    The fixture below stands in for ``importlib.metadata.entry_points``
    so the test doesn't depend on a real package being installed.
    """
    fixture = _FixtureFactory()

    class _FakeEntryPoint:
        name = "fixture"
        group = "switchyard.middlewares"

        def load(self) -> object:
            register(fixture)
            return fixture

    def _fake_entry_points(*, group: str) -> list[_FakeEntryPoint]:
        if group == "switchyard.middlewares":
            return [_FakeEntryPoint()]
        return []

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        _fake_entry_points,
    )

    try:
        names = discover()
        assert "test-fixture" in names
        assert "passthrough" in names
        assert lookup("test-fixture") is fixture
    finally:
        unregister("test-fixture")


# ---------------------------------------------------------------------------
# PassthroughFactory behaviour
# ---------------------------------------------------------------------------

def test_passthrough_factory_validate_from_dict() -> None:
    cfg = PassthroughFactory().validate({"enable_stats": False})
    assert isinstance(cfg, PassthroughConfig)
    assert cfg.enable_stats is False


def test_passthrough_factory_validate_passthrough_config_unchanged() -> None:
    cfg = PassthroughConfig(enable_stats=False)
    assert PassthroughFactory().validate(cfg) is cfg


def test_passthrough_factory_validate_rejects_garbage() -> None:
    with pytest.raises(TypeError, match="dict or PassthroughConfig"):
        PassthroughFactory().validate(42)


def test_passthrough_factory_default_is_no_stats() -> None:
    """Default ``enable_stats=False`` keeps stats processors off the chain.

    Config-driven hosts (NMP IGW) typically own their own observability
    and would double-count if switchyard's stats endpoint also fired.
    Factory consumers opt into stats explicitly via ``enable_stats=True``.
    The factory still ships a complete bundle (backend + translator) so
    callers can immediately convert it via ``to_switchyard()``.
    """
    factory = PassthroughFactory()
    cfg = factory.validate({"api_key": "test", "base_url": "https://example.invalid/v1"})
    bundle = MiddlewareBundle.from_factory(factory, cfg)

    assert isinstance(bundle, MiddlewareBundle)
    assert isinstance(bundle.request_pipeline, RequestPipeline)
    assert isinstance(bundle.response_pipeline, ResponsePipeline)
    assert list(bundle.request_pipeline.processors) == []
    assert list(bundle.response_pipeline.processors) == []
    assert bundle.backend is not None
    assert bundle.translator is not None


def test_passthrough_factory_with_stats_enabled_emits_two_processors() -> None:
    factory = PassthroughFactory()
    cfg = factory.validate({
        "api_key": "test",
        "base_url": "https://example.invalid/v1",
        "enable_stats": True,
    })
    bundle = MiddlewareBundle.from_factory(factory, cfg)

    request_types = [type(p) for p in bundle.request_pipeline.processors]
    response_types = [type(p) for p in bundle.response_pipeline.processors]
    assert request_types == [StatsRequestProcessor]
    assert response_types == [StatsResponseProcessor]
    # Passthrough is Rust-native, so stats uses the Rust backend wrapper.
    from switchyard.lib.backends.stats_llm_backend import (
        StatsLlmBackend,
    )

    assert isinstance(bundle.backend, StatsLlmBackend)
    assert bundle.translator is not None


def test_passthrough_factory_igw_path_skips_backend_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling only the pipeline part-builders never instantiates a client.

    Models the NMP IGW use case: the host owns its backend, calls
    ``build_request_pipeline`` / ``build_response_pipeline`` only, and
    must not pay the cost of importing the OpenAI SDK or instantiating
    a client with credentials it doesn't have.
    """
    import switchyard.lib.llm_client as llm_client_module

    constructed: list[Any] = []
    real_init = llm_client_module.OpenAILLMClient.__init__

    def _track(self: Any, *args: Any, **kwargs: Any) -> None:
        constructed.append((args, kwargs))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(llm_client_module.OpenAILLMClient, "__init__", _track)

    factory = PassthroughFactory()
    # No api_key / base_url — the IGW host owns the backend.
    cfg = factory.validate({"enable_stats": True})

    request_pipeline = factory.build_request_pipeline(cfg)
    response_pipeline = factory.build_response_pipeline(cfg)

    assert isinstance(request_pipeline, RequestPipeline)
    assert isinstance(response_pipeline, ResponsePipeline)
    assert constructed == [], (
        "OpenAILLMClient was instantiated on the IGW path; the factory's "
        "pipeline part-builders must not touch the backend"
    )


def test_passthrough_factory_validate_does_not_mutate_input_mapping() -> None:
    factory = PassthroughFactory()
    raw = {
        "tier": {
            "api_key": "sk-test",
            "base_url": "https://example.test/v1",
            "timeout_secs": 2.0,
        },
        "enable_stats": True,
    }

    factory.validate(raw)

    assert raw == {
        "tier": {
            "api_key": "sk-test",
            "base_url": "https://example.test/v1",
            "timeout_secs": 2.0,
        },
        "enable_stats": True,
    }


def test_middleware_bundle_to_switchyard_requires_backend_and_translator() -> None:
    bundle = MiddlewareBundle(
        request_pipeline=RequestPipeline([]),
        response_pipeline=ResponsePipeline([]),
    )
    with pytest.raises(ValueError, match="backend"):
        bundle.to_switchyard()


def test_middleware_bundle_to_switchyard_returns_full_chain() -> None:
    """A fully populated bundle converts to a runnable Switchyard."""
    from switchyard.lib.backends.openai_llm_backend import (
        OpenAiPassthroughBackend,
    )
    from switchyard.lib.switchyard import Switchyard
    from switchyard_rust.translation import TranslationEngine

    backend = OpenAiPassthroughBackend(
        api_key="test",
        base_url="https://example.invalid/v1",
    )
    bundle = MiddlewareBundle(
        request_pipeline=RequestPipeline([]),
        response_pipeline=ResponsePipeline([]),
        backend=backend,
        translator=TranslationEngine(),
    )
    sy = bundle.to_switchyard()
    assert isinstance(sy, Switchyard)


# ---------------------------------------------------------------------------
# Recipe delegates to the factory — single source of truth
# ---------------------------------------------------------------------------

def test_passthrough_recipe_delegates_to_factory_part_builders() -> None:
    """The recipe assembles its bundle via ``MiddlewareBundle.from_factory``.

    Asserts the no-drift contract: if someone re-implements the wiring
    inside ``passthrough_recipe``, the part-builder spies will fall
    short and this test will fail. Each of the four part-builders must
    be invoked exactly once with the same config the recipe constructs.
    """
    from switchyard.lib.factories.passthrough import factory as factory_module

    PF = factory_module.PassthroughFactory
    seen: dict[str, list[PassthroughConfig]] = {
        "request": [], "response": [], "backend": [], "translator": [],
    }

    def _wrap(name: str, real: Any) -> Any:
        def _spy(self: Any, config: PassthroughConfig) -> Any:
            seen[name].append(config)
            return real(self, config)
        return _spy

    with patch.object(PF, "build_request_pipeline", _wrap("request", PF.build_request_pipeline)), \
         patch.object(PF, "build_response_pipeline", _wrap("response", PF.build_response_pipeline)), \
         patch.object(PF, "build_backend", _wrap("backend", PF.build_backend)), \
         patch.object(PF, "build_translator", _wrap("translator", PF.build_translator)):
        SwitchyardRecipes.passthrough_recipe(
            api_key="test",
            base_url="https://example.invalid/v1",
            enable_stats=True,
        )

    for name, calls in seen.items():
        assert len(calls) == 1, f"build_{name}_* was called {len(calls)} times, expected 1"
        cfg = calls[0]
        assert cfg.api_key == "test"
        assert cfg.base_url == "https://example.invalid/v1"
        assert cfg.enable_stats is True


# ---------------------------------------------------------------------------
# Existing public API still works
# ---------------------------------------------------------------------------

def test_passthrough_recipe_still_returns_switchyard() -> None:
    """The existing recipe API is unchanged — SWITCH-166 is non-breaking."""
    sy = SwitchyardRecipes.passthrough_recipe(
        api_key="test", base_url="https://example.invalid/v1",
    )
    components = sy.iter_components()
    component_types = [type(c).__name__ for c in components]
    # Same shape as before the refactor.
    assert "StatsRequestProcessor" in component_types
    assert "StatsResponseProcessor" in component_types
    assert "TranslationEngine" in component_types


# ---------------------------------------------------------------------------
# Switchyard registry tests (SWITCH-219)
# ---------------------------------------------------------------------------


def test_register_switchyard_by_model() -> None:
    """Register a Switchyard instance for a model name."""
    clear_switchyards()
    try:
        switchyard = SwitchyardRecipes.passthrough_recipe(
            api_key="test", base_url="https://example.invalid/v1",
        )
        register_switchyard("gpt-4o", switchyard)
        assert lookup_switchyard("gpt-4o") is switchyard
    finally:
        clear_switchyards()


def test_register_switchyard_duplicate_raises() -> None:
    """Registering the same model twice raises ValueError."""
    clear_switchyards()
    try:
        switchyard = SwitchyardRecipes.passthrough_recipe(
            api_key="test", base_url="https://example.invalid/v1",
        )
        register_switchyard("gpt-4o", switchyard)
        with pytest.raises(ValueError, match="already registered"):
            register_switchyard("gpt-4o", switchyard)
    finally:
        clear_switchyards()


def test_lookup_switchyard_with_fallback_to_default() -> None:
    """lookup_switchyard falls back to default if model not found."""
    clear_switchyards()
    try:
        default_switchyard = SwitchyardRecipes.passthrough_recipe(
            api_key="default", base_url="https://example.invalid/v1",
        )
        specific_switchyard = SwitchyardRecipes.passthrough_recipe(
            api_key="specific", base_url="https://example.invalid/v1",
        )
        register_switchyard("gpt-4o", specific_switchyard)
        set_default_switchyard(default_switchyard)

        assert lookup_switchyard("gpt-4o") is specific_switchyard
        assert lookup_switchyard("unknown-model") is default_switchyard
    finally:
        clear_switchyards()


def test_lookup_switchyard_raises_without_default() -> None:
    """lookup_switchyard raises KeyError if model not found and no default."""
    clear_switchyards()
    try:
        switchyard = SwitchyardRecipes.passthrough_recipe(
            api_key="test", base_url="https://example.invalid/v1",
        )
        register_switchyard("gpt-4o", switchyard)
        # Unregistered models raise KeyError, matching lookup() behavior
        with pytest.raises(KeyError, match="No Switchyard registered"):
            lookup_switchyard("claude-opus-4-6")
    finally:
        clear_switchyards()


def test_set_default_switchyard() -> None:
    """set_default_switchyard sets the fallback for unregistered models."""
    clear_switchyards()
    try:
        switchyard = SwitchyardRecipes.passthrough_recipe(
            api_key="test", base_url="https://example.invalid/v1",
        )
        set_default_switchyard(switchyard)
        assert lookup_switchyard("any-model") is switchyard
    finally:
        clear_switchyards()


def test_registered_models_lists_all() -> None:
    """registered_models returns all currently registered model names."""
    clear_switchyards()
    try:
        sy1 = SwitchyardRecipes.passthrough_recipe(
            api_key="test", base_url="https://example.invalid/v1",
        )
        sy2 = SwitchyardRecipes.passthrough_recipe(
            api_key="test", base_url="https://example.invalid/v1",
        )
        register_switchyard("gpt-4o", sy1)
        register_switchyard("claude-opus-4-6", sy2)
        assert sorted(registered_models()) == ["claude-opus-4-6", "gpt-4o"]
    finally:
        clear_switchyards()


def test_unregister_switchyard() -> None:
    """unregister_switchyard removes a registered model."""
    clear_switchyards()
    try:
        switchyard = SwitchyardRecipes.passthrough_recipe(
            api_key="test", base_url="https://example.invalid/v1",
        )
        register_switchyard("gpt-4o", switchyard)
        assert "gpt-4o" in registered_models()
        unregister_switchyard("gpt-4o")
        assert "gpt-4o" not in registered_models()
    finally:
        clear_switchyards()


def test_clear_switchyards() -> None:
    """clear_switchyards removes all registered models and the default."""
    clear_switchyards()
    try:
        sy1 = SwitchyardRecipes.passthrough_recipe(
            api_key="test", base_url="https://example.invalid/v1",
        )
        sy2 = SwitchyardRecipes.passthrough_recipe(
            api_key="test", base_url="https://example.invalid/v1",
        )
        register_switchyard("gpt-4o", sy1)
        set_default_switchyard(sy2)
        assert len(registered_models()) == 1

        clear_switchyards()
        assert len(registered_models()) == 0
        with pytest.raises(KeyError):
            lookup_switchyard("gpt-4o")
    finally:
        clear_switchyards()
