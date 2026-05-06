# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for MiddlewareRegistry model-based HTTP dispatch."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from switchyard.lib.endpoints.anthropic_messages_endpoint import (
    SwitchyardV2AnthropicMessagesEndpoint,
)
from switchyard.lib.endpoints.openai_chat_endpoint import SwitchyardV2OpenAIChatEndpoint
from switchyard.lib.endpoints.responses_endpoint import SwitchyardV2ResponsesEndpoint
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.switchyard import SwitchyardV2
from switchyard.server.switchyard_v2_app import build_switchyard_v2_app


def _make_chain(name: str = "chain") -> MagicMock:
    chain = MagicMock(spec=SwitchyardV2)
    chain.call = AsyncMock(return_value={"chain": name})
    chain.iter_components.return_value = [MagicMock(name=f"{name}-component")]
    return chain


def _make_app(registry: MiddlewareRegistry) -> TestClient:
    app = FastAPI()
    app.state.switchyard_v2 = registry
    SwitchyardV2OpenAIChatEndpoint().register(app)
    SwitchyardV2AnthropicMessagesEndpoint().register(app)
    SwitchyardV2ResponsesEndpoint().register(app)
    return TestClient(app, raise_server_exceptions=False)


class TestMiddlewareRegistry:
    def test_lookup_returns_registered_chain(self) -> None:
        chain = _make_chain("specific")
        registry = MiddlewareRegistry()
        registry.register("gpt-4o", chain)

        assert registry.lookup_switchyard("gpt-4o") is chain

    def test_lookup_falls_back_to_default(self) -> None:
        default = _make_chain("default")
        registry = MiddlewareRegistry()
        registry.set_default(default)

        assert registry.lookup_switchyard("unknown-model") is default

    def test_lookup_raises_key_error_without_default(self) -> None:
        registry = MiddlewareRegistry()
        registry.register("gpt-4o", _make_chain())

        with pytest.raises(KeyError):
            registry.lookup_switchyard("not-registered")

    def test_register_overwrites_existing_key(self) -> None:
        first = _make_chain("first")
        second = _make_chain("second")
        registry = MiddlewareRegistry()
        registry.register("m", first)
        registry.register("m", second)

        assert registry.lookup_switchyard("m") is second

    def test_registered_model_takes_priority_over_default(self) -> None:
        specific = _make_chain("specific")
        default = _make_chain("default")
        registry = MiddlewareRegistry()
        registry.set_default(default)
        registry.register("gpt-4o", specific)

        assert registry.lookup_switchyard("gpt-4o") is specific

    def test_state_key_matches_switchyard_v2(self) -> None:
        assert MiddlewareRegistry.state_key == SwitchyardV2.state_key == "switchyard_v2"

    def test_iter_components_deduplicates_shared_instances(self) -> None:
        shared = MagicMock(name="shared")
        unique_a = MagicMock(name="unique-a")
        unique_b = MagicMock(name="unique-b")
        default = MagicMock(spec=SwitchyardV2)
        default.iter_components.return_value = [shared, unique_a]
        specific = MagicMock(spec=SwitchyardV2)
        specific.iter_components.return_value = [shared, unique_b]
        registry = MiddlewareRegistry()
        registry.set_default(default)
        registry.register("m", specific)

        components = registry.iter_components()

        assert components.count(shared) == 1
        assert unique_a in components
        assert unique_b in components
        assert len(components) == 3


def test_build_switchyard_v2_app_accepts_registry() -> None:
    registry = MiddlewareRegistry()
    app = build_switchyard_v2_app(registry)

    assert app.state.switchyard_v2 is registry


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"model": "registered", "messages": []}),
        ("/v1/messages", {"model": "registered", "max_tokens": 1, "messages": []}),
        ("/v1/responses", {"model": "registered", "input": "hi"}),
    ],
)
def test_http_dispatch_uses_registered_chain(path: str, body: dict[str, object]) -> None:
    registered = _make_chain("registered")
    default = _make_chain("default")
    registry = MiddlewareRegistry()
    registry.set_default(default)
    registry.register("registered", registered)

    with _make_app(registry) as client:
        response = client.post(path, json=body)

    assert response.status_code == 200
    assert response.json() == {"chain": "registered"}
    registered.call.assert_awaited_once()
    default.call.assert_not_awaited()


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"model": "unknown", "messages": []}),
        ("/v1/messages", {"model": "unknown", "max_tokens": 1, "messages": []}),
        ("/v1/responses", {"model": "unknown", "input": "hi"}),
    ],
)
def test_http_dispatch_falls_back_to_default(path: str, body: dict[str, object]) -> None:
    default = _make_chain("default")
    registry = MiddlewareRegistry()
    registry.set_default(default)

    with _make_app(registry) as client:
        response = client.post(path, json=body)

    assert response.status_code == 200
    assert response.json() == {"chain": "default"}
    default.call.assert_awaited_once()


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"model": "missing", "messages": []}),
        ("/v1/messages", {"model": "missing", "max_tokens": 1, "messages": []}),
        ("/v1/responses", {"model": "missing", "input": "hi"}),
    ],
)
def test_http_dispatch_returns_404_without_default(path: str, body: dict[str, object]) -> None:
    registry = MiddlewareRegistry()

    with _make_app(registry) as client:
        response = client.post(path, json=body)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
