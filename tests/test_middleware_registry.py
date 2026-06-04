# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for MiddlewareRegistry model-based HTTP dispatch."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from switchyard.lib.endpoints.anthropic_messages_endpoint import (
    AnthropicMessagesEndpoint,
)
from switchyard.lib.endpoints.openai_chat_endpoint import OpenAIChatEndpoint
from switchyard.lib.endpoints.responses_endpoint import ResponsesEndpoint
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.switchyard import Switchyard
from switchyard.server.switchyard_app import build_switchyard_app


def _make_chain(name: str = "chain") -> MagicMock:
    chain = MagicMock(spec=Switchyard)
    chain.call = AsyncMock(return_value={"chain": name})
    chain.iter_components.return_value = [MagicMock(name=f"{name}-component")]
    return chain


def _make_app(registry: MiddlewareRegistry) -> TestClient:
    app = FastAPI()
    app.state.switchyard = registry
    OpenAIChatEndpoint().register(app)
    AnthropicMessagesEndpoint().register(app)
    ResponsesEndpoint().register(app)
    return TestClient(app, raise_server_exceptions=False)


class TestMiddlewareRegistry:
    def test_lookup_returns_registered_chain(self) -> None:
        chain = _make_chain("specific")
        registry = MiddlewareRegistry()
        registry.register("gpt-4o", chain)

        assert registry.lookup_switchyard("gpt-4o") is chain

    def test_lookup_raises_key_error_for_unknown_model(self) -> None:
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

    def test_registered_models_preserves_registration_order(self) -> None:
        registry = MiddlewareRegistry()
        registry.register("first", _make_chain("first"))
        registry.register("second", _make_chain("second"))

        assert registry.registered_models() == ["first", "second"]

    def test_state_key_matches_switchyard(self) -> None:
        assert MiddlewareRegistry.state_key == Switchyard.state_key == "switchyard"

    def test_iter_components_deduplicates_shared_instances(self) -> None:
        shared = MagicMock(name="shared")
        unique_a = MagicMock(name="unique-a")
        unique_b = MagicMock(name="unique-b")
        first = MagicMock(spec=Switchyard)
        first.iter_components.return_value = [shared, unique_a]
        second = MagicMock(spec=Switchyard)
        second.iter_components.return_value = [shared, unique_b]
        registry = MiddlewareRegistry()
        registry.register("first", first)
        registry.register("second", second)

        components = registry.iter_components()

        assert components.count(shared) == 1
        assert unique_a in components
        assert unique_b in components
        assert len(components) == 3


def test_build_switchyard_app_accepts_registry() -> None:
    registry = MiddlewareRegistry()
    app = build_switchyard_app(registry)

    assert app.state.switchyard is registry


def test_models_endpoint_lists_registered_models() -> None:
    registry = MiddlewareRegistry()
    registry.register(
        "switchyard-default-random-12345678",
        _make_chain("random"),
        metadata={
            "display_name": "Switchyard random routing",
            "description": "Random routes strong and weak.",
            "switchyard": {
                "recipe": "random_routing",
                "strong_model": "strong/model",
                "weak_model": "weak/model",
                "strong_probability": 0.5,
            },
        },
    )
    registry.register("strong/model", _make_chain("strong"))

    with TestClient(build_switchyard_app(registry), raise_server_exceptions=False) as client:
        response = client.get("/v1/models?limit=1000")

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["has_more"] is False
    assert [item["id"] for item in body["data"]] == [
        "switchyard-default-random-12345678",
        "strong/model",
    ]
    assert body["data"][0]["display_name"] == "Switchyard random routing"
    assert body["data"][0]["description"] == "Random routes strong and weak."
    assert body["data"][0]["switchyard"]["recipe"] == "random_routing"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"model": "registered", "messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/messages", {"model": "registered", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/responses", {"model": "registered", "input": "hi"}),
    ],
)
def test_http_dispatch_uses_registered_chain(path: str, body: dict[str, object]) -> None:
    registered = _make_chain("registered")
    registry = MiddlewareRegistry()
    registry.register("registered", registered)

    with _make_app(registry) as client:
        response = client.post(path, json=body)

    assert response.status_code == 200
    assert response.json() == {"chain": "registered"}
    registered.call.assert_awaited_once()


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"model": "unknown", "messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/messages", {"model": "unknown", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/responses", {"model": "unknown", "input": "hi"}),
    ],
)
def test_http_dispatch_returns_404_for_unknown_model(
    path: str, body: dict[str, object],
) -> None:
    registered = _make_chain("registered")
    registry = MiddlewareRegistry()
    registry.register("registered", registered)

    with _make_app(registry) as client:
        response = client.post(path, json=body)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
    registered.call.assert_not_awaited()


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"model": "missing", "messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/messages", {"model": "missing", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/responses", {"model": "missing", "input": "hi"}),
    ],
)
def test_http_dispatch_returns_404_without_default(path: str, body: dict[str, object]) -> None:
    registry = MiddlewareRegistry()

    with _make_app(registry) as client:
        response = client.post(path, json=body)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
