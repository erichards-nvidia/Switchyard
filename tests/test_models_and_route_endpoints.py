"""Tests for the GET /v1/models endpoint."""

from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.server.endpoints.models_endpoint import ModelsEndpoint
from nemo_switchyard.strategy.base import NemoSwitchyardStrategy


class StubStrategy(NemoSwitchyardStrategy):
    """Strategy with no clients and no routing stats."""

    def process(self, ctx: Any, data: Any) -> Any:
        return data

    async def aprocess(self, ctx: Any, data: Any) -> Any:
        return data


class ClientStrategy(NemoSwitchyardStrategy):
    """Strategy that reports client info."""

    def __init__(self, clients: list[dict[str, Any]]) -> None:
        self._clients = clients

    def get_client_info(self) -> list[dict[str, Any]]:
        return self._clients

    def process(self, ctx: Any, data: Any) -> Any:
        return data

    async def aprocess(self, ctx: Any, data: Any) -> Any:
        return data


def _make_app(strategies: list[NemoSwitchyardStrategy]) -> FastAPI:
    """Build a minimal FastAPI app with proxy state for testing."""
    app = FastAPI()
    app.state.proxy = NemoSwitchyard(strategies)
    return app


# -----------------------------------------------------------------------
# GET /v1/models
# -----------------------------------------------------------------------


class TestModelsEndpoint:
    def test_no_strategies(self):
        app = _make_app([])
        ModelsEndpoint().register(app)
        resp = TestClient(app).get("/v1/models")
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "list"
        assert body["data"] == []

    def test_strategy_without_clients(self):
        app = _make_app([StubStrategy()])
        ModelsEndpoint().register(app)
        resp = TestClient(app).get("/v1/models")
        assert resp.json()["data"] == []

    def test_single_client(self):
        client_info = [{"type": "openai", "base_url": "https://api.openai.com/v1", "model": "gpt-4"}]
        app = _make_app([ClientStrategy(client_info)])
        ModelsEndpoint().register(app)
        resp = TestClient(app).get("/v1/models")
        data = resp.json()["data"]
        assert len(data) == 1
        assert data[0]["type"] == "openai"
        assert data[0]["base_url"] == "https://api.openai.com/v1"
        assert data[0]["model"] == "gpt-4"
        assert data[0]["strategy"] == "ClientStrategy"

    def test_multiple_strategies(self):
        s1 = ClientStrategy([{"type": "openai", "base_url": "https://a.com", "model": "m1"}])
        s2 = ClientStrategy([{"type": "anthropic", "base_url": "https://b.com", "model": "m2"}])
        s3 = StubStrategy()
        app = _make_app([s1, s2, s3])
        ModelsEndpoint().register(app)
        data = TestClient(app).get("/v1/models").json()["data"]
        assert len(data) == 2
        assert data[0]["type"] == "openai"
        assert data[1]["type"] == "anthropic"

    def test_strategy_with_multiple_clients(self):
        clients = [
            {"type": "openai", "base_url": "https://a.com", "model": "m1"},
            {"type": "litellm", "base_url": "<default>", "model": "<routed>"},
        ]
        app = _make_app([ClientStrategy(clients)])
        ModelsEndpoint().register(app)
        data = TestClient(app).get("/v1/models").json()["data"]
        assert len(data) == 2


# -----------------------------------------------------------------------
# get_client_info() on base strategy
# -----------------------------------------------------------------------


class TestStrategyGetClientInfo:
    def test_default_returns_none(self):
        s = StubStrategy()
        assert s.get_client_info() is None
