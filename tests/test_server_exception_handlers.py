"""Tests for global exception handlers in server.py (AIREDT-370)."""

import asyncio

import httpx
import openai
import pytest
from fastapi import FastAPI

from nemo_switchyard.server.server import _build_error_response, _register_exception_handlers


# ---------------------------------------------------------------------------
# Test app fixture
# ---------------------------------------------------------------------------


def _make_app() -> FastAPI:
    """Create a minimal FastAPI app with the exception handlers registered and
    a single route that raises whatever exception is stored in app.state."""
    app = FastAPI()
    _register_exception_handlers(app)

    @app.get("/raise")
    async def raise_exc():
        raise app.state.exc

    return app


@pytest.fixture
def app():
    return _make_app()


@pytest.fixture
def client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _get(client, app, exc) -> httpx.Response:
    app.state.exc = exc
    return await client.get("/raise")


# ---------------------------------------------------------------------------
# _build_error_response unit tests (pure, no HTTP)
# ---------------------------------------------------------------------------


class TestBuildErrorResponse:
    def test_basic_fields(self):
        resp = _build_error_response(400, "bad input", "invalid_request_error", "ValueError")
        assert resp.status_code == 400
        body = resp.body
        import json
        data = json.loads(body)
        assert data["error"]["message"] == "bad input"
        assert data["error"]["type"] == "invalid_request_error"
        assert data["error"]["code"] == "ValueError"

    def test_upstream_body_forwarded(self):
        upstream = {"error": {"message": "upstream error", "type": "auth_error"}}
        resp = _build_error_response(401, "ignored", "ignored", "ignored", upstream_body=upstream)
        import json
        data = json.loads(resp.body)
        assert data == upstream
        assert resp.status_code == 401

    def test_upstream_body_without_error_key_not_forwarded(self):
        upstream = {"detail": "something"}
        resp = _build_error_response(500, "internal", "server_error", "Error", upstream_body=upstream)
        import json
        data = json.loads(resp.body)
        assert "error" in data
        assert data["error"]["message"] == "internal"


# ---------------------------------------------------------------------------
# Exception handler integration tests
# ---------------------------------------------------------------------------


class TestExceptionHandlers:
    async def test_timeout_error_returns_504(self, client, app):
        resp = await _get(client, app, openai.APITimeoutError(request=httpx.Request("GET", "http://x")))
        assert resp.status_code == 504
        assert resp.json()["error"]["type"] == "timeout_error"

    async def test_connection_error_returns_502(self, client, app):
        resp = await _get(
            client, app,
            openai.APIConnectionError(message="conn refused", request=httpx.Request("GET", "http://x")),
        )
        assert resp.status_code == 502
        assert resp.json()["error"]["type"] == "connection_error"

    async def test_authentication_error_returns_401(self, client, app):
        dummy_req = httpx.Request("POST", "http://backend/v1/chat")
        raw = httpx.Response(401, json={"error": {"message": "bad key"}}, request=dummy_req)
        exc = openai.AuthenticationError(
            message="bad key",
            response=raw,
            body={"error": {"message": "bad key"}},
        )
        resp = await _get(client, app, exc)
        assert resp.status_code == 401

    async def test_rate_limit_error_returns_429(self, client, app):
        dummy_req = httpx.Request("POST", "http://backend/v1/chat")
        raw = httpx.Response(429, json={"error": {"message": "rate limited"}}, request=dummy_req)
        exc = openai.RateLimitError(
            message="rate limited",
            response=raw,
            body={"error": {"message": "rate limited"}},
        )
        resp = await _get(client, app, exc)
        assert resp.status_code == 429

    async def test_api_status_error_forwards_upstream_body(self, client, app):
        upstream = {"error": {"message": "upstream detail", "type": "rate_limit_exceeded"}}
        dummy_req = httpx.Request("POST", "http://backend/v1/chat")
        raw = httpx.Response(429, json=upstream, request=dummy_req)
        exc = openai.RateLimitError(message="rate limited", response=raw, body=upstream)
        resp = await _get(client, app, exc)
        assert resp.json()["error"]["message"] == "upstream detail"

    async def test_base_api_error_returns_500(self, client, app):
        exc = openai.APIError(
            message="generic api error",
            request=httpx.Request("GET", "http://x"),
            body=None,
        )
        resp = await _get(client, app, exc)
        assert resp.status_code == 500

    async def test_asyncio_timeout_returns_504(self, client, app):
        resp = await _get(client, app, asyncio.TimeoutError())
        assert resp.status_code == 504
        assert resp.json()["error"]["type"] == "timeout_error"

    async def test_value_error_returns_400(self, client, app):
        resp = await _get(client, app, ValueError("missing model field"))
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert "missing model field" in resp.json()["error"]["message"]

    async def test_generic_exception_returns_500(self, client, app):
        resp = await _get(client, app, RuntimeError("unexpected"))
        assert resp.status_code == 500
        assert "unexpected" in resp.json()["error"]["message"]

    async def test_exception_with_status_code_attr(self, client, app):
        class CustomError(Exception):
            status_code = 503

        resp = await _get(client, app, CustomError("service unavailable"))
        assert resp.status_code == 503

    async def test_response_body_is_json(self, client, app):
        resp = await _get(client, app, ValueError("bad"))
        assert resp.headers["content-type"].startswith("application/json")
