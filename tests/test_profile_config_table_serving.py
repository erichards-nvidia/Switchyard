# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for serving Rust profile configs through the Python FastAPI app."""

from __future__ import annotations

import argparse
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletionChunk

from switchyard import SwitchyardConfig
from switchyard.cli import switchyard_cli
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import LLMBackend
from switchyard.server.switchyard_app import build_switchyard_app
from switchyard_rust.core import (
    ChatRequest,
    ChatRequestType,
    ChatResponse,
    Switchyard,
    SwitchyardTable,
)
from switchyard_rust.translation import TranslationEngine
from tests._chain_test_helpers import _backend_payload, _OpenAICompatStub


class _EchoBackend(LLMBackend):
    """Backend fixture that returns OpenAI chat responses for table endpoints."""

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.OPENAI_CHAT]

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        ctx.selected_model = request.model
        if _request_wants_stream(request):
            return ChatResponse.openai_stream(_openai_stream(str(request.model or "echo-profile")))
        return ChatResponse.openai_completion(
            {
                "id": "chatcmpl-table",
                "object": "chat.completion",
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "table-ok"},
                        "finish_reason": "stop",
                    }
                ],
            }
        )


def _request_wants_stream(request: ChatRequest) -> bool:
    """Return whether the normalized request body asks for streaming."""
    body = request.body
    return isinstance(body, dict) and bool(body.get("stream"))


def _stream_chunk(
    *,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> ChatCompletionChunk:
    """Build a minimal OpenAI streaming chunk accepted by the translators."""
    return ChatCompletionChunk.model_validate({
        "id": "chatcmpl-table-stream",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    })


async def _openai_stream(model: str) -> AsyncIterator[ChatCompletionChunk]:
    """Yield a small complete OpenAI Chat Completions stream."""
    yield _stream_chunk(model=model, delta={"role": "assistant"})
    yield _stream_chunk(model=model, delta={"content": "stream-ok"})
    yield _stream_chunk(model=model, delta={}, finish_reason="stop")


def _build_echo_table() -> SwitchyardTable:
    """Build a table route backed by the echo backend fixture."""
    table = SwitchyardTable()
    table.insert(
        "echo-profile",
        Switchyard(backend=_EchoBackend(), translator=TranslationEngine()),
    )
    return table


def _profile_config_yaml(
    base_url: str = "https://example.invalid/v1",
    *,
    strong_probability: float = 0.3,
) -> str:
    """Return a minimal multi-profile config that builds without provider calls."""
    return f"""
endpoints:
  fake-openai:
    base_url: "{base_url}"
    api_key: "test-key"

targets:
  strong:
    endpoint: fake-openai
    model: "openai/gpt-5.2"
    format: openai

  weak:
    endpoint: fake-openai
    model: "nvidia/nemotron"
    format: openai

profiles:
  direct-strong:
    type: passthrough
    target: strong

  smart-cascade:
    type: random-routing
    strong: strong
    weak: weak
    strong_probability: {strong_probability}
    rng_seed: 42
"""


def test_switchyard_config_binding_builds_table_from_yaml_path(tmp_path: Path) -> None:
    path = tmp_path / "profiles.yaml"
    path.write_text(_profile_config_yaml(), encoding="utf-8")

    config = SwitchyardConfig.from_path(path)
    table = config.build()

    assert "direct-strong" in table
    assert "smart-cascade" in table
    assert table.contains("direct-strong")
    assert len(table) == 2
    assert table.model_entries() == [
        ("direct-strong", "openai/gpt-5.2"),
        ("smart-cascade", "smart-cascade"),
    ]


def test_stats_enabled_table_registers_stats_endpoint(tmp_path: Path) -> None:
    path = tmp_path / "profiles.yaml"
    with _OpenAICompatStub() as upstream:
        path.write_text(
            _profile_config_yaml(upstream.base_url, strong_probability=1.0),
            encoding="utf-8",
        )
        upstream.respond_json(
            _backend_payload(content="stats-ok", model="openai/gpt-5.2")
        )
        table = SwitchyardConfig.from_path(path).build()

        assert table.stats_accumulator() is not None

        with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
            chat_response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "smart-cascade",
                    "messages": [{"role": "user", "content": "ping"}],
                },
            )
            response = client.get("/v1/stats")

    assert chat_response.status_code == 200
    assert response.status_code == 200
    body = response.json()
    assert body["total_requests"] == 1
    assert body["total_tokens"]["total"] == 12
    assert body["models"]["openai/gpt-5.2"]["calls"] == 1
    assert body["models"]["openai/gpt-5.2"]["prompt_tokens"] == 8
    assert body["models"]["openai/gpt-5.2"]["completion_tokens"] == 4


def test_models_endpoint_lists_profiles_from_switchyard_table(tmp_path: Path) -> None:
    path = tmp_path / "profiles.yaml"
    path.write_text(_profile_config_yaml(), encoding="utf-8")
    table = SwitchyardConfig.from_path(str(path)).build()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.get("/v1/models")

    assert response.status_code == 200
    body = response.json()
    assert [entry["id"] for entry in body["data"]] == [
        "direct-strong",
        "smart-cascade",
    ]
    assert body["first_id"] == "direct-strong"
    assert body["last_id"] == "smart-cascade"


def test_table_backed_chat_endpoint_dispatches() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "echo-profile",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["model"] == "echo-profile"
    assert body["choices"][0]["message"]["content"] == "table-ok"


def test_table_backed_chat_endpoint_streams() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "echo-profile",
                "stream": True,
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "stream-ok" in response.text
    assert "data: [DONE]" in response.text


def test_table_backed_anthropic_endpoint_dispatches_and_translates() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/messages",
            json={
                "model": "echo-profile",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["role"] == "assistant"
    assert body["content"][0]["text"] == "table-ok"


def test_table_backed_anthropic_endpoint_streams_and_translates() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/messages",
            json={
                "model": "echo-profile",
                "stream": True,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "event: content_block_delta" in response.text
    assert "stream-ok" in response.text


def test_table_backed_responses_endpoint_dispatches_and_translates() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/responses",
            json={
                "model": "echo-profile",
                "input": "ping",
            },
        )

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["object"] == "response"
    assert body["output"][0]["content"][0]["text"] == "table-ok"


def test_table_backed_responses_endpoint_streams_and_translates() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/responses",
            json={
                "model": "echo-profile",
                "stream": True,
                "input": "ping",
            },
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "response.output_text.delta" in response.text
    assert "stream-ok" in response.text


def test_table_backed_endpoint_returns_model_not_found() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "missing-profile",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_table_backed_anthropic_endpoint_returns_model_not_found() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/messages",
            json={
                "model": "missing-profile",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_table_backed_responses_endpoint_returns_model_not_found() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/responses",
            json={
                "model": "missing-profile",
                "input": "ping",
            },
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_table_backed_endpoint_maps_invalid_model_id_to_bad_request() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "   ",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request_error"


def test_table_backed_endpoint_maps_missing_model_to_bad_request() -> None:
    table = _build_echo_table()

    with TestClient(build_switchyard_app(table), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "ping"}]},
        )

    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "invalid_request_error"
    assert "request model is required" in body["error"]["message"]


def _serve_args(**overrides: object) -> argparse.Namespace:
    """Build the small serve-namespace surface these tests exercise."""
    defaults: dict[str, object] = {
        "config": None,
        "routing_profiles": None,
        "intake_enabled": False,
        "host": "127.0.0.1",
        "port": 4000,
        "reload": False,
        "workers": 1,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_serve_config_cli_builds_switchyard_table(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "profiles.yaml"
    path.write_text(_profile_config_yaml(), encoding="utf-8")
    captured: dict[str, object] = {}
    monkeypatch.delenv("SWITCHYARD_INTAKE_ENABLED", raising=False)

    def fake_build_and_serve(
        args: argparse.Namespace,
        switchyard: object,
        *,
        inbound_default: str = "openai",
        disable_backend_streaming: bool = False,
        extra_endpoints: list[object] | None = None,
    ) -> None:
        """Capture the runtime object without starting uvicorn."""
        captured["args"] = args
        captured["switchyard"] = switchyard
        captured["inbound_default"] = inbound_default
        captured["disable_backend_streaming"] = disable_backend_streaming
        captured["extra_endpoints"] = extra_endpoints

    monkeypatch.setattr(switchyard_cli, "build_and_serve", fake_build_and_serve)
    monkeypatch.setattr(
        switchyard_cli,
        "_resolve_intake_processors",
        lambda _args: pytest.fail("profile config serving must not build intake processors"),
    )

    switchyard_cli._cmd_serve(_serve_args(config=str(path)))

    assert isinstance(captured["switchyard"], SwitchyardTable)
    assert captured["inbound_default"] == "both"


def test_serve_config_cli_rejects_legacy_route_bundle_together() -> None:
    with pytest.raises(SystemExit, match="not both"):
        switchyard_cli._cmd_serve(
            _serve_args(config="profiles.yaml", routing_profiles="routes.yaml"),
        )


def test_serve_config_cli_rejects_intake(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "profiles.yaml"
    path.write_text(_profile_config_yaml(), encoding="utf-8")
    monkeypatch.delenv("SWITCHYARD_INTAKE_ENABLED", raising=False)

    with pytest.raises(SystemExit, match="only supported with legacy"):
        switchyard_cli._cmd_serve(_serve_args(config=str(path), intake_enabled=True))
