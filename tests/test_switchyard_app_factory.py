# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the FastAPI app factory wiring."""

from __future__ import annotations

from typing import Protocol

from fastapi import FastAPI
from fastapi.testclient import TestClient

from switchyard.lib.endpoints.base import Endpoint
from switchyard.lib.processors.llm_classifier import (
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
    CTX_DETERMINISTIC_TIER_DECISION,
    RouteSignals,
    TierSelectionDecision,
)
from switchyard.lib.backends.deterministic_routing_llm_backend import (
    CTX_DETERMINISTIC_ROUTING_TIER,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.server.switchyard_app import build_switchyard_app


class _RequestWithBody(Protocol):
    body: dict[str, object]


class _RecordingSwitchyard:
    def __init__(self) -> None:
        self.requests: list[_RequestWithBody] = []

    async def call(
        self,
        request: _RequestWithBody,
        *,
        ctx: object | None = None,
    ) -> dict[str, object]:
        self.requests.append(request)
        return {
            "id": "resp-test",
            "object": "response",
            "model": request.body["model"],
            "output": [],
        }


class _MarkerEndpoint(Endpoint):
    def register(self, app: FastAPI) -> None:
        @app.get("/marker")
        async def marker() -> dict[str, str]:
            return {"status": "ok"}


class _EndpointContributor:
    def get_endpoint(self) -> Endpoint:
        return _MarkerEndpoint()


class _SwitchyardWithComponents(_RecordingSwitchyard):
    def iter_components(self) -> list[_EndpointContributor]:
        return [_EndpointContributor()]


class _PreviewableSwitchyard(_RecordingSwitchyard):
    async def preview(
        self,
        request: _RequestWithBody,
        *,
        ctx: ProxyContext | None = None,
    ) -> ProxyContext:
        context = ctx if ctx is not None else ProxyContext()
        context.selected_target = "strong"
        context.selected_model = "provider/strong"
        context.metadata[CTX_DETERMINISTIC_ROUTING_TIER] = "strong"
        context.metadata[CTX_DETERMINISTIC_TIER_DECISION] = TierSelectionDecision(
            tier="strong",
            source="policy_tier",
            reason="unit test preview",
        )
        context.metadata[CTX_DETERMINISTIC_ROUTE_SIGNALS] = RouteSignals(
            task_type="coding",
            complexity="complex",
            reasoning_depth="multi_step",
            tool_planning_required=False,
            precision_requirement="high",
            context_dependency="conversation",
            structured_output_risk="low",
            recommended_tier="complex",
            confidence=0.91,
            reason_code="coding_complex",
            abstain=False,
        )
        return context


def test_app_exposes_switchyard_under_endpoint_state_key() -> None:
    switchyard = _RecordingSwitchyard()

    app = build_switchyard_app(switchyard)  # type: ignore[arg-type]

    assert app.state.switchyard is switchyard
    assert app.state.switchyard is switchyard


def test_responses_endpoint_uses_app_factory_switchyard() -> None:
    switchyard = _RecordingSwitchyard()
    app = build_switchyard_app(switchyard)  # type: ignore[arg-type]

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/responses",
            json={"model": "test-model", "input": "ping"},
        )

    assert response.status_code == 200
    assert response.json()["model"] == "test-model"
    assert len(switchyard.requests) == 1


def test_app_registers_component_contributed_endpoints() -> None:
    app = build_switchyard_app(_SwitchyardWithComponents())  # type: ignore[arg-type]

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/marker")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_routing_preview_endpoint_returns_switchyard_decision_metadata() -> None:
    app = build_switchyard_app(_PreviewableSwitchyard())  # type: ignore[arg-type]

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/routing/preview",
            json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "switchyard.routing_preview"
    assert body["model"] == "smart"
    assert body["selected_target"] == "strong"
    assert body["selected_model"] == "provider/strong"
    assert body["routing_tier"] == "strong"
    assert body["tier_decision"]["source"] == "policy_tier"
    assert body["signals"]["recommended_tier"] == "complex"
