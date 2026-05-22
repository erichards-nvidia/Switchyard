# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit + integration tests for the outcome counters."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from switchyard.lib.backends.health_poller import HealthPoller
from switchyard.lib.config.latency_service_backend_config import (
    LatencyServiceBackendConfig,
    LatencyServiceEndpoint,
)
from switchyard.lib.endpoints import outcome_metrics
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.recipes import SwitchyardRecipes
from switchyard.server.switchyard_app import build_switchyard_app
from switchyard_rust.core import ChatRequest


@pytest.fixture(autouse=True)
def _reset_counters():
    outcome_metrics._reset_for_tests()
    yield
    outcome_metrics._reset_for_tests()


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


class TestClassify:
    @pytest.mark.parametrize("code", [200, 201, 204, 299])
    def test_2xx_is_success(self, code: int) -> None:
        assert outcome_metrics.classify(code) == "success"

    @pytest.mark.parametrize("code", [429, 500, 504])
    def test_spec_codes_are_retryable_error(self, code: int) -> None:
        """Exactly the codes the success criterion lists count as retryable."""
        assert outcome_metrics.classify(code) == "retryable_error"

    @pytest.mark.parametrize("code", [400, 401, 403, 404, 422, 502, 503])
    def test_other_codes_are_other_error(self, code: int) -> None:
        """Bad-payload / bad-key / non-spec 5xx fall outside the criterion."""
        assert outcome_metrics.classify(code) == "other_error"


# ---------------------------------------------------------------------------
# Render shape
# ---------------------------------------------------------------------------


class TestRender:
    def test_render_initial_state_is_all_zero(self) -> None:
        out = "\n".join(outcome_metrics.render_lines())
        assert 'switchyard_client_responses_total{outcome="success"} 0' in out
        assert 'switchyard_client_responses_total{outcome="retryable_error"} 0' in out
        assert 'switchyard_client_responses_total{outcome="other_error"} 0' in out
        assert 'switchyard_upstream_attempts_total{outcome="success"} 0' in out
        assert "switchyard_router_retry_recovered_total 0" in out

    def test_render_includes_help_and_type_lines(self) -> None:
        """Prometheus exposition needs HELP+TYPE before each metric family."""
        out = "\n".join(outcome_metrics.render_lines())
        for metric in (
            "switchyard_client_responses_total",
            "switchyard_upstream_attempts_total",
            "switchyard_router_retry_recovered_total",
        ):
            assert f"# HELP {metric}" in out
            assert f"# TYPE {metric}" in out

    def test_render_reflects_recorded_state(self) -> None:
        outcome_metrics.record_client_response(200)
        outcome_metrics.record_client_response(429)
        outcome_metrics.record_client_response(401)
        outcome_metrics.record_upstream_attempt(500)
        outcome_metrics.record_upstream_attempt(None)
        outcome_metrics.record_retry_recovered()

        out = "\n".join(outcome_metrics.render_lines())
        assert 'switchyard_client_responses_total{outcome="success"} 1' in out
        assert 'switchyard_client_responses_total{outcome="retryable_error"} 1' in out
        assert 'switchyard_client_responses_total{outcome="other_error"} 1' in out
        assert 'switchyard_upstream_attempts_total{outcome="retryable_error"} 2' in out
        assert "switchyard_router_retry_recovered_total 1" in out


# ---------------------------------------------------------------------------
# Latency-service backend wiring
# ---------------------------------------------------------------------------


def _config(*models: str) -> LatencyServiceBackendConfig:
    return LatencyServiceBackendConfig(
        latency_service_url="http://latency.test:8080",
        endpoints=[
            LatencyServiceEndpoint(
                model=model,
                base_url=f"http://llm-{model}.test/v1",
                api_key="test-key",
            )
            for model in models
        ],
        max_retries=2,
    )


def _build_backend(config: LatencyServiceBackendConfig):
    from switchyard.lib.backends.latency_service_llm_backend import (
        LatencyServiceLLMBackend,
    )

    with patch(
        "switchyard.lib.backends.latency_service_llm_backend.OpenAILLMClient",
    ) as mock_cls:
        mock_cls.side_effect = lambda **kw: MagicMock(name=f"client-{kw.get('base_url')}")
        with patch.object(HealthPoller, "start"):
            return LatencyServiceLLMBackend(config)


def _make_completion() -> ChatCompletion:
    return ChatCompletion(
        id="cmpl-test",
        object="chat.completion",
        created=1700000000,
        model="any",
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content="ok"),
                finish_reason="stop",
            )
        ],
    )


def _api_status_error(status_code: int) -> openai.APIStatusError:
    """Build a synthetic APIStatusError carrying the given status code.

    Mirrors what ``OpenAILLMClient.acompletion`` raises when the upstream
    HTTP call returns a non-2xx response.
    """
    import httpx

    response = httpx.Response(
        status_code,
        request=httpx.Request("POST", "http://llm.test/v1/chat/completions"),
        json={"error": {"message": "synthetic"}},
    )
    return openai.APIStatusError(
        "synthetic", response=response, body={"error": "synthetic"}
    )


class TestBackendCounters:
    async def test_success_records_one_attempt_success(self) -> None:
        backend = _build_backend(_config("model-A"))
        backend._clients["model-A"].acompletion = AsyncMock(
            return_value=_make_completion()
        )

        await backend.call(ProxyContext(), ChatRequest.openai_chat({
            "model": "model-A",
            "messages": [{"role": "user", "content": "hi"}],
        }))

        out = "\n".join(outcome_metrics.render_lines())
        assert 'switchyard_upstream_attempts_total{outcome="success"} 1' in out
        assert 'switchyard_upstream_attempts_total{outcome="retryable_error"} 0' in out
        assert "switchyard_router_retry_recovered_total 0" in out

    async def test_429_then_success_increments_recovered(self) -> None:
        """First attempt 429, retry succeeds — the steering signal we care about."""
        backend = _build_backend(_config("model-A", "model-B"))
        backend._clients["model-A"].acompletion = AsyncMock(
            side_effect=_api_status_error(429),
        )
        backend._clients["model-B"].acompletion = AsyncMock(
            return_value=_make_completion(),
        )

        await backend.call(ProxyContext(), ChatRequest.openai_chat({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
        }))

        out = "\n".join(outcome_metrics.render_lines())
        assert 'switchyard_upstream_attempts_total{outcome="retryable_error"} 1' in out
        assert 'switchyard_upstream_attempts_total{outcome="success"} 1' in out
        assert "switchyard_router_retry_recovered_total 1" in out

    async def test_401_does_not_count_as_retryable(self) -> None:
        """A 401 (bad key) is ``other_error`` — the spec excludes it."""
        backend = _build_backend(_config("model-A"))
        backend._clients["model-A"].acompletion = AsyncMock(
            side_effect=_api_status_error(401),
        )

        import pytest as _pytest
        with _pytest.raises(openai.APIStatusError):
            await backend.call(ProxyContext(), ChatRequest.openai_chat({
                "model": "x",
                "messages": [{"role": "user", "content": "hi"}],
            }))

        out = "\n".join(outcome_metrics.render_lines())
        # 3 attempts (1 + max_retries=2), all 401 → all other_error.
        assert 'switchyard_upstream_attempts_total{outcome="other_error"} 3' in out
        assert 'switchyard_upstream_attempts_total{outcome="retryable_error"} 0' in out
        assert "switchyard_router_retry_recovered_total 0" in out

    async def test_network_error_counts_as_retryable(self) -> None:
        """Non-HTTP exceptions (network, pre-status timeout) map to retryable_error."""
        backend = _build_backend(_config("model-A"))
        backend._clients["model-A"].acompletion = AsyncMock(
            side_effect=RuntimeError("connection refused"),
        )

        import pytest as _pytest
        with _pytest.raises(RuntimeError):
            await backend.call(ProxyContext(), ChatRequest.openai_chat({
                "model": "x",
                "messages": [{"role": "user", "content": "hi"}],
            }))

        out = "\n".join(outcome_metrics.render_lines())
        assert 'switchyard_upstream_attempts_total{outcome="retryable_error"} 3' in out


# ---------------------------------------------------------------------------
# FastAPI middleware — client-side counter
# ---------------------------------------------------------------------------


class TestClientResponseMiddleware:
    def test_successful_chat_completion_counts_as_success(self) -> None:
        with patch(
            "switchyard.lib.backends.latency_service_llm_backend.OpenAILLMClient",
        ) as mock_cls:
            mock_cls.side_effect = lambda **kw: MagicMock(name=f"client-{kw.get('base_url')}")
            with patch.object(HealthPoller, "start"), patch.object(HealthPoller, "stop"):
                switchyard = SwitchyardRecipes.latency_service_recipe(
                    latency_service_url="http://latency.test:8080",
                    endpoints=[
                        LatencyServiceEndpoint(
                            model="model-A",
                            api_key="test-key",
                            base_url="http://llm.test/v1",
                        ),
                    ],
                )
                backend = next(
                    component for component in switchyard.iter_components()
                    if hasattr(component, "_clients")
                )
                backend._clients["model-A"].acompletion = AsyncMock(
                    return_value=_make_completion(),
                )

                app = build_switchyard_app(switchyard)
                with TestClient(app, raise_server_exceptions=False) as client:
                    response = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "model-A",
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
                    assert response.status_code == 200
                    metrics = client.get("/metrics").text

        assert 'switchyard_client_responses_total{outcome="success"} 1' in metrics
        assert 'switchyard_client_responses_total{outcome="retryable_error"} 0' in metrics

    def test_metrics_route_is_not_counted_as_client_response(self) -> None:
        """Only the LLM routes feed the client outcome counter. Otherwise a
        scraper polling /metrics every 10s would inflate the success count."""
        with patch(
            "switchyard.lib.backends.latency_service_llm_backend.OpenAILLMClient",
        ) as mock_cls:
            mock_cls.side_effect = lambda **kw: MagicMock(name=f"client-{kw.get('base_url')}")
            with patch.object(HealthPoller, "start"), patch.object(HealthPoller, "stop"):
                switchyard = SwitchyardRecipes.latency_service_recipe(
                    latency_service_url="http://latency.test:8080",
                    endpoints=[
                        LatencyServiceEndpoint(
                            model="model-A",
                            api_key="test-key",
                            base_url="http://llm.test/v1",
                        ),
                    ],
                )
                app = build_switchyard_app(switchyard)
                with TestClient(app, raise_server_exceptions=False) as client:
                    for _ in range(5):
                        client.get("/metrics")
                        client.get("/health")
                        client.get("/v1/models")
                    metrics = client.get("/metrics").text

        assert 'switchyard_client_responses_total{outcome="success"} 0' in metrics
