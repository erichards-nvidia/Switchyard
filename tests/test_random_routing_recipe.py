# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``SwitchyardRecipes.random_routing_recipe``."""

from __future__ import annotations

import json
import random
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from pydantic import ValidationError

from switchyard.lib.factories.random_routing import (
    BackendFormat,
    LlmTarget,
    RandomRoutingConfig,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.recipes import SwitchyardRecipes
from switchyard.lib.roles import RequestProcessor, ResponseProcessor
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.lib.switchyard import Switchyard
from switchyard_rust.components import MultiLlmBackend, StatsLlmBackend
from switchyard_rust.core import ChatRequest, ChatResponse
from switchyard_rust.translation import TranslationEngine


class _OpenAICompatStub:
    def __init__(self) -> None:
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._requests: list[dict[str, Any]] = []

    def __enter__(self) -> _OpenAICompatStub:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("content-length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                with owner._lock:
                    owner._requests.append({
                        "path": self.path,
                        "authorization": self.headers.get("authorization"),
                        "body": body,
                    })

                response = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body.get("model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "hi"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, _format: str, *args: object) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("stub server is not running")
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    @property
    def requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._requests)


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
        strong=LlmTarget(
            model=strong_model,
            format=BackendFormat.OPENAI,
            api_key=api_key,
            base_url=base_url,
        ),
        weak=LlmTarget(
            model=weak_model,
            format=BackendFormat.OPENAI,
            api_key=api_key,
            base_url=base_url,
        ),
        strong_probability=strong_probability,
        enable_stats=enable_stats,
    fallback_target_on_evict="strong")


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
            if isinstance(c, MultiLlmBackend)
        ]
        assert len(backends) == 1

    def test_default_response_translator(self):
        switchyard = SwitchyardRecipes.random_routing_recipe(
            _openai_config(),
        )
        translators = [
            c for c in switchyard.iter_components()
            if isinstance(c, TranslationEngine)
        ]
        assert len(translators) == 1

    def test_config_propagated_to_backend(self):
        config = _openai_config(
            strong_model="s-123", weak_model="w-456", strong_probability=0.7,
            enable_stats=False,
        )
        switchyard = SwitchyardRecipes.random_routing_recipe(config)
        backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, MultiLlmBackend)
        )
        assert backend.target_ids() == ["strong", "weak"]

        from switchyard.lib.processors.random_routing_request_processor import (
            RandomRoutingRequestProcessor,
        )

        router = next(
            c for c in switchyard.iter_components()
            if isinstance(c, RandomRoutingRequestProcessor)
        )
        assert router.config.strong_probability == 0.7
        assert router.config.strong.model == "s-123"
        assert router.config.weak.model == "w-456"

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
            if isinstance(c, MultiLlmBackend)
        ]
        assert len(backends) == 1

    def test_preset_remains_on_config(self):
        """Preset provenance stays on the factory config."""
        config = _openai_config(enable_stats=False).model_copy(update={"preset": "opus_47_minimax"})
        switchyard = SwitchyardRecipes.random_routing_recipe(config)
        backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, MultiLlmBackend)
        )
        assert backend.target_ids() == ["strong", "weak"]
        assert config.preset == "opus_47_minimax"

    def test_preset_defaults_to_none(self):
        """No ``preset`` on config keeps recipe construction unannotated."""
        config = _openai_config(enable_stats=False)
        switchyard = SwitchyardRecipes.random_routing_recipe(_openai_config(enable_stats=False))
        backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, MultiLlmBackend)
        )
        assert backend.target_ids() == ["strong", "weak"]
        assert config.preset is None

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

    async def test_uses_supplied_stats_accumulator(self):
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
            if isinstance(c, StatsLlmBackend)
        )
        response_processor = next(
            c for c in switchyard.iter_components()
            if isinstance(c, StatsResponseProcessor)
        )

        await backend.accumulator.record_success("model-a")
        assert response_processor.accumulator.snapshot_sync()["total_requests"] == 1

    async def test_llm_target_recipe_builds_single_target_chain(self):
        from switchyard.lib.processors.stats_response_processor_accumulator import (
            StatsResponseProcessor,
        )

        stats = StatsAccumulator()
        switchyard = SwitchyardRecipes.llm_target_recipe(
            LlmTarget(
                model="single-m",
                format=BackendFormat.OPENAI,
                api_key="sk-test",
                base_url="https://example.invalid/v1",
            ),
            stats_accumulator=stats,
        )

        backend = next(
            c for c in switchyard.iter_components()
            if isinstance(c, StatsLlmBackend)
        )
        response_processor = next(
            c for c in switchyard.iter_components()
            if isinstance(c, StatsResponseProcessor)
        )

        assert [item.value for item in backend.supported_request_types] == ["openai_chat"]
        await backend.accumulator.record_success("single-m")
        assert response_processor.accumulator.snapshot_sync()["total_requests"] == 1


# ---------------------------------------------------------------------------
# Validation passthrough (all validation lives on the config dataclass)
# ---------------------------------------------------------------------------


class TestRecipeValidation:
    def test_invalid_probability_rejected_at_config_construction(self):
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            _openai_config(strong_probability=1.5)

    def test_empty_model_rejected_at_config_construction(self):
        with pytest.raises(ValidationError, match="must not be empty"):
            RandomRoutingConfig(
                strong={"model": ""},
                weak={"model": "w"},
            fallback_target_on_evict="strong")


# ---------------------------------------------------------------------------
# End-to-end smoke test
# ---------------------------------------------------------------------------


class TestRecipeEndToEnd:
    async def test_fifty_requests_hit_both_tiers_through_full_chain(self):
        """Fire 50 requests through the full recipe chain; both tiers should call upstream."""
        config = _openai_config(
            strong_model="strong-m", weak_model="weak-m",
            strong_probability=0.5,
            api_key="sk-local",
            enable_stats=False,
        )
        config = config.model_copy(update={"rng_seed": 42})
        with _OpenAICompatStub() as upstream:
            switchyard = SwitchyardRecipes.random_routing_recipe(
                config.model_copy(
                    update={
                        "strong": LlmTarget(
                            id="strong",
                            model="strong-m",
                            format=BackendFormat.OPENAI,
                            api_key="sk-local",
                            base_url=upstream.base_url,
                        ),
                        "weak": LlmTarget(
                            id="weak",
                            model="weak-m",
                            format=BackendFormat.OPENAI,
                            api_key="sk-local",
                            base_url=upstream.base_url,
                        ),
                    },
                ),
            )
            for _ in range(50):
                response = await switchyard.call(
                    ChatRequest.openai_chat({
                        "model": "client-sent",
                        "messages": [{"role": "user", "content": "hi"}],
                    }),
                )
                assert response["choices"][0]["message"]["content"] == "hi"

        bodies = [entry["body"] for entry in upstream.requests]
        paths = [entry["path"] for entry in upstream.requests]
        auth_headers = [entry["authorization"] for entry in upstream.requests]
        selected_models = [body["model"] for body in bodies]

        assert set(paths) == {"/v1/chat/completions"}
        assert set(auth_headers) == {"Bearer sk-local"}
        assert set(selected_models) <= {"strong-m", "weak-m"}
        assert "strong-m" in selected_models
        assert "weak-m" in selected_models
        assert all(body["messages"][0]["content"] == "hi" for body in bodies)
        counts = Counter(selected_models)
        assert sum(counts.values()) == 50
