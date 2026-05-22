# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Rust-owned switchyard_rust core bindings."""

from __future__ import annotations

import asyncio

import pytest

from switchyard.lib.chat_response import (
    AnthropicResponseStream,
    ResponsesApiStream,
    ResponseStream,
)
from switchyard_rust import (
    ChatRequest,
    ChatRequestType,
    ChatResponse,
    ChatResponseStream,
    ChatResponseType,
    LLMBackend,
    ProxyContext,
    ProxyMetadata,
    RequestProcessor,
    ResponseProcessor,
    SwitchyardBackendError,
    SwitchyardConfigError,
    SwitchyardDuplicateRegistrationError,
    SwitchyardInvalidIdError,
    SwitchyardModelNotFoundError,
    SwitchyardProcessorError,
    SwitchyardRuntimeError,
    SwitchyardTable,
)
from switchyard_rust.core import Switchyard


def test_openai_chat_request_owns_body_and_exposes_model() -> None:
    body = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
    }

    request = ChatRequest.openai_chat(body)

    assert request.request_type == ChatRequestType.OPENAI_CHAT
    assert request.request_type is ChatRequestType.OPENAI_CHAT
    assert hash(request.request_type) == hash(ChatRequestType.OPENAI_CHAT)
    assert request.request_type.value == "openai_chat"
    assert request.model == "gpt-4o"
    assert request.body == body
    assert request.body is not body

    body["model"] = "mutated-after-construction"
    assert request.model == "gpt-4o"


def test_request_constructors_preserve_wire_format() -> None:
    responses = ChatRequest.openai_responses({"model": "gpt-4o", "input": "hello"})
    anthropic = ChatRequest.anthropic({"model": "claude-sonnet-4.5", "messages": []})

    assert responses.request_type == ChatRequestType.OPENAI_RESPONSES
    assert responses.request_type.value == "openai_responses"
    assert responses.model == "gpt-4o"
    assert anthropic.request_type == ChatRequestType.ANTHROPIC
    assert anthropic.request_type.value == "anthropic"
    assert anthropic.model == "claude-sonnet-4.5"


def test_set_model_mutates_rust_owned_body() -> None:
    request = ChatRequest.openai_chat({"model": "old", "messages": []})

    request.set_model("new")

    assert request.model == "new"
    assert request.to_body() == {"model": "new", "messages": []}


def test_set_model_recovers_malformed_non_object_body() -> None:
    request = ChatRequest.anthropic(["not", "an", "object"])

    request.set_model("claude-sonnet-4.5")

    assert request.model == "claude-sonnet-4.5"
    assert request.body == {"model": "claude-sonnet-4.5"}


def test_replace_body_preserves_request_type() -> None:
    request = ChatRequest.openai_responses({"model": "old", "input": "hello"})

    request.replace_body({"model": "new", "input": "replacement"})

    assert request.request_type == ChatRequestType.OPENAI_RESPONSES
    assert request.request_type.value == "openai_responses"
    assert request.model == "new"
    assert request.body == {"model": "new", "input": "replacement"}


def test_non_json_body_is_rejected() -> None:
    class NonJsonable:
        pass

    with pytest.raises(ValueError):
        ChatRequest.openai_chat(NonJsonable())


def test_openai_completion_response_owns_body() -> None:
    body = {
        "id": "chatcmpl-test",
        "model": "gpt-4o",
        "choices": [{"message": {"role": "assistant", "content": "hello"}}],
    }

    response = ChatResponse.openai_completion(body)

    assert response.response_type == ChatResponseType.OPENAI_COMPLETION
    assert response.response_type is ChatResponseType.OPENAI_COMPLETION
    assert hash(response.response_type) == hash(ChatResponseType.OPENAI_COMPLETION)
    assert response.response_type.value == "openai_completion"
    assert response.body == body
    assert response.body is not body

    body["model"] = "mutated-after-construction"
    assert response.body["model"] == "gpt-4o"


def test_response_constructors_preserve_wire_shape() -> None:
    responses = ChatResponse.openai_responses_completion({
        "id": "resp-test",
        "model": "gpt-4o",
        "output": [],
    })
    anthropic = ChatResponse.anthropic_completion({
        "id": "msg-test",
        "model": "claude-sonnet-4.5",
        "content": [],
    })

    assert responses.response_type == ChatResponseType.OPENAI_RESPONSES_COMPLETION
    assert responses.response_type.value == "openai_responses_completion"
    assert anthropic.response_type == ChatResponseType.ANTHROPIC_COMPLETION
    assert anthropic.response_type.value == "anthropic_completion"


async def test_stream_response_uses_rust_owned_async_stream_and_rejects_body_access() -> None:
    async def source():
        yield {"delta": "hello"}

    response = ChatResponse.openai_stream(source())

    assert response.response_type == ChatResponseType.OPENAI_STREAM
    assert [event async for event in response.stream] == [{"delta": "hello"}]
    with pytest.raises(AttributeError):
        _ = response.body
    with pytest.raises(ValueError):
        response.replace_body({"not": "allowed"})


def test_stream_replace_body_rejects_before_serializing_body() -> None:
    class ExplodingBody:
        def model_dump(self, **kwargs: object) -> object:
            raise RuntimeError("should not serialize streaming replacement")

    response = ChatResponse.openai_stream(object())

    with pytest.raises(ValueError, match="streaming ChatResponse"):
        response.replace_body(ExplodingBody())


async def test_stream_response_supports_taps_maps_and_completion_callbacks() -> None:
    async def source():
        yield {"index": 0}
        yield {"index": 1}

    tapped: list[dict[str, int]] = []
    completed = False

    async def tap(event: dict[str, int]) -> None:
        tapped.append(dict(event))

    async def map_event(event: dict[str, int]) -> dict[str, int]:
        return {"index": event["index"] + 10}

    async def on_complete() -> None:
        nonlocal completed
        completed = True

    response = ChatResponse.openai_stream(source())
    stream = response.stream.tap(tap).map(map_event).on_complete(on_complete)

    assert [event async for event in stream] == [{"index": 10}, {"index": 11}]
    assert tapped == [{"index": 0}, {"index": 1}]
    assert completed is True

    with pytest.raises(RuntimeError, match="already been consumed"):
        _ = [event async for event in stream]


def test_proxy_context_is_rust_owned_with_rust_metadata_mapping() -> None:
    metadata = {"request_id": "client-visible", "nested": {"value": 1}}

    ctx = ProxyContext(metadata=metadata, request_id="rust-request")

    assert ctx.request_id == "rust-request"
    assert isinstance(ctx.metadata, ProxyMetadata)
    assert ctx.metadata is ctx.metadata
    assert ctx.metadata == metadata
    assert ctx.metadata is not metadata

    ctx.metadata["new"] = "value"
    ctx.metadata.setdefault("order", []).append("first")
    ctx.metadata.update({"updated": True})
    ctx.selected_model = "model-a"
    ctx.selected_target = "target-a"
    ctx.inbound_format = ChatRequestType.OPENAI_CHAT
    ctx.backend_call_latency_ms = 42.5

    assert ctx.metadata["new"] == "value"
    assert ctx.metadata["order"] == ["first"]
    assert ctx.metadata.get("missing", "fallback") == "fallback"
    assert ctx.metadata.copy()["updated"] is True
    assert sorted(ctx.metadata.keys()) == ["nested", "new", "order", "request_id", "updated"]
    del ctx.metadata["updated"]
    assert "updated" not in ctx.metadata
    assert ctx.selected_model == "model-a"
    assert ctx.selected_target == "target-a"
    assert ctx.inbound_format == ChatRequestType.OPENAI_CHAT
    assert ctx.backend_call_latency_ms == 42.5

    ctx.backend_call_latency_ms = None
    assert ctx.backend_call_latency_ms is None


def test_provider_stream_adapters_are_rust_chat_response_stream_aliases() -> None:
    assert ResponseStream is ChatResponseStream
    assert ResponsesApiStream is ChatResponseStream
    assert AnthropicResponseStream is ChatResponseStream


def test_role_classes_are_rust_owned_public_exports() -> None:
    from switchyard.lib.roles import LLMBackend as PublicLLMBackend
    from switchyard.lib.roles import RequestProcessor as PublicRequestProcessor
    from switchyard.lib.roles import ResponseProcessor as PublicResponseProcessor

    assert PublicRequestProcessor is RequestProcessor
    assert PublicLLMBackend is LLMBackend
    assert PublicResponseProcessor is ResponseProcessor


async def test_rust_owned_role_classes_keep_subclass_defaults() -> None:
    class Passthrough(RequestProcessor):
        async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
            return request

    processor = Passthrough()
    request = ChatRequest.openai_chat({"model": "gpt-4o", "messages": []})

    await processor.startup()
    assert await processor.process(ProxyContext(), request) is request
    await processor.shutdown()


def test_replace_body_preserves_response_type() -> None:
    response = ChatResponse.anthropic_completion({"model": "old"})

    response.replace_body({"model": "new", "content": []})

    assert response.response_type == ChatResponseType.ANTHROPIC_COMPLETION
    assert response.body == {"model": "new", "content": []}


class _ExplodingTranslator:
    """Translator sentinel proving table execution is host-owned and untranslated."""

    async def translate(
        self,
        ctx: ProxyContext,
        request: ChatRequest,
        response: ChatResponse,
    ) -> object:
        _ = ctx, request, response
        raise AssertionError("SwitchyardTable.call must not invoke per-chain translators")


class _TableRequestProcessor(RequestProcessor):
    """Request processor fixture with lifecycle and metadata hooks."""

    def __init__(
        self,
        events: list[str],
        *,
        model: str | None = None,
        fail_startup: bool = False,
        fail_shutdown: bool = False,
    ) -> None:
        self.events = events
        self.model = model
        self.fail_startup = fail_startup
        self.fail_shutdown = fail_shutdown

    async def startup(self) -> None:
        self.events.append("request.startup")
        if self.fail_startup:
            raise RuntimeError("request startup failed")

    async def shutdown(self) -> None:
        self.events.append("request.shutdown")
        if self.fail_shutdown:
            raise RuntimeError("request shutdown failed")

    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        self.events.append(f"request.process:{request.model}")
        ctx.metadata["request_seen"] = request.model
        if self.model is not None:
            request.set_model(self.model)
        return request


class _TableBackend(LLMBackend):
    """Backend fixture that records lifecycle, context, and final request model."""

    def __init__(
        self,
        events: list[str],
        *,
        fail_startup: bool = False,
        fail_shutdown: bool = False,
        stream: bool = False,
    ) -> None:
        self.events = events
        self.fail_startup = fail_startup
        self.fail_shutdown = fail_shutdown
        self.stream = stream
        self.calls: list[str | None] = []

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.OPENAI_CHAT]

    async def startup(self) -> None:
        self.events.append("backend.startup")
        if self.fail_startup:
            raise RuntimeError("backend startup failed")

    async def shutdown(self) -> None:
        self.events.append("backend.shutdown")
        if self.fail_shutdown:
            raise RuntimeError("backend shutdown failed")

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        self.events.append(f"backend.call:{request.model}")
        self.calls.append(request.model)
        ctx.metadata["backend_seen"] = request.model
        ctx.selected_model = request.model
        if self.stream:
            return ChatResponse.openai_stream(_table_stream())
        return ChatResponse.openai_completion({
            "id": "chatcmpl-table",
            "model": request.model,
            "choices": [{"message": {"role": "assistant", "content": "table"}}],
        })


class _BlockingTableBackend(LLMBackend):
    """Backend fixture that lets tests cancel an in-flight table call."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.OPENAI_CHAT]

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        ctx.metadata["entered_backend"] = request.model
        self.started.set()
        await self.release.wait()
        return ChatResponse.openai_completion({"model": request.model, "choices": []})


class _TableResponseProcessor(ResponseProcessor):
    """Response processor fixture with lifecycle and response mutation hooks."""

    def __init__(
        self,
        events: list[str],
        *,
        fail_startup: bool = False,
        fail_shutdown: bool = False,
    ) -> None:
        self.events = events
        self.fail_startup = fail_startup
        self.fail_shutdown = fail_shutdown

    async def startup(self) -> None:
        self.events.append("response.startup")
        if self.fail_startup:
            raise RuntimeError("response startup failed")

    async def shutdown(self) -> None:
        self.events.append("response.shutdown")
        if self.fail_shutdown:
            raise RuntimeError("response shutdown failed")

    async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse:
        self.events.append(f"response.process:{ctx.selected_model}")
        ctx.metadata["response_seen"] = ctx.selected_model
        if response.response_type == ChatResponseType.OPENAI_COMPLETION:
            body = response.body
            body["choices"][0]["message"]["content"] = "TABLE"
            response.replace_body(body)
        return response


async def _table_stream():
    yield {"delta": "table"}


def _table_chain(
    *,
    events: list[str] | None = None,
    request: _TableRequestProcessor | None = None,
    backend: LLMBackend | None = None,
    response: _TableResponseProcessor | None = None,
) -> Switchyard:
    events = events if events is not None else []
    backend = backend if backend is not None else _TableBackend(events)
    request_processors = [] if request is None else [request]
    response_processors = [] if response is None else [response]
    return Switchyard(
        request_processors=request_processors,
        backend=backend,
        response_processors=response_processors,
        translator=_ExplodingTranslator(),
    )


def test_switchyard_table_is_exported_from_lazy_surfaces() -> None:
    from switchyard_rust.core import SwitchyardTable as CoreSwitchyardTable

    assert SwitchyardTable is CoreSwitchyardTable
    assert issubclass(SwitchyardModelNotFoundError, SwitchyardRuntimeError)
    assert repr(SwitchyardTable()) == "SwitchyardTable(routes=0)"


def test_switchyard_table_insert_advertises_models_and_rejects_duplicates() -> None:
    table = SwitchyardTable()
    chain = _table_chain()

    assert len(table) == 0
    assert not table
    assert table.served_models() == []

    table.insert("profile-a", chain)

    assert len(table) == 1
    assert table
    assert "profile-a" in table
    assert table.contains("profile-a") is True
    assert table.served_models() == [{"id": "profile-a", "display_name": "profile-a"}]

    with pytest.raises(SwitchyardDuplicateRegistrationError, match="already registered"):
        table.insert("profile-a", chain)
    with pytest.raises(SwitchyardInvalidIdError, match="ModelId must not be empty"):
        table.insert("   ", chain)
    with pytest.raises(SwitchyardInvalidIdError, match="ModelId must not be empty"):
        table.contains("")


async def test_switchyard_table_call_runs_python_chain_without_translator() -> None:
    events: list[str] = []
    request = _TableRequestProcessor(events, model="backend-model")
    backend = _TableBackend(events)
    response = _TableResponseProcessor(events)
    table = SwitchyardTable()
    table.insert(
        "route-a",
        _table_chain(events=events, request=request, backend=backend, response=response),
    )
    ctx = ProxyContext(metadata={"caller": "test"})

    result = await table.call(
        ChatRequest.openai_chat({"model": "route-a", "messages": []}),
        ctx=ctx,
    )

    assert result.response_type == ChatResponseType.OPENAI_COMPLETION
    assert result.body["model"] == "backend-model"
    assert result.body["choices"][0]["message"]["content"] == "TABLE"
    assert backend.calls == ["backend-model"]
    assert ctx.selected_model == "backend-model"
    assert ctx.metadata.copy() == {
        "caller": "test",
        "request_seen": "route-a",
        "backend_seen": "backend-model",
        "response_seen": "backend-model",
    }
    assert events == [
        "request.process:route-a",
        "backend.call:backend-model",
        "response.process:backend-model",
    ]


async def test_switchyard_table_call_rejects_unknown_or_missing_route() -> None:
    table = SwitchyardTable()
    table.insert("known", _table_chain())

    with pytest.raises(SwitchyardModelNotFoundError, match="no model registered for unknown"):
        await table.call(ChatRequest.openai_chat({"model": "unknown", "messages": []}))
    with pytest.raises(SwitchyardConfigError, match="request model is required"):
        await table.call(ChatRequest.openai_chat({"messages": []}))


async def test_switchyard_table_lifecycle_deduplicates_shared_chain_components() -> None:
    events: list[str] = []
    table = SwitchyardTable()
    chain = _table_chain(
        events=events,
        request=_TableRequestProcessor(events),
        backend=_TableBackend(events),
        response=_TableResponseProcessor(events),
    )

    table.insert("primary", chain)
    table.insert("alias", chain)

    await table.startup()
    await table.shutdown()

    assert events == [
        "request.startup",
        "backend.startup",
        "response.startup",
        "response.shutdown",
        "backend.shutdown",
        "request.shutdown",
    ]


async def test_switchyard_table_startup_failure_rolls_back_started_components() -> None:
    events: list[str] = []
    table = SwitchyardTable()
    table.insert(
        "route",
        _table_chain(
            events=events,
            request=_TableRequestProcessor(events),
            backend=_TableBackend(events),
            response=_TableResponseProcessor(events, fail_startup=True),
        ),
    )

    with pytest.raises(SwitchyardProcessorError, match="response startup failed"):
        await table.startup()

    assert events == [
        "request.startup",
        "backend.startup",
        "response.startup",
        "backend.shutdown",
        "request.shutdown",
    ]


async def test_switchyard_table_backend_startup_failure_rolls_back_request_only() -> None:
    events: list[str] = []
    table = SwitchyardTable()
    table.insert(
        "route",
        _table_chain(
            events=events,
            request=_TableRequestProcessor(events),
            backend=_TableBackend(events, fail_startup=True),
            response=_TableResponseProcessor(events),
        ),
    )

    with pytest.raises(SwitchyardBackendError, match="backend startup failed"):
        await table.startup()

    assert events == [
        "request.startup",
        "backend.startup",
        "request.shutdown",
    ]


async def test_switchyard_table_shutdown_surfaces_first_error_but_continues() -> None:
    events: list[str] = []
    table = SwitchyardTable()
    table.insert(
        "route",
        _table_chain(
            events=events,
            request=_TableRequestProcessor(events, fail_shutdown=True),
            backend=_TableBackend(events, fail_shutdown=True),
            response=_TableResponseProcessor(events, fail_shutdown=True),
        ),
    )

    await table.startup()

    with pytest.raises(SwitchyardProcessorError, match="response shutdown failed"):
        await table.shutdown()

    assert events == [
        "request.startup",
        "backend.startup",
        "response.startup",
        "response.shutdown",
        "backend.shutdown",
        "request.shutdown",
    ]


async def test_switchyard_table_call_preserves_streaming_response() -> None:
    table = SwitchyardTable()
    table.insert("stream-route", _table_chain(backend=_TableBackend([], stream=True)))

    response = await table.call(
        ChatRequest.openai_chat({"model": "stream-route", "messages": []})
    )

    assert response.response_type == ChatResponseType.OPENAI_STREAM
    assert [event async for event in response.stream] == [{"delta": "table"}]


async def test_switchyard_table_call_cancellation_restores_proxy_context() -> None:
    backend = _BlockingTableBackend()
    table = SwitchyardTable()
    table.insert("slow-route", _table_chain(backend=backend))
    ctx = ProxyContext(metadata={"caller": "test"})

    task = asyncio.ensure_future(
        table.call(ChatRequest.openai_chat({"model": "slow-route", "messages": []}), ctx=ctx)
    )
    await backend.started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    ctx.metadata["after_cancel"] = True
    assert ctx.metadata.copy() == {
        "after_cancel": True,
        "caller": "test",
        "entered_backend": "slow-route",
    }
