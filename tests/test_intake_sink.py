# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the V2 intake sink usage case."""

from __future__ import annotations

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from switchyard.lib.chat_request import OpenAIChatRequest, ResponsesChatRequest
from switchyard.lib.chat_response import (
    AnthropicResponseStream,
    AnthropicStreamingChatResponse,
    CompletionChatResponse,
    ResponsesApiStream,
    ResponsesApiStreamingChatResponse,
    StreamingChatResponse,
)
from switchyard.lib.chat_response.openai_chat import ResponseStream
from switchyard.lib.factories.intake_sink import IntakeSinkConfig
from switchyard.lib.processors import (
    IntakeClient,
    IntakePayloadBuilder,
    IntakeRequestProcessor,
    IntakeResponseProcessor,
)
from switchyard.lib.processors.intake_payload_builder import (
    INTAKE_ENDED_AT_MS_KEY,
    INTAKE_INBOUND_FORMAT_KEY,
    INTAKE_REQUEST_SNAPSHOT_KEY,
    INTAKE_SKIP_KEY,
    INTAKE_STARTED_AT_MS_KEY,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.request_metadata import (
    CTX_REQUEST_METADATA,
    IntakeRequestMetadata,
    RequestMetadata,
)


def _completion(
    *,
    response_id: str = "chatcmpl-test",
    model: str = "openai/openai/gpt-5.2",
    content: str = "hello",
    include_usage: bool = True,
) -> ChatCompletion:
    return ChatCompletion(
        id=response_id,
        object="chat.completion",
        created=1700000000,
        model=model,
        choices=[
            Choice(
                index=0,
                message=ChatCompletionMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=(
            CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
            if include_usage
            else None
        ),
    )


def _chunk(
    *,
    content: str | None = None,
    finish_reason: str | None = None,
    usage: CompletionUsage | None = None,
) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-stream",
        object="chat.completion.chunk",
        created=1700000000,
        model="openai/openai/gpt-5.2",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def _responses_response_dict(
    *,
    response_id: str = "resp_123",
    model: str = "gpt-4o",
    text: str = "hello",
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> dict[str, object]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1700000000,
        "model": model,
        "output": [
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                        "annotations": [],
                    }
                ],
            }
        ],
        "status": "completed",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "text": {"format": {"type": "text"}},
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


class _FakeIntakeClient:
    def __init__(
        self,
        effective_config: IntakeSinkConfig | None = None,
    ) -> None:
        self.enqueue = AsyncMock()
        self.enqueue_background = Mock(side_effect=self._enqueue_background)
        self.aclose = AsyncMock()
        self.background_payloads: list[dict[str, object]] = []
        self.background_errors: list[Exception] = []
        self.effective_config = effective_config or IntakeSinkConfig(
            intake_base_url="http://localhost:8080",
            workspace="default",
            user_id="brian",
        )

    def _enqueue_background(self, payload_factory):
        try:
            self.background_payloads.append(payload_factory())
        except Exception as exc:
            self.background_errors.append(exc)


def _stub_sdk_client(monkeypatch) -> AsyncMock:
    """Replace ``_build_sdk_client`` so IntakeClient tests don't need the SDK installed."""
    fake = AsyncMock()
    fake.close = AsyncMock()
    fake.workspace = "default"
    monkeypatch.setattr(
        "switchyard.lib.processors.intake_client._build_sdk_client",
        lambda config: fake,
    )
    return fake


class TestRequestMetadata:
    def test_from_headers_extracts_only_explicit_fields(self):
        metadata = RequestMetadata.from_headers({
            "proxy_x_session_id": "sess-1",
            "x-switchyard-intake-enabled": "true",
            "x-switchyard-intake-app": "log2/codex",
            "x-switchyard-intake-task": "developer-session",
            "authorization": "Bearer secret",
        })

        assert metadata.session_id == "sess-1"
        assert metadata.intake.enabled is True
        assert metadata.intake.app == "log2/codex"
        assert metadata.intake.task == "developer-session"


class TestIntakePayloadBuilder:
    def test_responses_request_is_normalized_to_openai_shape(self):
        builder = IntakePayloadBuilder(
            IntakeSinkConfig(
                intake_base_url="http://localhost:8080",
                workspace="default",
            )
        )
        request = ResponsesChatRequest({
            "model": "openai/openai/gpt-5.2",
            "input": "say hi",
        })
        ctx = ProxyContext(metadata={
            CTX_REQUEST_METADATA: RequestMetadata(
                intake=IntakeRequestMetadata(
                    app="codex",
                    task="developer-session",
                ),
            ),
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "openai/openai/gpt-5.2",
        })

        payload = builder.build(
            ctx=ctx,
            request_snapshot=request,
            response=CompletionChatResponse(_completion()),
            stream=False,
        )

        assert payload["data"]["request"]["messages"][0]["content"] == "say hi"
        assert payload["context"]["app"] == "default/codex"
        assert payload["context"]["task"] == "developer-session"
        assert payload["external_id"] == "chatcmpl-test"
        assert "switchyard" not in payload["data"]["response"]
        assert payload["usage"]["model"] == "openai/openai/gpt-5.2"

    def test_synthetic_stream_id_is_not_used_as_external_id(self):
        builder = IntakePayloadBuilder(
            IntakeSinkConfig(
                intake_base_url="http://localhost:8080",
                workspace="default",
            )
        )
        request = OpenAIChatRequest({
            "model": "openai/openai/gpt-5.2",
            "messages": [{"role": "user", "content": "hi"}],
        })
        ctx = ProxyContext(metadata={
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "openai/openai/gpt-5.2",
        })

        payload = builder.build(
            ctx=ctx,
            request_snapshot=request,
            response=CompletionChatResponse(
                _completion(response_id="chatcmpl-switchyard-stream"),
            ),
            stream=True,
        )

        assert "external_id" not in payload

    def test_missing_served_model_yields_null_usage_model(self):
        builder = IntakePayloadBuilder(
            IntakeSinkConfig(
                intake_base_url="http://localhost:8080",
                workspace="default",
            )
        )
        request = OpenAIChatRequest({
            "model": "openai/openai/gpt-5.2",
            "messages": [{"role": "user", "content": "hi"}],
        })
        ctx = ProxyContext(metadata={
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
        })

        payload = builder.build(
            ctx=ctx,
            request_snapshot=request,
            response=CompletionChatResponse(_completion()),
            stream=False,
        )

        assert payload["usage"]["model"] is None
        assert "served_model" not in payload["data"]["request"]["switchyard"]
        assert "switchyard" not in payload["data"]["response"]

    def test_usage_block_carries_timing_and_tokens(self):
        builder = IntakePayloadBuilder(
            IntakeSinkConfig(
                intake_base_url="http://localhost:8080",
                workspace="default",
            )
        )
        request = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        })
        ctx = ProxyContext(metadata={
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "gpt-4o",
            INTAKE_STARTED_AT_MS_KEY: 1_700_000_000_000,
            INTAKE_ENDED_AT_MS_KEY: 1_700_000_001_840,
        })

        payload = builder.build(
            ctx=ctx,
            request_snapshot=request,
            response=CompletionChatResponse(_completion()),
            stream=False,
        )

        usage = payload["usage"]
        assert usage["model"] == "gpt-4o"
        assert usage["latency_ms"] == 1840
        assert usage["started_at"] is not None
        assert usage["ended_at"] is not None
        assert usage["input_tokens"] == 10
        assert usage["output_tokens"] == 5

        # Switchyard request metadata is now lighter — no served_model / timing duplication.
        request_switchyard = payload["data"]["request"]["switchyard"]
        assert "served_model" not in request_switchyard
        assert "started_at_ms" not in request_switchyard
        assert "ended_at_ms" not in request_switchyard
        assert "duration_ms" not in request_switchyard
        assert request_switchyard["stream"] is False
        assert request_switchyard["inbound_format"] == request.request_type.value

        # Response no longer carries a switchyard cost block — cost moved to top-level usage.
        assert "switchyard" not in payload["data"]["response"]

    def test_usage_omits_cost_for_unknown_model(self):
        """When the served model isn't in MODEL_PRICING, cost fields are None (not zeros)."""
        builder = IntakePayloadBuilder(
            IntakeSinkConfig(
                intake_base_url="http://localhost:8080",
                workspace="default",
            )
        )
        request = OpenAIChatRequest({
            "model": "made-up-model",
            "messages": [{"role": "user", "content": "hi"}],
        })
        ctx = ProxyContext(metadata={
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "made-up-model",
        })

        payload = builder.build(
            ctx=ctx,
            request_snapshot=request,
            response=CompletionChatResponse(_completion(model="made-up-model")),
            stream=False,
        )

        usage = payload["usage"]
        assert usage["model"] == "made-up-model"
        assert usage["cost_usd"] is None
        assert usage["cost_input_usd"] is None
        assert usage["cost_output_usd"] is None

    def test_usage_omits_cost_when_tokens_are_missing_for_known_model(self):
        builder = IntakePayloadBuilder(
            IntakeSinkConfig(
                intake_base_url="http://localhost:8080",
                workspace="default",
            )
        )
        request = OpenAIChatRequest({
            "model": "openai/openai/gpt-5.2",
            "messages": [{"role": "user", "content": "hi"}],
        })
        ctx = ProxyContext(metadata={
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "openai/openai/gpt-5.2",
        })

        payload = builder.build(
            ctx=ctx,
            request_snapshot=request,
            response=CompletionChatResponse(_completion(include_usage=False)),
            stream=False,
        )

        usage = payload["usage"]
        assert usage["model"] == "openai/openai/gpt-5.2"
        assert usage["input_tokens"] is None
        assert usage["output_tokens"] is None
        assert usage["cost_usd"] is None
        assert usage["cost_input_usd"] is None
        assert usage["cost_output_usd"] is None


class TestIntakeRequestProcessor:
    async def test_default_policy_skips_without_client_opt_in(self):
        processor = IntakeRequestProcessor()
        ctx = ProxyContext(metadata={
            CTX_REQUEST_METADATA: RequestMetadata(
                session_id="session-123",
            ),
        })
        request = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        })

        await processor.process(ctx, request)

        assert ctx.metadata["_intake_session_id"] == "session-123"
        assert INTAKE_REQUEST_SNAPSHOT_KEY not in ctx.metadata
        assert ctx.metadata[INTAKE_SKIP_KEY] is True

    async def test_store_true_opts_in_when_header_absent(self):
        processor = IntakeRequestProcessor()
        ctx = ProxyContext(metadata={
            CTX_REQUEST_METADATA: RequestMetadata(),
        })
        request = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "store": True,
        })

        await processor.process(ctx, request)

        assert ctx.metadata[INTAKE_SKIP_KEY] is False
        snapshot = ctx.metadata[INTAKE_REQUEST_SNAPSHOT_KEY]
        assert isinstance(snapshot, OpenAIChatRequest)
        assert snapshot is not request
        assert snapshot.body == request.body

    async def test_header_overrides_store_toggle(self):
        processor = IntakeRequestProcessor()
        ctx = ProxyContext(metadata={
            CTX_REQUEST_METADATA: RequestMetadata(
                intake=IntakeRequestMetadata(enabled=False),
            ),
        })
        request = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "store": True,
        })

        await processor.process(ctx, request)

        assert ctx.metadata[INTAKE_SKIP_KEY] is True

    async def test_header_true_opts_in(self):
        processor = IntakeRequestProcessor()
        ctx = ProxyContext(metadata={
            CTX_REQUEST_METADATA: RequestMetadata(
                intake=IntakeRequestMetadata(enabled=True),
            ),
        })
        request = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        })

        await processor.process(ctx, request)

        assert ctx.metadata[INTAKE_SKIP_KEY] is False

    async def test_store_false_skips_when_header_absent(self):
        processor = IntakeRequestProcessor()
        ctx = ProxyContext()
        request = OpenAIChatRequest({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "store": False,
        })

        await processor.process(ctx, request)

        assert ctx.metadata[INTAKE_SKIP_KEY] is True


class TestIntakeResponseProcessor:
    async def test_skip_metadata_leaves_response_untouched(self):
        client = _FakeIntakeClient()
        processor = IntakeResponseProcessor(client.effective_config, client)
        response = CompletionChatResponse(_completion(content="world"))
        ctx = ProxyContext(metadata={INTAKE_SKIP_KEY: True})

        returned = await processor.process(ctx, response)

        assert returned is response
        client.enqueue_background.assert_not_called()

    async def test_non_streaming_response_enqueues_payload(self):
        client = _FakeIntakeClient()
        processor = IntakeResponseProcessor(client.effective_config, client)
        request = OpenAIChatRequest({
            "model": "openai/openai/gpt-5.2",
            "messages": [{"role": "user", "content": "hi"}],
        })
        ctx = ProxyContext(metadata={
            CTX_REQUEST_METADATA: RequestMetadata(
                intake=IntakeRequestMetadata(
                    app="codex",
                    task="developer-session",
                ),
            ),
            INTAKE_REQUEST_SNAPSHOT_KEY: request,
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "openai/openai/gpt-5.2",
        })

        response = CompletionChatResponse(_completion(content="world"))
        returned = await processor.process(ctx, response)

        assert returned is response
        client.enqueue_background.assert_called_once()
        payload = client.background_payloads[0]
        assert payload["data"]["response"]["choices"][0]["message"]["content"] == "world"
        assert payload["context"]["app"] == "default/codex"
        assert payload["context"]["task"] == "developer-session"

    async def test_processor_failures_do_not_break_response(self):
        client = _FakeIntakeClient()
        processor = IntakeResponseProcessor(client.effective_config, client)
        response = CompletionChatResponse(_completion(content="world"))
        ctx = ProxyContext()

        returned = await processor.process(ctx, response)

        assert returned is response
        client.enqueue_background.assert_called_once()
        assert client.background_payloads == []
        assert len(client.background_errors) == 1

    async def test_streaming_response_enqueues_after_stream_end(self):
        client = _FakeIntakeClient()
        processor = IntakeResponseProcessor(client.effective_config, client)
        request = OpenAIChatRequest({
            "model": "openai/openai/gpt-5.2",
            "messages": [{"role": "user", "content": "hi"}],
        })
        ctx = ProxyContext(metadata={
            CTX_REQUEST_METADATA: RequestMetadata(),
            INTAKE_REQUEST_SNAPSHOT_KEY: request,
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "openai/openai/gpt-5.2",
        })

        async def source() -> AsyncIterator[ChatCompletionChunk]:
            yield _chunk(content="hel")
            yield _chunk(
                content="lo",
                finish_reason="stop",
                usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        response = StreamingChatResponse(ResponseStream(source()))
        returned = await processor.process(ctx, response)

        seen = []
        async for chunk in returned.stream:
            seen.append(chunk)

        assert len(seen) == 2
        client.enqueue_background.assert_called_once()
        payload = client.background_payloads[0]
        assert payload["data"]["response"]["choices"][0]["message"]["content"] == "hello"
        assert payload["data"]["response"]["usage"]["total_tokens"] == 15

    async def test_streaming_response_enqueues_after_stream_end_without_usage(self):
        client = _FakeIntakeClient()
        processor = IntakeResponseProcessor(client.effective_config, client)
        request = OpenAIChatRequest({
            "model": "openai/openai/gpt-5.2",
            "messages": [{"role": "user", "content": "hi"}],
        })
        ctx = ProxyContext(metadata={
            INTAKE_REQUEST_SNAPSHOT_KEY: request,
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "openai/openai/gpt-5.2",
        })

        async def source() -> AsyncIterator[ChatCompletionChunk]:
            yield _chunk(content="hel")
            yield _chunk(content="lo", finish_reason="stop")

        response = StreamingChatResponse(ResponseStream(source()))
        returned = await processor.process(ctx, response)

        async for _ in returned.stream:
            pass

        client.enqueue_background.assert_called_once()
        payload = client.background_payloads[0]
        assert payload["data"]["response"]["choices"][0]["message"]["content"] == "hello"
        assert "usage" not in payload["data"]["response"]

    async def test_anthropic_streaming_response_enqueues_after_stream_end(self):
        client = _FakeIntakeClient()
        processor = IntakeResponseProcessor(client.effective_config, client)
        request = OpenAIChatRequest({
            "model": "claude-opus-4-6",
            "messages": [{"role": "user", "content": "hi"}],
        })
        ctx = ProxyContext(metadata={
            INTAKE_REQUEST_SNAPSHOT_KEY: request,
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "claude-opus-4-6",
        })

        async def source():
            yield {
                "type": "message_start",
                "message": {
                    "id": "msg_123",
                    "model": "claude-opus-4-6",
                    "usage": {"input_tokens": 7},
                },
            }
            yield {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            }
            yield {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "hello"},
            }
            yield {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 3},
            }
            yield {"type": "message_stop"}

        response = AnthropicStreamingChatResponse(AnthropicResponseStream(source()))
        returned = await processor.process(ctx, response)

        async for _ in returned.stream:
            pass

        client.enqueue_background.assert_called_once()
        payload = client.background_payloads[0]
        openai_response = payload["data"]["response"]
        assert openai_response["choices"][0]["message"]["content"] == "hello"
        assert openai_response["usage"]["prompt_tokens"] == 7
        assert openai_response["usage"]["completion_tokens"] == 3

    async def test_responses_streaming_response_enqueues_after_stream_end(self):
        client = _FakeIntakeClient()
        processor = IntakeResponseProcessor(client.effective_config, client)
        request = ResponsesChatRequest({
            "model": "gpt-4o",
            "input": "hi",
        })
        ctx = ProxyContext(metadata={
            INTAKE_REQUEST_SNAPSHOT_KEY: request,
            INTAKE_INBOUND_FORMAT_KEY: request.request_type.value,
            "_proxy_actual_model": "gpt-4o",
        })

        async def source():
            yield {
                "type": "response.created",
                "response": _responses_response_dict(text="", input_tokens=0, output_tokens=0),
            }
            yield {"type": "response.output_text.delta", "delta": "hello"}
            yield {
                "type": "response.completed",
                "response": _responses_response_dict(input_tokens=11, output_tokens=4),
            }

        response = ResponsesApiStreamingChatResponse(ResponsesApiStream(source()))
        returned = await processor.process(ctx, response)

        async for _ in returned.stream:
            pass

        client.enqueue_background.assert_called_once()
        payload = client.background_payloads[0]
        openai_response = payload["data"]["response"]
        assert openai_response["choices"][0]["message"]["content"] == "hello"
        assert openai_response["usage"]["prompt_tokens"] == 11
        assert openai_response["usage"]["completion_tokens"] == 4


class TestIntakeClient:
    async def test_aclose_flushes_background_payloads(self, monkeypatch):
        _stub_sdk_client(monkeypatch)
        client = IntakeClient(
            IntakeSinkConfig(
                intake_base_url="http://localhost:8080",
                workspace="default",
            )
        )
        posted: list[dict[str, object]] = []

        async def fake_post(payload: dict[str, object]) -> None:
            posted.append(payload)

        monkeypatch.setattr(client, "_post_payload", fake_post)

        client.enqueue_background(lambda: {"ok": True})
        await client.aclose()

        assert posted == [{"ok": True}]

    async def test_post_payload_uses_sdk_generic_post(self, monkeypatch):
        sdk_client = _stub_sdk_client(monkeypatch)
        client = IntakeClient(
            IntakeSinkConfig(
                intake_base_url="http://localhost:8080",
                workspace="team space",
            )
        )
        payload = {"data": {"ok": True}}

        await client._post_payload(payload)

        sdk_client.post.assert_awaited_once_with(
            "/apis/intake/v2/workspaces/team%20space/entries",
            cast_to=object,
            body=payload,
        )

    def test_missing_sdk_raises_clear_error(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "nemo_platform", None)
        with pytest.raises(RuntimeError, match="NeMo Platform SDK"):
            IntakeClient(
                IntakeSinkConfig(
                    intake_base_url="http://localhost:8080",
                    workspace="default",
                )
            )
