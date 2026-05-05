# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for switchyard.foundation.infra — role ABCs."""

import pytest
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from switchyard.lib.chat_request import ChatRequestType, OpenAIChatRequest
from switchyard.lib.chat_response import CompletionChatResponse
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
    ResponseTranslator,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_ctx() -> ProxyContext:
    return ProxyContext()


def make_request() -> OpenAIChatRequest:
    return OpenAIChatRequest({"model": "gpt-4o", "messages": []})


# ---------------------------------------------------------------------------
# ABC instantiation guards
# ---------------------------------------------------------------------------


class TestABCsCannotBeInstantiated:
    def test_request_processor(self):
        with pytest.raises(TypeError):
            RequestProcessor()  # type: ignore[abstract]

    def test_llm_backend(self):
        with pytest.raises(TypeError):
            LLMBackend()  # type: ignore[abstract]

    def test_response_processor(self):
        with pytest.raises(TypeError):
            ResponseProcessor()  # type: ignore[abstract]

    def test_response_translator(self):
        with pytest.raises(TypeError):
            ResponseTranslator()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Concrete implementations for testing
# ---------------------------------------------------------------------------


class PassthroughProcessor(RequestProcessor):
    async def process(self, ctx, request):
        return request


class TaggedRequestProcessor(RequestProcessor):
    def __init__(self, tag: str) -> None:
        self._tag = tag

    async def process(self, ctx, request):
        ctx.metadata.setdefault("request_order", []).append(self._tag)
        return request


class EchoBackend(LLMBackend):
    @property
    def supported_request_types(self):
        return [ChatRequestType.OPENAI_CHAT]

    async def call(self, ctx, request):
        from openai.types.chat import ChatCompletion
        from openai.types.chat.chat_completion import Choice
        from openai.types.chat.chat_completion_message import ChatCompletionMessage
        from openai.types.completion_usage import CompletionUsage

        return CompletionChatResponse(
            ChatCompletion(
                id="chatcmpl-test",
                object="chat.completion",
                created=1700000000,
                model="gpt-4o",
                choices=[
                    Choice(
                        index=0,
                        message=ChatCompletionMessage(role="assistant", content="echo"),
                        finish_reason="stop",
                    )
                ],
                usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
        )


class NoopResponseProcessor(ResponseProcessor):
    async def process(self, ctx, response):
        return response


class TaggedResponseProcessor(ResponseProcessor):
    def __init__(self, tag: str) -> None:
        self._tag = tag

    async def process(self, ctx, response):
        ctx.metadata.setdefault("response_order", []).append(self._tag)
        return response


class PassthroughTranslator(ResponseTranslator):
    async def translate(self, ctx, request, response):
        return response


# ---------------------------------------------------------------------------
# RequestProcessor
# ---------------------------------------------------------------------------


class TestRequestProcessor:
    async def test_process(self):
        proc = PassthroughProcessor()
        req = make_request()
        result = await proc.process(make_ctx(), req)
        assert result is req


# ---------------------------------------------------------------------------
# RequestPipeline
# ---------------------------------------------------------------------------


class TestRequestPipeline:
    def test_is_request_processor(self):
        assert isinstance(RequestPipeline(), RequestProcessor)

    async def test_empty_pipeline_is_identity(self):
        pipeline = RequestPipeline()
        req = make_request()
        result = await pipeline.process(make_ctx(), req)
        assert result is req

    async def test_runs_processors_in_order(self):
        pipeline = RequestPipeline([
            TaggedRequestProcessor("first"),
        ]).then(TaggedRequestProcessor("second"))
        ctx = make_ctx()

        await pipeline.process(ctx, make_request())

        assert ctx.metadata["request_order"] == ["first", "second"]

    def test_rejects_wrong_role_at_construction(self):
        with pytest.raises(
            TypeError,
            match="RequestPipeline processor at index 0 must be RequestProcessor",
        ):
            RequestPipeline([NoopResponseProcessor()])  # type: ignore[list-item]

    def test_rejects_wrong_role_in_then(self):
        with pytest.raises(
            TypeError,
            match="RequestPipeline processor at index 0 must be RequestProcessor",
        ):
            RequestPipeline().then(NoopResponseProcessor())  # type: ignore[arg-type]

    def test_iter_processors_flattens_nested_pipelines(self):
        first = TaggedRequestProcessor("first")
        second = TaggedRequestProcessor("second")
        pipeline = RequestPipeline([RequestPipeline([first]), second])

        assert list(pipeline.iter_processors()) == [first, second]


# ---------------------------------------------------------------------------
# LLMBackend
# ---------------------------------------------------------------------------


class TestLLMBackend:
    async def test_call(self):
        backend = EchoBackend()
        resp = await backend.call(make_ctx(), make_request())
        assert isinstance(resp, CompletionChatResponse)
        assert resp.body.choices[0].message.content == "echo"


# ---------------------------------------------------------------------------
# ResponseProcessor
# ---------------------------------------------------------------------------


class TestResponseProcessor:
    async def test_process(self):
        from openai.types.chat import ChatCompletion
        from openai.types.chat.chat_completion import Choice
        from openai.types.chat.chat_completion_message import ChatCompletionMessage

        resp = CompletionChatResponse(
            ChatCompletion(
                id="test", object="chat.completion", created=0, model="m",
                choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="x"), finish_reason="stop")],
            )
        )
        proc = NoopResponseProcessor()
        result = await proc.process(make_ctx(), resp)
        assert result is resp


# ---------------------------------------------------------------------------
# ResponsePipeline
# ---------------------------------------------------------------------------


class TestResponsePipeline:
    def test_is_response_processor(self):
        assert isinstance(ResponsePipeline(), ResponseProcessor)

    async def test_empty_pipeline_is_identity(self):
        pipeline = ResponsePipeline()
        resp = CompletionChatResponse(
            ChatCompletion(
                id="test", object="chat.completion", created=0, model="m",
                choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="x"), finish_reason="stop")],
            )
        )
        result = await pipeline.process(make_ctx(), resp)
        assert result is resp

    async def test_runs_processors_in_order(self):
        pipeline = ResponsePipeline([
            TaggedResponseProcessor("first"),
        ]).then(TaggedResponseProcessor("second"))
        ctx = make_ctx()
        resp = CompletionChatResponse(
            ChatCompletion(
                id="test", object="chat.completion", created=0, model="m",
                choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="x"), finish_reason="stop")],
            )
        )

        await pipeline.process(ctx, resp)

        assert ctx.metadata["response_order"] == ["first", "second"]

    def test_rejects_wrong_role_at_construction(self):
        with pytest.raises(
            TypeError,
            match="ResponsePipeline processor at index 0 must be ResponseProcessor",
        ):
            ResponsePipeline([PassthroughProcessor()])  # type: ignore[list-item]

    def test_rejects_wrong_role_in_then(self):
        with pytest.raises(
            TypeError,
            match="ResponsePipeline processor at index 0 must be ResponseProcessor",
        ):
            ResponsePipeline().then(PassthroughProcessor())  # type: ignore[arg-type]

    def test_iter_processors_flattens_nested_pipelines(self):
        first = TaggedResponseProcessor("first")
        second = TaggedResponseProcessor("second")
        pipeline = ResponsePipeline([ResponsePipeline([first]), second])

        assert list(pipeline.iter_processors()) == [first, second]


# ---------------------------------------------------------------------------
# ResponseTranslator
# ---------------------------------------------------------------------------


class TestResponseTranslator:
    async def test_translate(self):
        from openai.types.chat import ChatCompletion
        from openai.types.chat.chat_completion import Choice
        from openai.types.chat.chat_completion_message import ChatCompletionMessage

        resp = CompletionChatResponse(
            ChatCompletion(
                id="test", object="chat.completion", created=0, model="m",
                choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="x"), finish_reason="stop")],
            )
        )
        translator = PassthroughTranslator()
        result = await translator.translate(make_ctx(), make_request(), resp)
        assert result is resp
