"""Tests for nemo_switchyard.foundation.infra — role ABCs."""

import pytest

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request import ChatRequestType, OpenAIChatRequest
from nemo_switchyard.foundation.chat_response import CompletionChatResponse
from nemo_switchyard.foundation.infra import (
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
