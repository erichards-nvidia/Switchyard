# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Switchyard executor."""

from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.request_pipeline import RequestPipeline
from switchyard.lib.response_pipeline import ResponsePipeline
from switchyard.lib.roles import (
    LLMBackend,
    RequestProcessor,
    ResponseProcessor,
)
from switchyard.lib.switchyard import Switchyard
from switchyard_rust.core import (
    ChatRequest,
    ChatRequestType,
    ChatResponse,
    ChatResponseType,
    response_type_matches,
)
from switchyard_rust.translation import TranslationEngine

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_completion(*, model: str = "gpt-4o", content: str = "hello") -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-test",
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
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def make_request(*, model: str = "gpt-4o") -> ChatRequest:
    return ChatRequest.openai_chat({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
    })


# ---------------------------------------------------------------------------
# Test helpers — concrete processors for testing
# ---------------------------------------------------------------------------


class ModelOverrideProcessor(RequestProcessor):
    """Mutates the model field on the request body."""

    def __init__(self, new_model: str) -> None:
        self._new_model = new_model

    async def process(self, ctx, request):
        request.set_model(self._new_model)
        return request


class MetadataTagProcessor(RequestProcessor):
    """Writes a tag into ctx.metadata to prove it ran."""

    def __init__(self, tag: str) -> None:
        self._tag = tag

    async def process(self, ctx, request):
        ctx.metadata[self._tag] = True
        return request


class ContentUpperProcessor(ResponseProcessor):
    """Uppercases the first choice's content (non-streaming only)."""

    async def process(self, ctx, response):
        if response_type_matches(response, ChatResponseType.OPENAI_COMPLETION):
            body = response.body
            body["choices"][0]["message"]["content"] = (
                body["choices"][0]["message"].get("content") or ""
            ).upper()
            response.replace_body(body)
        return response


class RecordingBackend(LLMBackend):
    """Returns a canned OpenAI response and records processed requests."""

    def __init__(self, *, content: str = "base") -> None:
        self._content = content
        self.requests: list[ChatRequest] = []

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return [ChatRequestType.OPENAI_CHAT]

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        if request.model:
            ctx.selected_model = request.model
        return ChatResponse.openai_completion(
            make_completion(model=request.model or "test-model", content=self._content)
        )


# ---------------------------------------------------------------------------
# Switchyard executor
# ---------------------------------------------------------------------------


class TestSwitchyard:
    def _make_chain(self, **overrides):
        defaults = {
            "backend": RecordingBackend(content="base"),
            "translator": TranslationEngine(),
        }
        defaults.update(overrides)
        return Switchyard(**defaults)

    async def test_minimal_chain(self):
        """Backend + translator only, no processors."""
        chain = self._make_chain()
        result = await chain.call(make_request())
        assert result["choices"][0]["message"]["content"] == "base"

    async def test_request_processor_runs(self):
        chain = self._make_chain(
            request_processors=[ModelOverrideProcessor("gpt-4o-mini")],
        )
        await chain.call(make_request(model="gpt-4o"))
        backend = chain._backend
        assert isinstance(backend, RecordingBackend)
        assert backend.requests[-1].model == "gpt-4o-mini"

    async def test_multiple_request_processors_chain(self):
        chain = self._make_chain(
            request_processors=[
                MetadataTagProcessor("first"),
                MetadataTagProcessor("second"),
            ],
        )
        await chain.call(make_request())

    async def test_response_processor_runs(self):
        chain = self._make_chain(
            response_processors=[ContentUpperProcessor()],
        )
        result = await chain.call(make_request())
        assert result["choices"][0]["message"]["content"] == "BASE"

    async def test_full_chain(self):
        """Request processors → backend → response processors → translator."""
        chain = self._make_chain(
            request_processors=[
                MetadataTagProcessor("tagged"),
                ModelOverrideProcessor("gpt-4o-mini"),
            ],
            response_processors=[ContentUpperProcessor()],
        )
        result = await chain.call(make_request())
        assert result["choices"][0]["message"]["content"] == "BASE"

    async def test_accepts_pipeline_objects_via_processor_slots(self):
        """Pipelines are role objects, so Switchyard needs no special args."""
        request_pipeline = RequestPipeline().then(
            ModelOverrideProcessor("gpt-4o-mini"),
        )
        response_pipeline = ResponsePipeline().then(ContentUpperProcessor())
        chain = self._make_chain(
            request_processors=request_pipeline,
            response_processors=response_pipeline,
        )

        result = await chain.call(make_request(model="gpt-4o"))

        assert result["choices"][0]["message"]["content"] == "BASE"
        backend = chain._backend
        assert isinstance(backend, RecordingBackend)
        assert backend.requests[-1].model == "gpt-4o-mini"

    def test_iter_components_flattens_pipeline_objects(self):
        request_processor = ModelOverrideProcessor("gpt-4o-mini")
        response_processor = ContentUpperProcessor()
        chain = self._make_chain(
            request_processors=[RequestPipeline([request_processor])],
            response_processors=[ResponsePipeline([response_processor])],
        )

        components = chain.iter_components()

        assert components[0] is request_processor
        assert components[1] is chain._backend
        assert components[2] is response_processor
        assert components[3] is chain._translator

    async def test_empty_processors_ok(self):
        chain = self._make_chain(
            request_processors=[],
            response_processors=[],
        )
        result = await chain.call(make_request())
        assert result["choices"][0]["message"]["content"] == "base"
