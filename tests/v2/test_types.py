"""Tests for nemo_switchyard.v2.core.types — Phase 1 of the refactor."""

from collections.abc import AsyncIterator

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from nemo_switchyard.v2 import ChatRequest, ChatResponse, InboundFormat, ResponseStream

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


def make_chunk(*, index: int = 0, content: str = "hi") -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-test",
        object="chat.completion.chunk",
        created=1700000000,
        model="gpt-4o",
        choices=[
            ChunkChoice(
                index=index,
                delta=ChoiceDelta(content=content),
                finish_reason=None,
            )
        ],
    )


async def fake_stream(chunks: list[ChatCompletionChunk]) -> AsyncIterator[ChatCompletionChunk]:
    for chunk in chunks:
        yield chunk


# ---------------------------------------------------------------------------
# ChatRequest
# ---------------------------------------------------------------------------


class TestChatRequest:
    def test_from_dict_basic(self):
        body: dict[str, object] = {"model": "gpt-4o", "messages": [], "stream": True}
        req = ChatRequest.from_dict(body)
        assert req.model == "gpt-4o"
        assert req.stream is True
        assert req.body == body
        assert req.translated_from == InboundFormat.CHAT_COMPLETIONS
        assert req.original_body is None

    def test_from_dict_defaults(self):
        req = ChatRequest.from_dict({})
        assert req.model == ""
        assert req.stream is False

    def test_from_dict_non_string_model(self):
        req = ChatRequest.from_dict({"model": 123})
        assert req.model == "123"

    def test_model_is_mutable(self):
        """Request processors must be able to change the model (routing)."""
        req = ChatRequest.from_dict({"model": "gpt-4o-mini"})
        req.model = "gpt-4o"
        assert req.model == "gpt-4o"

    def test_defaults(self):
        """body and model are required; other fields have defaults."""
        req = ChatRequest(body={"model": "gpt-4o"}, model="gpt-4o")  # type: ignore[arg-type]
        assert req.stream is False
        assert req.translated_from == InboundFormat.CHAT_COMPLETIONS
        assert req.original_body is None

    def test_body_is_completions_typed_dict(self):
        """body accepts Chat Completions params and supports dict access."""
        body: dict[str, object] = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "stream": False,
        }
        req = ChatRequest.from_dict(body)
        assert req.body["temperature"] == 0.7

    def test_translated_from_anthropic(self):
        """from_dict accepts translated_from for non-OpenAI inbound formats."""
        original = {"model": "claude-3", "messages": [{"role": "user", "content": "hi"}]}
        translated = {"model": "claude-3", "messages": [{"role": "user", "content": "hi"}]}
        req = ChatRequest.from_dict(
            translated,
            translated_from=InboundFormat.ANTHROPIC,
            original_body=original,
        )
        assert req.translated_from == InboundFormat.ANTHROPIC
        assert req.original_body == original

    def test_translated_from_responses(self):
        req = ChatRequest.from_dict(
            {"model": "gpt-4o", "messages": []},
            translated_from=InboundFormat.RESPONSES,
            original_body={"model": "gpt-4o", "input": "hi"},
        )
        assert req.translated_from == InboundFormat.RESPONSES
        assert req.original_body["input"] == "hi"


# ---------------------------------------------------------------------------
# ChatResponse
# ---------------------------------------------------------------------------


class TestChatResponse:
    def test_from_completion(self):
        completion = make_completion()
        resp = ChatResponse.from_completion(completion)
        assert resp.is_streaming is False
        assert resp.body is completion
        assert resp.stream is None

    def test_from_stream(self):
        chunks = [make_chunk(content="a"), make_chunk(content="b")]
        resp = ChatResponse.from_stream(fake_stream(chunks))
        assert resp.is_streaming is True
        assert resp.body is None
        assert resp.stream is not None

    def test_rejects_both_set(self):
        with pytest.raises(ValueError, match="cannot have both"):
            ChatResponse(
                body=make_completion(),
                stream=ResponseStream(fake_stream([])),
            )

    def test_rejects_neither_set(self):
        with pytest.raises(ValueError, match="must have either"):
            ChatResponse()


# ---------------------------------------------------------------------------
# ResponseStream
# ---------------------------------------------------------------------------


class TestResponseStream:
    async def test_basic_iteration(self):
        chunks = [make_chunk(content="a"), make_chunk(content="b")]
        stream = ResponseStream(fake_stream(chunks))
        result = [chunk async for chunk in stream]
        assert len(result) == 2
        assert result[0].choices[0].delta.content == "a"
        assert result[1].choices[0].delta.content == "b"

    async def test_single_consumption(self):
        """Stream can only be consumed once."""
        stream = ResponseStream(fake_stream([make_chunk()]))
        _ = [chunk async for chunk in stream]
        with pytest.raises(RuntimeError, match="already been consumed"):
            _ = [chunk async for chunk in stream]

    async def test_tap_observes_all_chunks(self):
        observed: list[str] = []

        async def log_tap(chunk: ChatCompletionChunk) -> None:
            content = chunk.choices[0].delta.content or ""
            observed.append(content)

        chunks = [make_chunk(content="x"), make_chunk(content="y")]
        stream = ResponseStream(fake_stream(chunks))
        stream.tap(log_tap)

        _ = [chunk async for chunk in stream]
        assert observed == ["x", "y"]

    async def test_map_transforms_chunks(self):
        async def upper_map(chunk: ChatCompletionChunk) -> ChatCompletionChunk:
            content = chunk.choices[0].delta.content or ""
            chunk.choices[0].delta.content = content.upper()
            return chunk

        chunks = [make_chunk(content="hello")]
        stream = ResponseStream(fake_stream(chunks))
        stream.map(upper_map)

        result = [chunk async for chunk in stream]
        assert result[0].choices[0].delta.content == "HELLO"

    async def test_tap_sees_original_before_map(self):
        """Taps fire before maps — they see untransformed data."""
        tap_saw: list[str] = []

        async def observe(chunk: ChatCompletionChunk) -> None:
            tap_saw.append(chunk.choices[0].delta.content or "")

        async def transform(chunk: ChatCompletionChunk) -> ChatCompletionChunk:
            chunk.choices[0].delta.content = "TRANSFORMED"
            return chunk

        stream = ResponseStream(fake_stream([make_chunk(content="original")]))
        stream.tap(observe)
        stream.map(transform)

        result = [chunk async for chunk in stream]
        assert tap_saw == ["original"]
        assert result[0].choices[0].delta.content == "TRANSFORMED"

    async def test_multiple_maps_compose(self):
        async def add_exclaim(chunk: ChatCompletionChunk) -> ChatCompletionChunk:
            chunk.choices[0].delta.content = (chunk.choices[0].delta.content or "") + "!"
            return chunk

        async def add_question(chunk: ChatCompletionChunk) -> ChatCompletionChunk:
            chunk.choices[0].delta.content = (chunk.choices[0].delta.content or "") + "?"
            return chunk

        stream = ResponseStream(fake_stream([make_chunk(content="hi")]))
        stream.map(add_exclaim).map(add_question)

        result = [chunk async for chunk in stream]
        assert result[0].choices[0].delta.content == "hi!?"

    async def test_tap_exception_does_not_break_stream(self):
        """A failing tap logs but doesn't kill the stream."""

        async def bad_tap(chunk: ChatCompletionChunk) -> None:
            raise ValueError("tap exploded")

        stream = ResponseStream(fake_stream([make_chunk(content="safe")]))
        stream.tap(bad_tap)

        result = [chunk async for chunk in stream]
        assert len(result) == 1
        assert result[0].choices[0].delta.content == "safe"

    async def test_failing_tap_is_quarantined(self):
        """A tap that fails on the first chunk is not called on subsequent chunks."""
        call_count = 0

        async def flaky_tap(chunk: ChatCompletionChunk) -> None:
            nonlocal call_count
            call_count += 1
            raise ValueError("always fails")

        chunks = [make_chunk(content="a"), make_chunk(content="b"), make_chunk(content="c")]
        stream = ResponseStream(fake_stream(chunks))
        stream.tap(flaky_tap)

        result = [chunk async for chunk in stream]
        assert len(result) == 3
        assert call_count == 1  # called once, then quarantined

    async def test_tap_returns_self_for_chaining(self):
        async def noop(chunk: ChatCompletionChunk) -> None:
            pass

        stream = ResponseStream(fake_stream([]))
        assert stream.tap(noop) is stream

    async def test_map_returns_self_for_chaining(self):
        async def identity(chunk: ChatCompletionChunk) -> ChatCompletionChunk:
            return chunk

        stream = ResponseStream(fake_stream([]))
        assert stream.map(identity) is stream

    async def test_empty_stream(self):
        stream = ResponseStream(fake_stream([]))
        result = [chunk async for chunk in stream]
        assert result == []
