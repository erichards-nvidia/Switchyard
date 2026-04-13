"""Tests for the ChatResponse type hierarchy and ResponseStream."""

from collections.abc import AsyncIterator

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage

from nemo_switchyard.chat_response import (
    ChatResponse,
    ChatResponseType,
    CompletionChatResponse,
    ResponseStream,
    StreamingChatResponse,
)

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
# ChatResponseType
# ---------------------------------------------------------------------------


class TestChatResponseType:
    def test_enum_values(self):
        assert ChatResponseType.COMPLETION.value == "completion"
        assert ChatResponseType.STREAM.value == "stream"

    def test_enum_members(self):
        assert set(ChatResponseType) == {
            ChatResponseType.COMPLETION,
            ChatResponseType.STREAM,
        }


# ---------------------------------------------------------------------------
# ChatResponse ABC
# ---------------------------------------------------------------------------


class TestChatResponseABC:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            ChatResponse()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# CompletionChatResponse
# ---------------------------------------------------------------------------


class TestCompletionChatResponse:
    def test_response_type(self):
        resp = CompletionChatResponse(make_completion())
        assert resp.response_type == ChatResponseType.COMPLETION

    def test_body_access(self):
        completion = make_completion()
        resp = CompletionChatResponse(completion)
        assert resp.body is completion

    def test_body_sdk_fields(self):
        resp = CompletionChatResponse(make_completion(model="gpt-4o", content="world"))
        assert resp.body.model == "gpt-4o"
        assert resp.body.choices[0].message.content == "world"
        assert resp.body.usage.total_tokens == 15

    def test_isinstance(self):
        resp = CompletionChatResponse(make_completion())
        assert isinstance(resp, ChatResponse)
        assert isinstance(resp, CompletionChatResponse)
        assert not isinstance(resp, StreamingChatResponse)


# ---------------------------------------------------------------------------
# StreamingChatResponse
# ---------------------------------------------------------------------------


class TestStreamingChatResponse:
    def test_response_type(self):
        stream = ResponseStream(fake_stream([]))
        resp = StreamingChatResponse(stream)
        assert resp.response_type == ChatResponseType.STREAM

    def test_stream_access(self):
        stream = ResponseStream(fake_stream([]))
        resp = StreamingChatResponse(stream)
        assert resp.stream is stream

    def test_isinstance(self):
        stream = ResponseStream(fake_stream([]))
        resp = StreamingChatResponse(stream)
        assert isinstance(resp, ChatResponse)
        assert isinstance(resp, StreamingChatResponse)
        assert not isinstance(resp, CompletionChatResponse)


# ---------------------------------------------------------------------------
# isinstance dispatch (the pattern strategies will use)
# ---------------------------------------------------------------------------


class TestIsinstanceDispatch:
    def _dispatch(self, response: ChatResponse) -> str:
        if isinstance(response, CompletionChatResponse):
            return "completion"
        if isinstance(response, StreamingChatResponse):
            return "stream"
        return "unknown"

    def test_dispatch_completion(self):
        resp = CompletionChatResponse(make_completion())
        assert self._dispatch(resp) == "completion"

    def test_dispatch_stream(self):
        resp = StreamingChatResponse(ResponseStream(fake_stream([])))
        assert self._dispatch(resp) == "stream"


class TestMatchDispatch:
    def _dispatch(self, response: ChatResponse) -> str:
        match response:
            case CompletionChatResponse():
                return "completion"
            case StreamingChatResponse():
                return "stream"
            case _:
                return "unknown"

    def test_match_completion(self):
        resp = CompletionChatResponse(make_completion())
        assert self._dispatch(resp) == "completion"

    def test_match_stream(self):
        resp = StreamingChatResponse(ResponseStream(fake_stream([])))
        assert self._dispatch(resp) == "stream"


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

    async def test_empty_stream(self):
        stream = ResponseStream(fake_stream([]))
        result = [chunk async for chunk in stream]
        assert result == []

    async def test_single_consumption(self):
        stream = ResponseStream(fake_stream([make_chunk()]))
        _ = [chunk async for chunk in stream]
        with pytest.raises(RuntimeError, match="already been consumed"):
            _ = [chunk async for chunk in stream]

    async def test_tap_observes_all_chunks(self):
        observed: list[str] = []

        async def log_tap(chunk: ChatCompletionChunk) -> None:
            observed.append(chunk.choices[0].delta.content or "")

        chunks = [make_chunk(content="x"), make_chunk(content="y")]
        stream = ResponseStream(fake_stream(chunks))
        stream.tap(log_tap)

        _ = [chunk async for chunk in stream]
        assert observed == ["x", "y"]

    async def test_map_transforms_chunks(self):
        async def upper_map(chunk: ChatCompletionChunk) -> ChatCompletionChunk:
            chunk.choices[0].delta.content = (chunk.choices[0].delta.content or "").upper()
            return chunk

        stream = ResponseStream(fake_stream([make_chunk(content="hello")]))
        stream.map(upper_map)

        result = [chunk async for chunk in stream]
        assert result[0].choices[0].delta.content == "HELLO"

    async def test_tap_sees_original_before_map(self):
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
        async def bad_tap(chunk: ChatCompletionChunk) -> None:
            raise ValueError("tap exploded")

        stream = ResponseStream(fake_stream([make_chunk(content="safe")]))
        stream.tap(bad_tap)

        result = [chunk async for chunk in stream]
        assert len(result) == 1
        assert result[0].choices[0].delta.content == "safe"

    async def test_failing_tap_is_quarantined(self):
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

    async def test_multiple_taps(self):
        seen_a: list[str] = []
        seen_b: list[str] = []

        async def tap_a(chunk: ChatCompletionChunk) -> None:
            seen_a.append(chunk.choices[0].delta.content or "")

        async def tap_b(chunk: ChatCompletionChunk) -> None:
            seen_b.append(chunk.choices[0].delta.content or "")

        stream = ResponseStream(fake_stream([make_chunk(content="x")]))
        stream.tap(tap_a).tap(tap_b)

        _ = [chunk async for chunk in stream]
        assert seen_a == ["x"]
        assert seen_b == ["x"]
