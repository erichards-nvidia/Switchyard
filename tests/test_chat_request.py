# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ChatRequest type hierarchy."""

import pytest

from switchyard.lib.chat_request import (
    AnthropicChatRequest,
    ChatRequest,
    ChatRequestType,
    OpenAIChatRequest,
    ResponsesChatRequest,
)


class TestChatRequestType:
    def test_enum_values(self):
        assert ChatRequestType.OPENAI_CHAT.value == "openai_chat"
        assert ChatRequestType.OPENAI_RESPONSES.value == "openai_responses"
        assert ChatRequestType.ANTHROPIC.value == "anthropic"

    def test_enum_members(self):
        assert set(ChatRequestType) == {
            ChatRequestType.OPENAI_CHAT,
            ChatRequestType.OPENAI_RESPONSES,
            ChatRequestType.ANTHROPIC,
        }


class TestChatRequestABC:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            ChatRequest()  # type: ignore[abstract]


class TestOpenAIChatRequest:
    @pytest.fixture()
    def body(self):
        return {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
        }

    def test_request_type(self, body):
        req = OpenAIChatRequest(body)
        assert req.request_type == ChatRequestType.OPENAI_CHAT

    def test_body_access(self, body):
        req = OpenAIChatRequest(body)
        assert req.body is body

    def test_body_field_access(self, body):
        req = OpenAIChatRequest(body)
        assert req.body["model"] == "gpt-4o"
        assert req.body["messages"][0]["role"] == "user"

    def test_isinstance(self, body):
        req = OpenAIChatRequest(body)
        assert isinstance(req, ChatRequest)
        assert isinstance(req, OpenAIChatRequest)
        assert not isinstance(req, ResponsesChatRequest)
        assert not isinstance(req, AnthropicChatRequest)

    def test_body_unpack(self, body):
        """Verify **request.body works for SDK create() calls."""
        req = OpenAIChatRequest(body)
        unpacked = {**req.body}
        assert unpacked == body

    def test_body_mutation(self, body):
        req = OpenAIChatRequest(body)
        req.body["model"] = "gpt-4o-mini"
        assert req.body["model"] == "gpt-4o-mini"


class TestResponsesChatRequest:
    @pytest.fixture()
    def body(self):
        return {
            "model": "gpt-4o",
            "input": "Hello, world!",
            "instructions": "Be helpful.",
        }

    def test_request_type(self, body):
        req = ResponsesChatRequest(body)
        assert req.request_type == ChatRequestType.OPENAI_RESPONSES

    def test_body_access(self, body):
        req = ResponsesChatRequest(body)
        assert req.body is body

    def test_body_field_access(self, body):
        req = ResponsesChatRequest(body)
        assert req.body["model"] == "gpt-4o"
        assert req.body["input"] == "Hello, world!"
        assert req.body["instructions"] == "Be helpful."

    def test_isinstance(self, body):
        req = ResponsesChatRequest(body)
        assert isinstance(req, ChatRequest)
        assert isinstance(req, ResponsesChatRequest)
        assert not isinstance(req, OpenAIChatRequest)
        assert not isinstance(req, AnthropicChatRequest)

    def test_responses_specific_fields(self):
        body = {
            "model": "gpt-4o",
            "input": "Continue",
            "previous_response_id": "resp_abc123",
            "truncation": "auto",
        }
        req = ResponsesChatRequest(body)
        assert req.body["previous_response_id"] == "resp_abc123"
        assert req.body["truncation"] == "auto"


class TestAnthropicChatRequest:
    @pytest.fixture()
    def body(self):
        return {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
        }

    def test_request_type(self, body):
        req = AnthropicChatRequest(body)
        assert req.request_type == ChatRequestType.ANTHROPIC

    def test_body_access(self, body):
        req = AnthropicChatRequest(body)
        assert req.body is body

    def test_body_field_access(self, body):
        req = AnthropicChatRequest(body)
        assert req.body["model"] == "claude-sonnet-4-20250514"
        assert req.body["max_tokens"] == 1024

    def test_isinstance(self, body):
        req = AnthropicChatRequest(body)
        assert isinstance(req, ChatRequest)
        assert isinstance(req, AnthropicChatRequest)
        assert not isinstance(req, OpenAIChatRequest)
        assert not isinstance(req, ResponsesChatRequest)

    def test_anthropic_specific_fields(self):
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 2048,
            "system": "You are a helpful assistant.",
            "stream": True,
        }
        req = AnthropicChatRequest(body)
        assert req.body["system"] == "You are a helpful assistant."
        assert req.body["stream"] is True


class TestIsinstanceDispatch:
    """Verify the isinstance-based dispatch pattern strategies will use."""

    def _dispatch(self, request: ChatRequest) -> str:
        if isinstance(request, OpenAIChatRequest):
            return "openai_chat"
        if isinstance(request, ResponsesChatRequest):
            return "responses"
        if isinstance(request, AnthropicChatRequest):
            return "anthropic"
        return "unknown"

    def test_dispatch_openai(self):
        req = OpenAIChatRequest({"model": "gpt-4o", "messages": []})
        assert self._dispatch(req) == "openai_chat"

    def test_dispatch_responses(self):
        req = ResponsesChatRequest({"model": "gpt-4o", "input": "hi"})
        assert self._dispatch(req) == "responses"

    def test_dispatch_anthropic(self):
        req = AnthropicChatRequest({"model": "claude-sonnet-4-20250514", "messages": [], "max_tokens": 1024})
        assert self._dispatch(req) == "anthropic"


class TestMatchDispatch:
    """Verify the match/case dispatch pattern strategies will use."""

    def _dispatch(self, request: ChatRequest) -> str:
        match request:
            case OpenAIChatRequest():
                return "openai_chat"
            case ResponsesChatRequest():
                return "responses"
            case AnthropicChatRequest():
                return "anthropic"
            case _:
                return "unknown"

    def test_match_openai(self):
        req = OpenAIChatRequest({"model": "gpt-4o", "messages": []})
        assert self._dispatch(req) == "openai_chat"

    def test_match_responses(self):
        req = ResponsesChatRequest({"model": "gpt-4o", "input": "hi"})
        assert self._dispatch(req) == "responses"

    def test_match_anthropic(self):
        req = AnthropicChatRequest({"model": "claude-sonnet-4-20250514", "messages": [], "max_tokens": 1024})
        assert self._dispatch(req) == "anthropic"
