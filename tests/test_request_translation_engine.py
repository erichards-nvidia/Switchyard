"""Tests for ChatRequestTranslationEngine."""

import copy

import pytest

from nemo_switchyard.chat_request.anthropic import AnthropicChatRequest
from nemo_switchyard.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.chat_request.openai_responses import ResponsesChatRequest
from nemo_switchyard.translation.request_engine import ChatRequestTranslationEngine


@pytest.fixture
def engine():
    return ChatRequestTranslationEngine()


# =========================================================================
# to_openai_chat
# =========================================================================


class TestToOpenAIChat:
    def test_openai_passthrough(self, engine):
        """OpenAIChatRequest passes through unchanged (same object)."""
        body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
        req = OpenAIChatRequest(body)
        result = engine.to_openai_chat(req)
        assert result is req

    def test_anthropic_to_openai_basic(self, engine):
        """AnthropicChatRequest is converted to OpenAIChatRequest."""
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
            "system": "Be helpful.",
        }
        req = AnthropicChatRequest(body)
        result = engine.to_openai_chat(req)

        assert isinstance(result, OpenAIChatRequest)
        msgs = result.body["messages"]
        # System prompt becomes first message
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "Be helpful."
        # User message follows
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"] == "Hello"
        assert result.body["model"] == "claude-sonnet-4-20250514"

    def test_anthropic_to_openai_with_tools(self, engine):
        """Anthropic tools are converted to OpenAI tool format."""
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "What's the weather?"}],
            "max_tokens": 1024,
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get weather for a location",
                    "input_schema": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                    },
                }
            ],
        }
        req = AnthropicChatRequest(body)
        result = engine.to_openai_chat(req)

        assert isinstance(result, OpenAIChatRequest)
        tools = result.body.get("tools", [])
        assert len(tools) == 1
        assert tools[0]["function"]["name"] == "get_weather"

    def test_anthropic_to_openai_does_not_mutate_original(self, engine):
        """The original AnthropicChatRequest body is not modified."""
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        }
        original = copy.deepcopy(body)
        req = AnthropicChatRequest(body)
        engine.to_openai_chat(req)
        assert req.body == original

    def test_responses_to_openai_basic(self, engine):
        """ResponsesChatRequest is converted to OpenAIChatRequest."""
        body = {
            "model": "gpt-4o",
            "input": "Hello world",
            "instructions": "Be brief.",
        }
        req = ResponsesChatRequest(body)
        result = engine.to_openai_chat(req)

        assert isinstance(result, OpenAIChatRequest)
        msgs = result.body["messages"]
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "Be brief."
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"] == "Hello world"

    def test_responses_to_openai_with_tools(self, engine):
        """Responses API tools are converted to OpenAI tool format."""
        body = {
            "model": "gpt-4o",
            "input": "Get weather",
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"loc": {"type": "string"}},
                    },
                }
            ],
        }
        req = ResponsesChatRequest(body)
        result = engine.to_openai_chat(req)

        tools = result.body.get("tools", [])
        assert len(tools) == 1
        assert tools[0]["function"]["name"] == "get_weather"

    def test_responses_to_openai_does_not_mutate_original(self, engine):
        """The original ResponsesChatRequest body is not modified."""
        body = {"model": "gpt-4o", "input": "Hi"}
        original = copy.deepcopy(body)
        req = ResponsesChatRequest(body)
        engine.to_openai_chat(req)
        assert req.body == original


# =========================================================================
# to_anthropic
# =========================================================================


class TestToAnthropic:
    def test_anthropic_passthrough(self, engine):
        """AnthropicChatRequest passes through unchanged."""
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        }
        req = AnthropicChatRequest(body)
        result = engine.to_anthropic(req)
        assert result is req

    def test_openai_to_anthropic(self, engine):
        """OpenAIChatRequest is converted to AnthropicChatRequest."""
        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Hello"},
            ],
            "max_tokens": 1024,
        }
        req = OpenAIChatRequest(body)
        result = engine.to_anthropic(req)

        assert isinstance(result, AnthropicChatRequest)
        assert result.body["system"] == "Be helpful."
        assert result.body["model"] == "gpt-4o"

    def test_responses_to_anthropic_not_implemented(self, engine):
        """Responses → Anthropic is not implemented in Phase 1."""
        body = {"model": "gpt-4o", "input": "Hi"}
        req = ResponsesChatRequest(body)
        with pytest.raises(NotImplementedError):
            engine.to_anthropic(req)


# =========================================================================
# to_responses
# =========================================================================


class TestToResponses:
    def test_responses_passthrough(self, engine):
        """ResponsesChatRequest passes through unchanged."""
        body = {"model": "gpt-4o", "input": "Hi"}
        req = ResponsesChatRequest(body)
        result = engine.to_responses(req)
        assert result is req

    def test_openai_to_responses_not_implemented(self, engine):
        """OpenAI → Responses is not implemented in Phase 1."""
        body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
        req = OpenAIChatRequest(body)
        with pytest.raises(NotImplementedError):
            engine.to_responses(req)

    def test_anthropic_to_responses_not_implemented(self, engine):
        """Anthropic → Responses is not implemented in Phase 1."""
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        }
        req = AnthropicChatRequest(body)
        with pytest.raises(NotImplementedError):
            engine.to_responses(req)
