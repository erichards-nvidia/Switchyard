# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""Tests for ChatRequestTranslationEngine."""

import copy

import pytest

from switchyard.lib.chat_request.anthropic import AnthropicChatRequest
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.chat_request.openai_responses import ResponsesChatRequest
from switchyard.lib.translation.request_engine import ChatRequestTranslationEngine

E = ChatRequestTranslationEngine


# =========================================================================
# to_openai_chat
# =========================================================================


class TestToOpenAIChat:
    def test_openai_passthrough(self):
        """OpenAIChatRequest passes through unchanged (same object)."""
        body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
        req = OpenAIChatRequest(body)
        result = E.to_openai_chat(req)
        assert result is req

    def test_anthropic_to_openai_basic(self):
        """AnthropicChatRequest is converted to OpenAIChatRequest."""
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
            "system": "Be helpful.",
        }
        req = AnthropicChatRequest(body)
        result = E.to_openai_chat(req)

        assert isinstance(result, OpenAIChatRequest)
        msgs = result.body["messages"]
        # System prompt becomes first message
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "Be helpful."
        # User message follows
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"] == "Hello"
        assert result.body["model"] == "claude-sonnet-4-20250514"

    def test_anthropic_to_openai_with_tools(self):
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
        result = E.to_openai_chat(req)

        assert isinstance(result, OpenAIChatRequest)
        tools = result.body.get("tools", [])
        assert len(tools) == 1
        assert tools[0]["function"]["name"] == "get_weather"

    def test_anthropic_to_openai_does_not_mutate_original(self):
        """The original AnthropicChatRequest body is not modified."""
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        }
        original = copy.deepcopy(body)
        req = AnthropicChatRequest(body)
        E.to_openai_chat(req)
        assert req.body == original

    def test_responses_to_openai_basic(self):
        """ResponsesChatRequest is converted to OpenAIChatRequest."""
        body = {
            "model": "gpt-4o",
            "input": "Hello world",
            "instructions": "Be brief.",
        }
        req = ResponsesChatRequest(body)
        result = E.to_openai_chat(req)

        assert isinstance(result, OpenAIChatRequest)
        msgs = result.body["messages"]
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "Be brief."
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"] == "Hello world"

    def test_responses_to_openai_with_tools(self):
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
        result = E.to_openai_chat(req)

        tools = result.body.get("tools", [])
        assert len(tools) == 1
        assert tools[0]["function"]["name"] == "get_weather"

    def test_responses_to_openai_does_not_mutate_original(self):
        """The original ResponsesChatRequest body is not modified."""
        body = {"model": "gpt-4o", "input": "Hi"}
        original = copy.deepcopy(body)
        req = ResponsesChatRequest(body)
        E.to_openai_chat(req)
        assert req.body == original

    def test_anthropic_only_top_level_fields_dropped(self):
        """Anthropic-only fields must not leak into the OpenAI request — the
        OpenAI SDK rejects them with TypeError at call time.

        Claude Code sends several of these on every request (``thinking`` for
        extended thinking, ``cache_control`` for prompt caching,
        ``context_management`` for long-context management, ``container`` for
        Claude containers). Including a synthetic ``made_up_beta_field`` to
        assert the whitelist strategy also handles future Anthropic-only
        fields we don't know about yet.
        """
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
            "thinking": {"type": "enabled", "budget_tokens": 8000},
            "cache_control": {"type": "ephemeral"},
            "container": "my-container",
            "inference_geo": "us-east-1",
            "output_config": {"some": "config"},
            "context_management": {"strategy": "auto"},
            "made_up_beta_field": "future-proofing",
        }
        req = AnthropicChatRequest(body)
        result = E.to_openai_chat(req)
        for field in (
            "thinking", "cache_control", "container", "inference_geo",
            "output_config", "context_management", "made_up_beta_field",
        ):
            assert field not in result.body, (
                f"{field!r} leaked into OpenAI request — "
                "OpenAI SDK would reject with TypeError"
            )


# =========================================================================
# to_anthropic
# =========================================================================


class TestToAnthropic:
    def test_anthropic_passthrough(self):
        """AnthropicChatRequest passes through unchanged."""
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        }
        req = AnthropicChatRequest(body)
        result = E.to_anthropic(req)
        assert result is req

    def test_openai_to_anthropic(self):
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
        result = E.to_anthropic(req)

        assert isinstance(result, AnthropicChatRequest)
        assert result.body["system"] == "Be helpful."
        assert result.body["model"] == "gpt-4o"

    def test_responses_to_anthropic_not_implemented(self):
        """Responses → Anthropic is not implemented in Phase 1."""
        body = {"model": "gpt-4o", "input": "Hi"}
        req = ResponsesChatRequest(body)
        with pytest.raises(NotImplementedError):
            E.to_anthropic(req)


# =========================================================================
# to_responses
# =========================================================================


class TestToResponses:
    def test_responses_passthrough(self):
        """ResponsesChatRequest passes through unchanged."""
        body = {"model": "gpt-4o", "input": "Hi"}
        req = ResponsesChatRequest(body)
        result = E.to_responses(req)
        assert result is req

    def test_openai_to_responses_not_implemented(self):
        """OpenAI → Responses is not implemented in Phase 1."""
        body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
        req = OpenAIChatRequest(body)
        with pytest.raises(NotImplementedError):
            E.to_responses(req)

    def test_anthropic_to_responses_not_implemented(self):
        """Anthropic → Responses is not implemented in Phase 1."""
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1024,
        }
        req = AnthropicChatRequest(body)
        with pytest.raises(NotImplementedError):
            E.to_responses(req)
