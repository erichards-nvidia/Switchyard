# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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

    def test_openai_to_anthropic_developer_and_system_concat(self):
        """OpenAI developer/system messages must not leak as invalid Anthropic roles."""
        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "System rules."},
                {"role": "developer", "content": "Developer rules."},
                {"role": "user", "content": "Hello"},
            ],
        }
        req = OpenAIChatRequest(body)
        result = E.to_anthropic(req)

        assert result.body["system"] == "System rules.\n\nDeveloper rules."
        assert [m["role"] for m in result.body["messages"]] == ["user"]

    def test_openai_to_anthropic_uses_max_completion_tokens(self):
        body = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_completion_tokens": 512,
        }
        req = OpenAIChatRequest(body)
        result = E.to_anthropic(req)
        assert result.body["max_tokens"] == 512

    def test_openai_to_anthropic_maps_reasoning_effort(self):
        body = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "high",
        }
        req = OpenAIChatRequest(body)
        result = E.to_anthropic(req)
        assert result.body["thinking"] == {"type": "adaptive"}
        assert result.body["output_config"] == {"effort": "high"}

    def test_openai_to_anthropic_maps_image_url_content(self):
        body = {
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://example.test/image.png",
                            },
                        },
                    ],
                }
            ],
        }
        req = OpenAIChatRequest(body)
        result = E.to_anthropic(req)
        content = result.body["messages"][0]["content"]
        assert content == [
            {"type": "text", "text": "Describe"},
            {
                "type": "image",
                "source": {
                    "type": "url",
                    "url": "https://example.test/image.png",
                },
            },
        ]

    def test_openai_to_anthropic_merges_consecutive_tool_results(self):
        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "call tools"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "a", "arguments": "{}"},
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "b", "arguments": "{}"},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "one"},
                {"role": "tool", "tool_call_id": "call_2", "content": "two"},
            ],
        }
        req = OpenAIChatRequest(body)
        result = E.to_anthropic(req)

        tool_result_msg = result.body["messages"][2]
        assert tool_result_msg["role"] == "user"
        assert tool_result_msg["content"] == [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "one"},
            {"type": "tool_result", "tool_use_id": "call_2", "content": "two"},
        ]

    def test_anthropic_tool_result_followup_text_is_preserved(self):
        body = {
            "model": "claude-sonnet-4-20250514",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "72F",
                        },
                        {"type": "text", "text": "Now summarize it."},
                    ],
                }
            ],
            "max_tokens": 1024,
        }
        req = AnthropicChatRequest(body)
        result = E.to_openai_chat(req)
        assert result.body["messages"] == [
            {"role": "tool", "tool_call_id": "toolu_1", "content": "72F"},
            {"role": "user", "content": "Now summarize it."},
        ]

    def test_openai_to_anthropic_sanitizes_tool_call_ids(self):
        """Tool call IDs and matching tool results must stay valid together."""
        invalid_id = "call.bad:id/with space"
        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "search"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": invalid_id,
                            "type": "function",
                            "function": {
                                "name": "search",
                                "arguments": '{"q":"test"}',
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": invalid_id,
                    "content": "ok",
                },
            ],
            "max_tokens": 1024,
        }
        req = OpenAIChatRequest(body)

        result = E.to_anthropic(req)

        messages = result.body["messages"]
        sanitized_id = "call_bad_id_with_space"
        assert messages[1]["content"][0]["id"] == sanitized_id
        assert messages[2]["content"][0]["tool_use_id"] == sanitized_id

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
