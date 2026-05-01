# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""Tests for switchyard.foundation.translation.responses_openai."""

from unittest.mock import MagicMock

from switchyard.lib.translation.responses_openai import (
    convert_chat_response_to_responses,
    convert_responses_request_to_chat_completions,
)

# ---------------------------------------------------------------------------
# Request conversion tests
# ---------------------------------------------------------------------------


class TestConvertResponsesRequestToChatCompletions:
    """Tests for convert_responses_request_to_chat_completions."""

    def test_simple_string_input(self):
        body = {
            "model": "gpt-4",
            "input": "Hello, world!",
        }
        result = convert_responses_request_to_chat_completions(body)

        assert result["model"] == "gpt-4"
        assert len(result["messages"]) == 1
        assert result["messages"][0] == {"role": "user", "content": "Hello, world!"}

    def test_instructions_becomes_system_message(self):
        body = {
            "model": "gpt-4",
            "input": "What is 2+2?",
            "instructions": "You are a math tutor.",
        }
        result = convert_responses_request_to_chat_completions(body)

        assert len(result["messages"]) == 2
        assert result["messages"][0] == {"role": "system", "content": "You are a math tutor."}
        assert result["messages"][1] == {"role": "user", "content": "What is 2+2?"}

    def test_max_output_tokens_becomes_max_tokens(self):
        body = {
            "model": "gpt-4",
            "input": "Hi",
            "max_output_tokens": 1024,
        }
        result = convert_responses_request_to_chat_completions(body)

        assert result["max_tokens"] == 1024
        assert "max_output_tokens" not in result

    def test_tools_conversion(self):
        body = {
            "model": "gpt-4",
            "input": "Get weather",
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                        },
                        "required": ["location"],
                    },
                }
            ],
        }
        result = convert_responses_request_to_chat_completions(body)

        assert len(result["tools"]) == 1
        tool = result["tools"][0]
        assert tool["type"] == "function"
        assert tool["function"]["name"] == "get_weather"
        assert tool["function"]["description"] == "Get the weather"
        assert tool["function"]["parameters"]["type"] == "object"

    def test_codex_tools_format(self):
        """Codex CLI sends tools with id/inputSchema instead of name/parameters."""
        body = {
            "model": "gpt-4",
            "input": "List files",
            "tools": [
                {
                    "id": "exec_command",
                    "description": "Runs a command in a PTY.",
                    "inputSchema": {
                        "jsonSchema": {
                            "type": "object",
                            "properties": {
                                "cmd": {"type": "string", "description": "Shell command"},
                            },
                            "required": ["cmd"],
                            "additionalProperties": False,
                        }
                    },
                },
                {
                    "id": "view_image",
                    "description": "View a local image.",
                    "inputSchema": {
                        "jsonSchema": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                            },
                            "required": ["path"],
                        }
                    },
                },
            ],
        }
        result = convert_responses_request_to_chat_completions(body)

        assert len(result["tools"]) == 2
        tool0 = result["tools"][0]
        assert tool0["type"] == "function"
        assert tool0["function"]["name"] == "exec_command"
        assert tool0["function"]["description"] == "Runs a command in a PTY."
        assert tool0["function"]["parameters"]["type"] == "object"
        assert "cmd" in tool0["function"]["parameters"]["properties"]

        tool1 = result["tools"][1]
        assert tool1["function"]["name"] == "view_image"
        assert tool1["function"]["parameters"]["required"] == ["path"]

    def test_empty_tools_filtered(self):
        """Ghost tools with empty id/name should be filtered out."""
        body = {
            "model": "gpt-4",
            "input": "Hi",
            "tools": [
                {
                    "id": "exec_command",
                    "description": "Run a command",
                    "inputSchema": {"jsonSchema": {"type": "object", "properties": {}}},
                },
                {
                    "id": "",
                    "description": "",
                    "inputSchema": {"jsonSchema": {}},
                },
            ],
        }
        result = convert_responses_request_to_chat_completions(body)

        assert len(result["tools"]) == 1
        assert result["tools"][0]["function"]["name"] == "exec_command"

    def test_tool_choice_passthrough(self):
        body = {
            "model": "gpt-4",
            "input": "Hi",
            "tool_choice": "required",
        }
        result = convert_responses_request_to_chat_completions(body)
        assert result["tool_choice"] == "required"

    def test_passthrough_params(self):
        body = {
            "model": "gpt-4",
            "input": "Hi",
            "temperature": 0.7,
            "top_p": 0.9,
            "stream": True,
        }
        result = convert_responses_request_to_chat_completions(body)

        assert result["temperature"] == 0.7
        assert result["top_p"] == 0.9
        assert result["stream"] is True

    def test_multi_turn_input_with_messages(self):
        body = {
            "model": "gpt-4",
            "input": [
                {"type": "message", "role": "user", "content": "Hello"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hi there!"}],
                },
                {"type": "message", "role": "user", "content": "How are you?"},
            ],
        }
        result = convert_responses_request_to_chat_completions(body)

        assert len(result["messages"]) == 3
        assert result["messages"][0] == {"role": "user", "content": "Hello"}
        assert result["messages"][1] == {"role": "assistant", "content": "Hi there!"}
        assert result["messages"][2] == {"role": "user", "content": "How are you?"}

    def test_multi_turn_with_function_calls_and_outputs(self):
        body = {
            "model": "gpt-4",
            "input": [
                {"type": "message", "role": "user", "content": "Get weather in SF and NY"},
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "call_id": "call_abc",
                    "arguments": '{"location": "SF"}',
                },
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "call_id": "call_def",
                    "arguments": '{"location": "NY"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_abc",
                    "output": "72F sunny",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_def",
                    "output": "65F cloudy",
                },
            ],
        }
        result = convert_responses_request_to_chat_completions(body)

        msgs = result["messages"]
        assert msgs[0] == {"role": "user", "content": "Get weather in SF and NY"}

        # Consecutive function_calls should be merged into one assistant message
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["content"] is None
        assert len(msgs[1]["tool_calls"]) == 2
        assert msgs[1]["tool_calls"][0]["id"] == "call_abc"
        assert msgs[1]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert msgs[1]["tool_calls"][1]["id"] == "call_def"

        # function_call_output -> tool messages
        assert msgs[2]["role"] == "tool"
        assert msgs[2]["tool_call_id"] == "call_abc"
        assert msgs[2]["content"] == "72F sunny"

        assert msgs[3]["role"] == "tool"
        assert msgs[3]["tool_call_id"] == "call_def"
        assert msgs[3]["content"] == "65F cloudy"

    def test_interleaved_function_calls_produce_separate_turns(self):
        """Sequential function_call/output pairs represent separate turns.

        Codex sends interleaved pairs (call A, output A, call B, output B)
        when each call was a separate LLM turn.  The transition from
        function_call_output -> function_call marks a turn boundary.
        Each turn should produce its own assistant message.
        """
        body = {
            "model": "gpt-4",
            "input": [
                {"type": "message", "role": "user", "content": "Explore the repo"},
                {
                    "type": "function_call",
                    "name": "exec_command",
                    "call_id": "call_1",
                    "arguments": '{"cmd": "ls -la"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "file1.py file2.py",
                },
                {
                    "type": "function_call",
                    "name": "str_replace_editor",
                    "call_id": "call_2",
                    "arguments": '{"filename": "AGENTS.md", "command": "view"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_2",
                    "output": "# Agents\n...",
                },
                {
                    "type": "function_call",
                    "name": "exec_command",
                    "call_id": "call_3",
                    "arguments": '{"cmd": "cat README.md"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_3",
                    "output": "# README",
                },
            ],
        }
        result = convert_responses_request_to_chat_completions(body)
        msgs = result["messages"]

        # user message
        assert msgs[0] == {"role": "user", "content": "Explore the repo"}

        # Turn 1: call_1
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["content"] is None
        assert len(msgs[1]["tool_calls"]) == 1
        assert msgs[1]["tool_calls"][0]["id"] == "call_1"
        assert msgs[1]["tool_calls"][0]["function"]["name"] == "exec_command"
        assert msgs[2] == {"role": "tool", "tool_call_id": "call_1", "content": "file1.py file2.py"}

        # Turn 2: call_2
        assert msgs[3]["role"] == "assistant"
        assert len(msgs[3]["tool_calls"]) == 1
        assert msgs[3]["tool_calls"][0]["id"] == "call_2"
        assert msgs[3]["tool_calls"][0]["function"]["name"] == "str_replace_editor"
        assert msgs[4] == {"role": "tool", "tool_call_id": "call_2", "content": "# Agents\n..."}

        # Turn 3: call_3
        assert msgs[5]["role"] == "assistant"
        assert len(msgs[5]["tool_calls"]) == 1
        assert msgs[5]["tool_calls"][0]["id"] == "call_3"
        assert msgs[5]["tool_calls"][0]["function"]["name"] == "exec_command"
        assert msgs[6] == {"role": "tool", "tool_call_id": "call_3", "content": "# README"}

        # Total: 1 user + 3 * (assistant + tool) = 7 messages
        assert len(msgs) == 7

    def test_tool_blocks_separated_by_message(self):
        """Tool blocks separated by a message should produce separate assistant messages."""
        body = {
            "model": "gpt-4",
            "input": [
                {"type": "message", "role": "user", "content": "Do task"},
                {
                    "type": "function_call",
                    "name": "tool_a",
                    "call_id": "call_a",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_a",
                    "output": "result_a",
                },
                # Assistant text response separates the two blocks
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "I found something."}],
                },
                {
                    "type": "function_call",
                    "name": "tool_b",
                    "call_id": "call_b",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_b",
                    "output": "result_b",
                },
            ],
        }
        result = convert_responses_request_to_chat_completions(body)
        msgs = result["messages"]

        # user, assistant(tool_a), tool_a, assistant_text, assistant(tool_b), tool_b
        assert msgs[0]["role"] == "user"
        assert msgs[1]["role"] == "assistant"
        assert len(msgs[1]["tool_calls"]) == 1
        assert msgs[1]["tool_calls"][0]["id"] == "call_a"
        assert msgs[2]["role"] == "tool"
        assert msgs[3] == {"role": "assistant", "content": "I found something."}
        assert msgs[4]["role"] == "assistant"
        assert len(msgs[4]["tool_calls"]) == 1
        assert msgs[4]["tool_calls"][0]["id"] == "call_b"
        assert msgs[5]["role"] == "tool"
        assert len(msgs) == 6

    def test_content_blocks_flattened(self):
        """Content blocks with input_text/output_text types should be flattened."""
        body = {
            "model": "gpt-4",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Hello "},
                        {"type": "input_text", "text": "world"},
                    ],
                },
            ],
        }
        result = convert_responses_request_to_chat_completions(body)
        assert result["messages"][0]["content"] == "Hello \nworld"


# ---------------------------------------------------------------------------
# Response conversion tests
# ---------------------------------------------------------------------------


class TestConvertChatResponseToResponses:
    """Tests for convert_chat_response_to_responses."""

    def test_text_response(self):
        response = {
            "id": "chatcmpl-123",
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        result = convert_chat_response_to_responses(response, {"model": "gpt-4"})

        assert result["id"] == "chatcmpl-123"
        assert result["object"] == "response"
        assert result["status"] == "completed"
        assert result["model"] == "gpt-4"

        assert len(result["output"]) == 1
        out = result["output"][0]
        assert out["type"] == "message"
        assert out["role"] == "assistant"
        assert out["content"][0]["type"] == "output_text"
        assert out["content"][0]["text"] == "Hello!"

    def test_tool_calls_response(self):
        response = {
            "id": "chatcmpl-456",
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"location": "SF"}',
                                },
                            },
                            {
                                "id": "call_def",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"location": "NY"}',
                                },
                            },
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 30,
                "total_tokens": 50,
            },
        }
        result = convert_chat_response_to_responses(response, {"model": "gpt-4"})

        assert result["status"] == "completed"
        # No text message, just function calls
        assert len(result["output"]) == 2
        assert result["output"][0]["type"] == "function_call"
        assert result["output"][0]["call_id"] == "call_abc"
        assert result["output"][0]["name"] == "get_weather"
        assert result["output"][0]["arguments"] == '{"location": "SF"}'

        assert result["output"][1]["type"] == "function_call"
        assert result["output"][1]["call_id"] == "call_def"

    def test_usage_mapping(self):
        response = {
            "id": "chatcmpl-789",
            "model": "gpt-4",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hi"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
        }
        result = convert_chat_response_to_responses(response, {"model": "gpt-4"})

        assert result["usage"]["input_tokens"] == 100
        assert result["usage"]["output_tokens"] == 50
        assert result["usage"]["total_tokens"] == 150

    def test_response_object_with_model_dump(self):
        """Test with a response object that has model_dump (like litellm responses)."""
        mock_response = MagicMock()
        mock_response.model_dump.return_value = {
            "id": "chatcmpl-obj",
            "model": "gpt-4",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "From object"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }

        result = convert_chat_response_to_responses(mock_response, {"model": "gpt-4"})
        assert result["output"][0]["content"][0]["text"] == "From object"

    def test_mixed_text_and_tool_calls(self):
        response = {
            "id": "chatcmpl-mixed",
            "model": "gpt-4",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Let me check that.",
                        "tool_calls": [
                            {
                                "id": "call_123",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"query": "test"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }
        result = convert_chat_response_to_responses(response, {"model": "gpt-4"})

        assert len(result["output"]) == 2
        assert result["output"][0]["type"] == "message"
        assert result["output"][0]["content"][0]["text"] == "Let me check that."
        assert result["output"][1]["type"] == "function_call"
        assert result["output"][1]["name"] == "lookup"
