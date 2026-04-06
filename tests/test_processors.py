"""Tests for log entry processors."""

import json
import pytest
from unittest.mock import MagicMock

from nemo_switchyard.log_format import (
    LogFormatter,
    LogFormatterInput,
    MessageHistoryFormatter,
    PairFormatter,
)


class TestLogFormatterInput:
    """Tests for LogFormatterInput dataclass."""

    def test_create_processor_input(self):
        """Should create processor input with all fields."""
        ctx = MagicMock()
        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="Hello, world!",
            tool_calls=[{"id": "call_1", "name": "bash"}],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            original_request={"model": "gpt-4", "messages": []},
        )

        assert input_data.ctx == ctx
        assert input_data.accumulated_content == "Hello, world!"
        assert input_data.tool_calls == [{"id": "call_1", "name": "bash"}]
        assert input_data.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        assert input_data.original_request == {"model": "gpt-4", "messages": []}


class TestMessageHistoryFormatter:
    """Tests for MessageHistoryFormatter."""

    def test_process_basic_conversation(self):
        """Should process a basic conversation."""
        processor = MessageHistoryFormatter()
        ctx = MagicMock()

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="Hello! How can I help you?",
            tool_calls=[],
            usage={"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
            original_request={
                "model": "gpt-4",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Hi there!"},
                ],
            },
        )

        entry = processor.process(input_data)

        assert "uuid" in entry
        assert entry["is_valid"] is True
        assert len(entry["messages"]) == 3
        assert entry["messages"][0]["role"] == "system"
        assert entry["messages"][1]["role"] == "user"
        assert entry["messages"][2]["role"] == "assistant"
        assert entry["messages"][2]["content"] == "Hello! How can I help you?"
        assert entry["token_count"]["prompt_tokens"] == 10
        assert entry["token_count"]["completion_tokens"] == 8
        assert entry["token_count"]["total_tokens"] == 18

    def test_exclude_system_prompt(self):
        """Should exclude system prompt when configured."""
        processor = MessageHistoryFormatter(include_system_prompt=False)
        ctx = MagicMock()

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="Hello!",
            tool_calls=[],
            usage={},
            original_request={
                "model": "gpt-4",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Hi!"},
                ],
            },
        )

        entry = processor.process(input_data)

        assert len(entry["messages"]) == 2
        assert entry["messages"][0]["role"] == "user"
        assert entry["messages"][1]["role"] == "assistant"

    def test_include_tool_calls(self):
        """Should include tool calls in assistant message."""
        processor = MessageHistoryFormatter(include_tool_calls=True)
        ctx = MagicMock()

        tool_calls = [
            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}
        ]

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="",
            tool_calls=tool_calls,
            usage={},
            original_request={"model": "gpt-4", "messages": [{"role": "user", "content": "List files"}]},
        )

        entry = processor.process(input_data)

        assert entry["messages"][-1]["tool_calls"] == tool_calls

    def test_exclude_tool_calls(self):
        """Should exclude tool calls when configured."""
        processor = MessageHistoryFormatter(include_tool_calls=False)
        ctx = MagicMock()

        tool_calls = [
            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}
        ]

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="",
            tool_calls=tool_calls,
            usage={},
            original_request={"model": "gpt-4", "messages": [{"role": "user", "content": "List files"}]},
        )

        entry = processor.process(input_data)

        assert "tool_calls" not in entry["messages"][-1]

    def test_truncate_content(self):
        """Should truncate content when exceeding limit."""
        processor = MessageHistoryFormatter(max_content_length=10)
        ctx = MagicMock()

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="This is a very long response that should be truncated",
            tool_calls=[],
            usage={},
            original_request={"model": "gpt-4", "messages": []},
        )

        entry = processor.process(input_data)

        assert entry["messages"][-1]["content"] == "This is a ...[truncated]"

    def test_extract_tools_from_request(self):
        """Should extract tools from request."""
        processor = MessageHistoryFormatter()
        ctx = MagicMock()

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="I'll help you.",
            tool_calls=[],
            usage={},
            original_request={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "description": "Run a bash command",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
            },
        )

        entry = processor.process(input_data)

        assert len(entry["tools"]) == 1
        assert entry["tools"][0]["id"] == "bash"
        assert entry["tools"][0]["description"] == "Run a bash command"

    def test_tool_choice_string(self):
        """Should handle string tool_choice."""
        processor = MessageHistoryFormatter()
        ctx = MagicMock()

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="",
            tool_calls=[],
            usage={},
            original_request={"model": "gpt-4", "messages": [], "tool_choice": "required"},
        )

        entry = processor.process(input_data)

        assert entry["tool_choice"] == "required"

    def test_tool_choice_dict(self):
        """Should handle dict tool_choice."""
        processor = MessageHistoryFormatter()
        ctx = MagicMock()

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="",
            tool_calls=[],
            usage={},
            original_request={"model": "gpt-4", "messages": [], "tool_choice": {"type": "function"}},
        )

        entry = processor.process(input_data)

        assert entry["tool_choice"] == "function"


class TestPairFormatter:
    """Tests for PairFormatter."""

    def test_create_trace_entry_structure(self):
        """Should create trace entry with correct structure."""
        processor = PairFormatter(provider_id="openai", agent="default")
        entry = processor.create_trace_entry({
            "model": "gpt-4",
            "messages": [
                {"role": "system", "content": "System prompt"},
                {"role": "user", "content": "Hello"},
            ],
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 32000,
            "_proxy_session_id": "test-session",  # Session ID from header
        })

        assert entry["sessionID"] == "test-session"
        assert entry["providerID"] == "openai"
        assert entry["modelID"] == "gpt-4"
        assert entry["agent"] == "default"
        assert entry["request"]["messages"] == [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Hello"},
        ]
        assert entry["request"]["temperature"] == 0.7
        assert entry["request"]["top_p"] == 0.9
        assert entry["request"]["max_tokens"] == 32000
        assert entry["response"] is None
        assert entry["error"] is None
        assert entry["duration"] is None

    def test_update_trace_with_response(self):
        """Should update trace entry with response data."""
        processor = PairFormatter()
        entry = processor.create_trace_entry({"model": "gpt-4", "messages": []})

        processor.update_trace_with_response(
            entry,
            accumulated_content="Hello, world!",
            tool_calls=[],
            usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            duration=1234,
        )

        assert entry["response"] is not None
        assert entry["response"]["choices"][0]["finish_reason"] == "stop"
        assert entry["response"]["usage"]["prompt_tokens"] == 100
        assert entry["response"]["usage"]["completion_tokens"] == 50
        assert entry["response"]["choices"][0]["message"]["content"] == "Hello, world!"
        assert entry["duration"] == 1234

    def test_handle_error(self):
        """Should handle errors in trace entry."""
        processor = PairFormatter()
        entry = processor.create_trace_entry({"model": "gpt-4", "messages": []})

        error = ValueError("Test error")
        processor.update_trace_with_response(entry, "", [], {}, error=error)

        assert entry["error"] is not None
        assert entry["error"]["name"] == "ValueError"
        assert entry["error"]["message"] == "Test error"

    def test_tool_calls_in_response(self):
        """Should include tool calls in response."""
        processor = PairFormatter()
        entry = processor.create_trace_entry({"model": "gpt-4", "messages": []})

        processor.update_trace_with_response(
            entry,
            accumulated_content="",
            tool_calls=[
                {"id": "call_1", "name": "bash", "input": {"command": "ls -la"}},
                {"id": "call_2", "name": "read_file", "input": {"path": "test.txt"}},
            ],
            usage={},
        )

        tool_calls = entry["response"]["choices"][0]["message"]["tool_calls"]
        assert len(tool_calls) == 2
        assert tool_calls[0]["function"]["name"] == "bash"
        assert tool_calls[1]["function"]["name"] == "read_file"
        assert entry["response"]["choices"][0]["finish_reason"] == "tool_calls"

    def test_tools_dict_to_array(self):
        """Should convert tools dict to array."""
        processor = PairFormatter()
        entry = processor.create_trace_entry({
            "model": "gpt-4",
            "messages": [],
            "tools": {"bash": {"name": "bash"}, "read": {"name": "read"}},  # dict format
        })

        assert entry["request"]["tools"] == [{"name": "bash"}, {"name": "read"}]

    def test_tools_list_passthrough(self):
        """Should pass through tools list unchanged."""
        processor = PairFormatter()
        tools = [{"type": "function", "function": {"name": "bash"}}]
        entry = processor.create_trace_entry({
            "model": "gpt-4",
            "messages": [],
            "tools": tools,
        })

        assert entry["request"]["tools"] == tools

    def test_tools_none(self):
        """Should handle None tools."""
        processor = PairFormatter()
        entry = processor.create_trace_entry({
            "model": "gpt-4",
            "messages": [],
        })

        assert entry["request"]["tools"] is None

    def test_process_combines_create_and_update(self):
        """Should combine create and update in single process call."""
        processor = PairFormatter(provider_id="test-provider")
        ctx = MagicMock()

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="Hello!",
            tool_calls=[],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            original_request={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "Hi"}],
                "_proxy_session_id": "test-session",  # Session ID from header
            },
        )

        entry = processor.process(input_data)

        assert entry["sessionID"] == "test-session"
        assert entry["providerID"] == "test-provider"
        assert entry["response"] is not None
        assert entry["response"]["choices"][0]["message"]["content"] == "Hello!"
        assert entry["response"]["usage"]["prompt_tokens"] == 10

    def test_request_id_format(self):
        """Should generate request ID with correct format."""
        processor = PairFormatter()
        request_id = processor._generate_request_id()

        assert request_id.startswith("trace_")
        parts = request_id.split("_")
        assert len(parts) == 3

    def test_system_info_included(self):
        """Should include system info when configured."""
        processor = PairFormatter(include_system_info=True)
        entry = processor.create_trace_entry({"model": "gpt-4", "messages": []})
        processor.update_trace_with_response(entry, "test", [], {})

        assert entry["system"] is not None
        assert "platform" in entry["system"]
        assert "python_version" in entry["system"]

    def test_system_info_excluded(self):
        """Should exclude system info when configured."""
        processor = PairFormatter(include_system_info=False)
        entry = processor.create_trace_entry({"model": "gpt-4", "messages": []})
        processor.update_trace_with_response(entry, "test", [], {})

        assert entry["system"] is None

    def test_format_tool_calls_with_function_format(self):
        """Should handle tool calls in function format."""
        processor = PairFormatter()

        tool_calls = [
            {"id": "call_1", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}
        ]

        formatted = processor._format_tool_calls(tool_calls)

        assert len(formatted) == 1
        assert formatted[0]["id"] == "call_1"
        assert formatted[0]["type"] == "function"
        assert formatted[0]["function"]["name"] == "bash"
        assert formatted[0]["function"]["arguments"] == '{"cmd": "ls"}'

    def test_format_tool_calls_with_input_format(self):
        """Should handle tool calls in input format."""
        processor = PairFormatter()

        tool_calls = [
            {"id": "call_1", "name": "bash", "input": {"cmd": "ls"}}
        ]

        formatted = processor._format_tool_calls(tool_calls)

        assert len(formatted) == 1
        assert formatted[0]["function"]["name"] == "bash"
        # Input dict should be JSON stringified
        assert formatted[0]["function"]["arguments"] == '{"cmd": "ls"}'

    def test_truncate_content(self):
        """Should truncate content when exceeding limit."""
        processor = PairFormatter(max_content_length=10)
        entry = processor.create_trace_entry({"model": "gpt-4", "messages": []})

        processor.update_trace_with_response(
            entry,
            accumulated_content="This is a very long response",
            tool_calls=[],
            usage={},
        )

        assert entry["response"]["choices"][0]["message"]["content"] == "This is a ...[truncated]"

    def test_cache_tokens_in_usage(self):
        """Should include cache tokens in usage."""
        processor = PairFormatter()
        entry = processor.create_trace_entry({"model": "gpt-4", "messages": []})

        processor.update_trace_with_response(
            entry,
            accumulated_content="test",
            tool_calls=[],
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
                "cache_read_tokens": 20,
                "cache_write_tokens": 30,
            },
        )

        usage = entry["response"]["usage"]
        assert usage["cache_read_tokens"] == 20
        assert usage["cache_write_tokens"] == 30

    def test_generate_session_id_when_not_provided(self):
        """Should generate session ID when not provided in request."""
        processor = PairFormatter()
        # No _proxy_session_id in request - should generate UUID
        entry = processor.create_trace_entry({"model": "gpt-4", "messages": []})

        assert entry["sessionID"] is not None
        assert len(entry["sessionID"]) > 0

    def test_actual_model_override_from_context(self):
        """Should parse actual model from context and extract provider/model."""
        processor = PairFormatter()
        ctx = MagicMock()
        # Simulate the OpenAI client strategy setting the actual model
        ctx.metadata = {"_proxy_actual_model": "nvidia/openai/gpt-oss-20b"}

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="Hello!",
            tool_calls=[],
            usage={},
            original_request={
                "model": "gpt-4",  # Original request has different model
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        entry = processor.process(input_data)

        # modelID should be parsed from actual model (split on last /)
        assert entry["modelID"] == "gpt-oss-20b"
        # providerID should be extracted from actual model
        assert entry["providerID"] == "nvidia/openai"
        # request.model should preserve the original request model
        assert entry["request"]["model"] == "gpt-4"

    def test_falls_back_to_request_model_when_no_override(self):
        """Should use request model when no actual model in context."""
        processor = PairFormatter(provider_id="default-provider")
        ctx = MagicMock()
        ctx.metadata = {}  # No _proxy_actual_model set

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="Hello!",
            tool_calls=[],
            usage={},
            original_request={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

        entry = processor.process(input_data)

        # modelID should fall back to request model (not parsed, no override)
        assert entry["modelID"] == "gpt-4"
        # providerID should use the configured default
        assert entry["providerID"] == "default-provider"
        assert entry["request"]["model"] == "gpt-4"

    def test_parse_model_string(self):
        """Should parse model string into provider and model name."""
        processor = PairFormatter()

        # Test with multiple slashes - split on last /
        provider, model = processor._parse_model_string("nvidia/openai/gpt-oss-20b")
        assert provider == "nvidia/openai"
        assert model == "gpt-oss-20b"

        # Test with single slash
        provider, model = processor._parse_model_string("openai/gpt-4")
        assert provider == "openai"
        assert model == "gpt-4"

        # Test without slash - no provider
        provider, model = processor._parse_model_string("gpt-4")
        assert provider is None
        assert model == "gpt-4"

        # Test empty string
        provider, model = processor._parse_model_string("")
        assert provider is None
        assert model == ""

    def test_model_without_slash_keeps_configured_provider(self):
        """Should keep configured providerID when model has no slash."""
        processor = PairFormatter(provider_id="configured-provider")
        ctx = MagicMock()
        ctx.metadata = {"_proxy_actual_model": "gpt-4"}  # No slash in model

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="Hello!",
            tool_calls=[],
            usage={},
            original_request={"model": "gpt-4", "messages": []},
        )

        entry = processor.process(input_data)

        # No provider parsed, so should keep the configured one
        assert entry["providerID"] == "configured-provider"
        assert entry["modelID"] == "gpt-4"

    def test_reasoning_content_in_response(self):
        """Should include reasoning_content in response when provided."""
        processor = PairFormatter()
        entry = processor.create_trace_entry({"model": "o1", "messages": []})

        processor.update_trace_with_response(
            entry,
            accumulated_content="The answer is 42.",
            tool_calls=[],
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            reasoning_content="Let me think step by step...",
        )

        message = entry["response"]["choices"][0]["message"]
        assert message["content"] == "The answer is 42."
        assert message["reasoning_content"] == "Let me think step by step..."

    def test_reasoning_content_via_process(self):
        """Should pass reasoning_content through process() method."""
        processor = PairFormatter()
        ctx = MagicMock()
        ctx.metadata = {}

        input_data = LogFormatterInput(
            ctx=ctx,
            accumulated_content="Final answer: 42",
            tool_calls=[],
            usage={"prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150},
            original_request={"model": "o1", "messages": []},
            reasoning_content="Step 1: Consider the question...",
        )

        entry = processor.process(input_data)

        message = entry["response"]["choices"][0]["message"]
        assert message["content"] == "Final answer: 42"
        assert message["reasoning_content"] == "Step 1: Consider the question..."

    def test_reasoning_content_none_when_not_provided(self):
        """Should have reasoning_content as None when not provided."""
        processor = PairFormatter()
        entry = processor.create_trace_entry({"model": "gpt-4", "messages": []})

        processor.update_trace_with_response(
            entry,
            accumulated_content="Hello!",
            tool_calls=[],
            usage={},
        )

        message = entry["response"]["choices"][0]["message"]
        assert message["reasoning_content"] is None


class TestLogFormatterAbstract:
    """Tests for LogFormatter abstract base class."""

    def test_cannot_instantiate_abstract_class(self):
        """Should not be able to instantiate abstract class."""
        with pytest.raises(TypeError):
            LogFormatter()

    def test_subclass_must_implement_process(self):
        """Subclass must implement process method."""

        class IncompleteProcessor(LogFormatter):
            pass

        with pytest.raises(TypeError):
            IncompleteProcessor()
