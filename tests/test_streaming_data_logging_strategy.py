"""Unit tests for NemoSwitchyardStreamingDataLoggingStrategy (streaming and non-streaming)."""

import json
import tempfile
from pathlib import Path
import pytest

from nemo_switchyard.proxy_context import ProxyContext
from nemo_switchyard.strategy.nemo_switchyard_streaming_data_logging_strategy import (
    NemoSwitchyardStreamingDataLoggingStrategy,
)
from nemo_switchyard.nemo_switchyard_streaming_data_logging_strategy_config import (
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)


def _collect_log_entries(log_dir: Path) -> list[dict]:
    """Read all JSON trace files from log_dir and return parsed entries."""
    entries = []
    for p in sorted(log_dir.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            entries.append(json.load(f))
    return entries


class TestNonStreamingMode:
    """Tests for non-streaming response handling (stream=False)."""

    @pytest.fixture
    def log_dir(self):
        """Temporary directory for trace logs."""
        with tempfile.TemporaryDirectory() as d:
            yield Path(d)

    @pytest.fixture
    def ctx(self):
        """ProxyContext with original_request for logging."""
        return ProxyContext(
            metadata={
                "original_request": {
                    "model": "gpt-4",
                    "messages": [
                        {"role": "user", "content": "Say hello"},
                    ],
                }
            }
        )

    @pytest.mark.asyncio
    async def test_non_streaming_dict_response_logs_trace(self, log_dir, ctx):
        """Non-streaming response as dict is logged and response is passed through."""
        config = NemoSwitchyardStreamingDataLoggingStrategyConfig(log_dir=str(log_dir))
        strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Hello!",
                        "tool_calls": None,
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
            },
        }

        result = await strategy.aprocess(ctx, response)
        strategy.flush()

        assert result is response
        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1
        entry = entries[0]
        assert "messages" in entry
        assert entry["messages"][-1]["role"] == "assistant"
        assert entry["messages"][-1]["content"] == "Hello!"
        assert entry["token_count"]["prompt_tokens"] == 10
        assert entry["token_count"]["completion_tokens"] == 2

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_non_streaming_object_response_logs_trace(self, log_dir, ctx):
        """Non-streaming response as object (e.g. OpenAI model) is logged."""
        config = NemoSwitchyardStreamingDataLoggingStrategyConfig(log_dir=str(log_dir))
        strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

        # Use a simple object without __aiter__/__anext__ so it is not treated as a stream
        class Usage:
            prompt_tokens = 5
            completion_tokens = 3
            total_tokens = 8

        class Message:
            content = "Hi there"
            tool_calls = None
            reasoning_content = None

        class Choice:
            message = Message()

        class Response:
            choices = [Choice()]
            usage = Usage()

        response = Response()
        result = await strategy.aprocess(ctx, response)
        strategy.flush()

        assert result is response
        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1
        entry = entries[0]
        assert entry["messages"][-1]["content"] == "Hi there"
        assert entry["token_count"]["prompt_tokens"] == 5
        assert entry["token_count"]["completion_tokens"] == 3

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_non_streaming_response_with_tool_calls(self, log_dir, ctx):
        """Non-streaming response with tool_calls is extracted and logged."""
        config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=str(log_dir),
            include_tool_calls=True,
        )
        strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {"name": "bash", "arguments": '{"cmd": "ls"}'},
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

        await strategy.aprocess(ctx, response)
        strategy.flush()

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1
        entry = entries[0]
        assert entry["messages"][-1]["tool_calls"] == [
            {"id": "call_abc", "type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}
        ]

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_non_streaming_response_with_reasoning_content(self, log_dir, ctx):
        """Non-streaming response with reasoning_content (e.g. o1) is logged; pair format includes it."""
        config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=str(log_dir),
            processor_type="pair",
        )
        strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "The answer is 4.",
                        "reasoning_content": "Let me add 2+2.",
                        "tool_calls": None,
                    }
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 10, "total_tokens": 12},
        }

        await strategy.aprocess(ctx, response)
        strategy.flush()

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1
        entry = entries[0]
        assert entry["response"]["choices"][0]["message"]["content"] == "The answer is 4."
        assert entry["response"]["choices"][0]["message"]["reasoning_content"] == "Let me add 2+2."

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_non_streaming_no_choices_passthrough(self, log_dir, ctx):
        """When response has no choices, nothing is logged and data is passed through."""
        config = NemoSwitchyardStreamingDataLoggingStrategyConfig(log_dir=str(log_dir))
        strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

        data = {"id": "chat-123", "usage": None}

        result = await strategy.aprocess(ctx, data)
        strategy.flush()

        assert result is data
        entries = _collect_log_entries(log_dir)
        assert len(entries) == 0

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_non_streaming_pair_processor_writes_request_response(self, log_dir, ctx):
        """With processor_type=pair, written entry has request and response in OpenCode trace format."""
        config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=str(log_dir),
            processor_type="pair",
            provider_id="openai",
            agent="test-agent",
        )
        strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

        response = {
            "choices": [
                {"message": {"role": "assistant", "content": "Done.", "tool_calls": None}}
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
        }

        await strategy.aprocess(ctx, response)
        strategy.flush()

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1
        entry = entries[0]
        assert "request" in entry
        assert "response" in entry
        assert entry["request"]["model"] == "gpt-4"
        assert entry["request"]["messages"] == [{"role": "user", "content": "Say hello"}]
        assert entry["response"] is not None
        assert entry["providerID"] == "openai"
        assert entry["agent"] == "test-agent"
        assert "sessionID" in entry
        assert "requestID" in entry

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_non_streaming_empty_choices_list_no_log(self, log_dir, ctx):
        """Response with choices=[] does not log (no first choice)."""
        config = NemoSwitchyardStreamingDataLoggingStrategyConfig(log_dir=str(log_dir))
        strategy = NemoSwitchyardStreamingDataLoggingStrategy(config)

        response = {"choices": [], "usage": None}

        result = await strategy.aprocess(ctx, response)
        strategy.flush()

        assert result is response
        entries = _collect_log_entries(log_dir)
        assert len(entries) == 0

        strategy.shutdown()
