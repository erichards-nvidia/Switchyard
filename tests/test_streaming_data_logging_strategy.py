"""Unit tests for NemoSwitchyardStreamingDataLoggingStrategy (streaming and non-streaming)."""

import json
import time
import tempfile
from pathlib import Path
import pytest

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.strategy.nemo_switchyard_streaming_data_logging_strategy import (
    NemoSwitchyardStreamingDataLoggingStrategy,
)
from nemo_switchyard.config.nemo_switchyard_streaming_data_logging_strategy_config import (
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


# ---------------------------------------------------------------------------
# Deferred logging (tool_results stitching)
# ---------------------------------------------------------------------------


class TestDeferredLogging:
    """Tests for deferred logging when response has tool_calls."""

    SESSION_ID = "test-session-123"

    @pytest.fixture
    def log_dir(self):
        with tempfile.TemporaryDirectory() as d:
            yield Path(d)

    def _make_strategy(self, log_dir):
        config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=str(log_dir),
            include_tool_calls=True,
        )
        return NemoSwitchyardStreamingDataLoggingStrategy(config)

    def _ctx_with_session(self, messages, session_id=None, defer_tool_results=False):
        """Build a ProxyContext whose original_request has the given messages and session."""
        req: dict = {
            "model": "gpt-4",
            "messages": messages,
        }
        if session_id:
            req["_proxy_session_id"] = session_id
        if defer_tool_results:
            req["_proxy_defer_tool_results"] = True
        return ProxyContext(metadata={"original_request": req})

    # -- _extract_trailing_tool_results -----------------------------------------

    def test_extract_trailing_tool_results_basic(self):
        """Trailing tool messages are collected in order."""
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1"}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "result1"},
            {"role": "tool", "tool_call_id": "call_2", "content": "result2"},
        ]
        results = NemoSwitchyardStreamingDataLoggingStrategy._extract_trailing_tool_results(messages)
        assert results == [
            {"tool_call_id": "call_1", "content": "result1"},
            {"tool_call_id": "call_2", "content": "result2"},
        ]

    def test_extract_trailing_tool_results_no_tool_messages(self):
        """No trailing tool messages returns empty list."""
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        results = NemoSwitchyardStreamingDataLoggingStrategy._extract_trailing_tool_results(messages)
        assert results == []

    def test_extract_trailing_tool_results_empty(self):
        """Empty messages list returns empty list."""
        assert NemoSwitchyardStreamingDataLoggingStrategy._extract_trailing_tool_results([]) == []

    def test_extract_trailing_tool_results_stops_at_non_tool(self):
        """Only collects consecutive trailing tool messages, not earlier ones."""
        messages = [
            {"role": "tool", "tool_call_id": "old", "content": "old_result"},
            {"role": "assistant", "content": "thinking..."},
            {"role": "tool", "tool_call_id": "new", "content": "new_result"},
        ]
        results = NemoSwitchyardStreamingDataLoggingStrategy._extract_trailing_tool_results(messages)
        assert len(results) == 1
        assert results[0]["tool_call_id"] == "new"

    # -- deferred logging end-to-end -------------------------------------------

    @pytest.mark.asyncio
    async def test_tool_calls_response_is_deferred(self, log_dir):
        """Response with tool_calls + session_id + defer flag is NOT written immediately."""
        strategy = self._make_strategy(log_dir)

        ctx = self._ctx_with_session(
            [{"role": "user", "content": "list files"}],
            session_id=self.SESSION_ID,
            defer_tool_results=True,
        )
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_abc", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}},
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        await strategy.aprocess(ctx, response)
        # Brief wait for writer queue to drain (should be empty since entry is deferred)
        time.sleep(0.2)

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 0, "Entry should be deferred, not written yet"
        assert strategy.get_stats()["pending_deferred"] == 1

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_deferred_entry_gets_tool_results_on_next_request(self, log_dir):
        """Next request from same session flushes deferred entry with tool_results."""
        strategy = self._make_strategy(log_dir)

        # Turn 1: response has tool_calls → deferred (Responses API path)
        ctx1 = self._ctx_with_session(
            [{"role": "user", "content": "list files"}],
            session_id=self.SESSION_ID,
            defer_tool_results=True,
        )
        response1 = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_abc", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}},
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }
        await strategy.aprocess(ctx1, response1)

        # Turn 2: next request carries tool results; response is text-only
        ctx2 = self._ctx_with_session(
            [
                {"role": "user", "content": "list files"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_abc"}]},
                {"role": "tool", "tool_call_id": "call_abc", "content": "file1.py\nfile2.py"},
                {"role": "tool", "tool_call_id": "call_def", "content": "success"},
            ],
            session_id=self.SESSION_ID,
            defer_tool_results=True,
        )
        response2 = {
            "choices": [{"message": {"role": "assistant", "content": "I see 2 files.", "tool_calls": None}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
        }
        await strategy.aprocess(ctx2, response2)
        strategy.flush()

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 2

        # Identify entries by content (file ordering is timestamp-based and
        # can be non-deterministic when entries are written back-to-back).
        deferred_entry = next(e for e in entries if "tool_results" in e)
        text_entry = next(e for e in entries if "tool_results" not in e)

        # Deferred entry (from turn 1) should have tool_results attached
        assert deferred_entry["tool_results"] == [
            {"tool_call_id": "call_abc", "content": "file1.py\nfile2.py"},
            {"tool_call_id": "call_def", "content": "success"},
        ]

        # Text-only entry (turn 2) should NOT have tool_results
        assert text_entry["messages"][-1]["content"] == "I see 2 files."

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_no_session_id_writes_immediately(self, log_dir):
        """Without session_id, tool_calls response is written immediately (no deferral)."""
        strategy = self._make_strategy(log_dir)

        ctx = self._ctx_with_session(
            [{"role": "user", "content": "list files"}],
            session_id=None,  # no session ID
            defer_tool_results=True,
        )
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_abc", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}},
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        await strategy.aprocess(ctx, response)
        strategy.flush()

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1, "Without session_id, entry should be written immediately"
        assert "tool_results" not in entries[0]
        assert strategy.get_stats()["pending_deferred"] == 0

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_chat_completions_client_writes_immediately(self, log_dir):
        """Chat completions clients (opencode/claude) have session_id but no defer flag → write immediately."""
        strategy = self._make_strategy(log_dir)

        ctx = self._ctx_with_session(
            [{"role": "user", "content": "list files"}],
            session_id=self.SESSION_ID,
            defer_tool_results=False,  # chat completions path: no defer flag
        )
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_abc", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}},
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        await strategy.aprocess(ctx, response)
        strategy.flush()

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1, "Chat completions client should write immediately even with tool_calls"
        assert "tool_results" not in entries[0]
        assert strategy.get_stats()["pending_deferred"] == 0

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_no_tool_calls_writes_immediately(self, log_dir):
        """Response without tool_calls is written immediately even with session_id."""
        strategy = self._make_strategy(log_dir)

        ctx = self._ctx_with_session(
            [{"role": "user", "content": "say hi"}],
            session_id=self.SESSION_ID,
        )
        response = {
            "choices": [{"message": {"role": "assistant", "content": "Hi!", "tool_calls": None}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }

        await strategy.aprocess(ctx, response)
        strategy.flush()

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1
        assert "tool_results" not in entries[0]
        assert strategy.get_stats()["pending_deferred"] == 0

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_flush_writes_pending_without_tool_results(self, log_dir):
        """flush() writes deferred entries without tool_results (no follow-up arrived)."""
        strategy = self._make_strategy(log_dir)

        ctx = self._ctx_with_session(
            [{"role": "user", "content": "do something"}],
            session_id=self.SESSION_ID,
            defer_tool_results=True,
        )
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_xyz", "type": "function", "function": {"name": "exec", "arguments": "{}"}},
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

        await strategy.aprocess(ctx, response)
        assert strategy.get_stats()["pending_deferred"] == 1

        strategy.flush()

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1
        assert "tool_results" not in entries[0]
        assert strategy.get_stats()["pending_deferred"] == 0

        strategy.shutdown()

    @pytest.mark.asyncio
    async def test_shutdown_writes_pending_without_tool_results(self, log_dir):
        """shutdown() writes deferred entries without tool_results."""
        strategy = self._make_strategy(log_dir)

        ctx = self._ctx_with_session(
            [{"role": "user", "content": "do something"}],
            session_id=self.SESSION_ID,
            defer_tool_results=True,
        )
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_xyz", "type": "function", "function": {"name": "exec", "arguments": "{}"}},
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

        await strategy.aprocess(ctx, response)
        strategy.shutdown()

        entries = _collect_log_entries(log_dir)
        assert len(entries) == 1
        assert "tool_results" not in entries[0]

    @pytest.mark.asyncio
    async def test_get_stats_reports_pending_deferred(self, log_dir):
        """get_stats() includes pending_deferred count."""
        strategy = self._make_strategy(log_dir)
        assert strategy.get_stats()["pending_deferred"] == 0

        ctx = self._ctx_with_session(
            [{"role": "user", "content": "do something"}],
            session_id=self.SESSION_ID,
            defer_tool_results=True,
        )
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

        await strategy.aprocess(ctx, response)
        assert strategy.get_stats()["pending_deferred"] == 1

        strategy.flush()
        assert strategy.get_stats()["pending_deferred"] == 0

        strategy.shutdown()
