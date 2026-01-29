"""Integration tests for OpenCode proxy.

These tests verify the full end-to-end flow:
OpenCode CLI -> Proxy Server -> NVIDIA API -> RL Data Logs

Prerequisites:
    - NVIDIA_API_KEY environment variable must be set
    - OpenCode CLI must be installed and available in PATH
    - The adaptive-llm-proxy-opencode command must be available

Run with:
    NVIDIA_API_KEY="your-key" pytest tests/offline_production_tests/ -v
"""

import time

import pytest

# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration

from tests.offline_production_tests.conftest import (
    get_all_traces,
    get_latest_trace,
    run_opencode_cli,
)


class TestOpenCodeProxy:
    """Integration tests for the OpenCode proxy."""

    def test_simple_prompt_returns_success(self, proxy_server: dict) -> None:
        """Test that a simple prompt returns successfully."""
        result = run_opencode_cli("Say hello in one word", proxy_server["port"])

        assert result.returncode == 0, (
            f"OpenCode CLI failed with return code {result.returncode}.\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

    def test_trace_is_logged(self, proxy_server: dict) -> None:
        """Test that RL trace is logged after a request."""
        # Get initial trace count
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # Run a command
        result = run_opencode_cli("What is 2+2?", proxy_server["port"])
        assert result.returncode == 0, f"Command failed: {result.stderr}"

        # Wait a moment for the trace to be written
        time.sleep(1)

        # Check that a new trace was logged
        traces = get_all_traces(proxy_server["rl_dir"])
        assert len(traces) > initial_count, "No new trace was logged"

    def test_trace_contains_user_message(self, proxy_server: dict) -> None:
        """Test that the logged trace contains the user's message."""
        test_prompt = "What is the capital of France?"

        result = run_opencode_cli(test_prompt, proxy_server["port"])
        assert result.returncode == 0, f"Command failed: {result.stderr}"

        # Wait for trace to be written
        time.sleep(1)

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Check that the trace contains the user message
        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]

        assert len(user_messages) > 0, "No user messages in trace"

        # The user message content should contain our prompt
        # Note: OpenCode may wrap the prompt in a system message, so we check
        # if any user message contains our prompt text
        prompt_found = any(
            test_prompt in str(m.get("content", ""))
            for m in user_messages
        )
        assert prompt_found, f"Prompt '{test_prompt}' not found in user messages"

    def test_trace_contains_assistant_response(self, proxy_server: dict) -> None:
        """Test that the logged trace contains the assistant's response."""
        result = run_opencode_cli("Say 'hello world'", proxy_server["port"])
        assert result.returncode == 0, f"Command failed: {result.stderr}"

        # Wait for trace to be written
        time.sleep(1)

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Check for assistant message in messages array
        # The streaming data logging strategy adds the assistant response
        # to the messages array after accumulating from streaming chunks
        messages = trace.get("messages", [])
        assistant_messages = [m for m in messages if m.get("role") == "assistant"]

        assert len(assistant_messages) > 0, (
            "No assistant messages in trace. "
            "The streaming data logging strategy should capture the response."
        )

        # Check that at least one assistant message has content
        assistant_content = assistant_messages[-1].get("content", "")
        assert assistant_content, (
            "Assistant message content is empty. "
            "The streaming data logging strategy should have accumulated the response."
        )

    def test_trace_has_required_fields(self, proxy_server: dict) -> None:
        """Test that the logged trace contains required fields."""
        result = run_opencode_cli("Hello", proxy_server["port"])
        assert result.returncode == 0, f"Command failed: {result.stderr}"

        # Wait for trace to be written
        time.sleep(1)

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Check for required fields in the trace format
        assert "uuid" in trace, "UUID not found in trace"
        assert "messages" in trace, "Messages not found in trace"
        assert "tools" in trace, "Tools not found in trace"
        assert "tool_choice" in trace, "Tool choice not found in trace"
        assert "is_valid" in trace, "is_valid flag not found in trace"

        # UUID should be a valid string
        assert isinstance(trace["uuid"], str) and len(trace["uuid"]) > 0, (
            "UUID should be a non-empty string"
        )

    def test_multiple_requests_create_multiple_traces(self, proxy_server: dict) -> None:
        """Test that multiple requests create multiple traces."""
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # Run multiple commands
        prompts = ["Count to 3", "What color is the sky?", "Name a fruit"]
        for prompt in prompts:
            result = run_opencode_cli(prompt, proxy_server["port"])
            assert result.returncode == 0, f"Command '{prompt}' failed: {result.stderr}"
            time.sleep(0.5)  # Small delay between requests

        # Wait for all traces to be written
        time.sleep(2)

        # Check trace count
        traces = get_all_traces(proxy_server["rl_dir"])
        new_traces = len(traces) - initial_count

        assert new_traces >= len(prompts), (
            f"Expected at least {len(prompts)} new traces, got {new_traces}"
        )


class TestOpenCodeProxyErrorHandling:
    """Tests for error handling in the proxy."""

    @pytest.mark.skip(reason="Requires intentionally misconfigured server")
    def test_invalid_api_key_returns_error(self, proxy_server: dict) -> None:
        """Test that invalid API key returns appropriate error."""
        # This test would require starting a server with an invalid key
        pass

    @pytest.mark.skip(reason="Requires server to be down")
    def test_server_down_returns_error(self) -> None:
        """Test that requests fail gracefully when server is down."""
        # This test would require the server to not be running
        pass
