"""Integration tests for Claude Code proxy (Anthropic format).

These tests verify the full end-to-end flow:
Claude Code CLI -> Anthropic Proxy Server -> NVIDIA API -> RL Data Logs

Prerequisites:
    - NVIDIA_API_KEY environment variable must be set (or secrets/secrets.json)
    - Claude Code CLI must be installed and available in PATH
    - The nemo-switchyard-anthropic command must be available

Run with:
    pytest tests/offline_production_tests/test_claude_switchyard.py -v

Or run all integration tests:
    pytest tests/offline_production_tests/ -v

Test Categories:
    - TestClaudeModelsEndpoint: /v1/models endpoint on Anthropic proxy (2 tests)
    - TestClaudeProxy: Basic single-turn tests
    - TestClaudeTraceValidation: Trace field validation
    - TestClaudeEdgeCases: Edge cases (special chars, Unicode, etc.)
"""

import json
from pathlib import Path

import pytest

# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration

import requests

from tests.offline_production_tests.conftest import (
    get_claude_traces,
    get_latest_claude_trace,
    run_claude_cli,
)


class TestClaudeModelsEndpoint:
    """Verify that the /v1/models endpoint works on the Anthropic proxy server."""

    def test_models_endpoint_returns_200(self, claude_proxy_server: dict) -> None:
        """GET /v1/models should return 200 on the Anthropic proxy server.

        Even though the Anthropic server's primary endpoint is /v1/messages,
        it also exposes /v1/models via the ModelsEndpoint lego block, which
        passes through to the backend via the OpenAI client strategy.
        """
        models_url = f"{claude_proxy_server['base_url']}/v1/models"
        response = requests.get(models_url, timeout=10)

        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

    def test_models_response_has_openai_format(self, claude_proxy_server: dict) -> None:
        """The response should follow the OpenAI /v1/models schema."""
        models_url = f"{claude_proxy_server['base_url']}/v1/models"
        response = requests.get(models_url, timeout=10)

        assert response.status_code == 200
        data = response.json()

        assert data.get("object") == "list", (
            f"Expected 'object': 'list', got: {data.get('object')}"
        )
        assert "data" in data, f"Response missing 'data' key: {data}"
        assert isinstance(data["data"], list), "data should be a list"
        assert len(data["data"]) > 0, "Expected at least one model in the list"

        # Each model entry should have required fields
        for model in data["data"]:
            assert "id" in model, f"Model entry missing 'id': {model}"
            assert model.get("object") == "model", (
                f"Expected 'object': 'model', got: {model.get('object')}"
            )


class TestClaudeProxy:
    """Basic integration tests for the Claude Code proxy."""

    def test_simple_prompt_returns_success(self, claude_proxy_server: dict) -> None:
        """Test that a simple prompt returns successfully."""
        result = run_claude_cli("Say hello in one word", claude_proxy_server["port"])

        assert result.returncode == 0, (
            f"Claude CLI failed with return code {result.returncode}.\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

    def test_trace_is_logged(self, claude_proxy_server: dict) -> None:
        """Test that RL trace is logged after a request."""
        # Get initial trace count
        initial_traces = get_claude_traces(claude_proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # Run a command
        result = run_claude_cli("What is 2+2?", claude_proxy_server["port"])
        assert result.returncode == 0, f"Command failed: {result.stderr}"

        # Check that a new trace was logged
        traces = get_claude_traces(claude_proxy_server["rl_dir"])
        assert len(traces) > initial_count, "No new trace was logged"

    def test_trace_contains_user_message(self, claude_proxy_server: dict) -> None:
        """Test that the logged trace contains the user's message."""
        test_prompt = "What is the capital of France?"

        result = run_claude_cli(test_prompt, claude_proxy_server["port"])
        assert result.returncode == 0, f"Command failed: {result.stderr}"

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "No user messages in trace"

        # The user message content should contain our prompt
        prompt_found = any(
            test_prompt in str(m.get("content", ""))
            for m in user_messages
        )
        assert prompt_found, f"Prompt '{test_prompt}' not found in user messages"

    def test_trace_contains_assistant_response(self, claude_proxy_server: dict) -> None:
        """Test that the logged trace contains the assistant's response."""
        result = run_claude_cli("Say 'hello world'", claude_proxy_server["port"])
        assert result.returncode == 0, f"Command failed: {result.stderr}"

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        assistant_messages = [m for m in messages if m.get("role") == "assistant"]
        assert len(assistant_messages) > 0, "No assistant messages in trace"

    def test_trace_has_required_fields(self, claude_proxy_server: dict) -> None:
        """Test that the logged trace contains required fields."""
        result = run_claude_cli("Hello", claude_proxy_server["port"])
        assert result.returncode == 0, f"Command failed: {result.stderr}"

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Check for required fields in the trace format
        assert "uuid" in trace, "UUID not found in trace"
        assert "messages" in trace, "Messages not found in trace"

        # UUID should be a valid string
        assert isinstance(trace["uuid"], str) and len(trace["uuid"]) > 0, (
            "UUID should be a non-empty string"
        )

    def test_multiple_requests_create_multiple_traces(self, claude_proxy_server: dict) -> None:
        """Test that multiple requests create multiple traces."""
        initial_traces = get_claude_traces(claude_proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # Run multiple commands
        prompts = ["Count to 3", "What color is the sky?", "Name a fruit"]
        for prompt in prompts:
            result = run_claude_cli(prompt, claude_proxy_server["port"])
            assert result.returncode == 0, f"Command '{prompt}' failed: {result.stderr}"

        # Check trace count
        traces = get_claude_traces(claude_proxy_server["rl_dir"])
        new_traces = len(traces) - initial_count

        assert new_traces >= len(prompts), (
            f"Expected at least {len(prompts)} new traces, got {new_traces}"
        )


class TestClaudeTraceValidation:
    """Comprehensive tests for Claude trace field validation."""

    def test_trace_uuid_unique(self, claude_proxy_server: dict) -> None:
        """Test that each trace has a unique UUID."""
        initial_traces = get_claude_traces(claude_proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # Create multiple traces
        for i in range(3):
            result = run_claude_cli(f"Test message {i+1}", claude_proxy_server["port"])
            assert result.returncode == 0

        traces = get_claude_traces(claude_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]

        # Check UUID uniqueness
        uuids = [t.get("uuid") for t in new_traces if t.get("uuid")]
        assert len(uuids) == len(set(uuids)), "UUIDs are not unique"

    def test_trace_messages_structure(self, claude_proxy_server: dict) -> None:
        """Test that trace messages array has correct structure."""
        result = run_claude_cli("Test message for structure validation", claude_proxy_server["port"])
        assert result.returncode == 0

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        assert isinstance(messages, list), "Messages should be a list"
        assert len(messages) > 0, "Messages should not be empty"

        # Check message structure
        valid_roles = {"system", "user", "assistant", "tool"}
        for msg in messages:
            assert "role" in msg, "Message should have 'role' field"
            assert msg["role"] in valid_roles, f"Invalid role: {msg['role']}"

    def test_trace_has_user_and_assistant(self, claude_proxy_server: dict) -> None:
        """Test that trace has both user and assistant messages."""
        result = run_claude_cli(
            "This is a user message that expects a response.",
            claude_proxy_server["port"],
        )
        assert result.returncode == 0

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        user_msgs = [m for m in messages if m.get("role") == "user"]
        assistant_msgs = [m for m in messages if m.get("role") == "assistant"]

        assert len(user_msgs) > 0, "Should have user message"
        assert len(assistant_msgs) > 0, "Should have assistant message"


class TestClaudeEdgeCases:
    """Tests for edge cases and unusual inputs with Claude proxy."""

    def test_very_long_prompt(self, claude_proxy_server: dict) -> None:
        """Test handling of very long prompt."""
        long_text = "This is a test sentence. " * 200  # ~5KB
        prompt = f"Summarize this text in one sentence: {long_text}"

        result = run_claude_cli(prompt, claude_proxy_server["port"])
        assert result.returncode == 0, f"Long prompt failed: {result.stderr}"

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found for long prompt"

    def test_unicode_prompt(self, claude_proxy_server: dict) -> None:
        """Test handling of Unicode characters."""
        prompt = "Translate this: 你好 こんにちは 안녕하세요"

        result = run_claude_cli(prompt, claude_proxy_server["port"])
        assert result.returncode == 0, f"Unicode prompt failed: {result.stderr}"

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "User message should be in trace"

    def test_special_characters_prompt(self, claude_proxy_server: dict) -> None:
        """Test handling of special characters."""
        prompt = r"Handle these special chars: !@#$%^&*()_+-=[]{}|;':\",./<>?`~"

        result = run_claude_cli(prompt, claude_proxy_server["port"])
        assert result.returncode == 0, f"Special chars prompt failed: {result.stderr}"

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_json_content_in_prompt(self, claude_proxy_server: dict) -> None:
        """Test handling of JSON-like content in prompt."""
        prompt = 'Parse this JSON: {"name": "Alice", "age": 30, "active": true}'

        result = run_claude_cli(prompt, claude_proxy_server["port"])
        assert result.returncode == 0, f"JSON prompt failed: {result.stderr}"

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_code_in_prompt(self, claude_proxy_server: dict) -> None:
        """Test handling of code snippets in prompt."""
        prompt = "Explain this Python code: def factorial(n): return 1 if n <= 1 else n * factorial(n-1)"

        result = run_claude_cli(prompt, claude_proxy_server["port"])
        assert result.returncode == 0, f"Code prompt failed: {result.stderr}"

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"


class TestClaudeTraceDataIntegrity:
    """Tests for trace data integrity with Claude proxy."""

    def test_trace_captures_exact_user_prompt(self, claude_proxy_server: dict) -> None:
        """Test that the trace captures the exact user prompt text."""
        unique_marker = "UNIQUE_MARKER_CLAUDE_12345"
        test_prompt = f"Please echo back this exact text: {unique_marker}"

        result = run_claude_cli(test_prompt, claude_proxy_server["port"])
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_claude_trace(claude_proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "No user messages found in trace"

        last_user_content = str(user_messages[-1].get("content", ""))
        assert unique_marker in last_user_content, (
            f"Unique marker '{unique_marker}' not found in trace user message."
        )

    def test_trace_file_valid_json(self, claude_proxy_server: dict) -> None:
        """Test that all trace files contain valid JSON."""
        prompts = [
            "Simple hello",
            "JSON test: {\"key\": \"value\"}",
            "Unicode: 你好世界",
        ]

        for prompt in prompts:
            result = run_claude_cli(prompt, claude_proxy_server["port"])
            assert result.returncode == 0, f"Request failed for '{prompt}': {result.stderr}"

        rl_dir = claude_proxy_server["rl_dir"]

        # Check for both .json (streaming strategy) and .jsonl (RL logging strategy) files
        json_files = list(rl_dir.glob("*.json"))
        jsonl_files = list(rl_dir.glob("*.jsonl"))
        assert len(json_files) > 0 or len(jsonl_files) > 0, "No trace files found"

        # Validate .json files (JSON arrays from streaming strategy)
        for json_file in json_files:
            try:
                with open(json_file) as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        for i, entry in enumerate(data):
                            assert isinstance(entry, dict), (
                                f"Entry {i} in {json_file.name} should be a dict"
                            )
                    else:
                        assert isinstance(data, dict), (
                            f"Content in {json_file.name} should be a dict or list"
                        )
            except json.JSONDecodeError as e:
                pytest.fail(f"Invalid JSON in {json_file.name}: {e}")

        # Validate .jsonl files (JSONL from RL logging strategy)
        for jsonl_file in jsonl_files:
            with open(jsonl_file) as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        assert isinstance(data, dict), (
                            f"Line {line_num} in {jsonl_file.name} should be a dict"
                        )
                    except json.JSONDecodeError as e:
                        pytest.fail(f"Invalid JSON at line {line_num} in {jsonl_file.name}: {e}")

    def test_concurrent_traces_no_data_mixing(self, claude_proxy_server: dict) -> None:
        """Test that rapid sequential requests don't mix data between traces."""
        unique_ids = [f"CLAUDE_REQUEST_ID_{i}_UNIQUE" for i in range(3)]

        for uid in unique_ids:
            result = run_claude_cli(
                f"Echo identifier: {uid}",
                claude_proxy_server["port"],
            )
            assert result.returncode == 0, f"Request {uid} failed"

        traces = get_claude_traces(claude_proxy_server["rl_dir"])
        assert len(traces) >= 3, f"Expected at least 3 traces, got {len(traces)}"

        # Verify each trace contains only its own unique ID
        for i, trace in enumerate(traces[-3:]):
            messages = trace.get("messages", [])
            user_messages = [m for m in messages if m.get("role") == "user"]

            if not user_messages:
                continue

            last_user_content = str(user_messages[-1].get("content", ""))
            found_ids = [uid for uid in unique_ids if uid in last_user_content]

            # Should find at most one unique ID (no data mixing)
            assert len(found_ids) <= 1, (
                f"Trace {i} contains multiple unique IDs: {found_ids} - data mixing detected"
            )
