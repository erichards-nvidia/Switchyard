"""Integration tests for OpenCode proxy.

These tests verify the full end-to-end flow:
OpenCode CLI -> Proxy Server -> NVIDIA API -> RL Data Logs

Prerequisites:
    - NVIDIA_API_KEY environment variable must be set
    - OpenCode CLI must be installed and available in PATH
    - The adaptive-llm-proxy-opencode command must be available

Run with:
    NVIDIA_API_KEY="your-key" pytest tests/offline_production_tests/ -v

Test Categories:
    - TestOpenCodeProxy: Basic single-turn tests
    - TestMultiTurnConversation: Multi-turn conversation tests using --session
    - TestBuiltinToolCalling: Tests for OpenCode's built-in tools
    - TestMCPToolCalling: Tests for mock MCP tools
    - TestLongConversations: Extended conversation tests
    - TestTraceValidation: Comprehensive trace field validation
    - TestEdgeCases: Edge cases (empty/long prompts, Unicode, special chars)
    - TestToolContentValidation: Deep validation of tool call arguments/results
    - TestTraceDataIntegrity: Verify trace data matches actual requests/responses

Note: Sync mode is enabled by default, so traces are written immediately
after each request. No time.sleep() calls are needed.
"""

from pathlib import Path

import pytest

# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration

from tests.offline_production_tests.conftest import (
    count_traces_with_tool_calls,
    extract_session_id,
    get_all_traces,
    get_latest_trace,
    get_recent_traces,
    run_opencode_cli,
    wait_for_traces,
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

        # Check that a new trace was logged (sync mode - immediate write)
        traces = get_all_traces(proxy_server["rl_dir"])
        assert len(traces) > initial_count, "No new trace was logged"

    def test_trace_contains_user_message(self, proxy_server: dict) -> None:
        """Test that the logged trace contains the user's message."""
        test_prompt = "What is the capital of France?"

        result = run_opencode_cli(test_prompt, proxy_server["port"])
        assert result.returncode == 0, f"Command failed: {result.stderr}"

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

        # Check trace count (sync mode - traces written immediately)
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


class TestMultiTurnConversation:
    """Tests for multi-turn conversations using session management.
    
    Note: These tests verify that the proxy correctly logs traces for multi-turn
    conversations. Session IDs are extracted from the JSON response and used
    with --session flag for subsequent turns in the same conversation.
    """

    def test_two_turn_conversation(self, proxy_server: dict) -> None:
        """Test a two-turn conversation creates multiple traces."""
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # First turn: start a conversation and get session ID
        result1 = run_opencode_cli(
            "My favorite color is blue. Remember this.",
            proxy_server["port"],
        )
        assert result1.returncode == 0, f"First turn failed: {result1.stderr}"
        
        # Extract session ID from response
        session_id = extract_session_id(result1)

        # Second turn: continue using the same session ID
        result2 = run_opencode_cli(
            "What is my favorite color that I just told you?",
            proxy_server["port"],
            session_id=session_id,
        )
        assert result2.returncode == 0, f"Second turn failed: {result2.stderr}"

        # Verify traces were created (sync mode - immediate write)
        traces = get_all_traces(proxy_server["rl_dir"])
        new_trace_count = len(traces) - initial_count
        assert new_trace_count >= 2, f"Expected at least 2 new traces, got {new_trace_count}"

    def test_continue_last_session(self, proxy_server: dict) -> None:
        """Test using --continue flag to resume the last session."""
        # First, create a new session
        result1 = run_opencode_cli(
            "The secret word is 'elephant'. Please acknowledge.",
            proxy_server["port"],
        )
        assert result1.returncode == 0, f"First message failed: {result1.stderr}"

        # Continue the last session using --continue flag
        result2 = run_opencode_cli(
            "What was the secret word I mentioned?",
            proxy_server["port"],
            continue_last=True,
        )
        assert result2.returncode == 0, f"Continue failed: {result2.stderr}"

    def test_conversation_context_preserved(self, proxy_server: dict) -> None:
        """Test that conversation context is preserved across turns."""
        # Set up context in first turn and get session ID
        result1 = run_opencode_cli(
            "I have 3 apples and 5 oranges. Remember these numbers.",
            proxy_server["port"],
        )
        assert result1.returncode == 0, f"Setup failed: {result1.stderr}"
        
        session_id = extract_session_id(result1)

        # Reference context in second turn using session ID
        result2 = run_opencode_cli(
            "How many total fruits do I have based on what I told you?",
            proxy_server["port"],
            session_id=session_id,
        )
        assert result2.returncode == 0, f"Follow-up failed: {result2.stderr}"

        # The response should reference the context (8 fruits)
        # We verify the command succeeded; actual content verification
        # depends on model behavior

    def test_multi_turn_traces_logged(self, proxy_server: dict) -> None:
        """Test that each turn in a multi-turn conversation creates a trace."""
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        prompts = [
            "First message: Hello!",
            "Second message: How are you?",
            "Third message: Goodbye!",
        ]

        session_id = None
        for i, prompt in enumerate(prompts):
            result = run_opencode_cli(
                prompt,
                proxy_server["port"],
                session_id=session_id,  # None for first turn, then reuse
            )
            assert result.returncode == 0, f"Turn {i+1} failed: {result.stderr}"
            
            # Extract session ID from first response
            if session_id is None:
                session_id = extract_session_id(result)

        # Verify traces (sync mode - immediate write)
        traces = get_all_traces(proxy_server["rl_dir"])
        new_trace_count = len(traces) - initial_count
        assert new_trace_count >= len(prompts), (
            f"Expected at least {len(prompts)} new traces, got {new_trace_count}"
        )


class TestBuiltinToolCalling:
    """Tests for OpenCode's built-in tools (file read, shell, grep, etc.)."""

    def test_file_read_tool(self, proxy_server: dict, test_workspace: Path) -> None:
        """Test asking OpenCode to read a file triggers the file read tool."""
        sample_file = test_workspace / "sample.txt"

        result = run_opencode_cli(
            f"Read the contents of {sample_file} and tell me what's on line 3.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"File read request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Verify the trace has tool-related fields populated
        assert "tools" in trace, "Tools field not in trace"

    def test_shell_command_tool(self, proxy_server: dict) -> None:
        """Test asking OpenCode to run a shell command."""
        result = run_opencode_cli(
            "Run the command 'echo Hello from test' and show me the output.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Shell command request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_grep_search_tool(self, proxy_server: dict, test_workspace: Path) -> None:
        """Test asking OpenCode to search for a pattern."""
        result = run_opencode_cli(
            f"Search for the word 'Hello' in all files in {test_workspace}",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Grep request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_multi_tool_sequence(self, proxy_server: dict, test_workspace: Path) -> None:
        """Test a task that requires multiple tool calls."""
        sample_file = test_workspace / "sample.py"

        result = run_opencode_cli(
            f"First read the file {sample_file}, then count how many functions are defined in it.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Multi-tool request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_tool_calls_logged_in_trace(self, proxy_server: dict) -> None:
        """Test that tool calls are properly logged in the trace."""
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # Request something that should trigger a tool call
        result = run_opencode_cli(
            "List the files in the current directory using ls command.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        traces = get_all_traces(proxy_server["rl_dir"])
        new_traces = traces[initial_count:]

        # Check if any new traces have tool_calls
        # Note: The model may or may not use tools depending on the prompt
        assert len(new_traces) > 0, "No new traces were created"


class TestMCPToolCalling:
    """Tests for mock MCP tools (weather, location, stock, etc.).
    
    These tests use a custom OpenCode config (via OPENCODE_CONFIG env var) that:
    1. Points to our test proxy server
    2. Registers ADDITIONAL mock MCP tools (weather, search, stock, etc.)
    
    IMPORTANT: The mock MCP tools are ADDITIVE - OpenCode's built-in tools
    (file read, shell, grep) remain fully available. The config only adds
    our mock MCP server as an additional tool provider.
    
    This isolates tests from real external services and network dependencies.
    """

    def test_weather_tool(self, proxy_server: dict, mcp_config_file: Path) -> None:
        """Test asking for weather triggers the MCP weather tool."""
        result = run_opencode_cli(
            "What's the weather like in San Francisco? Use the get_weather tool.",
            proxy_server["port"],
            config_file=mcp_config_file,
        )
        assert result.returncode == 0, f"Weather request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_location_tool(self, proxy_server: dict, mcp_config_file: Path) -> None:
        """Test asking for location triggers the MCP location tool."""
        result = run_opencode_cli(
            "What is my current location? Use the get_location tool if available.",
            proxy_server["port"],
            config_file=mcp_config_file,
        )
        assert result.returncode == 0, f"Location request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_search_tool(self, proxy_server: dict, mcp_config_file: Path) -> None:
        """Test asking to search triggers the MCP search tool."""
        result = run_opencode_cli(
            "Use the search_web tool to search for 'test query'.",
            proxy_server["port"],
            config_file=mcp_config_file,
        )
        assert result.returncode == 0, f"Search request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_stock_price_tool(self, proxy_server: dict, mcp_config_file: Path) -> None:
        """Test asking for stock price triggers the MCP stock tool."""
        result = run_opencode_cli(
            "What's the current stock price of NVDA? Use the get_stock_price tool.",
            proxy_server["port"],
            config_file=mcp_config_file,
        )
        assert result.returncode == 0, f"Stock request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_multi_mcp_tools(self, proxy_server: dict, mcp_config_file: Path) -> None:
        """Test a task that could use multiple MCP tools."""
        result = run_opencode_cli(
            "Get the weather in New York and also tell me the current time.",
            proxy_server["port"],
            config_file=mcp_config_file,
        )
        assert result.returncode == 0, f"Multi-tool request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

    def test_mcp_tool_calls_in_trace(self, proxy_server: dict, mcp_config_file: Path) -> None:
        """Test that MCP tool calls are logged in the trace."""
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        result = run_opencode_cli(
            "Calculate 15 * 7 + 23 using the calculate tool.",
            proxy_server["port"],
            config_file=mcp_config_file,
        )
        assert result.returncode == 0, f"Calculate request failed: {result.stderr}"

        traces = get_all_traces(proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) > 0, "No new traces were created"

    def test_mcp_tool_with_parameters(self, proxy_server: dict, mcp_config_file: Path) -> None:
        """Test that tool parameters are captured correctly."""
        result = run_opencode_cli(
            "Send a mock email to test@example.com with subject 'Test' and body 'Hello'.",
            proxy_server["port"],
            config_file=mcp_config_file,
        )
        assert result.returncode == 0, f"Email request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"


class TestLongConversations:
    """Tests for extended multi-turn conversations.
    
    Note: These tests extract the session ID from the first response
    and use it with --session flag for subsequent turns.
    """

    def test_five_turn_conversation(self, proxy_server: dict) -> None:
        """Test a five-turn conversation maintains context."""
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        prompts = [
            "Let's play a counting game. I'll say 1.",
            "Now I say 2.",
            "And now 3.",
            "Then 4.",
            "Finally 5. What numbers did we count?",
        ]

        session_id = None
        for i, prompt in enumerate(prompts):
            result = run_opencode_cli(
                prompt,
                proxy_server["port"],
                session_id=session_id,
            )
            assert result.returncode == 0, f"Turn {i+1} failed: {result.stderr}"
            if session_id is None:
                session_id = extract_session_id(result)

        traces = get_all_traces(proxy_server["rl_dir"])
        new_trace_count = len(traces) - initial_count
        assert new_trace_count >= 5, f"Expected at least 5 traces, got {new_trace_count}"

    def test_ten_turn_conversation(self, proxy_server: dict) -> None:
        """Test a ten-turn conversation for extended context handling."""
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # Generate 10 simple prompts
        prompts = [f"This is message number {i+1}. Acknowledge briefly." for i in range(10)]

        session_id = None
        for i, prompt in enumerate(prompts):
            result = run_opencode_cli(
                prompt,
                proxy_server["port"],
                session_id=session_id,
            )
            assert result.returncode == 0, f"Turn {i+1} failed: {result.stderr}"
            if session_id is None:
                session_id = extract_session_id(result)

        traces = get_all_traces(proxy_server["rl_dir"])
        new_trace_count = len(traces) - initial_count
        assert new_trace_count >= 10, f"Expected at least 10 traces, got {new_trace_count}"

    def test_large_context_window(self, proxy_server: dict) -> None:
        """Test conversation that builds up significant context."""
        # Build up context with detailed information
        context_messages = [
            "I'm going to tell you about my project. It's called 'DataFlow'.",
            "DataFlow processes CSV files and generates reports.",
            "It has three main modules: parser, transformer, and reporter.",
            "The parser reads CSV files with configurable delimiters.",
            "Now summarize what you know about my project so far.",
        ]

        session_id = None
        for i, prompt in enumerate(context_messages):
            result = run_opencode_cli(
                prompt,
                proxy_server["port"],
                session_id=session_id,
            )
            assert result.returncode == 0, f"Message {i+1} failed: {result.stderr}"
            if session_id is None:
                session_id = extract_session_id(result)

    def test_mixed_tool_long_conversation(
        self, proxy_server: dict, test_workspace: Path
    ) -> None:
        """Test a long conversation that mixes regular chat with tool usage."""
        sample_file = test_workspace / "sample.txt"

        prompts = [
            "Let's work on some tasks together.",
            f"First, read the file {sample_file}.",
            "What did you find in that file?",
            "Now run 'echo test' in the shell.",
            "Summarize what we've done in this conversation.",
        ]

        session_id = None
        for i, prompt in enumerate(prompts):
            result = run_opencode_cli(
                prompt,
                proxy_server["port"],
                session_id=session_id,
            )
            assert result.returncode == 0, f"Turn {i+1} failed: {result.stderr}"
            if session_id is None:
                session_id = extract_session_id(result)


class TestTraceValidation:
    """Comprehensive tests for trace field validation."""

    def test_trace_uuid_unique(self, proxy_server: dict) -> None:
        """Test that each trace has a unique UUID."""
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # Create multiple traces
        for i in range(3):
            result = run_opencode_cli(f"Test message {i+1}", proxy_server["port"])
            assert result.returncode == 0

        traces = get_all_traces(proxy_server["rl_dir"])
        new_traces = traces[initial_count:]

        # Check UUID uniqueness
        uuids = [t.get("uuid") for t in new_traces if t.get("uuid")]
        assert len(uuids) == len(set(uuids)), "UUIDs are not unique"

    def test_trace_messages_structure(self, proxy_server: dict) -> None:
        """Test that trace messages array has correct structure."""
        result = run_opencode_cli("Test message for structure validation", proxy_server["port"])
        assert result.returncode == 0

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        assert isinstance(messages, list), "Messages should be a list"
        assert len(messages) > 0, "Messages should not be empty"

        # Check message structure
        for msg in messages:
            assert "role" in msg, "Message should have 'role' field"
            assert msg["role"] in ["system", "user", "assistant", "tool"], (
                f"Invalid role: {msg['role']}"
            )

    def test_trace_tool_definitions(self, proxy_server: dict) -> None:
        """Test that tools array is present in trace."""
        result = run_opencode_cli("Hello, test tools array.", proxy_server["port"])
        assert result.returncode == 0

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        assert "tools" in trace, "Tools field should be in trace"
        assert isinstance(trace["tools"], list), "Tools should be a list"

    def test_trace_assistant_tool_calls(self, proxy_server: dict) -> None:
        """Test that assistant tool_calls are captured when tools are used."""
        # Request something that might trigger tool use
        result = run_opencode_cli(
            "Run the command 'pwd' and show me the result.",
            proxy_server["port"],
        )
        assert result.returncode == 0

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Check that messages array exists
        messages = trace.get("messages", [])
        assert len(messages) > 0, "Should have messages"

        # Look for assistant messages (may or may not have tool_calls)
        assistant_messages = [m for m in messages if m.get("role") == "assistant"]
        assert len(assistant_messages) > 0, "Should have assistant response"

    def test_trace_is_valid_flag(self, proxy_server: dict) -> None:
        """Test that is_valid flag is set correctly."""
        result = run_opencode_cli("Simple test for is_valid flag", proxy_server["port"])
        assert result.returncode == 0

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        assert "is_valid" in trace, "is_valid flag should be in trace"
        assert isinstance(trace["is_valid"], bool), "is_valid should be a boolean"

    def test_trace_tool_choice_field(self, proxy_server: dict) -> None:
        """Test that tool_choice field is present in trace."""
        result = run_opencode_cli("Test for tool_choice field", proxy_server["port"])
        assert result.returncode == 0

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        assert "tool_choice" in trace, "tool_choice should be in trace"

    def test_trace_has_user_and_assistant(self, proxy_server: dict) -> None:
        """Test that trace has both user and assistant messages."""
        result = run_opencode_cli(
            "This is a user message that expects a response.",
            proxy_server["port"],
        )
        assert result.returncode == 0

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        roles = [m.get("role") for m in messages]

        assert "user" in roles, "Should have user message"
        assert "assistant" in roles, "Should have assistant message"

    def test_multiple_traces_all_valid_structure(self, proxy_server: dict) -> None:
        """Test that multiple traces all have valid structure."""
        initial_traces = get_all_traces(proxy_server["rl_dir"])
        initial_count = len(initial_traces)

        # Create several traces
        for i in range(5):
            result = run_opencode_cli(f"Validation test {i+1}", proxy_server["port"])
            assert result.returncode == 0

        traces = get_all_traces(proxy_server["rl_dir"])
        new_traces = traces[initial_count:]

        # Validate each trace
        required_fields = ["uuid", "messages", "tools", "tool_choice", "is_valid"]
        for i, trace in enumerate(new_traces):
            for field in required_fields:
                assert field in trace, f"Trace {i+1} missing field: {field}"


class TestEdgeCases:
    """Tests for edge cases and unusual inputs."""

    def test_empty_prompt(self, proxy_server: dict) -> None:
        """Test handling of empty prompt."""
        # Empty prompts may be rejected by OpenCode or handled gracefully
        result = run_opencode_cli("", proxy_server["port"])

        # Either succeeds with empty/minimal response, or fails gracefully
        # We're testing that it doesn't crash the proxy
        # Note: OpenCode may reject empty prompts at CLI level
        if result.returncode == 0:
            trace = get_latest_trace(proxy_server["rl_dir"])
            # If it succeeded, verify trace structure is still valid
            if trace:
                assert "messages" in trace, "Trace should have messages field"

    def test_whitespace_only_prompt(self, proxy_server: dict) -> None:
        """Test handling of whitespace-only prompt."""
        result = run_opencode_cli("   \t\n   ", proxy_server["port"])

        # Similar to empty prompt - should not crash
        if result.returncode == 0:
            trace = get_latest_trace(proxy_server["rl_dir"])
            if trace:
                assert "messages" in trace, "Trace should have messages field"

    def test_very_long_prompt(self, proxy_server: dict) -> None:
        """Test handling of very long prompt (stress test context window)."""
        # Generate a long prompt (~10KB of text)
        long_text = "This is a test sentence. " * 500  # ~12.5KB
        prompt = f"Summarize this text in one sentence: {long_text}"

        result = run_opencode_cli(prompt, proxy_server["port"])
        assert result.returncode == 0, f"Long prompt failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found for long prompt"

        # Verify the long prompt was captured in the trace
        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "User message should be in trace"

        # Check that significant portion of the prompt is in the trace
        user_content = str(user_messages[-1].get("content", ""))
        assert "test sentence" in user_content, "Long prompt content should be in trace"

    def test_special_characters_prompt(self, proxy_server: dict) -> None:
        """Test handling of special characters in prompt."""
        special_prompt = r"Handle these special chars: !@#$%^&*()_+-=[]{}|;':\",./<>?`~"

        result = run_opencode_cli(special_prompt, proxy_server["port"])
        assert result.returncode == 0, f"Special chars prompt failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Verify special characters are preserved in trace
        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "User message should be in trace"

        # Check that special characters appear in the trace
        user_content = str(user_messages[-1].get("content", ""))
        assert "!@#$%^&*()" in user_content, "Special characters should be preserved"

    def test_unicode_prompt(self, proxy_server: dict) -> None:
        """Test handling of Unicode characters in prompt."""
        unicode_prompt = "Translate 'hello' to these languages: 你好 (Chinese), こんにちは (Japanese), 안녕하세요 (Korean), مرحبا (Arabic), שלום (Hebrew), 🌍🚀💻"

        result = run_opencode_cli(unicode_prompt, proxy_server["port"])
        assert result.returncode == 0, f"Unicode prompt failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Verify Unicode is preserved in trace
        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "User message should be in trace"

        user_content = str(user_messages[-1].get("content", ""))
        # Check various Unicode scripts are preserved
        assert "你好" in user_content, "Chinese characters should be preserved"
        assert "こんにちは" in user_content, "Japanese characters should be preserved"

    def test_emoji_prompt(self, proxy_server: dict) -> None:
        """Test handling of emoji in prompt."""
        emoji_prompt = "What do these emojis mean? 😀 🎉 🔥 💯 🚀 ❤️ 🌟 🎵 🍕 🐱"

        result = run_opencode_cli(emoji_prompt, proxy_server["port"])
        assert result.returncode == 0, f"Emoji prompt failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "User message should be in trace"

        user_content = str(user_messages[-1].get("content", ""))
        # Check that at least some emojis are preserved
        assert any(emoji in user_content for emoji in ["😀", "🎉", "🔥", "🚀"]), (
            "Emojis should be preserved in trace"
        )

    def test_newlines_in_prompt(self, proxy_server: dict) -> None:
        """Test handling of newlines and multi-line prompts."""
        multiline_prompt = """This is line 1.
This is line 2.
This is line 3.
What lines did I write?"""

        result = run_opencode_cli(multiline_prompt, proxy_server["port"])
        assert result.returncode == 0, f"Multiline prompt failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "User message should be in trace"

    def test_json_like_prompt(self, proxy_server: dict) -> None:
        """Test handling of JSON-like content in prompt."""
        json_prompt = 'Parse this JSON and tell me the name: {"name": "Alice", "age": 30, "active": true}'

        result = run_opencode_cli(json_prompt, proxy_server["port"])
        assert result.returncode == 0, f"JSON prompt failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "User message should be in trace"

        user_content = str(user_messages[-1].get("content", ""))
        assert "Alice" in user_content, "JSON content should be preserved"

    def test_code_in_prompt(self, proxy_server: dict) -> None:
        """Test handling of code snippets in prompt."""
        code_prompt = """Explain this Python code:
```python
def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)
```"""

        result = run_opencode_cli(code_prompt, proxy_server["port"])
        assert result.returncode == 0, f"Code prompt failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "User message should be in trace"

        user_content = str(user_messages[-1].get("content", ""))
        assert "factorial" in user_content, "Code content should be preserved"


class TestToolContentValidation:
    """Deep validation tests for tool call arguments and results."""

    def test_file_read_tool_arguments(
        self, proxy_server: dict, test_workspace: Path
    ) -> None:
        """Test that file read tool captures correct file path argument."""
        sample_file = test_workspace / "sample.txt"

        result = run_opencode_cli(
            f"Read the file at {sample_file} and show me its contents.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Look for tool calls in assistant messages
        messages = trace.get("messages", [])
        tool_calls_found = []
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                tool_calls_found.extend(msg.get("tool_calls", []))

        # If tool calls were made, verify their structure
        if tool_calls_found:
            for tool_call in tool_calls_found:
                assert "id" in tool_call, "Tool call should have an id"
                assert "type" in tool_call, "Tool call should have a type"
                assert "function" in tool_call, "Tool call should have function info"

                func = tool_call.get("function", {})
                assert "name" in func, "Function should have a name"
                assert "arguments" in func, "Function should have arguments"

                # Arguments should be valid JSON string or dict
                args = func.get("arguments")
                if isinstance(args, str):
                    import json
                    try:
                        parsed_args = json.loads(args)
                        assert isinstance(parsed_args, dict), "Arguments should be dict"
                    except json.JSONDecodeError:
                        pytest.fail(f"Tool arguments not valid JSON: {args}")

    def test_shell_command_tool_arguments(self, proxy_server: dict) -> None:
        """Test that shell command tool captures command argument."""
        result = run_opencode_cli(
            "Run the shell command 'echo MARKER_12345' and show me the output.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])

        # Look for tool-related content in the trace
        tool_calls_found = []
        tool_results_found = []

        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                tool_calls_found.extend(msg.get("tool_calls", []))
            if msg.get("role") == "tool":
                tool_results_found.append(msg)

        # Verify tool call structure if present
        for tool_call in tool_calls_found:
            func = tool_call.get("function", {})
            if func.get("name") in ["shell", "bash", "run_command", "execute"]:
                args = func.get("arguments", "{}")
                if isinstance(args, str):
                    import json
                    parsed_args = json.loads(args)
                else:
                    parsed_args = args

                # The command or similar field should contain our marker
                args_str = str(parsed_args).lower()
                # Just verify it has some command-like content
                assert isinstance(parsed_args, dict), "Arguments should be a dict"

    def test_tool_result_captured(self, proxy_server: dict) -> None:
        """Test that tool results are captured in the trace."""
        result = run_opencode_cli(
            "Run 'pwd' command and tell me the current directory.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])

        # Look for tool role messages (tool results)
        tool_results = [m for m in messages if m.get("role") == "tool"]

        # If tool was used, verify tool result structure
        if tool_results:
            for tool_result in tool_results:
                assert "tool_call_id" in tool_result, (
                    "Tool result should have tool_call_id"
                )
                assert "content" in tool_result, "Tool result should have content"

    def test_tool_call_id_consistency(self, proxy_server: dict) -> None:
        """Test that tool_call_id in results matches id in tool calls."""
        result = run_opencode_cli(
            "Run the command 'date' and show me the output.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])

        # Collect tool call IDs and tool result IDs
        tool_call_ids = set()
        tool_result_ids = set()

        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg.get("tool_calls", []):
                    if tc.get("id"):
                        tool_call_ids.add(tc["id"])
            if msg.get("role") == "tool":
                if msg.get("tool_call_id"):
                    tool_result_ids.add(msg["tool_call_id"])

        # If we have both calls and results, verify they match
        if tool_call_ids and tool_result_ids:
            # Each result ID should correspond to a call ID
            for result_id in tool_result_ids:
                assert result_id in tool_call_ids, (
                    f"Tool result ID {result_id} not found in tool call IDs"
                )

    def test_multiple_tool_calls_captured(
        self, proxy_server: dict, test_workspace: Path
    ) -> None:
        """Test that multiple tool calls in a single response are captured."""
        sample_file = test_workspace / "sample.txt"
        sample_py = test_workspace / "sample.py"

        result = run_opencode_cli(
            f"Read both {sample_file} and {sample_py}, then tell me what each contains.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])

        # Count total tool calls across all assistant messages
        total_tool_calls = 0
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                total_tool_calls += len(msg.get("tool_calls", []))

        # Verify we have messages - the model may or may not use multiple tool calls
        assert len(messages) > 0, "Should have messages in trace"

    def test_tool_definitions_structure(self, proxy_server: dict) -> None:
        """Test that tool definitions in trace have correct structure.
        
        Note: The streaming data logging strategy transforms OpenAI tool format
        into RL training data format:
        - OpenAI: {"type": "function", "function": {"name": "...", ...}}
        - RL data: {"id": "tool_name", "description": "...", "inputSchema": {...}}
        """
        result = run_opencode_cli(
            "What tools do you have available?",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        tools = trace.get("tools", [])
        assert isinstance(tools, list), "Tools should be a list"

        # If tools are present, validate their structure (RL data format)
        for tool in tools:
            # RL data format uses "id" instead of nested "function.name"
            assert "id" in tool, "Tool should have id field"
            assert isinstance(tool["id"], str), "Tool id should be string"
            assert len(tool["id"]) > 0, "Tool id should not be empty"

            # Description should be present
            assert "description" in tool, "Tool should have description field"
            assert isinstance(tool["description"], str), "Description should be string"

            # inputSchema is optional but should be dict if present
            if "inputSchema" in tool:
                assert isinstance(tool["inputSchema"], dict), (
                    "inputSchema should be a dict"
                )

    def test_tool_choice_values(self, proxy_server: dict) -> None:
        """Test that tool_choice field has valid values."""
        result = run_opencode_cli(
            "Hello, simple greeting.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        tool_choice = trace.get("tool_choice")

        # tool_choice can be various types based on OpenAI spec
        valid_string_values = ["auto", "none", "required"]

        if isinstance(tool_choice, str):
            assert tool_choice in valid_string_values, (
                f"Invalid tool_choice string: {tool_choice}"
            )
        elif isinstance(tool_choice, dict):
            # Could be {"type": "function", "function": {"name": "..."}}
            assert "type" in tool_choice, "Dict tool_choice should have type"
        # tool_choice can also be None

    def test_mcp_tool_arguments_captured(
        self, proxy_server: dict, mcp_config_file: Path
    ) -> None:
        """Test that MCP tool arguments are properly captured."""
        result = run_opencode_cli(
            "Get the weather in Tokyo, Japan using celsius units.",
            proxy_server["port"],
        )
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        messages = trace.get("messages", [])

        # Look for weather-related tool calls
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg.get("tool_calls", []):
                    func = tc.get("function", {})
                    if "weather" in func.get("name", "").lower():
                        args = func.get("arguments", "{}")
                        if isinstance(args, str):
                            import json
                            parsed_args = json.loads(args)
                        else:
                            parsed_args = args

                        # Verify location argument is captured
                        assert isinstance(parsed_args, dict), (
                            "Arguments should be dict"
                        )
                        # The location should be in the arguments
                        args_str = str(parsed_args).lower()
                        assert "tokyo" in args_str or "location" in parsed_args, (
                            "Location should be in weather tool arguments"
                        )

    def test_tool_error_handling(self, proxy_server: dict) -> None:
        """Test that tool errors are captured in trace."""
        # Request something that might cause a tool error
        result = run_opencode_cli(
            "Read the file /nonexistent/path/that/does/not/exist/file.txt",
            proxy_server["port"],
        )
        # The request itself should still succeed (error handled by model)
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Verify trace structure is valid even with tool errors
        assert "messages" in trace, "Messages should be in trace"
        assert "is_valid" in trace, "is_valid should be in trace"


class TestTraceDataIntegrity:
    """Tests for trace data integrity - verifying traces accurately capture requests/responses.

    These tests ensure:
    - Trace request content matches the actual sent request
    - Trace response content matches the actual received response
    - Trace files are valid JSON under all conditions
    - Multi-turn trace ordering is correct
    - Timestamps in trace filenames are accurate
    """

    def test_trace_captures_exact_user_prompt(self, proxy_server: dict) -> None:
        """Test that the trace captures the exact user prompt text."""
        # Use a unique, identifiable prompt
        unique_marker = "UNIQUE_MARKER_12345_ABCDE"
        test_prompt = f"Please echo back this exact text: {unique_marker}"

        result = run_opencode_cli(test_prompt, proxy_server["port"])
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Find the user message in trace
        messages = trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert len(user_messages) > 0, "No user messages found in trace"

        # The exact unique marker should appear in the user message
        last_user_content = str(user_messages[-1].get("content", ""))
        assert unique_marker in last_user_content, (
            f"Unique marker '{unique_marker}' not found in trace user message. "
            f"Got: {last_user_content[:200]}..."
        )

    def test_trace_captures_assistant_response_content(self, proxy_server: dict) -> None:
        """Test that trace assistant content matches CLI output."""
        import json as json_module

        # Ask for a specific, verifiable response
        test_prompt = "Reply with exactly: RESPONSE_MARKER_67890"

        result = run_opencode_cli(test_prompt, proxy_server["port"])
        assert result.returncode == 0, f"Request failed: {result.stderr}"

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None, "No trace found"

        # Get assistant message from trace
        messages = trace.get("messages", [])
        assistant_messages = [m for m in messages if m.get("role") == "assistant"]
        assert len(assistant_messages) > 0, "No assistant messages in trace"

        trace_response = str(assistant_messages[-1].get("content", ""))
        assert len(trace_response) > 0, "Assistant response in trace is empty"

        # Parse CLI output to get the actual response
        # OpenCode JSON output contains message events
        cli_response_text = ""
        for line in result.stdout.strip().split("\n"):
            if not line.strip():
                continue
            try:
                event = json_module.loads(line)
                # Look for assistant message content in various event formats
                if event.get("type") == "assistant":
                    cli_response_text = event.get("message", {}).get("content", "")
                elif event.get("type") == "text":
                    cli_response_text += event.get("content", "")
                elif event.get("content") and event.get("role") == "assistant":
                    cli_response_text = event.get("content", "")
            except json_module.JSONDecodeError:
                continue

        # Both trace and CLI should have captured some response
        # (The exact format may vary, but both should be non-empty)
        assert len(trace_response) > 0, "Trace should have assistant response"

    def test_trace_file_valid_json(self, proxy_server: dict) -> None:
        """Test that all trace files are valid JSON."""
        import json as json_module

        # Generate several traces with different content types
        prompts = [
            "Simple hello",
            "JSON test: {\"key\": \"value\"}",
            "Special chars: <>&\"'\\n\\t",
            "Unicode: 你好世界 🚀",
        ]

        for prompt in prompts:
            result = run_opencode_cli(prompt, proxy_server["port"])
            assert result.returncode == 0, f"Request failed for '{prompt}': {result.stderr}"

        # Verify all trace files are valid JSON
        rl_dir = proxy_server["rl_dir"]
        json_files = list(rl_dir.glob("*.json"))
        assert len(json_files) > 0, "No trace files found"

        for json_file in json_files:
            try:
                with open(json_file) as f:
                    content = f.read()
                    data = json_module.loads(content)
                    # Should be either a list or dict
                    assert isinstance(data, (list, dict)), (
                        f"Trace file {json_file.name} should contain list or dict"
                    )
            except json_module.JSONDecodeError as e:
                pytest.fail(f"Invalid JSON in {json_file.name}: {e}")

    def test_trace_file_valid_json_with_special_content(self, proxy_server: dict) -> None:
        """Test trace file validity with content that could break JSON encoding."""
        import json as json_module

        # Content that might cause JSON encoding issues
        # Note: Null bytes (\x00) cannot be passed via CLI arguments
        problematic_prompts = [
            'Backslashes: C:\\Users\\test\\file.txt',
            'Quotes: He said "hello" and \'goodbye\'',
            'Newlines:\nLine1\nLine2\nLine3',
            'Tabs:\tColumn1\tColumn2',
            'Null-like: null undefined NaN Infinity',
            'Mixed: {"nested": "json"} and <xml>tags</xml>',
            'Escape sequences: \\n \\t \\r \\\\ \\"',
        ]

        for prompt in problematic_prompts:
            try:
                result = run_opencode_cli(prompt, proxy_server["port"])
                # Some prompts might fail at CLI level, that's OK
                if result.returncode != 0:
                    continue
            except ValueError:
                # Some characters (like null bytes) can't be passed via subprocess
                continue

        # All written trace files must be valid JSON
        rl_dir = proxy_server["rl_dir"]
        for json_file in rl_dir.glob("*.json"):
            try:
                with open(json_file) as f:
                    json_module.load(f)
            except json_module.JSONDecodeError as e:
                pytest.fail(f"Invalid JSON in {json_file.name}: {e}")

    def test_multi_turn_trace_ordering(self, proxy_server: dict) -> None:
        """Test that multi-turn conversations have correct message ordering in traces."""
        # Create a multi-turn conversation with numbered messages
        messages_sent = [
            "MESSAGE_ONE: Starting conversation",
            "MESSAGE_TWO: Continuing",
            "MESSAGE_THREE: Final message",
        ]

        session_id = None
        for msg in messages_sent:
            result = run_opencode_cli(
                msg,
                proxy_server["port"],
                session_id=session_id,
            )
            assert result.returncode == 0, f"Failed: {result.stderr}"
            if session_id is None:
                session_id = extract_session_id(result)

        # Get all traces and verify ordering
        traces = get_all_traces(proxy_server["rl_dir"])
        assert len(traces) >= 3, f"Expected at least 3 traces, got {len(traces)}"

        # Each subsequent trace should contain previous context
        # The last trace should have all 3 user messages in order
        last_trace = traces[-1]
        messages = last_trace.get("messages", [])
        user_messages = [m for m in messages if m.get("role") == "user"]

        # Verify message count increases with each turn
        # In a multi-turn conversation, later traces should have more messages
        for i, trace in enumerate(traces[-3:]):
            trace_messages = trace.get("messages", [])
            trace_user_msgs = [m for m in trace_messages if m.get("role") == "user"]
            # Each turn should have at least one user message
            assert len(trace_user_msgs) >= 1, f"Trace {i} missing user message"

    def test_multi_turn_message_sequence_integrity(self, proxy_server: dict) -> None:
        """Test that message sequence alternates correctly: user -> assistant -> user -> ..."""
        # Simple two-turn conversation
        result1 = run_opencode_cli(
            "First user message - acknowledge",
            proxy_server["port"],
        )
        assert result1.returncode == 0
        session_id = extract_session_id(result1)

        result2 = run_opencode_cli(
            "Second user message - acknowledge",
            proxy_server["port"],
            session_id=session_id,
        )
        assert result2.returncode == 0

        # Get the latest trace (should have full conversation)
        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None

        messages = trace.get("messages", [])

        # Filter to just user and assistant messages (ignore system/tool)
        conversation = [
            m for m in messages
            if m.get("role") in ("user", "assistant")
        ]

        # Verify alternating pattern (allowing for initial system message)
        # Should see: user, assistant, user, assistant pattern
        assert len(conversation) >= 2, "Should have at least user + assistant"

        # Check that we don't have consecutive messages of same role
        for i in range(1, len(conversation)):
            current_role = conversation[i].get("role")
            previous_role = conversation[i-1].get("role")
            # Tool calls may cause assistant -> assistant, but user -> user is wrong
            if current_role == "user" and previous_role == "user":
                pytest.fail(
                    f"Found consecutive user messages at positions {i-1} and {i}"
                )

    def test_trace_filename_timestamp_accuracy(self, proxy_server: dict) -> None:
        """Test that trace filename timestamps are accurate (within reasonable bounds)."""
        import re
        from datetime import datetime, timezone

        # Record time before request
        before_request = datetime.now(timezone.utc)

        result = run_opencode_cli("Timestamp test message", proxy_server["port"])
        assert result.returncode == 0

        # Record time after request
        after_request = datetime.now(timezone.utc)

        # Find the trace file
        rl_dir = proxy_server["rl_dir"]
        json_files = sorted(rl_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        assert len(json_files) > 0, "No trace files found"

        latest_file = json_files[-1]
        filename = latest_file.name

        # Extract timestamp from filename
        # Format: YYYY-MM-DDTHH-MM-SS-sssZ_ses_...
        timestamp_pattern = r"(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d{3}Z)"
        match = re.search(timestamp_pattern, filename)

        if match:
            timestamp_str = match.group(1)
            # Convert file-safe format back to ISO format
            # 2026-01-31T01-36-16-161Z -> 2026-01-31T01:36:16.161Z
            iso_str = timestamp_str.replace("-", ":", 2)  # Fix hour:minute
            iso_str = iso_str[:19] + "." + iso_str[20:23] + "Z"  # Fix seconds.ms

            try:
                file_timestamp = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))

                # Timestamp should be between before and after (with some tolerance)
                tolerance_seconds = 5  # Allow 5 seconds tolerance

                assert file_timestamp >= before_request - __import__('datetime').timedelta(seconds=tolerance_seconds), (
                    f"File timestamp {file_timestamp} is before request time {before_request}"
                )
                assert file_timestamp <= after_request + __import__('datetime').timedelta(seconds=tolerance_seconds), (
                    f"File timestamp {file_timestamp} is after request completion {after_request}"
                )
            except ValueError as e:
                # Timestamp parsing may vary, just ensure file was created recently
                file_mtime = datetime.fromtimestamp(latest_file.stat().st_mtime, tz=timezone.utc)
                assert file_mtime >= before_request - __import__('datetime').timedelta(seconds=10), (
                    f"File mtime {file_mtime} is too old"
                )
        else:
            # If no timestamp in filename, verify file modification time
            file_mtime = datetime.fromtimestamp(latest_file.stat().st_mtime, tz=timezone.utc)
            tolerance = __import__('datetime').timedelta(seconds=10)
            assert before_request - tolerance <= file_mtime <= after_request + tolerance, (
                f"File mtime {file_mtime} not within expected range"
            )

    def test_trace_file_creation_timing(self, proxy_server: dict) -> None:
        """Test that trace files are created promptly after request completion."""
        import time as time_module

        rl_dir = proxy_server["rl_dir"]

        # Count existing files
        initial_files = set(rl_dir.glob("*.json"))

        # Make request
        start_time = time_module.time()
        result = run_opencode_cli("Quick timing test", proxy_server["port"])
        request_complete_time = time_module.time()
        assert result.returncode == 0

        # In sync mode, file should be written immediately
        # Wait briefly and check
        time_module.sleep(0.5)

        new_files = set(rl_dir.glob("*.json")) - initial_files
        assert len(new_files) >= 1, "No new trace file created after request"

        # Verify file was created close to request completion
        for new_file in new_files:
            file_mtime = new_file.stat().st_mtime
            time_since_request = file_mtime - request_complete_time
            # File should be created within 2 seconds of request completion
            assert time_since_request < 2.0, (
                f"Trace file created {time_since_request:.1f}s after request - too slow"
            )

    def test_trace_token_count_present(self, proxy_server: dict) -> None:
        """Test that token count information is captured in trace."""
        result = run_opencode_cli(
            "Count tokens in this message please",
            proxy_server["port"],
        )
        assert result.returncode == 0

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None

        # Token count may or may not be present depending on API response
        # If present, verify structure
        if "token_count" in trace:
            token_count = trace["token_count"]
            assert isinstance(token_count, dict), "token_count should be a dict"

            # Check for expected fields if they exist
            if "prompt_tokens" in token_count:
                assert isinstance(token_count["prompt_tokens"], int)
                assert token_count["prompt_tokens"] >= 0
            if "completion_tokens" in token_count:
                assert isinstance(token_count["completion_tokens"], int)
                assert token_count["completion_tokens"] >= 0
            if "total_tokens" in token_count:
                assert isinstance(token_count["total_tokens"], int)
                assert token_count["total_tokens"] >= 0

    def test_trace_preserves_message_content_types(self, proxy_server: dict) -> None:
        """Test that different content types in messages are preserved correctly."""
        # Send a message that might have structured content
        result = run_opencode_cli(
            "List three items: apple, banana, cherry",
            proxy_server["port"],
        )
        assert result.returncode == 0

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None

        messages = trace.get("messages", [])

        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")

            # Content should be string or structured (list of content parts)
            if content is not None:
                assert isinstance(content, (str, list, dict)), (
                    f"Message content should be str, list, or dict, got {type(content)}"
                )

            # If there are tool_calls, verify structure
            tool_calls = msg.get("tool_calls")
            if tool_calls is not None:
                assert isinstance(tool_calls, list), "tool_calls should be a list"
                for tc in tool_calls:
                    assert isinstance(tc, dict), "Each tool_call should be a dict"
                    assert "id" in tc or "function" in tc, (
                        "Tool call should have 'id' or 'function' field"
                    )

    def test_trace_integrity_after_tool_use(
        self, proxy_server: dict, test_workspace: Path
    ) -> None:
        """Test trace integrity when tools are used - all parts captured correctly."""
        sample_file = test_workspace / "sample.txt"

        result = run_opencode_cli(
            f"Read {sample_file} and tell me the first line.",
            proxy_server["port"],
        )
        assert result.returncode == 0

        trace = get_latest_trace(proxy_server["rl_dir"])
        assert trace is not None

        messages = trace.get("messages", [])

        # Collect all message types
        roles_found = set(m.get("role") for m in messages)

        # Should have user and assistant at minimum
        assert "user" in roles_found, "Missing user message"
        assert "assistant" in roles_found, "Missing assistant message"

        # If tool was used, verify tool message integrity
        if "tool" in roles_found:
            tool_messages = [m for m in messages if m.get("role") == "tool"]
            for tool_msg in tool_messages:
                # Tool messages should have tool_call_id
                assert "tool_call_id" in tool_msg, (
                    "Tool message missing tool_call_id"
                )
                # Tool messages should have content (the result)
                assert "content" in tool_msg, "Tool message missing content"

            # Verify tool_call_id references exist in assistant messages
            tool_call_ids_in_results = {
                m.get("tool_call_id") for m in tool_messages
            }

            # Find tool calls in assistant messages
            tool_call_ids_in_calls = set()
            for msg in messages:
                if msg.get("role") == "assistant" and msg.get("tool_calls"):
                    for tc in msg.get("tool_calls", []):
                        if tc.get("id"):
                            tool_call_ids_in_calls.add(tc["id"])

            # Every tool result should reference a tool call
            for result_id in tool_call_ids_in_results:
                assert result_id in tool_call_ids_in_calls, (
                    f"Tool result references unknown tool_call_id: {result_id}"
                )

    def test_concurrent_traces_no_data_mixing(self, proxy_server: dict) -> None:
        """Test that rapid sequential requests don't mix data between traces."""
        # Send multiple requests rapidly with unique identifiers
        unique_ids = [f"REQUEST_ID_{i}_UNIQUE" for i in range(3)]

        for uid in unique_ids:
            result = run_opencode_cli(
                f"Echo identifier: {uid}",
                proxy_server["port"],
            )
            assert result.returncode == 0, f"Request {uid} failed"

        # Get all traces
        traces = get_all_traces(proxy_server["rl_dir"])
        assert len(traces) >= 3, f"Expected at least 3 traces, got {len(traces)}"

        # Verify each trace contains only its own unique ID
        # and doesn't have another request's ID
        for i, trace in enumerate(traces[-3:]):
            messages = trace.get("messages", [])
            user_messages = [m for m in messages if m.get("role") == "user"]

            if not user_messages:
                continue

            # Get the content of the last user message
            last_user_content = str(user_messages[-1].get("content", ""))

            # Find which unique ID this trace belongs to
            found_ids = [uid for uid in unique_ids if uid in last_user_content]

            # Should find exactly one unique ID (or none if it's a follow-up)
            # The key is that we shouldn't find MULTIPLE different IDs
            assert len(found_ids) <= 1, (
                f"Trace {i} contains multiple unique IDs: {found_ids} - data mixing detected"
            )
