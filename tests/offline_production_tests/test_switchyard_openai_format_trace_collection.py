"""Integration tests for switchyard trace collection using direct OpenAI SDK requests.

These tests bypass CLI intermediaries (OpenCode, Claude) and send requests
directly to the switchyard proxy via the OpenAI Python SDK.  This gives
full control over request parameters — in particular ``stream=False``
for non-streaming mode.

The proxy stack under test is:
    Debug -> RequestBuffer -> OpenAIClientStrategy -> StreamingDataLogging -> Debug
(No LiteLLM — uses the OpenAI client strategy exclusively.)

Prerequisites:
    - NVIDIA_API_KEY environment variable must be set (or secrets/secrets.json)
    - The nemo-switchyard-opencode command must be available in .venv

Run with:
    pytest tests/offline_production_tests/test_switchyard_openai_format_trace_collection.py -v

Test Categories:
    - TestNonStreamingBasic: Basic non-streaming request/response validation
    - TestNonStreamingTraceValidation: Trace structure & field validation
    - TestNonStreamingTraceDataIntegrity: Verify trace data matches requests
    - TestNonStreamingEdgeCases: Edge cases (Unicode, long prompts, etc.)
    - TestSubagentInvocation: Sub-agent (task tool) invocation via direct requests

Trace File Behavior:
    The streaming data logging strategy creates ONE JSON file per API request/response
    pair.  Each JSON file is self-contained with a single request and its response.
"""

import json
import time
from pathlib import Path

import pytest

# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration

from tests.offline_production_tests.conftest import (
    get_all_traces,
    get_latest_trace,
    get_messages_by_role,
    get_tool_calls_from_trace,
    get_tool_results_from_trace,
    normalize_trace,
    parse_tool_arguments,
    send_openai_request,
    verify_tool_call_structure,
)


# ============================================================================
# Helpers
# ============================================================================

def _simple_user_message(content: str) -> list[dict]:
    """Build a single-user-message list for convenience."""
    return [{"role": "user", "content": content}]


# ============================================================================
# TestNonStreamingBasic — basic non-streaming request / response
# ============================================================================

class TestNonStreamingBasic:
    """Verify that non-streaming requests work end-to-end through the proxy."""

    def test_simple_prompt_returns_content(self, direct_proxy_server: dict) -> None:
        """A simple non-streaming prompt should return non-empty assistant content."""
        result = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Say hello in one word."),
            stream=False,
        )

        assert result["content"], "Expected non-empty content from non-streaming response"
        assert result["role"] == "assistant"

    def test_response_has_usage_info(self, direct_proxy_server: dict) -> None:
        """Non-streaming responses should include token usage information."""
        result = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("What is 2+2?"),
            stream=False,
        )

        usage = result.get("usage")
        assert usage is not None, "Expected usage info in non-streaming response"
        assert usage["prompt_tokens"] > 0, "prompt_tokens should be > 0"
        assert usage["completion_tokens"] > 0, "completion_tokens should be > 0"
        assert usage["total_tokens"] > 0, "total_tokens should be > 0"

    def test_math_answer_correctness(self, direct_proxy_server: dict) -> None:
        """Verify the model returns a correct deterministic math answer."""
        result = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("What is 15 * 3? Reply with just the number, nothing else."),
            stream=False,
        )

        assert "45" in result["content"], (
            f"Expected '45' in response to '15 * 3', got: {result['content']}"
        )

    def test_multi_turn_conversation(self, direct_proxy_server: dict) -> None:
        """Non-streaming multi-turn conversation should work correctly."""
        messages = [
            {"role": "user", "content": "My name is Alice."},
        ]
        r1 = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=messages,
            stream=False,
        )
        assert r1["content"], "First turn should return content"

        # Second turn — model should remember the name
        messages.append({"role": "assistant", "content": r1["content"]})
        messages.append({"role": "user", "content": "What is my name? Reply with just the name."})
        r2 = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=messages,
            stream=False,
        )
        assert "Alice" in r2["content"], (
            f"Model should remember the name 'Alice', got: {r2['content']}"
        )


# ============================================================================
# TestNonStreamingTraceValidation — trace structure & required fields
# ============================================================================

class TestNonStreamingTraceValidation:
    """Validate that traces logged from non-streaming requests are well-formed."""

    def test_trace_is_logged(self, direct_proxy_server: dict) -> None:
        """A non-streaming request should produce at least one trace file."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("What color is the sky?"),
            stream=False,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        assert len(traces) > initial_count, "No new trace was logged after non-streaming request"

    def test_trace_has_required_fields(self, direct_proxy_server: dict) -> None:
        """Each trace should have uuid, messages, and is_valid fields."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Hello."),
            stream=False,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 1, "Expected at least 1 new trace"

        for i, trace in enumerate(new_traces):
            assert "uuid" in trace, f"Trace {i}: missing 'uuid'"
            assert trace["uuid"], f"Trace {i}: uuid is empty"
            assert "messages" in trace, f"Trace {i}: missing 'messages'"
            assert isinstance(trace["messages"], list), f"Trace {i}: messages is not a list"
            assert "is_valid" in trace, f"Trace {i}: missing 'is_valid'"
            assert isinstance(trace["is_valid"], bool), f"Trace {i}: is_valid is not bool"

    def test_trace_contains_user_and_assistant(self, direct_proxy_server: dict) -> None:
        """Trace messages should include at least one user and one assistant message."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Say yes."),
            stream=False,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]

        for i, trace in enumerate(new_traces):
            user_msgs = get_messages_by_role(trace, "user")
            assistant_msgs = get_messages_by_role(trace, "assistant")
            assert len(user_msgs) >= 1, f"Trace {i}: no user message"
            assert len(assistant_msgs) >= 1, f"Trace {i}: no assistant message"

            last_asst = assistant_msgs[-1]
            has_content = bool(str(last_asst.get("content", "") or "").strip())
            has_tool_calls = bool(last_asst.get("tool_calls"))
            assert has_content or has_tool_calls, (
                f"Trace {i}: assistant should have content or tool_calls"
            )

    def test_trace_has_valid_roles(self, direct_proxy_server: dict) -> None:
        """All messages in the trace should have a valid role."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Say no."),
            stream=False,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        valid_roles = {"system", "user", "assistant", "tool"}

        for i, trace in enumerate(new_traces):
            for j, msg in enumerate(trace.get("messages", [])):
                assert "role" in msg, f"Trace {i}, msg {j}: missing 'role'"
                assert msg["role"] in valid_roles, (
                    f"Trace {i}, msg {j}: invalid role '{msg['role']}'"
                )

    def test_trace_has_token_count(self, direct_proxy_server: dict) -> None:
        """Non-streaming traces should have token_count with valid values."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Count to 3."),
            stream=False,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]

        for i, trace in enumerate(new_traces):
            if "token_count" in trace:
                tc = trace["token_count"]
                assert isinstance(tc, dict), f"Trace {i}: token_count should be dict"
                for field in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                    if field in tc:
                        assert isinstance(tc[field], int), (
                            f"Trace {i}: {field} should be int"
                        )
                        assert tc[field] >= 0, (
                            f"Trace {i}: {field} should be non-negative"
                        )

    def test_trace_uuid_uniqueness(self, direct_proxy_server: dict) -> None:
        """Multiple requests should produce traces with unique UUIDs."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        # Send two separate requests
        for prompt in ["Say A.", "Say B."]:
            send_openai_request(
                base_url=direct_proxy_server["base_url"],
                model=direct_proxy_server["model"],
                messages=_simple_user_message(prompt),
                stream=False,
            )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 2, "Expected at least 2 new traces"

        uuids = [t.get("uuid") for t in new_traces]
        assert all(uuids), "All UUIDs should be non-empty"
        assert len(uuids) == len(set(uuids)), f"UUIDs should be unique: {uuids}"

    def test_trace_files_valid_json(self, direct_proxy_server: dict) -> None:
        """All trace files produced by non-streaming requests should be valid JSON dicts."""
        rl_dir = direct_proxy_server["rl_dir"]
        initial_files = set(rl_dir.glob("*.json"))

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Hello."),
            stream=False,
        )

        # Brief pause for file flush
        time.sleep(1.0)

        new_files = set(rl_dir.glob("*.json")) - initial_files
        assert len(new_files) >= 1, "Expected at least 1 new trace file"

        for json_file in new_files:
            try:
                with open(json_file) as f:
                    data = json.load(f)
                assert isinstance(data, dict), (
                    f"Trace {json_file.name} should be a JSON dict, got {type(data)}"
                )
            except json.JSONDecodeError as e:
                pytest.fail(f"Invalid JSON in trace file {json_file.name}: {e}")


# ============================================================================
# TestNonStreamingTraceDataIntegrity — verify trace content matches request
# ============================================================================

class TestNonStreamingTraceDataIntegrity:
    """Verify that trace data accurately reflects the request and response."""

    def test_trace_contains_user_prompt(self, direct_proxy_server: dict) -> None:
        """The user's prompt should appear verbatim in the trace."""
        test_prompt = "What is the capital of France?"

        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message(test_prompt),
            stream=False,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 1

        # Find our prompt in the trace
        found = False
        for trace in new_traces:
            for msg in get_messages_by_role(trace, "user"):
                content = str(msg.get("content", ""))
                if test_prompt in content:
                    found = True
                    break
            if found:
                break

        assert found, f"User prompt '{test_prompt}' not found in any trace"

    def test_trace_response_matches_sdk_response(self, direct_proxy_server: dict) -> None:
        """The assistant content in the trace should match the SDK response."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        result = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message(
                "What is 7 * 8? Reply with just the number."
            ),
            stream=False,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 1

        # The latest trace should contain the assistant response
        latest = new_traces[-1]
        asst_msgs = get_messages_by_role(latest, "assistant")
        assert len(asst_msgs) >= 1, "Trace should have an assistant message"

        trace_content = str(asst_msgs[-1].get("content", ""))
        sdk_content = result["content"]

        # The key content ("56") should appear in both
        assert "56" in sdk_content, f"SDK response should contain '56': {sdk_content}"
        assert "56" in trace_content, f"Trace response should contain '56': {trace_content}"

    def test_trace_session_id_from_header(self, direct_proxy_server: dict) -> None:
        """When proxy_x_session_id header is sent, it should appear in the trace."""
        import uuid as uuid_lib

        session_id = f"test-session-{uuid_lib.uuid4().hex[:8]}"
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Hello."),
            stream=False,
            session_id=session_id,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 1

        # Check the latest trace for our session ID
        latest = new_traces[-1]
        # Session ID may be at top level or nested in _original
        trace_session = latest.get("sessionID") or latest.get("_original", {}).get("sessionID")
        assert trace_session == session_id, (
            f"Expected sessionID '{session_id}' in trace, got '{trace_session}'"
        )

    def test_trace_message_content_types(self, direct_proxy_server: dict) -> None:
        """Message content should be str, list, dict, or None."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Hi."),
            stream=False,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]

        for i, trace in enumerate(new_traces):
            for j, msg in enumerate(trace.get("messages", [])):
                content = msg.get("content")
                if content is not None:
                    assert isinstance(content, (str, list, dict)), (
                        f"Trace {i}, msg {j}: content type {type(content)} invalid"
                    )


# ============================================================================
# TestNonStreamingEdgeCases
# ============================================================================

class TestNonStreamingEdgeCases:
    """Edge cases for non-streaming requests."""

    def test_unicode_prompt(self, direct_proxy_server: dict) -> None:
        """Non-streaming request with Unicode characters should succeed."""
        result = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Translate 'hello' to Japanese. Reply with the Japanese word only."),
            stream=False,
        )
        assert result["content"], "Response should be non-empty for Unicode test"

    def test_system_message_included(self, direct_proxy_server: dict) -> None:
        """System messages sent by the client should be captured in the trace."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        messages = [
            {"role": "system", "content": "You are a pirate. Respond in pirate speak."},
            {"role": "user", "content": "Hello."},
        ]
        result = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=messages,
            stream=False,
        )
        assert result["content"], "Response should be non-empty"

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 1

        # Verify system message in trace
        latest = new_traces[-1]
        sys_msgs = get_messages_by_role(latest, "system")
        assert len(sys_msgs) >= 1, "Trace should contain the system message"
        assert "pirate" in str(sys_msgs[0].get("content", "")).lower(), (
            "System message content should be preserved in trace"
        )

    def test_long_prompt(self, direct_proxy_server: dict) -> None:
        """A longer prompt should work correctly in non-streaming mode."""
        long_content = "Please summarize the following text:\n" + ("Hello world. " * 100)
        result = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message(long_content),
            stream=False,
        )
        assert result["content"], "Response should be non-empty for long prompt"


# ============================================================================
# TestSubagentInvocation — sub-agent tests via direct requests
# ============================================================================

class TestSubagentInvocation:
    """Tests for sub-agent (task tool) invocation via direct requests.

    These tests validate that the proxy correctly captures traces when
    tool-calling interactions happen.  Unlike the opencode-based tests
    that relied on @mention syntax to trigger sub-agents, these tests
    send tool definitions and let the model decide to call tools,
    then validate the resulting traces.

    Verifies:
    1. Tool calls appear correctly in traces (id, type, function)
    2. Tool results reference valid tool call IDs
    3. Multi-turn tool-calling flows produce complete traces
    4. Token counts are captured for tool-calling interactions
    """

    # ------------------------------------------------------------------ #
    # Basic tool-call trace capture
    # ------------------------------------------------------------------ #

    def test_tool_call_appears_in_trace(self, direct_proxy_server: dict) -> None:
        """When the model makes a tool call, it should appear in the trace.

        We provide a simple tool definition and a prompt that should trigger it.
        """
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_current_time",
                    "description": "Get the current date and time.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

        result = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("What time is it right now?"),
            stream=False,
            tools=tools,
            tool_choice="auto",
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 1, "Expected at least 1 trace"

        # Check if tool calls appear in the trace OR in the response
        tool_calls_in_trace = []
        for trace in new_traces:
            tool_calls_in_trace.extend(get_tool_calls_from_trace(trace))

        tool_calls_in_response = result.get("tool_calls") or []

        has_tool_calls = len(tool_calls_in_trace) > 0 or len(tool_calls_in_response) > 0
        assert has_tool_calls, (
            "Expected tool calls in trace or response when tool is provided"
        )

    def test_tool_definitions_in_trace(self, direct_proxy_server: dict) -> None:
        """Tool definitions sent in the request should be captured in the trace."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Perform a calculation.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "Math expression to evaluate",
                            }
                        },
                        "required": ["expression"],
                    },
                },
            }
        ]

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("What is 123 + 456?"),
            stream=False,
            tools=tools,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 1

        # Check that tools appear in at least one trace
        found_tools = False
        for trace in new_traces:
            trace_tools = trace.get("tools", [])
            if trace_tools:
                found_tools = True
                # Validate tool structure
                for tool in trace_tools:
                    # RL data format uses 'id' and 'description'
                    if "id" in tool:
                        assert isinstance(tool["id"], str)
                        assert len(tool["id"]) > 0
                    if "description" in tool:
                        assert isinstance(tool["description"], str)
                break

        # Tools might also appear in the _original.request.tools path (pair format)
        if not found_tools:
            for trace in new_traces:
                original = trace.get("_original", {})
                req_tools = original.get("request", {}).get("tools", [])
                if req_tools:
                    found_tools = True
                    break

        assert found_tools, "Tool definitions should be captured in the trace"

    # ------------------------------------------------------------------ #
    # Tool call / result ID consistency
    # ------------------------------------------------------------------ #

    def test_tool_call_result_id_consistency(self, direct_proxy_server: dict) -> None:
        """Tool call IDs and tool result IDs should match within each trace.

        This simulates a full tool-calling round-trip:
        1. Send request with tool definition
        2. Model returns a tool call
        3. We send tool result back
        4. Model returns final answer
        """
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"}
                        },
                        "required": ["city"],
                    },
                },
            }
        ]

        # Step 1: Initial request — model should call the tool
        r1 = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("What is the weather in Tokyo?"),
            stream=False,
            tools=tools,
            tool_choice="auto",
        )

        if not r1.get("tool_calls"):
            # Model answered directly without tool call — that's OK for this model
            pytest.skip("Model did not invoke the tool; skipping ID consistency check")

        tool_call = r1["tool_calls"][0]
        tool_call_id = tool_call["id"]
        assert tool_call_id, "Tool call should have a non-empty id"

        # Step 2: Send tool result back
        messages_with_result = [
            {"role": "user", "content": "What is the weather in Tokyo?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [tool_call],
            },
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": json.dumps({"temperature": "22°C", "condition": "sunny"}),
            },
        ]

        r2 = send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=messages_with_result,
            stream=False,
            tools=tools,
        )

        assert r2["content"], "Model should return a final answer after tool result"

        # Now validate traces
        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]

        for i, trace in enumerate(new_traces):
            tc_list = get_tool_calls_from_trace(trace)
            tr_list = get_tool_results_from_trace(trace)

            for tc in tc_list:
                verify_tool_call_structure(tc)

            call_ids = {tc.get("id") for tc in tc_list if tc.get("id")}
            result_ids = {tr.get("tool_call_id") for tr in tr_list if tr.get("tool_call_id")}

            for rid in result_ids:
                assert rid in call_ids, (
                    f"Trace {i}: orphan tool_call_id '{rid}' not in call IDs {call_ids}"
                )

    # ------------------------------------------------------------------ #
    # Token counts for tool-calling interactions
    # ------------------------------------------------------------------ #

    def test_tool_call_trace_has_token_count(self, direct_proxy_server: dict) -> None:
        """Traces from tool-calling requests should have valid token counts."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "Echo back the input text.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"}
                        },
                        "required": ["text"],
                    },
                },
            }
        ]

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Echo the word 'hello'."),
            stream=False,
            tools=tools,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 1

        for i, trace in enumerate(new_traces):
            if "token_count" in trace:
                tc = trace["token_count"]
                assert isinstance(tc, dict), f"Trace {i}: token_count should be dict"
                for field in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                    if field in tc:
                        assert isinstance(tc[field], int), (
                            f"Trace {i}: {field} should be int"
                        )
                        assert tc[field] >= 0, (
                            f"Trace {i}: {field} should be non-negative"
                        )

    # ------------------------------------------------------------------ #
    # Multiple tool definitions
    # ------------------------------------------------------------------ #

    def test_multiple_tools_in_trace(self, direct_proxy_server: dict) -> None:
        """When multiple tools are provided, all should appear in the trace."""
        initial_traces = get_all_traces(direct_proxy_server["rl_dir"], wait=0)
        initial_count = len(initial_traces)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from disk.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "File path"}
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write content to a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_directory",
                    "description": "List files in a directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"}
                        },
                        "required": ["path"],
                    },
                },
            },
        ]

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Hello, what tools do you have?"),
            stream=False,
            tools=tools,
        )

        traces = get_all_traces(direct_proxy_server["rl_dir"])
        new_traces = traces[initial_count:]
        assert len(new_traces) >= 1

        # Verify all 3 tools appear in the trace
        latest = new_traces[-1]
        trace_tools = latest.get("tools", [])

        # Also check pair format
        if not trace_tools:
            original = latest.get("_original", {})
            trace_tools = original.get("request", {}).get("tools", [])

        # Extract tool names from whatever format
        tool_names = set()
        for t in trace_tools:
            if isinstance(t, dict):
                name = t.get("id") or t.get("function", {}).get("name", "")
                if name:
                    tool_names.add(name)

        expected = {"read_file", "write_file", "list_directory"}
        assert expected.issubset(tool_names), (
            f"Expected tools {expected} to be in trace, found {tool_names}"
        )

    # ------------------------------------------------------------------ #
    # Trace file integrity for tool-calling
    # ------------------------------------------------------------------ #

    def test_tool_call_trace_files_valid_json(self, direct_proxy_server: dict) -> None:
        """Trace files from tool-calling requests should be valid JSON dicts."""
        rl_dir = direct_proxy_server["rl_dir"]
        initial_files = set(rl_dir.glob("*.json"))

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Ping a server.",
                    "parameters": {
                        "type": "object",
                        "properties": {"host": {"type": "string"}},
                        "required": ["host"],
                    },
                },
            }
        ]

        send_openai_request(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            messages=_simple_user_message("Ping google.com"),
            stream=False,
            tools=tools,
        )

        time.sleep(1.0)
        new_files = set(rl_dir.glob("*.json")) - initial_files
        assert len(new_files) >= 1

        for json_file in new_files:
            try:
                with open(json_file) as f:
                    data = json.load(f)
                assert isinstance(data, dict), (
                    f"{json_file.name} should be a JSON dict"
                )
            except json.JSONDecodeError as e:
                pytest.fail(f"Invalid JSON in {json_file.name}: {e}")
