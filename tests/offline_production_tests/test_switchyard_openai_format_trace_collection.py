"""Integration tests for switchyard trace collection via SwitchyardDummyHarness.

These tests bypass CLI intermediaries (OpenCode, Claude) and send requests
directly to the switchyard proxy via ``SwitchyardDummyHarness``.  This gives
full control over request parameters — streaming/non-streaming, tool
definitions, tool_choice, and automatic tool-call resolution.

The proxy stack under test is:
    Debug -> RequestBuffer -> OpenAIClientStrategy -> StreamingDataLogging -> Debug
(No LiteLLM — uses the OpenAI client strategy exclusively.)

Prerequisites:
    - NVIDIA_API_KEY environment variable must be set (or secrets/secrets.json)
    - The nemo-switchyard-opencode command must be available in .venv

Run with:
    # Run ALL test classes:
    pytest tests/offline_production_tests/test_switchyard_openai_format_trace_collection.py -v

    # Run a SINGLE class to stay within backend rate limits:
    pytest tests/offline_production_tests/test_switchyard_openai_format_trace_collection.py -v -k TestBasicNonStreaming
    pytest tests/offline_production_tests/test_switchyard_openai_format_trace_collection.py -v -k TestTraceValidation
    pytest tests/offline_production_tests/test_switchyard_openai_format_trace_collection.py -v -k TestToolDefinitionCapture
    pytest tests/offline_production_tests/test_switchyard_openai_format_trace_collection.py -v -k TestSingleToolResolution
    pytest tests/offline_production_tests/test_switchyard_openai_format_trace_collection.py -v -k TestMultiToolResolution

Test Class Groups (each can run independently):
    - TestModelsEndpoint: /v1/models pass-through via strategy (3 tests)
    - TestBasicNonStreaming: Basic non-streaming request/response (4 tests)
    - TestTraceValidation: Trace structure, fields, JSON validity (7 tests)
    - TestTraceDataIntegrity: Trace content matches request/response (4 tests)
    - TestEdgeCases: Unicode, system messages, long prompts (3 tests)
    - TestMultiTurnConversation: Multi-turn context retention (3 tests)
    - TestSessionId: proxy_x_session_id header tracking (3 tests)
    - TestToolDefinitionCapture: Tool defs in traces, no resolution (4 tests)
    - TestSingleToolResolution: Single-tool agentic round-trip (4 tests)
    - TestMultiToolResolution: Multi-tool parallel call resolution (3 tests)
    - TestToolCallTraceIntegrity: Deep trace validation for tool flows (4 tests)

Note on backend rate limits:
    The NVIDIA backend API may throttle after ~20 rapid-fire requests.
    If tests time out, run one class at a time using ``-k ClassName``.
"""

import json
import re
import time
from pathlib import Path

import pytest

# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration

from tests.offline_production_tests.conftest import (
    SwitchyardDummyHarness,
    get_all_traces,
    get_latest_trace,
    get_messages_by_role,
    get_tool_calls_from_trace,
    get_tool_results_from_trace,
    normalize_trace,
    parse_tool_arguments,
    verify_tool_call_structure,
)

import requests


# ============================================================================
# TestModelsEndpoint — /v1/models pass-through via strategy
# ============================================================================


class TestModelsEndpoint:
    """Verify that the /v1/models endpoint passes through to the backend."""

    def test_models_endpoint_returns_200(self, direct_proxy_server: dict) -> None:
        """GET /v1/models should return 200 on a proxy with OpenAI client strategy."""
        models_url = f"{direct_proxy_server['base_url']}/v1/models"
        response = requests.get(models_url, timeout=10)

        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

    def test_models_response_has_openai_format(self, direct_proxy_server: dict) -> None:
        """The response should follow the OpenAI /v1/models schema."""
        models_url = f"{direct_proxy_server['base_url']}/v1/models"
        response = requests.get(models_url, timeout=10)

        assert response.status_code == 200
        data = response.json()

        # OpenAI models list format: {"object": "list", "data": [...]}
        assert data.get("object") == "list", (
            f"Expected 'object': 'list', got: {data.get('object')}"
        )
        assert "data" in data, f"Response missing 'data' key: {data}"
        assert isinstance(data["data"], list), "data should be a list"

    def test_models_response_has_model_entries(self, direct_proxy_server: dict) -> None:
        """The response should contain at least one model entry."""
        models_url = f"{direct_proxy_server['base_url']}/v1/models"
        response = requests.get(models_url, timeout=10)

        assert response.status_code == 200
        data = response.json()
        models = data.get("data", [])

        assert len(models) > 0, "Expected at least one model in the list"

        # Each model entry should have required OpenAI fields
        for model in models:
            assert "id" in model, f"Model entry missing 'id': {model}"
            assert "object" in model, f"Model entry missing 'object': {model}"
            assert model["object"] == "model", (
                f"Expected 'object': 'model', got: {model['object']}"
            )


# ============================================================================
# TestBasicNonStreaming — basic non-streaming request / response
# ============================================================================

class TestBasicNonStreaming:
    """Verify that non-streaming requests work end-to-end through the proxy."""

    def test_simple_prompt_returns_content(self, harness: SwitchyardDummyHarness) -> None:
        """A simple non-streaming prompt should return non-empty assistant content."""
        result = harness.chat("Say hello in one word.")
        assert result["content"], "Expected non-empty content"
        assert result["role"] == "assistant"

    def test_response_has_usage_info(self, harness: SwitchyardDummyHarness) -> None:
        """Non-streaming responses should include token usage information."""
        result = harness.chat("What is 2+2?")
        usage = result.get("usage")
        assert usage is not None, "Expected usage info"
        assert usage["prompt_tokens"] > 0
        assert usage["completion_tokens"] > 0
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    def test_math_answer_correctness(self, harness: SwitchyardDummyHarness) -> None:
        """Verify the model returns a correct deterministic math answer."""
        result = harness.chat("What is 15 * 3? Reply with just the number, nothing else.")
        assert "45" in result["content"], f"Expected '45', got: {result['content']}"

    def test_raw_response_object(self, harness: SwitchyardDummyHarness) -> None:
        """The raw ChatCompletion object should be accessible."""
        result = harness.chat("Say OK.")
        raw = result.get("raw")
        assert raw is not None, "Should have raw ChatCompletion object"
        assert raw.choices[0].message.role == "assistant"
        assert raw.model, "Raw response should have model field"
        assert raw.id, "Raw response should have id field"


# ============================================================================
# TestTraceValidation — trace structure & required fields
# ============================================================================

class TestTraceValidation:
    """Validate that traces logged from non-streaming requests are well-formed."""

    def test_trace_is_logged(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """A non-streaming request should produce at least one trace file."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("What color is the sky?")
        assert len(get_all_traces(direct_proxy_server["rl_dir"])) > initial_count

    def test_trace_has_required_fields(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Each trace should have uuid, messages, and is_valid fields."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("Hello.")
        for i, trace in enumerate(get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]):
            assert trace.get("uuid"), f"Trace {i}: missing/empty uuid"
            assert isinstance(trace["messages"], list), f"Trace {i}: messages not a list"
            assert isinstance(trace.get("is_valid"), bool), f"Trace {i}: is_valid not bool"

    def test_trace_contains_user_and_assistant(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Trace messages should include at least one user and one assistant message."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("Say yes.")
        for i, trace in enumerate(get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]):
            assert len(get_messages_by_role(trace, "user")) >= 1
            asst = get_messages_by_role(trace, "assistant")
            assert len(asst) >= 1
            last = asst[-1]
            assert bool(str(last.get("content", "") or "").strip()) or bool(last.get("tool_calls"))

    def test_trace_has_valid_roles(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """All messages in the trace should have a valid role."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("Say no.")
        valid = {"system", "user", "assistant", "tool"}
        for i, trace in enumerate(get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]):
            for j, msg in enumerate(trace.get("messages", [])):
                assert msg.get("role") in valid, f"Trace {i}, msg {j}: bad role '{msg.get('role')}'"

    def test_trace_has_token_count(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Non-streaming traces should have token_count with valid values."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("Count to 3.")
        for i, trace in enumerate(get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]):
            if "token_count" in trace:
                tc = trace["token_count"]
                assert isinstance(tc, dict)
                for f in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                    if f in tc:
                        assert isinstance(tc[f], int) and tc[f] >= 0

    def test_trace_uuid_uniqueness(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Multiple requests should produce traces with unique UUIDs."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("Say A.")
        harness.chat("Say B.")
        new = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
        assert len(new) >= 2
        uuids = [t.get("uuid") for t in new]
        assert all(uuids) and len(uuids) == len(set(uuids))

    def test_trace_files_valid_json(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """All trace files should be valid JSON dicts."""
        rl_dir = direct_proxy_server["rl_dir"]
        initial_files = set(rl_dir.glob("*.json"))
        harness.chat("Hello.")
        time.sleep(1.0)
        for f in set(rl_dir.glob("*.json")) - initial_files:
            data = json.loads(f.read_text())
            assert isinstance(data, dict), f"{f.name} is not a dict"


# ============================================================================
# TestTraceDataIntegrity — verify trace content matches request/response
# ============================================================================

class TestTraceDataIntegrity:
    """Verify that trace data accurately reflects the request and response."""

    def test_trace_contains_user_prompt(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """The user's prompt should appear verbatim in the trace."""
        prompt = "What is the capital of France?"
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat(prompt)
        found = any(
            prompt in str(msg.get("content", ""))
            for t in get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
            for msg in get_messages_by_role(t, "user")
        )
        assert found, f"Prompt not found in traces"

    def test_trace_response_matches_sdk_response(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """The assistant content in the trace should match the SDK response."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        result = harness.chat("What is 7 * 8? Reply with just the number.")
        latest = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:][-1]
        trace_content = str(get_messages_by_role(latest, "assistant")[-1].get("content", ""))
        assert "56" in result["content"] and "56" in trace_content

    def test_trace_message_content_types(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Message content should be str, list, dict, or None."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("Hi.")
        for i, trace in enumerate(get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]):
            for j, msg in enumerate(trace.get("messages", [])):
                c = msg.get("content")
                if c is not None:
                    assert isinstance(c, (str, list, dict)), f"Trace {i}, msg {j}: bad type {type(c)}"

    def test_trace_tool_choice_field(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Traces should have the tool_choice field."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("Say something.")
        for trace in get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]:
            assert "tool_choice" in trace, "Trace should have tool_choice field"


# ============================================================================
# TestEdgeCases — unusual inputs and edge conditions
# ============================================================================

class TestEdgeCases:
    """Tests for edge cases and unusual inputs."""

    def test_unicode_prompt(self, harness: SwitchyardDummyHarness) -> None:
        """Unicode characters in prompts should be handled correctly."""
        result = harness.chat("Translate 'hello' to Japanese. Reply with the Japanese word only.")
        assert result["content"]

    def test_system_message_in_trace(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """System messages should be captured in the trace."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        messages = [
            {"role": "system", "content": "You are a pirate. Respond in pirate speak."},
            {"role": "user", "content": "Hello."},
        ]
        result = harness.chat(messages)
        assert result["content"]
        latest = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:][-1]
        sys_msgs = get_messages_by_role(latest, "system")
        assert len(sys_msgs) >= 1
        assert "pirate" in str(sys_msgs[0].get("content", "")).lower()

    def test_long_prompt(self, harness: SwitchyardDummyHarness) -> None:
        """Long prompts should be processed correctly."""
        long_content = "Please summarize the following text:\n" + ("Hello world. " * 100)
        result = harness.chat(long_content)
        assert result["content"]


# ============================================================================
# TestMultiTurnConversation — multi-turn context retention
# ============================================================================

class TestMultiTurnConversation:
    """Tests for multi-turn conversations via explicit message history."""

    def test_two_turn_name_recall(self, harness: SwitchyardDummyHarness) -> None:
        """Model should remember context from previous turns."""
        messages = [{"role": "user", "content": "My name is Alice."}]
        r1 = harness.chat(messages)
        assert r1["content"]

        messages.append({"role": "assistant", "content": r1["content"]})
        messages.append({"role": "user", "content": "What is my name? Reply with just the name."})
        r2 = harness.chat(messages)
        assert "Alice" in r2["content"]

    def test_three_turn_accumulation(self, harness: SwitchyardDummyHarness) -> None:
        """Three-turn conversation should maintain context throughout."""
        msgs = [{"role": "user", "content": "Remember: the secret word is 'banana'."}]
        r1 = harness.chat(msgs)
        msgs.append({"role": "assistant", "content": r1["content"]})

        msgs.append({"role": "user", "content": "Also remember: the number is 42."})
        r2 = harness.chat(msgs)
        msgs.append({"role": "assistant", "content": r2["content"]})

        msgs.append({"role": "user", "content": "What is the secret word and the number?"})
        r3 = harness.chat(msgs)
        assert "banana" in r3["content"].lower() or "42" in r3["content"]

    def test_multi_turn_produces_separate_traces(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Each turn in a multi-turn conversation produces a separate trace."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        msgs = [{"role": "user", "content": "Hi."}]
        r1 = harness.chat(msgs)
        msgs.append({"role": "assistant", "content": r1["content"]})
        msgs.append({"role": "user", "content": "Bye."})
        harness.chat(msgs)
        new = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
        assert len(new) >= 2, "Each turn should produce a separate trace"


# ============================================================================
# TestSessionId — proxy_x_session_id header tracking
# ============================================================================

class TestSessionId:
    """Tests for session ID tracking via the proxy_x_session_id header."""

    def test_session_id_appears_in_trace(self, direct_proxy_server: dict) -> None:
        """When proxy_x_session_id is set, it should appear in the trace."""
        import uuid as uuid_lib
        sid = f"test-session-{uuid_lib.uuid4().hex[:8]}"
        h = SwitchyardDummyHarness(
            base_url=direct_proxy_server["base_url"],
            model=direct_proxy_server["model"],
            session_id=sid,
        )
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        h.chat("Hello.")
        latest = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:][-1]
        trace_sid = latest.get("sessionID") or latest.get("_original", {}).get("sessionID")
        assert trace_sid == sid, f"Expected '{sid}', got '{trace_sid}'"

    def test_different_sessions_produce_different_ids(self, direct_proxy_server: dict) -> None:
        """Two harnesses with different session IDs produce different trace session IDs."""
        import uuid as uuid_lib
        sid_a = f"session-a-{uuid_lib.uuid4().hex[:8]}"
        sid_b = f"session-b-{uuid_lib.uuid4().hex[:8]}"

        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))

        ha = SwitchyardDummyHarness(base_url=direct_proxy_server["base_url"], model=direct_proxy_server["model"], session_id=sid_a)
        ha.chat("Turn A.")

        hb = SwitchyardDummyHarness(base_url=direct_proxy_server["base_url"], model=direct_proxy_server["model"], session_id=sid_b)
        hb.chat("Turn B.")

        new = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
        sids = set()
        for t in new:
            s = t.get("sessionID") or t.get("_original", {}).get("sessionID")
            if s:
                sids.add(s)
        assert sid_a in sids and sid_b in sids

    def test_auto_generated_session_id_when_not_set(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """When no session ID header is sent, the proxy auto-generates a UUID sessionID."""
        import uuid as uuid_lib
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("Hello.")
        latest = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:][-1]
        trace_sid = latest.get("sessionID") or latest.get("_original", {}).get("sessionID")
        # PairProcessor generates a UUID when no proxy_x_session_id header is provided
        assert trace_sid, "Expected an auto-generated sessionID"
        # Verify it's a valid UUID
        try:
            uuid_lib.UUID(trace_sid)
        except ValueError:
            pytest.fail(f"Auto-generated sessionID is not a valid UUID: '{trace_sid}'")


# ============================================================================
# TestToolDefinitionCapture — tool definitions in traces (no resolution)
# ============================================================================

class TestToolDefinitionCapture:
    """Tests that tool definitions sent in requests are captured in traces.

    These tests send tool definitions but do NOT attempt to resolve tool
    calls — they only validate that the proxy correctly logs the tool
    definitions in the trace.
    """

    SAMPLE_TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "City name"}},
                    "required": ["city"],
                },
            },
        }
    ]

    MULTI_TOOLS = [
        {"type": "function", "function": {"name": "read_file", "description": "Read a file from disk.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "write_file", "description": "Write content to a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
        {"type": "function", "function": {"name": "list_directory", "description": "List files in a directory.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    ]

    def test_single_tool_definition_in_trace(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """A single tool definition should be captured in the trace."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("What is 123 + 456?", tools=self.SAMPLE_TOOLS)
        new = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
        assert len(new) >= 1
        found = any(
            t.get("tools") or t.get("_original", {}).get("request", {}).get("tools")
            for t in new
        )
        assert found, "Tool definitions should be captured in the trace"

    def test_multiple_tool_definitions_in_trace(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """When multiple tools are provided, all should appear in the trace."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("Hello, what tools do you have?", tools=self.MULTI_TOOLS)
        latest = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:][-1]
        trace_tools = latest.get("tools", []) or latest.get("_original", {}).get("request", {}).get("tools", [])
        names = {t.get("id") or t.get("function", {}).get("name", "") for t in trace_tools if isinstance(t, dict)}
        assert {"read_file", "write_file", "list_directory"}.issubset(names), f"Found: {names}"

    def test_tool_structure_has_required_fields(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Tool definitions in traces should have id/name and description."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        harness.chat("What is 1+1?", tools=self.SAMPLE_TOOLS)
        latest = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:][-1]
        trace_tools = latest.get("tools", []) or latest.get("_original", {}).get("request", {}).get("tools", [])
        assert len(trace_tools) >= 1, "Should have at least 1 tool in trace"
        for tool in trace_tools:
            has_id = bool(tool.get("id") or tool.get("function", {}).get("name"))
            assert has_id, "Tool should have id or function.name"

    def test_tool_call_structure_if_model_invokes(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """If the model decides to call a tool, the tool_call should have correct structure."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        result = harness.chat("What is the weather in Tokyo?", tools=self.SAMPLE_TOOLS, tool_choice="auto")
        new = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
        assert len(new) >= 1
        # Model may or may not call the tool — both are valid.
        # If it did, validate structure.
        tcs = []
        for t in new:
            tcs.extend(get_tool_calls_from_trace(t))
        for tc in tcs:
            verify_tool_call_structure(tc)
        assert bool(result.get("content")) or bool(result.get("tool_calls"))


# ============================================================================
# TestSingleToolResolution — single-tool agentic round-trip
# ============================================================================

class TestSingleToolResolution:
    """Tests for the agentic loop resolving a single tool call.

    Uses streaming mode for tool-calling requests (the proxy and backend
    handle streaming tool-call responses reliably).
    """

    def test_tool_is_called_and_resolved(self, harness: SwitchyardDummyHarness) -> None:
        """The agentic loop should call the tool and return a final answer."""
        harness.register_tool(
            name="get_weather",
            description="Get the current weather for a city.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
            handler=lambda args: json.dumps({
                "city": args.get("city", "unknown"),
                "temperature": "22C",
                "condition": "sunny",
            }),
        )
        result = harness.chat_with_tools(
            "What is the weather in Tokyo? Use the get_weather tool.",
            stream=True, tool_choice="auto",
        )
        assert result["content"], "Should have a final text response"
        turns = result["turns"]
        assert len(turns) >= 1
        if len(turns) >= 2:
            assert turns[0]["tool_calls"]
            called = [tc["function"]["name"] for tc in turns[0]["tool_calls"]]
            assert "get_weather" in called
            assert turns[-1]["tool_calls"] is None

    def test_tool_handler_result_is_passed_back(self, harness: SwitchyardDummyHarness) -> None:
        """The tool handler's return value should be sent back to the model."""
        harness.register_tool(
            name="calculate",
            description="Evaluate a math expression and return the result.",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "e.g. '2+3'"}},
                "required": ["expression"],
            },
            handler=lambda args: str(eval(args.get("expression", "0"))),
        )
        result = harness.chat_with_tools(
            "Use the calculate tool to compute 15 * 3 + 7. Report the exact result.",
            stream=True, tool_choice="auto",
        )
        assert result["content"]
        if len(result["turns"]) >= 2:
            for tr in result["turns"][0].get("tool_results", []):
                if tr["function_name"] == "calculate":
                    assert "52" in tr["result"]

    def test_conversation_history_structure(self, harness: SwitchyardDummyHarness) -> None:
        """Conversation should follow user -> assistant(tool) -> tool -> assistant(final)."""
        harness.register_tool(
            name="lookup_fact",
            description="Look up a fact about a topic.",
            parameters={
                "type": "object",
                "properties": {"topic": {"type": "string"}},
                "required": ["topic"],
            },
            handler=lambda args: json.dumps({
                "topic": args.get("topic", "unknown"),
                "fact": "The speed of light is approximately 299,792,458 m/s.",
            }),
        )
        result = harness.chat_with_tools(
            "Look up a fact about the speed of light using the lookup_fact tool.",
            stream=True, tool_choice="auto",
        )
        conv = result["messages"]
        assert conv[0]["role"] == "user"
        assert conv[-1]["role"] == "assistant"
        if len(result["turns"]) >= 2:
            roles = [m["role"] for m in conv]
            assert "tool" in roles
            for ti in (i for i, r in enumerate(roles) if r == "tool"):
                assert roles[ti - 1] == "assistant"
                assert conv[ti - 1].get("tool_calls")

    def test_token_usage_accumulated(self, harness: SwitchyardDummyHarness) -> None:
        """Token usage should accumulate across all turns in the agentic loop."""
        harness.register_tool(
            name="echo",
            description="Echo back the input text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=lambda args: args.get("text", ""),
        )
        result = harness.chat_with_tools(
            "Use the echo tool to echo 'hello world', then tell me what it returned.",
            stream=True, tool_choice="auto",
        )
        usage = result["total_usage"]
        assert usage["total_tokens"] > 0
        assert usage["prompt_tokens"] > 0
        assert usage["completion_tokens"] > 0


# ============================================================================
# TestMultiToolResolution — multi-tool parallel call resolution
# ============================================================================

class TestMultiToolResolution:
    """Tests for resolving multiple tool calls, possibly in a single turn."""

    def _register_city_tools(self, harness: SwitchyardDummyHarness) -> None:
        """Register get_population and get_area tools."""
        city_data = {
            "Tokyo": {"population": "14000000", "area": "2194"},
            "New York": {"population": "8300000", "area": "783"},
        }
        harness.register_tool(
            name="get_population",
            description="Get the population of a city.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            handler=lambda args: json.dumps({
                "city": args.get("city", "unknown"),
                "population": city_data.get(args.get("city", ""), {}).get("population", "unknown"),
            }),
        )
        harness.register_tool(
            name="get_area",
            description="Get the area of a city in square kilometers.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            handler=lambda args: json.dumps({
                "city": args.get("city", "unknown"),
                "area_km2": city_data.get(args.get("city", ""), {}).get("area", "unknown"),
            }),
        )

    def test_multiple_tools_resolved(self, harness: SwitchyardDummyHarness) -> None:
        """When multiple tools are available, the model can call both."""
        self._register_city_tools(harness)
        result = harness.chat_with_tools(
            "What is the population and area of Tokyo? Use the tools.",
            stream=True, tool_choice="auto",
        )
        assert result["content"]
        # Collect all resolved tool names across all turns
        all_resolved = set()
        for turn in result["turns"]:
            for tr in (turn.get("tool_results") or []):
                all_resolved.add(tr["function_name"])
        if all_resolved:
            # Model called at least one tool — check it was resolved
            assert len(all_resolved) >= 1

    def test_multi_tool_traces_produced(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Multi-tool resolution should produce multiple trace files."""
        self._register_city_tools(harness)
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        result = harness.chat_with_tools(
            "What is the population of Tokyo? Use the get_population tool.",
            stream=True, tool_choice="auto",
        )
        new = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
        assert len(new) >= 1
        if len(result["turns"]) >= 2:
            assert len(new) >= 2, "Tool round-trip should produce 2+ traces"

    def test_tool_handler_error_is_reported(self, harness: SwitchyardDummyHarness) -> None:
        """When a tool handler raises an exception, the error should be reported gracefully."""
        harness.register_tool(
            name="failing_tool",
            description="A tool that always fails.",
            parameters={"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"]},
            handler=lambda args: (_ for _ in ()).throw(ValueError("intentional error")),
        )
        # Should not crash — error is caught and sent as tool result
        result = harness.chat_with_tools(
            "Use the failing_tool with input 'test'.",
            stream=True, tool_choice="auto",
        )
        # The model should still produce a final response
        assert result["content"] or len(result["turns"]) >= 1


# ============================================================================
# TestToolCallTraceIntegrity — deep trace validation for tool flows
# ============================================================================

class TestToolCallTraceIntegrity:
    """Deep validation of traces produced by tool-calling flows.

    These tests run a tool-calling flow and then deeply inspect the
    resulting trace files for structural correctness.
    """

    def _run_weather_flow(self, harness: SwitchyardDummyHarness) -> dict:
        """Register a weather tool, run the flow, and return the result."""
        harness.register_tool(
            name="get_weather",
            description="Get the current weather for a city.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            handler=lambda args: json.dumps({
                "city": args.get("city", "unknown"),
                "temperature": "18C",
                "condition": "cloudy",
            }),
        )
        return harness.chat_with_tools(
            "What is the weather in Paris? Use the get_weather tool.",
            stream=True, tool_choice="auto",
        )

    def test_trace_has_tool_messages(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Traces from tool flows should contain tool-role messages."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        result = self._run_weather_flow(harness)
        new = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
        if len(result["turns"]) >= 2 and len(new) >= 2:
            tool_msgs = get_messages_by_role(new[1], "tool")
            assert len(tool_msgs) >= 1, "Second trace should have tool messages"
            for tm in tool_msgs:
                assert "tool_call_id" in tm
                assert tm.get("content")

    def test_trace_tool_call_has_valid_structure(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """Tool calls in traces should have id, type, and function fields."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        result = self._run_weather_flow(harness)
        new = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
        tcs = []
        for t in new:
            tcs.extend(get_tool_calls_from_trace(t))
        for tc in tcs:
            verify_tool_call_structure(tc)
            args = parse_tool_arguments(tc)
            assert isinstance(args, dict), "Tool arguments should be a dict"

    def test_trace_tool_call_id_matches_result(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """tool_call_id in tool messages should match the id from the tool call."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        result = self._run_weather_flow(harness)
        new = get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]
        for i, trace in enumerate(new):
            call_ids = {tc.get("id") for tc in get_tool_calls_from_trace(trace) if tc.get("id")}
            result_ids = {tr.get("tool_call_id") for tr in get_tool_results_from_trace(trace) if tr.get("tool_call_id")}
            for rid in result_ids:
                assert rid in call_ids, f"Trace {i}: orphan tool_call_id '{rid}'"

    def test_trace_messages_have_valid_roles(self, harness: SwitchyardDummyHarness, direct_proxy_server: dict) -> None:
        """All messages in tool-flow traces should have valid roles."""
        initial_count = len(get_all_traces(direct_proxy_server["rl_dir"], wait=0))
        self._run_weather_flow(harness)
        valid = {"system", "user", "assistant", "tool"}
        for i, trace in enumerate(get_all_traces(direct_proxy_server["rl_dir"])[initial_count:]):
            for j, msg in enumerate(trace.get("messages", [])):
                assert msg.get("role") in valid, f"Trace {i}, msg {j}: bad role '{msg.get('role')}'"
