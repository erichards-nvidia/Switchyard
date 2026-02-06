"""Test data generation for performance scenarios."""

from benchmark.perf.perf_config import PerfScenario
from benchmark.perf.scenarios.scenarios import MESSAGE_SIZES


def generate_message_content(size: str) -> str:
    """Generate message content of specified size.

    Args:
        size: Size category ("small", "medium", "large")

    Returns:
        Message content string
    """
    char_count = MESSAGE_SIZES.get(size, 500)
    # Generate text that's approximately the right length
    base_text = "This is a test message for performance benchmarking. "
    repetitions = (char_count // len(base_text)) + 1
    return (base_text * repetitions)[:char_count]


def generate_tool_definition(index: int) -> dict:
    """Generate a tool definition.

    Args:
        index: Tool index for unique naming

    Returns:
        OpenAI-format tool definition
    """
    return {
        "type": "function",
        "function": {
            "name": f"test_function_{index}",
            "description": f"Test function {index} for performance benchmarking",
            "parameters": {
                "type": "object",
                "properties": {
                    "param1": {
                        "type": "string",
                        "description": "First parameter",
                    },
                    "param2": {
                        "type": "integer",
                        "description": "Second parameter",
                    },
                    "param3": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Array parameter",
                    },
                },
                "required": ["param1"],
            },
        },
    }


def generate_tool_call(index: int) -> dict:
    """Generate a tool call.

    Args:
        index: Tool call index for unique IDs

    Returns:
        OpenAI-format tool call
    """
    return {
        "id": f"call_test_{index}",
        "type": "function",
        "function": {
            "name": f"test_function_{index % 5}",  # Cycle through first 5 functions
            "arguments": '{"param1": "test_value", "param2": 42}',
        },
    }


def generate_request_kwargs(scenario: PerfScenario) -> dict:
    """Generate request kwargs for a scenario.

    Args:
        scenario: Performance scenario configuration

    Returns:
        OpenAI-format request kwargs
    """
    # Generate messages
    messages = []
    content = generate_message_content(scenario.message_size)

    # Alternate between user and assistant messages
    for i in range(scenario.message_count):
        role = "user" if i % 2 == 0 else "assistant"
        message = {
            "role": role,
            "content": content,
        }

        # Add tool calls to some assistant messages
        if role == "assistant" and scenario.tool_calls_count > 0:
            # Distribute tool calls across assistant messages
            assistant_msg_index = i // 2
            if assistant_msg_index < scenario.tool_calls_count:
                message["tool_calls"] = [generate_tool_call(assistant_msg_index)]

        messages.append(message)

    # Generate tools
    tools = None
    if scenario.tools_count > 0:
        tools = [generate_tool_definition(i) for i in range(scenario.tools_count)]

    # Build kwargs
    kwargs = {
        "model": "gpt-4o",
        "messages": messages,
        "stream": scenario.streaming,
    }

    if tools:
        kwargs["tools"] = tools

    return kwargs


def calculate_request_size(kwargs: dict) -> int:
    """Estimate request size in bytes.

    Args:
        kwargs: Request kwargs

    Returns:
        Approximate size in bytes
    """
    import json
    # Rough approximation via JSON serialization
    try:
        return len(json.dumps(kwargs).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


def calculate_response_size(response: dict) -> int:
    """Estimate response size in bytes.

    Args:
        response: Response object

    Returns:
        Approximate size in bytes
    """
    import json
    try:
        return len(json.dumps(response).encode("utf-8"))
    except (TypeError, ValueError):
        return 0
