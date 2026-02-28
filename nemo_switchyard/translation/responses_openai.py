"""Responses API <-> OpenAI Chat Completions format conversion utilities.

This module provides pure functions for translating between the OpenAI
Responses API format and the OpenAI Chat Completions API format.

Canonical internal format: OpenAI Chat Completions (messages, tools, tool_choice).
Backend target: vLLM OpenAI-compatible endpoint.

Mapping summary (request):
- Responses ``input`` (string) -> single user message
- Responses ``input`` (array of items) -> messages list
- Responses ``instructions`` -> system message
- Responses ``max_output_tokens`` -> ``max_tokens``
- Responses ``tools[i].{name, description, parameters}``
    -> ``tools[i].{type: "function", function: {name, description, parameters}}``
- ``tool_choice``, ``model``, ``temperature``, ``top_p``, ``stream`` -> passthrough

Mapping summary (response):
- ``choices[0].message.content`` -> output message with output_text
- ``choices[0].message.tool_calls`` -> output function_call items
- ``usage.prompt_tokens`` -> ``usage.input_tokens``
- ``usage.completion_tokens`` -> ``usage.output_tokens``
"""

import json
import uuid
from typing import Any, Optional


# -----------------------------------------------------------------------------
# Responses API -> Chat Completions (Request)
# -----------------------------------------------------------------------------

def convert_responses_request_to_chat_completions(body: dict[str, Any]) -> dict[str, Any]:
    """Convert a Responses API request body to Chat Completions format.

    Args:
        body: The raw Responses API request body.

    Returns:
        A dict suitable for ``proxy.acompletion(**result)``.
    """
    result: dict[str, Any] = {}

    # -- messages --
    messages: list[dict[str, Any]] = []

    # instructions -> system message
    instructions = body.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": instructions})

    # input -> user/assistant/tool messages
    input_data = body.get("input", "")
    if isinstance(input_data, str):
        messages.append({"role": "user", "content": input_data})
    elif isinstance(input_data, list):
        messages.extend(_convert_input_items_to_messages(input_data))

    result["messages"] = messages

    # -- model (passthrough) --
    if "model" in body:
        result["model"] = body["model"]

    # -- max_output_tokens -> max_tokens --
    if "max_output_tokens" in body:
        result["max_tokens"] = body["max_output_tokens"]

    # -- tools --
    tools = body.get("tools")
    if tools:
        result["tools"] = _convert_responses_tools_to_chat(tools)

    # -- tool_choice (passthrough: auto, required, none) --
    if "tool_choice" in body:
        result["tool_choice"] = body["tool_choice"]

    # -- simple passthrough params --
    for key in ("temperature", "top_p", "stream"):
        if key in body:
            result[key] = body[key]

    return result


def _convert_input_items_to_messages(
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert Responses API input items array to Chat Completions messages.

    Handles:
    - ``{type: "message", role: "user"|"system", content: ...}``
    - ``{type: "message", role: "assistant", content: ...}`` with possible
      tool calls embedded in content blocks
    - ``{type: "function_call", name, call_id, arguments}`` (assistant tool call)
    - ``{type: "function_call_output", call_id, output}`` (tool result)

    Consecutive ``function_call`` and ``function_call_output`` items are
    merged into a single assistant message with multiple ``tool_calls``
    followed by the corresponding tool result messages.  This encourages
    the model to generate parallel tool calls instead of one-per-turn.
    """
    messages: list[dict[str, Any]] = []
    # Buffers for a contiguous block of tool calls / outputs
    pending_tool_calls: list[dict[str, Any]] = []
    pending_tool_outputs: list[dict[str, Any]] = []

    for item in items:
        item_type = item.get("type")

        if item_type == "message":
            # Flush any pending tool block first
            if pending_tool_calls or pending_tool_outputs:
                messages.extend(
                    _flush_tool_block(pending_tool_calls, pending_tool_outputs)
                )
                pending_tool_calls = []
                pending_tool_outputs = []

            role = item.get("role", "user")
            content = _extract_text_from_content(item.get("content", ""))
            messages.append({"role": role, "content": content})

        elif item_type == "function_call":
            # If we already have pending outputs, a new function_call means
            # we've crossed a turn boundary (the previous turn's outputs are
            # done and a new LLM response is starting).  Flush first.
            if pending_tool_outputs:
                messages.extend(
                    _flush_tool_block(pending_tool_calls, pending_tool_outputs)
                )
                pending_tool_calls = []
                pending_tool_outputs = []

            # Buffer tool calls — they'll be merged into one assistant message
            pending_tool_calls.append({
                "id": item.get("call_id", f"call_{uuid.uuid4().hex[:24]}"),
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            })

        elif item_type == "function_call_output":
            # Buffer tool outputs — they'll follow the merged assistant message
            pending_tool_outputs.append({
                "role": "tool",
                "tool_call_id": item.get("call_id", ""),
                "content": item.get("output", ""),
            })

    # Flush remaining tool block
    if pending_tool_calls or pending_tool_outputs:
        messages.extend(
            _flush_tool_block(pending_tool_calls, pending_tool_outputs)
        )

    return messages


def _flush_tool_block(
    tool_calls: list[dict[str, Any]],
    tool_outputs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create an assistant message with all tool_calls followed by tool result messages.

    Merges all buffered ``function_call`` items into a single assistant
    message and appends all ``function_call_output`` items as tool messages.
    """
    result: list[dict[str, Any]] = []
    if tool_calls:
        result.append({
            "role": "assistant",
            "content": None,
            "tool_calls": list(tool_calls),
        })
    result.extend(tool_outputs)
    return result


def _extract_text_from_content(content: Any) -> str:
    """Flatten content blocks to a plain string.

    Handles:
    - str: returned as-is
    - list of content blocks: text from ``input_text``/``output_text``/``text``
      type blocks is concatenated
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type", "")
                if btype in ("input_text", "output_text", "text"):
                    parts.append(block.get("text", ""))
        return "\n".join(parts) if parts else ""

    return str(content) if content else ""


def _convert_responses_tools_to_chat(
    tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert Responses API tool definitions to Chat Completions format.

    Handles two tool definition formats:
    - Standard Responses API: ``{type: "function", name: "...", parameters: {...}}``
    - Codex CLI format: ``{id: "...", inputSchema: {jsonSchema: {...}}}``
    """
    chat_tools: list[dict[str, Any]] = []
    for tool in tools:
        # Tool name: prefer "name", fall back to "id" (Codex format)
        name = tool.get("name") or tool.get("id", "")

        # Skip tools with empty names (e.g. ghost entries from Codex)
        if not name:
            continue

        # Parameters: prefer "parameters", fall back to
        # "inputSchema.jsonSchema" (Codex format)
        parameters = tool.get("parameters")
        if parameters is None:
            input_schema = tool.get("inputSchema")
            if isinstance(input_schema, dict):
                parameters = input_schema.get("jsonSchema", {})
            else:
                parameters = {}

        chat_tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": tool.get("description", ""),
                "parameters": parameters,
            },
        })
    return chat_tools


# -----------------------------------------------------------------------------
# Chat Completions -> Responses API (Response, non-streaming)
# -----------------------------------------------------------------------------

def convert_chat_response_to_responses(
    response: Any,
    original_body: dict[str, Any],
) -> dict[str, Any]:
    """Convert a Chat Completions response to Responses API format.

    Args:
        response: The Chat Completions response (object or dict).
        original_body: The original Responses API request body (for model name).

    Returns:
        Responses API response dict.
    """
    # Normalise to dict
    if hasattr(response, "model_dump"):
        resp = response.model_dump()
    elif hasattr(response, "to_dict"):
        resp = response.to_dict()
    elif isinstance(response, dict):
        resp = response
    else:
        resp = {}

    resp_id = resp.get("id", f"resp_{uuid.uuid4().hex[:24]}")
    model = resp.get("model") or original_body.get("model", "unknown")

    # Extract choice
    choices = resp.get("choices", [])
    output: list[dict[str, Any]] = []
    status = "completed"

    if choices:
        choice = choices[0]
        message = choice.get("message", {})
        finish_reason = choice.get("finish_reason", "stop")

        # Text content
        text = message.get("content")
        if text:
            output.append({
                "type": "message",
                "id": f"msg_{uuid.uuid4().hex[:24]}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            })

        # Tool calls
        tool_calls = message.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                func = tc.get("function", {})
                output.append({
                    "type": "function_call",
                    "id": f"fc_{uuid.uuid4().hex[:24]}",
                    "call_id": tc.get("id", f"call_{uuid.uuid4().hex[:24]}"),
                    "name": func.get("name", ""),
                    "arguments": func.get("arguments", "{}"),
                    "status": "completed",
                })

    # Usage
    usage_data = resp.get("usage", {})
    usage = {
        "input_tokens": usage_data.get("prompt_tokens", 0),
        "output_tokens": usage_data.get("completion_tokens", 0),
        "total_tokens": usage_data.get("total_tokens", 0),
    }

    return {
        "id": resp_id,
        "object": "response",
        "status": status,
        "model": model,
        "output": output,
        "usage": usage,
    }
