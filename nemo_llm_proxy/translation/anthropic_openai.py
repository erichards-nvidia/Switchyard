"""Anthropic ↔ OpenAI format conversion utilities.

This module provides pure functions for translating between Anthropic Messages API
and OpenAI Chat Completions API formats, including tool calls.

Canonical internal format: OpenAI Chat Completions (messages, tools, tool_choice).
Backend target: vLLM OpenAI-compatible endpoint.

Mapping summary:
- Anthropic `system` param → OpenAI system message
- Anthropic `text` block → OpenAI content string
- Anthropic `tool_use` block → OpenAI assistant message with `tool_calls`
- Anthropic `tool_result` block → OpenAI `tool` role message with `tool_call_id`
- Anthropic tool definitions → OpenAI `tools` with JSON schema
- Anthropic `stop_reason` ↔ OpenAI `finish_reason`
"""

import json
import uuid
from typing import Any, Optional


# -----------------------------------------------------------------------------
# Anthropic → OpenAI (Request)
# -----------------------------------------------------------------------------

def convert_anthropic_request_to_openai(
    messages: list[dict[str, Any]],
    system: Optional[str | list[dict[str, Any]]] = None,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Optional[dict[str, Any] | str] = None,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    stop_sequences: Optional[list[str]] = None,
    stream: Optional[bool] = None,
    **extra_kwargs: Any,
) -> dict[str, Any]:
    """
    Convert Anthropic Messages API request to OpenAI Chat Completions format.

    Args:
        messages: Anthropic messages list (with content blocks).
        system: Anthropic system prompt (string or list of blocks).
        tools: Anthropic tool definitions.
        tool_choice: Anthropic tool_choice.
        model: Model name.
        max_tokens: Max tokens.
        temperature: Temperature.
        top_p: Top-p sampling.
        top_k: Top-k sampling (not directly supported in OpenAI, passed as extra).
        stop_sequences: Anthropic stop sequences → OpenAI `stop`.
        stream: Whether to stream.
        **extra_kwargs: Additional kwargs to pass through.

    Returns:
        OpenAI-format request dict.
    """
    openai_messages: list[dict[str, Any]] = []

    # Convert system prompt
    if system:
        if isinstance(system, str):
            openai_messages.append({"role": "system", "content": system})
        elif isinstance(system, list):
            # Handle structured system content blocks
            system_text_parts = []
            for block in system:
                if isinstance(block, dict) and block.get("type") == "text":
                    system_text_parts.append(block.get("text", ""))
            if system_text_parts:
                openai_messages.append({"role": "system", "content": " ".join(system_text_parts)})

    # Convert messages
    for msg in messages:
        openai_msg = _convert_anthropic_message_to_openai(msg)
        if openai_msg:
            if isinstance(openai_msg, list):
                openai_messages.extend(openai_msg)
            else:
                openai_messages.append(openai_msg)

    # Build request dict
    request: dict[str, Any] = {
        "messages": openai_messages,
    }

    if model:
        request["model"] = model
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    if temperature is not None:
        request["temperature"] = temperature
    if top_p is not None:
        request["top_p"] = top_p
    if stop_sequences:
        request["stop"] = stop_sequences
    if stream is not None:
        request["stream"] = stream

    # Convert tools
    if tools:
        request["tools"] = _convert_anthropic_tools_to_openai(tools)

    # Convert tool_choice
    if tool_choice:
        request["tool_choice"] = _convert_anthropic_tool_choice_to_openai(tool_choice)

    # Pass through extra kwargs
    for key, value in extra_kwargs.items():
        if key not in request and value is not None:
            request[key] = value

    return request


def _convert_anthropic_message_to_openai(
    msg: dict[str, Any],
) -> dict[str, Any] | list[dict[str, Any]] | None:
    """
    Convert a single Anthropic message to OpenAI format.

    Handles:
    - text blocks → content string
    - tool_use blocks → assistant message with tool_calls
    - tool_result blocks → tool role message
    """
    role = msg.get("role", "user")
    content = msg.get("content")

    if content is None:
        return {"role": role, "content": ""}

    # String content (simple case)
    if isinstance(content, str):
        return {"role": role, "content": content}

    # Content blocks (list)
    if isinstance(content, list):
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []

        for block in content:
            if not isinstance(block, dict):
                continue

            block_type = block.get("type")

            if block_type == "text":
                text_parts.append(block.get("text", ""))

            elif block_type == "tool_use":
                # Anthropic tool_use → OpenAI tool_calls entry
                tool_call = {
                    "id": block.get("id", f"call_{uuid.uuid4().hex[:24]}"),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    },
                }
                tool_calls.append(tool_call)

            elif block_type == "tool_result":
                # Anthropic tool_result → OpenAI tool message
                tool_result_content = block.get("content", "")
                if isinstance(tool_result_content, list):
                    # Flatten content blocks to string
                    tool_result_content = " ".join(
                        b.get("text", "") for b in tool_result_content if isinstance(b, dict) and b.get("type") == "text"
                    )
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": str(tool_result_content),
                })

        # Build output message(s)
        result_messages: list[dict[str, Any]] = []

        # If there are tool_results, they become separate tool messages
        if tool_results:
            result_messages.extend(tool_results)

        # If there are tool_calls (assistant requesting tools)
        if tool_calls:
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": " ".join(text_parts) if text_parts else None,
                "tool_calls": tool_calls,
            }
            result_messages.insert(0, assistant_msg)
        elif text_parts:
            # Regular message with just text
            result_messages.append({
                "role": role,
                "content": " ".join(text_parts),
            })

        if len(result_messages) == 1:
            return result_messages[0]
        elif len(result_messages) > 1:
            return result_messages
        else:
            return {"role": role, "content": ""}

    return {"role": role, "content": str(content)}


def _convert_anthropic_tools_to_openai(
    tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert Anthropic tool definitions to OpenAI format."""
    openai_tools: list[dict[str, Any]] = []
    for tool in tools:
        openai_tool = {
            "type": "function",
            "function": {
                "name": tool.get("name", ""),
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {}),
            },
        }
        openai_tools.append(openai_tool)
    return openai_tools


def _convert_anthropic_tool_choice_to_openai(
    tool_choice: dict[str, Any] | str,
) -> str | dict[str, Any]:
    """Convert Anthropic tool_choice to OpenAI format."""
    if isinstance(tool_choice, str):
        # Anthropic: "auto", "any", "none" → OpenAI: "auto", "required", "none"
        mapping = {
            "auto": "auto",
            "any": "required",
            "none": "none",
        }
        return mapping.get(tool_choice, tool_choice)

    if isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")
        if choice_type == "tool":
            # Specific tool choice
            return {
                "type": "function",
                "function": {"name": tool_choice.get("name", "")},
            }
        elif choice_type == "auto":
            return "auto"
        elif choice_type == "any":
            return "required"
        elif choice_type == "none":
            return "none"

    return "auto"


# -----------------------------------------------------------------------------
# OpenAI → Anthropic (Response)
# -----------------------------------------------------------------------------

def convert_openai_response_to_anthropic(
    response: Any,
    model: Optional[str] = None,
) -> dict[str, Any]:
    """
    Convert OpenAI Chat Completions response to Anthropic Messages format.

    Args:
        response: OpenAI response object (or dict).
        model: Model name override.

    Returns:
        Anthropic-format response dict.
    """
    # Extract from response object or dict
    if hasattr(response, "model_dump"):
        response_dict = response.model_dump()
    elif hasattr(response, "to_dict"):
        response_dict = response.to_dict()
    elif isinstance(response, dict):
        response_dict = response
    else:
        # Try to access attributes directly
        response_dict = {}
        for attr in ["id", "model", "choices", "usage"]:
            if hasattr(response, attr):
                response_dict[attr] = getattr(response, attr)

    # Extract model
    resp_model = model or response_dict.get("model", "unknown")

    # Extract first choice
    choices = response_dict.get("choices", [])
    if not choices:
        return _create_empty_anthropic_response(resp_model)

    choice = choices[0]

    # Handle dict or object choice
    if hasattr(choice, "message"):
        message = choice.message
        finish_reason = getattr(choice, "finish_reason", "end_turn")
    elif isinstance(choice, dict):
        message = choice.get("message", {})
        finish_reason = choice.get("finish_reason", "end_turn")
    else:
        return _create_empty_anthropic_response(resp_model)

    # Convert message to content blocks
    content_blocks = _convert_openai_message_to_anthropic_content(message)

    # Map finish_reason to stop_reason
    stop_reason = _map_openai_finish_reason_to_anthropic(finish_reason)

    # Extract usage
    usage = response_dict.get("usage", {})
    if hasattr(usage, "prompt_tokens"):
        input_tokens = usage.prompt_tokens
        output_tokens = getattr(usage, "completion_tokens", 0)
    elif isinstance(usage, dict):
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
    else:
        input_tokens = 0
        output_tokens = 0

    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "content": content_blocks,
        "model": resp_model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }


def _convert_openai_message_to_anthropic_content(
    message: Any,
) -> list[dict[str, Any]]:
    """Convert OpenAI assistant message to Anthropic content blocks."""
    content_blocks: list[dict[str, Any]] = []

    # Handle dict or object
    if hasattr(message, "content"):
        content = message.content
        tool_calls = getattr(message, "tool_calls", None)
    elif isinstance(message, dict):
        content = message.get("content")
        tool_calls = message.get("tool_calls")
    else:
        return [{"type": "text", "text": ""}]

    # Add text block if content exists
    if content:
        content_blocks.append({
            "type": "text",
            "text": str(content),
        })

    # Convert tool_calls to tool_use blocks
    if tool_calls:
        for tc in tool_calls:
            if hasattr(tc, "id"):
                tc_id = tc.id
                tc_function = tc.function
                tc_name = tc_function.name if hasattr(tc_function, "name") else ""
                tc_args = tc_function.arguments if hasattr(tc_function, "arguments") else "{}"
            elif isinstance(tc, dict):
                tc_id = tc.get("id", f"call_{uuid.uuid4().hex[:24]}")
                tc_function = tc.get("function", {})
                tc_name = tc_function.get("name", "")
                tc_args = tc_function.get("arguments", "{}")
            else:
                continue

            # Parse arguments
            try:
                input_obj = json.loads(tc_args) if isinstance(tc_args, str) else tc_args
            except json.JSONDecodeError:
                input_obj = {"raw": tc_args}

            content_blocks.append({
                "type": "tool_use",
                "id": tc_id,
                "name": tc_name,
                "input": input_obj,
            })

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    return content_blocks


def _map_openai_finish_reason_to_anthropic(finish_reason: Optional[str]) -> str:
    """Map OpenAI finish_reason to Anthropic stop_reason."""
    mapping = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "content_filter": "end_turn",
        "function_call": "tool_use",  # legacy
    }
    return mapping.get(finish_reason or "stop", "end_turn")


def _create_empty_anthropic_response(model: str) -> dict[str, Any]:
    """Create an empty Anthropic response."""
    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": ""}],
        "model": model,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


# -----------------------------------------------------------------------------
# OpenAI → Anthropic (Request) - for completeness / reverse proxy
# -----------------------------------------------------------------------------

def convert_openai_request_to_anthropic(
    messages: list[dict[str, Any]],
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    stop: Optional[str | list[str]] = None,
    stream: Optional[bool] = None,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Optional[str | dict[str, Any]] = None,
    **extra_kwargs: Any,
) -> dict[str, Any]:
    """
    Convert OpenAI Chat Completions request to Anthropic Messages format.

    Args:
        messages: OpenAI messages list.
        model: Model name.
        max_tokens: Max tokens (required for Anthropic).
        temperature: Temperature.
        top_p: Top-p sampling.
        stop: OpenAI stop sequences → Anthropic stop_sequences.
        stream: Whether to stream.
        tools: OpenAI tool definitions.
        tool_choice: OpenAI tool_choice.
        **extra_kwargs: Additional kwargs.

    Returns:
        Anthropic-format request dict.
    """
    anthropic_messages: list[dict[str, Any]] = []
    system_prompt: Optional[str] = None

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls")
        tool_call_id = msg.get("tool_call_id")

        if role == "system":
            # Extract system prompt
            system_prompt = content if isinstance(content, str) else str(content)
            continue

        if role == "tool":
            # OpenAI tool message → Anthropic user message with tool_result block
            anthropic_messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_call_id or "",
                        "content": content if isinstance(content, str) else str(content),
                    }
                ],
            })
            continue

        if role == "assistant" and tool_calls:
            # Assistant with tool_calls → Anthropic assistant with tool_use blocks
            content_blocks: list[dict[str, Any]] = []
            if content:
                content_blocks.append({"type": "text", "text": str(content)})
            for tc in tool_calls:
                tc_id = tc.get("id", f"call_{uuid.uuid4().hex[:24]}")
                tc_function = tc.get("function", {})
                tc_name = tc_function.get("name", "")
                tc_args = tc_function.get("arguments", "{}")
                try:
                    input_obj = json.loads(tc_args) if isinstance(tc_args, str) else tc_args
                except json.JSONDecodeError:
                    input_obj = {"raw": tc_args}
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc_id,
                    "name": tc_name,
                    "input": input_obj,
                })
            anthropic_messages.append({
                "role": "assistant",
                "content": content_blocks,
            })
            continue

        # Regular message
        if isinstance(content, str):
            anthropic_messages.append({
                "role": role,
                "content": content,
            })
        elif isinstance(content, list):
            # OpenAI multimodal content blocks → Anthropic blocks
            anthropic_blocks: list[dict[str, Any]] = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        anthropic_blocks.append({"type": "text", "text": block.get("text", "")})
                    elif block.get("type") == "image_url":
                        # Simplified: pass through as-is (may need adjustment)
                        anthropic_blocks.append(block)
                    else:
                        anthropic_blocks.append(block)
            anthropic_messages.append({
                "role": role,
                "content": anthropic_blocks if anthropic_blocks else "",
            })
        else:
            anthropic_messages.append({
                "role": role,
                "content": str(content) if content else "",
            })

    # Build request
    request: dict[str, Any] = {
        "messages": anthropic_messages,
    }

    if model:
        request["model"] = model
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    else:
        # Anthropic requires max_tokens
        request["max_tokens"] = 4096
    if temperature is not None:
        request["temperature"] = temperature
    if top_p is not None:
        request["top_p"] = top_p
    if stream is not None:
        request["stream"] = stream

    if stop:
        if isinstance(stop, str):
            request["stop_sequences"] = [stop]
        else:
            request["stop_sequences"] = stop

    if system_prompt:
        request["system"] = system_prompt

    # Convert tools
    if tools:
        request["tools"] = _convert_openai_tools_to_anthropic(tools)

    # Convert tool_choice
    if tool_choice:
        request["tool_choice"] = _convert_openai_tool_choice_to_anthropic(tool_choice)

    return request


def _convert_openai_tools_to_anthropic(
    tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert OpenAI tool definitions to Anthropic format."""
    anthropic_tools: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") != "function":
            continue
        func = tool.get("function", {})
        anthropic_tools.append({
            "name": func.get("name", ""),
            "description": func.get("description", ""),
            "input_schema": func.get("parameters", {}),
        })
    return anthropic_tools


def _convert_openai_tool_choice_to_anthropic(
    tool_choice: str | dict[str, Any],
) -> dict[str, Any] | str:
    """Convert OpenAI tool_choice to Anthropic format."""
    if isinstance(tool_choice, str):
        mapping = {
            "auto": {"type": "auto"},
            "required": {"type": "any"},
            "none": {"type": "none"},
        }
        return mapping.get(tool_choice, {"type": "auto"})

    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function":
            func = tool_choice.get("function", {})
            return {
                "type": "tool",
                "name": func.get("name", ""),
            }

    return {"type": "auto"}


# -----------------------------------------------------------------------------
# Anthropic → OpenAI (Response) - for completeness / reverse proxy
# -----------------------------------------------------------------------------

def convert_anthropic_response_to_openai(
    response: dict[str, Any],
    model: Optional[str] = None,
) -> dict[str, Any]:
    """
    Convert Anthropic Messages response to OpenAI Chat Completions format.

    Args:
        response: Anthropic response dict.
        model: Model name override.

    Returns:
        OpenAI-format response dict.
    """
    import time

    resp_model = model or response.get("model", "unknown")
    content_blocks = response.get("content", [])
    stop_reason = response.get("stop_reason", "end_turn")
    usage = response.get("usage", {})

    # Convert content blocks to OpenAI message
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for block in content_blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text_parts.append(block.get("text", ""))
        elif block_type == "tool_use":
            tool_calls.append({
                "id": block.get("id", f"call_{uuid.uuid4().hex[:24]}"),
                "type": "function",
                "function": {
                    "name": block.get("name", ""),
                    "arguments": json.dumps(block.get("input", {})),
                },
            })

    # Build message
    message: dict[str, Any] = {
        "role": "assistant",
        "content": " ".join(text_parts) if text_parts else None,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls

    # Map stop_reason to finish_reason
    finish_reason = _map_anthropic_stop_reason_to_openai(stop_reason)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": resp_model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        },
    }


def _map_anthropic_stop_reason_to_openai(stop_reason: Optional[str]) -> str:
    """Map Anthropic stop_reason to OpenAI finish_reason."""
    mapping = {
        "end_turn": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
        "stop_sequence": "stop",
    }
    return mapping.get(stop_reason or "end_turn", "stop")
