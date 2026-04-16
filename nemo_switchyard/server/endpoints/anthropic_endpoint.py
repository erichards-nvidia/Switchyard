"""Anthropic-compatible endpoint for /v1/messages.

Handles Anthropic Messages API format requests.
Provides the AnthropicMessagesEndpoint composable endpoint module.

Error handling strategy:
    * Non-streaming requests let exceptions propagate to the global
      exception handler registered in NemoSwitchyardServer, which maps
      upstream errors (auth, rate-limit, timeout, etc.) to correct HTTP
      status codes.
    * For streaming requests the ``proxy.acompletion()`` call is made
      *before* the EventSourceResponse is created.  If it fails, the
      exception propagates normally (HTTP error with correct status).
      Only errors that occur *during* chunk iteration are sent as SSE
      error events (mid-stream errors cannot change the HTTP status).
"""

import json
import logging
import os
import re
import uuid
from typing import TYPE_CHECKING, Any, AsyncGenerator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse, ServerSentEvent

from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint
from nemo_switchyard.translation.anthropic_openai import (
    convert_openai_response_to_anthropic,
    stream_openai_to_anthropic,
)

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

_SENSITIVE_HEADERS = frozenset({
    "authorization", "cookie", "set-cookie", "x-api-key", "proxy-authorization",
})


def _redact_headers(headers: Any) -> dict[str, str]:
    """Convert request headers to a dict, redacting sensitive values."""
    redacted: dict[str, str] = {}
    for name, value in headers.items():
        lower = name.lower()
        if lower in _SENSITIVE_HEADERS or "token" in lower or "secret" in lower:
            redacted[name] = "[REDACTED]"
        else:
            redacted[name] = value
    return redacted

# Internal APIRouter -- implementation detail, not part of public API.
_api_routes = APIRouter()


def _filter_system_prompt(
    system: str | list[dict[str, Any]] | None,
) -> str | list[dict[str, Any]] | None:
    """
    Filter the system prompt based on environment variable settings.

    By default, removes the "Assist with defensive security tasks only" restriction
    that causes some models to refuse non-security tasks.
    Set STRIP_SECURITY_RESTRICTION=false to disable this behavior.
    """
    if os.environ.get("STRIP_SECURITY_RESTRICTION", "").lower() in ("false", "0", "no"):
        return system

    if system is None:
        return None

    # Pattern to match the security restriction phrase
    pattern = r"IMPORTANT:\s*Assist with defensive security tasks only\.\s*"

    if isinstance(system, str):
        return re.sub(pattern, "", system)
    elif isinstance(system, list):
        # Handle structured system content blocks
        filtered = []
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                filtered_text = re.sub(pattern, "", text)
                filtered.append({**block, "text": filtered_text})
            else:
                filtered.append(block)
        return filtered

    return system


class AnthropicContentBlock(BaseModel):
    """Anthropic content block (text, tool_use, tool_result, image)."""
    type: str
    # For text blocks
    text: str | None = None
    # For image blocks
    source: dict[str, Any] | None = None
    # For tool_use blocks
    id: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None
    # For tool_result blocks
    tool_use_id: str | None = None
    content: str | list[Any] | None = None
    is_error: bool | None = None

    class Config:
        extra = "allow"


class AnthropicMessage(BaseModel):
    """Anthropic message format."""
    role: str
    content: str | list[AnthropicContentBlock] | list[dict[str, Any]]


class AnthropicTool(BaseModel):
    """Anthropic tool definition."""
    name: str
    description: str | None = None
    input_schema: dict[str, Any] | None = None


class AnthropicMessagesRequest(BaseModel):
    """Anthropic Messages API request format."""
    model: str
    messages: list[AnthropicMessage]
    max_tokens: int  # Required in Anthropic API
    system: str | list[dict[str, Any]] | None = None
    stop_sequences: list[str] | None = None
    stream: bool | None = False
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    metadata: dict[str, Any] | None = None
    tools: list[AnthropicTool] | None = None
    tool_choice: dict[str, Any] | str | None = None

    class Config:
        extra = "allow"  # Allow additional fields for forward compatibility


def _create_anthropic_response(
    content: str,
    model: str,
    stop_reason: str = "end_turn",
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> dict[str, Any]:
    """Create a standard Anthropic Messages response."""
    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "content": [
            {
                "type": "text",
                "text": content,
            }
        ],
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }


def _extract_tool_results_from_content(
    content: list[Any],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """
    Extract tool results from Claude message content and convert to OpenAI format.

    Returns: (remaining_content, tool_messages)
    """
    remaining_content = []
    tool_messages = []

    for block in content:
        block_type = block.type if hasattr(block, 'type') else block.get("type")

        if block_type == "tool_result":
            # Extract tool_use_id and content
            tool_use_id = block.tool_use_id if hasattr(block, 'tool_use_id') else block.get("tool_use_id")
            tool_content = block.content if hasattr(block, 'content') else block.get("content", "")

            # Handle content that might be a list of blocks
            if isinstance(tool_content, list):
                text_parts = []
                for b in tool_content:
                    b_type = b.type if hasattr(b, 'type') else b.get("type")
                    if b_type == "text":
                        text = b.text if hasattr(b, 'text') else b.get("text", "")
                        text_parts.append(text)
                tool_content = " ".join(text_parts)

            tool_messages.append({
                "role": "tool",
                "tool_call_id": tool_use_id,
                "content": tool_content if tool_content else "",
            })
        else:
            remaining_content.append(block)

    return remaining_content, tool_messages


def _convert_anthropic_to_openai_messages(
    messages: list[AnthropicMessage],
    system: str | list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert Anthropic message format to OpenAI format.

    Handles:
    - System parameter as first message
    - User messages with tool_result content blocks
    - Assistant messages with tool_use content blocks
    """
    openai_messages: list[dict[str, Any]] = []

    # Add system message if provided
    if system:
        if isinstance(system, str):
            openai_messages.append({"role": "system", "content": system})
        elif isinstance(system, list):
            # Handle structured system content
            system_text = "\n".join(
                block.get("text", "") for block in system if block.get("type") == "text"
            )
            if system_text:
                openai_messages.append({"role": "system", "content": system_text})

    # Convert messages
    for msg in messages:
        content = msg.content

        # Handle user messages - may contain tool_result blocks
        if msg.role == "user" and isinstance(content, list):
            remaining_content, tool_messages = _extract_tool_results_from_content(content)

            # Add tool result messages first (must follow assistant's tool_calls)
            openai_messages.extend(tool_messages)

            # Add user message with remaining content if any
            if remaining_content:
                text_parts = []
                for block in remaining_content:
                    block_type = block.type if hasattr(block, 'type') else block.get("type")
                    if block_type == "text":
                        text = block.text if hasattr(block, 'text') else block.get("text", "")
                        text_parts.append(text)
                if text_parts:
                    openai_messages.append({
                        "role": "user",
                        "content": "\n".join(text_parts),
                    })

        # Handle assistant messages - may contain tool_use blocks
        elif msg.role == "assistant" and isinstance(content, list):
            text_parts = []
            tool_calls = []

            for block in content:
                block_type = block.type if hasattr(block, 'type') else block.get("type")

                if block_type == "text":
                    text = block.text if hasattr(block, 'text') else block.get("text", "")
                    text_parts.append(text)
                elif block_type == "tool_use":
                    # Convert to OpenAI tool_calls format
                    tool_id = block.id if hasattr(block, 'id') else block.get("id")
                    tool_name = block.name if hasattr(block, 'name') else block.get("name")
                    tool_input = block.input if hasattr(block, 'input') else block.get("input", {})

                    tool_calls.append({
                        "id": tool_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(tool_input) if isinstance(tool_input, dict) else tool_input,
                        }
                    })

            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if text_parts:
                assistant_msg["content"] = "\n".join(text_parts)
            else:
                assistant_msg["content"] = None
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls

            openai_messages.append(assistant_msg)

        # Handle simple string content
        else:
            if isinstance(content, list):
                text_parts = []
                for block in content:
                    block_type = block.type if hasattr(block, 'type') else block.get("type")
                    if block_type == "text":
                        text = block.text if hasattr(block, 'text') else block.get("text", "")
                        text_parts.append(text)
                content = "\n".join(text_parts)

            openai_messages.append({
                "role": msg.role,
                "content": content,
            })

    return openai_messages


def _convert_anthropic_tools_to_openai(
    tools: list[AnthropicTool] | None,
) -> list[dict[str, Any]] | None:
    """Convert Anthropic tools format to OpenAI tools format."""
    if not tools:
        return None

    openai_tools = []
    for tool in tools:
        openai_tool = {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema or {"type": "object", "properties": {}},
            }
        }
        openai_tools.append(openai_tool)

    return openai_tools


def _convert_openai_response_to_anthropic(
    openai_response: Any,
    model: str,
) -> dict[str, Any]:
    """Convert OpenAI response format to Anthropic format."""
    # Extract content from OpenAI response
    content = ""
    if hasattr(openai_response, "choices") and openai_response.choices:
        choice = openai_response.choices[0]
        message = getattr(choice, "message", None)
        if message:
            content = getattr(message, "content", "") or ""

    # Extract usage info
    usage = getattr(openai_response, "usage", None)
    input_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
    output_tokens = getattr(usage, "completion_tokens", 0) if usage else 0

    return _create_anthropic_response(
        content=content,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


async def _stream_anthropic_chunks(
    response: Any,
    model: str,
) -> AsyncGenerator[ServerSentEvent, None]:
    """Wrap stream_openai_to_anthropic() events in ServerSentEvent.

    The ``proxy.acompletion()`` call that creates *response* is made by the
    endpoint handler **before** the EventSourceResponse is created.  This means
    initial failures (auth, connection, etc.) are raised as normal exceptions
    and handled by the global exception handler with correct HTTP status codes.

    Only errors that occur **during** chunk iteration land here.  Because the
    HTTP 200 status has already been sent at that point, the best we can do is
    emit an SSE error event so the client can react.
    """
    try:
        async for event_dict in stream_openai_to_anthropic(response, model):
            yield ServerSentEvent(data=json.dumps(event_dict), event=event_dict["type"])
    except Exception as e:
        logger.error("Error during Anthropic streaming: %s: %s", type(e).__name__, e)
        error_data = {
            "type": "error",
            "error": {
                "type": type(e).__name__,
                "message": str(e),
            },
        }
        yield ServerSentEvent(data=json.dumps(error_data), event="error")


@_api_routes.post("/v1/messages", response_model=None)
async def messages(
    request: Request,
    body: AnthropicMessagesRequest,
):
    """
    Anthropic-compatible messages endpoint.

    Accepts Anthropic Messages API requests and routes them
    through the NemoSwitchyard strategy chain.
    """
    # Get the proxy instance from app state
    proxy = request.app.state.proxy

    logger.info(
        "Anthropic messages request: model=%s, stream=%s",
        body.model,
        body.stream or False,
    )

    # Filter system prompt if STRIP_SECURITY_RESTRICTION is enabled
    filtered_system = _filter_system_prompt(body.system)

    # Convert Anthropic format to OpenAI format for internal processing
    openai_messages = _convert_anthropic_to_openai_messages(
        body.messages,
        filtered_system,
    )

    # Build the request dict in OpenAI format (what the proxy expects)
    request_dict: dict[str, Any] = {
        "model": body.model,
        "messages": openai_messages,
        "max_tokens": body.max_tokens,
    }

    # Capture HTTP headers (with sensitive values redacted) for trace logging.
    request_dict["_proxy_headers"] = _redact_headers(request.headers)

    if body.temperature is not None:
        request_dict["temperature"] = body.temperature
    if body.top_p is not None:
        request_dict["top_p"] = body.top_p
    if body.stop_sequences is not None:
        request_dict["stop"] = body.stop_sequences

    # Convert and add tools if present
    if body.tools:
        openai_tools = _convert_anthropic_tools_to_openai(body.tools)
        if openai_tools:
            request_dict["tools"] = openai_tools
    if body.tool_choice is not None:
        # Convert Anthropic tool_choice to OpenAI format
        if isinstance(body.tool_choice, str):
            if body.tool_choice == "any":
                request_dict["tool_choice"] = "required"
            elif body.tool_choice == "none":
                request_dict["tool_choice"] = "none"
            else:
                request_dict["tool_choice"] = "auto"
        elif isinstance(body.tool_choice, dict):
            if body.tool_choice.get("type") == "tool":
                request_dict["tool_choice"] = {
                    "type": "function",
                    "function": {"name": body.tool_choice.get("name", "")}
                }
            else:
                request_dict["tool_choice"] = "auto"

    stream = body.stream or False
    model = body.model

    if stream:
        # Call the proxy BEFORE creating EventSourceResponse so that initial
        # failures (auth, connection, rate-limit, etc.) raise exceptions that
        # the global handler converts to proper HTTP errors.  Only mid-stream
        # errors are sent as SSE events (HTTP 200 is already committed).
        request_dict["stream"] = True
        response = await proxy.acompletion(**request_dict)
        return EventSourceResponse(
            _stream_anthropic_chunks(response, model),
            media_type="text/event-stream",
        )

    # Non-streaming: exceptions propagate to the global exception handler.
    response = await proxy.acompletion(**request_dict)

    # Use the translation module's function which properly handles tool_calls
    anthropic_response = convert_openai_response_to_anthropic(response, model)
    return JSONResponse(content=anthropic_response)


class AnthropicMessagesEndpoint(NemoSwitchyardEndpoint):
    """
    Composable endpoint module for Anthropic-compatible API surface.

    Registers the following route:
    - POST /v1/messages

    Requires the sse-starlette optional dependency.
    Install with: pip install nemo-switchyard[anthropic]
    """

    def register(self, app: "FastAPI") -> None:
        """Register Anthropic-compatible routes onto the FastAPI app."""
        app.include_router(_api_routes, tags=["Anthropic Compatible"])
