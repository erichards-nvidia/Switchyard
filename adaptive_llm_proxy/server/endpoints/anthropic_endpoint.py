"""Anthropic-compatible endpoint for /v1/messages.

Handles Anthropic Messages API format requests.
"""

import json
import time
import uuid
from typing import Any, AsyncGenerator, Optional

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

router = APIRouter()


class AnthropicContentBlock(BaseModel):
    """Anthropic content block (text or image)."""
    type: str
    text: Optional[str] = None
    source: Optional[dict[str, Any]] = None  # For image content


class AnthropicMessage(BaseModel):
    """Anthropic message format."""
    role: str
    content: str | list[AnthropicContentBlock]


class AnthropicMessagesRequest(BaseModel):
    """Anthropic Messages API request format."""
    model: str
    messages: list[AnthropicMessage]
    max_tokens: int  # Required in Anthropic API
    system: Optional[str | list[dict[str, Any]]] = None
    stop_sequences: Optional[list[str]] = None
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    metadata: Optional[dict[str, Any]] = None
    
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


def _convert_anthropic_to_openai_messages(
    messages: list[AnthropicMessage],
    system: Optional[str | list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Convert Anthropic message format to OpenAI format.
    
    Anthropic has system as a separate parameter, while OpenAI has it in messages.
    """
    openai_messages: list[dict[str, Any]] = []
    
    # Add system message if provided
    if system:
        if isinstance(system, str):
            openai_messages.append({"role": "system", "content": system})
        elif isinstance(system, list):
            # Handle structured system content
            system_text = " ".join(
                block.get("text", "") for block in system if block.get("type") == "text"
            )
            if system_text:
                openai_messages.append({"role": "system", "content": system_text})
    
    # Convert messages
    for msg in messages:
        content = msg.content
        if isinstance(content, list):
            # Convert content blocks to string (simplified)
            text_parts = []
            for block in content:
                if block.type == "text" and block.text:
                    text_parts.append(block.text)
            content = " ".join(text_parts)
        
        openai_messages.append({
            "role": msg.role,
            "content": content,
        })
    
    return openai_messages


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


async def _stream_anthropic_response(
    proxy: Any,
    request_dict: dict[str, Any],
    model: str,
) -> AsyncGenerator[str, None]:
    """Stream the response using Anthropic SSE format."""
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    
    try:
        # Send message_start event
        message_start = {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }
        }
        yield f"event: message_start\ndata: {json.dumps(message_start)}\n\n"
        
        # Send content_block_start
        content_block_start = {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        }
        yield f"event: content_block_start\ndata: {json.dumps(content_block_start)}\n\n"
        
        # Call the proxy with streaming enabled
        request_dict["stream"] = True
        response = await proxy.acompletion(**request_dict)
        
        output_tokens = 0
        async for chunk in response:
            if hasattr(chunk, "choices") and chunk.choices:
                choice = chunk.choices[0]
                delta = getattr(choice, "delta", None)
                
                if delta:
                    content = getattr(delta, "content", None) or ""
                    if content:
                        output_tokens += 1  # Rough estimate
                        content_delta = {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": content},
                        }
                        yield f"event: content_block_delta\ndata: {json.dumps(content_delta)}\n\n"
        
        # Send content_block_stop
        content_block_stop = {"type": "content_block_stop", "index": 0}
        yield f"event: content_block_stop\ndata: {json.dumps(content_block_stop)}\n\n"
        
        # Send message_delta with stop reason
        message_delta = {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        }
        yield f"event: message_delta\ndata: {json.dumps(message_delta)}\n\n"
        
        # Send message_stop
        message_stop = {"type": "message_stop"}
        yield f"event: message_stop\ndata: {json.dumps(message_stop)}\n\n"
        
    except Exception as e:
        # Send error event
        error_data = {
            "type": "error",
            "error": {
                "type": "server_error",
                "message": str(e),
            }
        }
        yield f"event: error\ndata: {json.dumps(error_data)}\n\n"


@router.post("/v1/messages")
async def messages(
    request: Request,
    body: AnthropicMessagesRequest,
) -> JSONResponse | EventSourceResponse:
    """
    Anthropic-compatible messages endpoint.
    
    Accepts Anthropic Messages API requests and routes them
    through the AdaptiveLLMProxy strategy chain.
    """
    # Get the proxy instance from app state
    proxy = request.app.state.proxy
    
    # Convert Anthropic format to OpenAI format for internal processing
    openai_messages = _convert_anthropic_to_openai_messages(
        body.messages,
        body.system,
    )
    
    # Build the request dict in OpenAI format (what LiteLLM expects)
    request_dict: dict[str, Any] = {
        "model": body.model,
        "messages": openai_messages,
        "max_tokens": body.max_tokens,
    }
    
    if body.temperature is not None:
        request_dict["temperature"] = body.temperature
    if body.top_p is not None:
        request_dict["top_p"] = body.top_p
    if body.stop_sequences is not None:
        request_dict["stop"] = body.stop_sequences
    
    stream = body.stream or False
    model = body.model
    
    if stream:
        # Return streaming response in Anthropic format
        return EventSourceResponse(
            _stream_anthropic_response(proxy, request_dict, model),
            media_type="text/event-stream",
        )
    
    try:
        # Non-streaming: call proxy and convert response to Anthropic format
        response = await proxy.acompletion(**request_dict)
        
        anthropic_response = _convert_openai_response_to_anthropic(response, model)
        return JSONResponse(content=anthropic_response)
            
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "error": {
                    "type": "server_error",
                    "message": str(e),
                }
            }
        )
