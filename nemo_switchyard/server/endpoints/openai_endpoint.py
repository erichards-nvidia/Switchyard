"""OpenAI-compatible endpoint for /v1/chat/completions."""

import json
import logging
import time
import uuid
from typing import Any, AsyncGenerator, Optional

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter()


class ChatMessage(BaseModel):
    """OpenAI chat message format."""
    role: str
    content: str | list[Any] | None = None
    name: Optional[str] = None
    tool_calls: Optional[list[Any]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    """OpenAI ChatCompletion request format."""
    model: str
    messages: list[ChatMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: Optional[int] = None
    stream: Optional[bool] = False
    stop: Optional[str | list[str]] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Optional[dict[str, float]] = None
    user: Optional[str] = None
    tools: Optional[list[Any]] = None
    tool_choice: Optional[str | dict[str, Any]] = None
    response_format: Optional[dict[str, Any]] = None
    seed: Optional[int] = None
    
    class Config:
        extra = "allow"  # Allow additional fields for forward compatibility


def _create_chat_completion_response(
    content: str,
    model: str,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """Create a standard OpenAI ChatCompletion response."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 0,  # Would need to count actual tokens
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def _create_stream_chunk(
    content: str,
    model: str,
    chunk_id: str,
    finish_reason: Optional[str] = None,
    is_first: bool = False,
    tool_calls: Optional[list[Any]] = None,
) -> dict[str, Any]:
    """Create a streaming chunk in OpenAI format."""
    delta: dict[str, Any] = {}
    
    if is_first:
        delta["role"] = "assistant"
    if content:
        delta["content"] = content
    if tool_calls:
        delta["tool_calls"] = tool_calls
    
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }


def _serialize_tool_calls(tool_calls: Any) -> list[dict[str, Any]] | None:
    """Serialize tool_calls from a streaming delta to JSON-serializable format."""
    if not tool_calls:
        return None
    
    result = []
    for tc in tool_calls:
        tc_dict: dict[str, Any] = {
            "index": getattr(tc, "index", 0),
        }
        # Include id if present (usually only in first chunk for each tool call)
        tc_id = getattr(tc, "id", None)
        if tc_id:
            tc_dict["id"] = tc_id
        # Include type if present
        tc_type = getattr(tc, "type", None)
        if tc_type:
            tc_dict["type"] = tc_type
        # Include function details
        func = getattr(tc, "function", None)
        if func:
            func_dict: dict[str, Any] = {}
            func_name = getattr(func, "name", None)
            if func_name:
                func_dict["name"] = func_name
            func_args = getattr(func, "arguments", None)
            if func_args:
                func_dict["arguments"] = func_args
            if func_dict:
                tc_dict["function"] = func_dict
        result.append(tc_dict)
    
    return result if result else None


async def _stream_response(
    proxy: Any,
    request_dict: dict[str, Any],
    model: str,
) -> AsyncGenerator[str, None]:
    """Stream the response using SSE format."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    
    try:
        # Call the proxy with streaming enabled
        request_dict["stream"] = True
        response = await proxy.acompletion(**request_dict)
        
        is_first = True
        async for chunk in response:
            # Extract content from the chunk
            if hasattr(chunk, "choices") and chunk.choices:
                choice = chunk.choices[0]
                delta = getattr(choice, "delta", None)
                
                if delta:
                    content = getattr(delta, "content", None) or ""
                    finish_reason = getattr(choice, "finish_reason", None)
                    # Extract tool_calls from delta (important for MCP tool support)
                    tool_calls = _serialize_tool_calls(getattr(delta, "tool_calls", None))
                    
                    stream_chunk = _create_stream_chunk(
                        content=content,
                        model=model,
                        chunk_id=chunk_id,
                        finish_reason=finish_reason,
                        is_first=is_first,
                        tool_calls=tool_calls,
                    )
                    is_first = False
                    
                    yield f"data: {json.dumps(stream_chunk)}\n\n"
        
        # Send the final [DONE] message
        yield "data: [DONE]\n\n"
        
    except Exception as e:
        # Send error as a stream event
        error_data = {
            "error": {
                "message": str(e),
                "type": "server_error",
            }
        }
        yield f"data: {json.dumps(error_data)}\n\n"


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
):
    """
    OpenAI-compatible chat completions endpoint.
    
    Accepts standard OpenAI ChatCompletion requests and routes them
    through the NemoSwitchyard strategy chain.
    """
    # DEBUG: Log all incoming headers to find session-related info
    logger.info("=" * 60)
    logger.info("INCOMING REQUEST HEADERS:")
    for header_name, header_value in request.headers.items():
        # Mask authorization header value for security
        if header_name.lower() == "authorization":
            logger.info(f"  {header_name}: [MASKED]")
        else:
            logger.info(f"  {header_name}: {header_value}")
    logger.info("=" * 60)
    
    # Get the proxy instance from app state
    proxy = request.app.state.proxy
    
    # Convert Pydantic model to dict for the proxy
    request_dict = body.model_dump(exclude_none=True)
    
    # Convert messages to the format expected by the proxy
    request_dict["messages"] = [
        msg.model_dump(exclude_none=True) for msg in body.messages
    ]
    
    stream = body.stream or False
    model = body.model
    
    if stream:
        # Return streaming response using StreamingResponse
        # We format SSE manually in _stream_response
        return StreamingResponse(
            _stream_response(proxy, request_dict, model),
            media_type="text/event-stream",
        )
    
    try:
        # Non-streaming: call proxy and return response
        response = await proxy.acompletion(**request_dict)
        
        # If the response is already a dict-like object, convert it
        if hasattr(response, "model_dump"):
            return JSONResponse(content=response.model_dump())
        elif hasattr(response, "__dict__"):
            # Handle response objects with to_dict method
            return JSONResponse(content=response.to_dict() if hasattr(response, "to_dict") else dict(response))
        else:
            # Assume it's already serializable
            return JSONResponse(content=response)
            
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "error": {
                    "message": str(e),
                    "type": "server_error",
                }
            }
        )
