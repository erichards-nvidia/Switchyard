"""OpenAI Responses API endpoint (/v1/responses).

Converts Responses API requests to Chat Completions format, calls
``proxy.acompletion()``, and converts the streaming Chat Completions
response back to Responses API SSE events.

This follows the same proven pattern as ``anthropic_endpoint.py``:
translate at the edge, use the standard Chat Completions pipeline
internally.
"""

import json
import logging
import uuid
from typing import Any, AsyncGenerator, TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint
from nemo_switchyard.translation.responses_openai import (
    convert_responses_request_to_chat_completions,
    convert_chat_response_to_responses,
)

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

_api_routes = APIRouter()


async def _stream_responses_sse(
    chat_stream: Any,
    original_body: dict[str, Any],
) -> AsyncGenerator[str, None]:
    """Convert Chat Completions streaming chunks to Responses API SSE events.

    Emits the full Responses API SSE lifecycle:
    1. ``response.created``
    2. For text: ``response.output_item.added`` (message),
       ``response.content_part.added``, ``response.output_text.delta`` per chunk,
       ``response.content_part.done``, ``response.output_item.done``
    3. For each tool call: ``response.output_item.added`` (function_call),
       ``response.function_call_arguments.delta`` per chunk,
       ``response.output_item.done``
    4. ``response.completed``
    """
    resp_id = f"resp_{uuid.uuid4().hex[:24]}"
    model = original_body.get("model", "unknown")

    # Tracking state
    text_started = False
    text_content = ""
    tool_calls: dict[int, dict[str, Any]] = {}  # index -> {name, call_id, arguments, started}
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    output_index_offset = 0  # text message takes index 0 if present

    try:
        # 1. response.created
        created_event = {
            "type": "response.created",
            "response": {
                "id": resp_id,
                "object": "response",
                "status": "in_progress",
                "model": model,
                "output": [],
                "usage": usage,
            },
        }
        yield f"event: response.created\ndata: {json.dumps(created_event)}\n\n"

        async for chunk in chat_stream:
            if not hasattr(chunk, "choices") or not chunk.choices:
                # Capture usage from final chunk
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage:
                    usage["input_tokens"] = getattr(chunk_usage, "prompt_tokens", 0) or 0
                    usage["output_tokens"] = getattr(chunk_usage, "completion_tokens", 0) or 0
                    usage["total_tokens"] = getattr(chunk_usage, "total_tokens", 0) or 0
                continue

            choice = chunk.choices[0]
            delta = getattr(choice, "delta", None)
            finish_reason = getattr(choice, "finish_reason", None)

            # Capture usage from chunk if present
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage:
                usage["input_tokens"] = getattr(chunk_usage, "prompt_tokens", 0) or 0
                usage["output_tokens"] = getattr(chunk_usage, "completion_tokens", 0) or 0
                usage["total_tokens"] = getattr(chunk_usage, "total_tokens", 0) or 0

            if delta:
                # --- Text content ---
                content = getattr(delta, "content", None)
                if content:
                    if not text_started:
                        text_started = True
                        output_index_offset = 1  # text takes index 0

                        # output_item.added (message)
                        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
                        item_added = {
                            "type": "response.output_item.added",
                            "output_index": 0,
                            "item": {
                                "type": "message",
                                "id": msg_id,
                                "role": "assistant",
                                "status": "in_progress",
                                "content": [],
                            },
                        }
                        yield f"event: response.output_item.added\ndata: {json.dumps(item_added)}\n\n"

                        # content_part.added
                        part_added = {
                            "type": "response.content_part.added",
                            "output_index": 0,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": ""},
                        }
                        yield f"event: response.content_part.added\ndata: {json.dumps(part_added)}\n\n"

                    text_content += content
                    text_delta = {
                        "type": "response.output_text.delta",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": content,
                    }
                    yield f"event: response.output_text.delta\ndata: {json.dumps(text_delta)}\n\n"

                # --- Tool calls ---
                tool_calls_delta = getattr(delta, "tool_calls", None)
                if tool_calls_delta:
                    for tc in tool_calls_delta:
                        tc_index = getattr(tc, "index", 0)
                        tc_id = getattr(tc, "id", None)
                        tc_function = getattr(tc, "function", None)

                        # Initialize tracking for new tool call
                        if tc_index not in tool_calls:
                            tool_calls[tc_index] = {
                                "name": "",
                                "call_id": tc_id or f"call_{uuid.uuid4().hex[:24]}",
                                "arguments": "",
                                "started": False,
                            }

                        if tc_id and tc_id != tool_calls[tc_index]["call_id"]:
                            tool_calls[tc_index]["call_id"] = tc_id

                        if tc_function:
                            fn_name = getattr(tc_function, "name", None)
                            fn_args = getattr(tc_function, "arguments", None)

                            if fn_name:
                                tool_calls[tc_index]["name"] = fn_name

                            if fn_args:
                                tool_calls[tc_index]["arguments"] += fn_args

                        # Emit output_item.added once we have the name
                        if tool_calls[tc_index]["name"] and not tool_calls[tc_index]["started"]:
                            tool_calls[tc_index]["started"] = True
                            output_idx = output_index_offset + tc_index

                            fc_id = f"fc_{uuid.uuid4().hex[:24]}"
                            tool_calls[tc_index]["fc_id"] = fc_id
                            item_added = {
                                "type": "response.output_item.added",
                                "output_index": output_idx,
                                "item": {
                                    "type": "function_call",
                                    "id": fc_id,
                                    "call_id": tool_calls[tc_index]["call_id"],
                                    "name": tool_calls[tc_index]["name"],
                                    "arguments": "",
                                    "status": "in_progress",
                                },
                            }
                            yield f"event: response.output_item.added\ndata: {json.dumps(item_added)}\n\n"

                            # Emit any buffered arguments
                            if tool_calls[tc_index]["arguments"]:
                                args_delta = {
                                    "type": "response.function_call_arguments.delta",
                                    "output_index": output_idx,
                                    "delta": tool_calls[tc_index]["arguments"],
                                }
                                yield f"event: response.function_call_arguments.delta\ndata: {json.dumps(args_delta)}\n\n"

                        # Emit argument deltas for already-started tool calls
                        elif tool_calls[tc_index]["started"] and tc_function:
                            fn_args = getattr(tc_function, "arguments", None)
                            if fn_args:
                                output_idx = output_index_offset + tc_index
                                args_delta = {
                                    "type": "response.function_call_arguments.delta",
                                    "output_index": output_idx,
                                    "delta": fn_args,
                                }
                                yield f"event: response.function_call_arguments.delta\ndata: {json.dumps(args_delta)}\n\n"

        # --- Close lifecycle events ---

        # Close text block if started
        if text_started:
            part_done = {
                "type": "response.content_part.done",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": text_content},
            }
            yield f"event: response.content_part.done\ndata: {json.dumps(part_done)}\n\n"

            item_done = {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text_content}],
                },
            }
            yield f"event: response.output_item.done\ndata: {json.dumps(item_done)}\n\n"

        # Close tool call blocks
        for tc_index in sorted(tool_calls.keys()):
            tc_info = tool_calls[tc_index]
            if not tc_info.get("started"):
                continue
            output_idx = output_index_offset + tc_index

            # Emit response.function_call_arguments.done
            args_done = {
                "type": "response.function_call_arguments.done",
                "output_index": output_idx,
                "arguments": tc_info["arguments"],
            }
            yield f"event: response.function_call_arguments.done\ndata: {json.dumps(args_done)}\n\n"

            item_done = {
                "type": "response.output_item.done",
                "output_index": output_idx,
                "item": {
                    "type": "function_call",
                    "id": tc_info.get("fc_id", f"fc_{uuid.uuid4().hex[:24]}"),
                    "call_id": tc_info["call_id"],
                    "name": tc_info["name"],
                    "arguments": tc_info["arguments"],
                    "status": "completed",
                },
            }
            yield f"event: response.output_item.done\ndata: {json.dumps(item_done)}\n\n"

        # Build final output array
        final_output: list[dict[str, Any]] = []
        if text_started:
            final_output.append({
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text_content}],
            })
        for tc_index in sorted(tool_calls.keys()):
            tc_info = tool_calls[tc_index]
            if tc_info.get("started"):
                final_output.append({
                    "type": "function_call",
                    "id": tc_info.get("fc_id", f"fc_{uuid.uuid4().hex[:24]}"),
                    "call_id": tc_info["call_id"],
                    "name": tc_info["name"],
                    "arguments": tc_info["arguments"],
                    "status": "completed",
                })

        # 4. response.completed
        completed_event = {
            "type": "response.completed",
            "response": {
                "id": resp_id,
                "object": "response",
                "status": "completed",
                "model": model,
                "output": final_output,
                "usage": usage,
            },
        }
        yield f"event: response.completed\ndata: {json.dumps(completed_event)}\n\n"

    except Exception as e:
        logger.error("Error during Responses API streaming: %s: %s", type(e).__name__, e)
        error_data = {"type": "error", "message": str(e)}
        yield f"event: error\ndata: {json.dumps(error_data)}\n\n"


async def _synthesize_responses_sse(
    response: Any,
    original_body: dict[str, Any],
) -> AsyncGenerator[str, None]:
    """Convert a non-streaming Chat Completions response to Responses API SSE events.

    Used when the backend doesn't support streaming tool call parsing
    (e.g. vLLM with ``llama_nemotron_json`` parser). The proxy makes a
    non-streaming request to the backend, then synthesizes the full SSE
    lifecycle so the client (e.g. Codex) sees a normal streaming response.
    """
    resp_id = f"resp_{uuid.uuid4().hex[:24]}"
    model = original_body.get("model", "unknown")

    # Convert to Responses API format
    responses_result = convert_chat_response_to_responses(response, original_body)
    output = responses_result.get("output", [])
    usage = responses_result.get("usage", {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})

    # 1. response.created
    created_event = {
        "type": "response.created",
        "response": {
            "id": resp_id,
            "object": "response",
            "status": "in_progress",
            "model": model,
            "output": [],
            "usage": usage,
        },
    }
    yield f"event: response.created\ndata: {json.dumps(created_event)}\n\n"

    # 2. Emit lifecycle events for each output item
    for idx, item in enumerate(output):
        if item.get("type") == "message":
            # output_item.added
            item_added = {
                "type": "response.output_item.added",
                "output_index": idx,
                "item": {
                    "type": "message",
                    "id": item.get("id", f"msg_{uuid.uuid4().hex[:24]}"),
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            }
            yield f"event: response.output_item.added\ndata: {json.dumps(item_added)}\n\n"

            # Emit content parts
            for ci, part in enumerate(item.get("content", [])):
                text = part.get("text", "")

                # content_part.added
                part_added = {
                    "type": "response.content_part.added",
                    "output_index": idx,
                    "content_index": ci,
                    "part": {"type": "output_text", "text": ""},
                }
                yield f"event: response.content_part.added\ndata: {json.dumps(part_added)}\n\n"

                # output_text.delta (emit full text as one delta)
                if text:
                    text_delta = {
                        "type": "response.output_text.delta",
                        "output_index": idx,
                        "content_index": ci,
                        "delta": text,
                    }
                    yield f"event: response.output_text.delta\ndata: {json.dumps(text_delta)}\n\n"

                # content_part.done
                part_done = {
                    "type": "response.content_part.done",
                    "output_index": idx,
                    "content_index": ci,
                    "part": {"type": "output_text", "text": text},
                }
                yield f"event: response.content_part.done\ndata: {json.dumps(part_done)}\n\n"

            # output_item.done
            item_done = {
                "type": "response.output_item.done",
                "output_index": idx,
                "item": {**item, "status": "completed"},
            }
            yield f"event: response.output_item.done\ndata: {json.dumps(item_done)}\n\n"

        elif item.get("type") == "function_call":
            # output_item.added
            item_added = {
                "type": "response.output_item.added",
                "output_index": idx,
                "item": {**item, "arguments": "", "status": "in_progress"},
            }
            yield f"event: response.output_item.added\ndata: {json.dumps(item_added)}\n\n"

            # function_call_arguments.delta (emit full args as one delta)
            args = item.get("arguments", "")
            if args:
                args_delta = {
                    "type": "response.function_call_arguments.delta",
                    "output_index": idx,
                    "delta": args,
                }
                yield f"event: response.function_call_arguments.delta\ndata: {json.dumps(args_delta)}\n\n"

            # function_call_arguments.done
            args_done = {
                "type": "response.function_call_arguments.done",
                "output_index": idx,
                "arguments": args,
            }
            yield f"event: response.function_call_arguments.done\ndata: {json.dumps(args_done)}\n\n"

            # output_item.done
            item_done = {
                "type": "response.output_item.done",
                "output_index": idx,
                "item": {**item, "status": "completed"},
            }
            yield f"event: response.output_item.done\ndata: {json.dumps(item_done)}\n\n"

    # 3. response.completed
    completed_event = {
        "type": "response.completed",
        "response": {
            "id": resp_id,
            "object": "response",
            "status": "completed",
            "model": model,
            "output": output,
            "usage": usage,
        },
    }
    yield f"event: response.completed\ndata: {json.dumps(completed_event)}\n\n"


@_api_routes.post("/v1/responses", response_model=None)
@_api_routes.post("/responses", response_model=None, include_in_schema=False)
async def responses(request: Request):
    """OpenAI Responses API endpoint.

    Converts the Responses API request to Chat Completions format,
    calls ``proxy.acompletion()``, and converts the response back.
    Follows the same pattern as the Anthropic endpoint.
    """
    proxy = request.app.state.proxy
    body: dict[str, Any] = await request.json()

    logger.info(
        "Responses API request: model=%s, stream=%s",
        body.get("model"),
        body.get("stream", False),
    )

    # Convert Responses API -> Chat Completions
    chat_request = convert_responses_request_to_chat_completions(body)

    # Extract proxy_x_session_id from headers if present (same as chat endpoint)
    proxy_session_id = request.headers.get("proxy_x_session_id") or request.headers.get("proxy-x-session-id")
    if proxy_session_id:
        chat_request["_proxy_session_id"] = proxy_session_id

    # Responses API clients (e.g. Codex) send tool results in a separate
    # follow-up request, so the logging strategy must defer writing the trace
    # until that follow-up arrives.  Chat completions clients already include
    # tool results in the message history, so they don't need this.
    chat_request["_proxy_defer_tool_results"] = True

    stream = body.get("stream", False)
    # When the backend doesn't support streaming tool call parsing
    # (e.g. vLLM with llama_nemotron_json), make a non-streaming request
    # and synthesize SSE events from the complete response.
    disable_backend_streaming = getattr(
        request.app.state, "disable_backend_streaming", False
    )

    if stream:
        if disable_backend_streaming:
            # Non-streaming to backend, synthesize SSE to client
            chat_request.pop("stream", None)
            response = await proxy.acompletion(**chat_request)
            return StreamingResponse(
                _synthesize_responses_sse(response, body),
                media_type="text/event-stream",
            )

        chat_request["stream"] = True
        response = await proxy.acompletion(**chat_request)
        return StreamingResponse(
            _stream_responses_sse(response, body),
            media_type="text/event-stream",
        )

    # Non-streaming
    response = await proxy.acompletion(**chat_request)
    responses_result = convert_chat_response_to_responses(response, body)
    return JSONResponse(content=responses_result)


class OpenAIResponsesEndpoint(NemoSwitchyardEndpoint):
    """Composable endpoint module for the OpenAI Responses API.

    Registers: POST /v1/responses, POST /responses

    Args:
        disable_backend_streaming: If ``True``, always make non-streaming
            requests to the backend and synthesize SSE events. Required
            when the backend's tool call parser doesn't support streaming
            (e.g. vLLM with ``llama_nemotron_json``).
    """

    def __init__(self, disable_backend_streaming: bool = False) -> None:
        self._disable_backend_streaming = disable_backend_streaming

    def register(self, app: "FastAPI") -> None:
        if self._disable_backend_streaming:
            app.state.disable_backend_streaming = True
        app.include_router(_api_routes, tags=["OpenAI Responses API"])
