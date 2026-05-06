# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request generation for V2 performance scenarios.

Produces concrete :class:`ChatRequest` subclasses — one per
``PerfScenario.request_format`` — so the runner can pass the real V2
wire object straight into ``SwitchyardV2.call``.  Generators build
bodies using the SDK ``TypedDict`` shapes the production code path
expects, matching the fidelity goal of the mock backend.
"""

from __future__ import annotations

import json
from typing import Any

from dev.benchmarks.perf.perf_config import PerfScenario
from dev.benchmarks.perf.scenarios.scenarios import MESSAGE_SIZES
from switchyard.lib.chat_request.anthropic import AnthropicChatRequest
from switchyard.lib.chat_request.base import ChatRequest
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.chat_request.openai_responses import ResponsesChatRequest


def generate_message_content(size: str) -> str:
    """Generate deterministic message content of approximately ``size`` chars."""
    char_count = MESSAGE_SIZES.get(size, 500)
    base_text = "This is a test message for performance benchmarking. "
    repetitions = (char_count // len(base_text)) + 1
    return (base_text * repetitions)[:char_count]


def _generate_openai_tool(index: int) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": f"test_function_{index}",
            "description": f"Test function {index} for performance benchmarking",
            "parameters": {
                "type": "object",
                "properties": {
                    "param1": {"type": "string", "description": "First parameter"},
                    "param2": {"type": "integer", "description": "Second parameter"},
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


def _generate_anthropic_tool(index: int) -> dict[str, Any]:
    return {
        "name": f"test_function_{index}",
        "description": f"Test function {index} for performance benchmarking",
        "input_schema": {
            "type": "object",
            "properties": {
                "param1": {"type": "string", "description": "First parameter"},
                "param2": {"type": "integer", "description": "Second parameter"},
            },
            "required": ["param1"],
        },
    }


def _generate_openai_tool_call(index: int) -> dict[str, Any]:
    return {
        "id": f"call_test_{index}",
        "type": "function",
        "function": {
            "name": f"test_function_{index % 5}",
            "arguments": '{"param1": "test_value", "param2": 42}',
        },
    }


# ---------------------------------------------------------------------------
# OpenAI Chat Completions
# ---------------------------------------------------------------------------


def _build_openai_chat_request(scenario: PerfScenario) -> OpenAIChatRequest:
    content = generate_message_content(scenario.message_size)
    messages: list[dict[str, Any]] = []
    for i in range(scenario.message_count):
        role = "user" if i % 2 == 0 else "assistant"
        message: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant" and scenario.tool_calls_count > 0:
            assistant_msg_index = i // 2
            if assistant_msg_index < scenario.tool_calls_count:
                message["tool_calls"] = [_generate_openai_tool_call(assistant_msg_index)]
        messages.append(message)

    body: dict[str, Any] = {
        "model": "gpt-4o",
        "messages": messages,
        "stream": scenario.streaming,
    }
    if scenario.tools_count > 0:
        body["tools"] = [_generate_openai_tool(i) for i in range(scenario.tools_count)]
    return OpenAIChatRequest(body)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Anthropic Messages
# ---------------------------------------------------------------------------


def _build_anthropic_request(scenario: PerfScenario) -> AnthropicChatRequest:
    content = generate_message_content(scenario.message_size)
    messages: list[dict[str, Any]] = []
    # Anthropic requires the first message to be ``role=user`` and the
    # roles to alternate; keep the same ``message_count`` but force the
    # leading-user convention to avoid schema errors if a translator
    # ever validates the history shape.
    for i in range(scenario.message_count):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append({"role": role, "content": content})

    body: dict[str, Any] = {
        "model": "claude-sonnet-4-20250514",
        "messages": messages,
        "max_tokens": 1024,
        "stream": scenario.streaming,
    }
    if scenario.tools_count > 0:
        body["tools"] = [_generate_anthropic_tool(i) for i in range(scenario.tools_count)]
    return AnthropicChatRequest(body)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# OpenAI Responses API
# ---------------------------------------------------------------------------


def _build_responses_request(scenario: PerfScenario) -> ResponsesChatRequest:
    content = generate_message_content(scenario.message_size)
    # Responses API represents conversation history as a list of input
    # items.  Keep each item shaped like the ``message`` item type,
    # which is what clients send when continuing a chat.
    input_items: list[dict[str, Any]] = []
    for i in range(scenario.message_count):
        role = "user" if i % 2 == 0 else "assistant"
        input_items.append({
            "type": "message",
            "role": role,
            "content": [{"type": "input_text", "text": content}] if role == "user" else
                       [{"type": "output_text", "text": content, "annotations": []}],
        })

    body: dict[str, Any] = {
        "model": "gpt-4o",
        "input": input_items,
        "stream": scenario.streaming,
    }
    if scenario.tools_count > 0:
        body["tools"] = [
            {
                "type": "function",
                "name": f"test_function_{i}",
                "description": f"Test function {i} for performance benchmarking",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "param1": {"type": "string"},
                    },
                    "required": ["param1"],
                },
                "strict": False,
            }
            for i in range(scenario.tools_count)
        ]
    return ResponsesChatRequest(body)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------


def generate_chat_request(scenario: PerfScenario) -> ChatRequest:
    """Build a :class:`ChatRequest` for the scenario's inbound wire format.

    Returns a concrete subclass (:class:`OpenAIChatRequest`,
    :class:`AnthropicChatRequest`, or :class:`ResponsesChatRequest`)
    that the runner feeds directly into ``SwitchyardV2.call``.
    """
    if scenario.request_format == "openai_chat":
        return _build_openai_chat_request(scenario)
    if scenario.request_format == "anthropic":
        return _build_anthropic_request(scenario)
    if scenario.request_format == "responses":
        return _build_responses_request(scenario)
    raise ValueError(
        f"Unsupported request_format {scenario.request_format!r} "
        f"on scenario {scenario.name!r}"
    )


def calculate_request_size(request: ChatRequest | dict[str, Any]) -> int:
    """Estimate request size in bytes via JSON serialization of ``body``.

    Accepts either a bare ``body`` dict or a wrapped ``ChatRequest`` —
    keeps the helper usable from tests that already have a dict in
    hand (e.g. the ``tools`` fixtures in :mod:`test_data`).
    """
    body: Any
    if isinstance(request, ChatRequest):
        body = getattr(request, "body", None)
    else:
        body = request
    try:
        return len(json.dumps(body).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


def calculate_response_size(response: Any) -> int:
    """Estimate response size in bytes via JSON serialization.

    Handles both raw dicts and Pydantic-style SDK objects that expose
    :meth:`model_dump` (e.g. OpenAI ``ChatCompletion``).
    """
    if hasattr(response, "model_dump"):
        try:
            return len(json.dumps(response.model_dump()).encode("utf-8"))
        except (TypeError, ValueError):
            return 0
    try:
        return len(json.dumps(response).encode("utf-8"))
    except (TypeError, ValueError):
        return 0
