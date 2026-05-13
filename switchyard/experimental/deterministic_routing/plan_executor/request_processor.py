# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM-backed planning request processor."""

from __future__ import annotations

import json
import logging
from enum import Enum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from switchyard.experimental.deterministic_routing.plan_executor.plan import (
    CTX_DETERMINISTIC_EXECUTION_PLAN,
    CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT,
    ExecutionPlan,
    render_execution_plan,
)
from switchyard.lib.llm_client import OpenAILLMClient
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import RequestProcessor
from switchyard_rust.core import ChatRequest, ChatRequestType

log = logging.getLogger(__name__)

DEFAULT_PLANNER_SYSTEM_PROMPT = """\
You are a planning model for an LLM proxy.

Inspect the incoming request summary and return exactly one JSON object matching
this schema:

{
  "task_summary": "short summary of the user's task",
  "steps": [
    {
      "id": "1",
      "title": "short imperative step",
      "kind": one of ["inspect", "edit", "test", "verify", "communicate"],
      "details": "optional concise details"
    }
  ],
  "risks": ["optional concise risk"],
  "test_strategy": ["optional concise test or verification step"],
  "confidence": number between 0 and 1
}

Keep the plan concise and operational. Do not include markdown, commentary, or
chain-of-thought.
"""


class PlanningTriggerMode(str, Enum):
    """How :class:`PlanningRequestProcessor` decides whether to run."""

    DISABLED = "disabled"
    ALWAYS = "always"


class PlanningError(RuntimeError):
    """Raised when the planner cannot produce a valid execution plan."""


class PlanningConfig(BaseModel):
    """Configuration for :class:`PlanningRequestProcessor`.

    Planning is intentionally independent from classifier routing signals for
    the MVP. Use ``trigger_mode=ALWAYS`` to run for every request, or
    ``DISABLED`` to leave requests untouched.
    """

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    api_key: str | None = None
    base_url: str | None = None
    timeout_s: float | None = Field(default=None, gt=0.0)
    max_request_chars: int = Field(default=16_000, ge=256)
    trigger_mode: PlanningTriggerMode = PlanningTriggerMode.ALWAYS
    inject_plan: bool = True
    fail_open: bool = True
    system_prompt: str = Field(default=DEFAULT_PLANNER_SYSTEM_PROMPT, min_length=1)


class PlannerClient(Protocol):
    """Protocol for the underlying LLM used by the planning processor."""

    async def plan(
        self,
        *,
        model: str,
        system_prompt: str,
        request_summary: str,
    ) -> str:
        """Return a JSON string that validates as :class:`ExecutionPlan`."""
        ...


class OpenAIChatPlannerClient:
    """OpenAI-chat-compatible implementation of :class:`PlannerClient`."""

    def __init__(self, client: OpenAILLMClient) -> None:
        self._client = client

    async def plan(
        self,
        *,
        model: str,
        system_prompt: str,
        request_summary: str,
    ) -> str:
        result = await self._client.acompletion(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request_summary},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        return _completion_content(result)


class PlanningRequestProcessor(RequestProcessor):
    """Generate and optionally inject an execution plan before backend dispatch."""

    def __init__(
        self,
        config: PlanningConfig,
        *,
        client: PlannerClient | None = None,
    ) -> None:
        self._config = config
        self._client = client or OpenAIChatPlannerClient(
            OpenAILLMClient(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout_s,
            ),
        )

    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        if not self._should_plan():
            return request

        request_summary = _summarize_request(
            request,
            max_chars=self._config.max_request_chars,
        )
        try:
            raw = await self._client.plan(
                model=self._config.model,
                system_prompt=self._config.system_prompt,
                request_summary=request_summary,
            )
            plan = parse_execution_plan(raw)
        except Exception as exc:
            if not self._config.fail_open:
                raise PlanningError("planner failed to produce a valid plan") from exc
            log.warning(
                "PlanningRequestProcessor: planner failed; continuing without plan: %s",
                exc,
            )
            return request

        plan_text = render_execution_plan(plan)
        ctx.metadata[CTX_DETERMINISTIC_EXECUTION_PLAN] = plan
        ctx.metadata[CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT] = plan_text
        if self._config.inject_plan:
            _inject_plan(request, plan_text)
        return request

    def _should_plan(self) -> bool:
        return self._config.trigger_mode is PlanningTriggerMode.ALWAYS


def parse_execution_plan(raw: str) -> ExecutionPlan:
    """Parse planner JSON output into :class:`ExecutionPlan`."""
    stripped = _strip_markdown_fence(raw)
    try:
        return ExecutionPlan.model_validate_json(stripped)
    except ValidationError as exc:
        raise PlanningError("planner JSON did not match ExecutionPlan") from exc


def _summarize_request(
    request: ChatRequest,
    *,
    max_chars: int,
) -> str:
    body = getattr(request, "body", {})
    payload = {
        "request_type": request.request_type.value,
        "body": body,
    }
    text = json.dumps(payload, default=str, ensure_ascii=False, sort_keys=True)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 32] + "...<truncated>"


def _inject_plan(request: ChatRequest, plan_text: str) -> None:
    body = getattr(request, "body", None)
    if not isinstance(body, dict):
        return

    if request.request_type is ChatRequestType.OPENAI_CHAT:
        messages = body.get("messages")
        if not isinstance(messages, list):
            messages = []
            body["messages"] = messages
        messages.insert(0, {"role": "system", "content": plan_text})
    elif request.request_type is ChatRequestType.ANTHROPIC:
        existing = body.get("system")
        if isinstance(existing, str) and existing:
            body["system"] = f"{existing}\n\n{plan_text}"
        else:
            body["system"] = plan_text
    elif request.request_type is ChatRequestType.OPENAI_RESPONSES:
        raw_input = body.get("input")
        if isinstance(raw_input, str):
            body["input"] = f"{plan_text}\n\nUser request:\n{raw_input}"
        elif isinstance(raw_input, list):
            raw_input.insert(0, {"role": "system", "content": plan_text})
        else:
            body["input"] = plan_text
    else:
        return
    request.replace_body(body)


def _completion_content(result: Any) -> str:
    choices = getattr(result, "choices", None)
    if not choices:
        raise PlanningError("planner completion had no choices")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    raise PlanningError("planner completion had empty content")


def _strip_markdown_fence(raw: str) -> str:
    stripped = raw.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


__all__ = [
    "DEFAULT_PLANNER_SYSTEM_PROMPT",
    "OpenAIChatPlannerClient",
    "PlannerClient",
    "PlanningConfig",
    "PlanningError",
    "PlanningRequestProcessor",
    "PlanningTriggerMode",
    "parse_execution_plan",
]
