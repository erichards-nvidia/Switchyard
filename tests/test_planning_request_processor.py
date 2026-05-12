# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the experimental planning request processor."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest

from switchyard.experimental.deterministic_routing.plan_executor import (
    CTX_DETERMINISTIC_EXECUTION_PLAN,
    CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT,
    ExecutionPlan,
    PlanningConfig,
    PlanningError,
    PlanningRequestProcessor,
    PlanningTriggerMode,
    parse_execution_plan,
)
from switchyard.lib.chat_request.anthropic import AnthropicChatRequest
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.chat_request.openai_responses import ResponsesChatRequest
from switchyard.lib.proxy_context import ProxyContext


class _FakePlannerClient:
    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.calls: list[dict[str, str]] = []

    async def plan(
        self,
        *,
        model: str,
        system_prompt: str,
        request_summary: str,
    ) -> str:
        self.calls.append({
            "model": model,
            "system_prompt": system_prompt,
            "request_summary": request_summary,
        })
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _plan_json(**overrides: Any) -> str:
    payload: dict[str, Any] = {
        "task_summary": "Refactor the auth middleware and update tests.",
        "steps": [
            {
                "id": "1",
                "title": "Inspect current middleware and tests",
                "kind": "inspect",
                "details": "Find existing auth flow and regression coverage.",
            },
            {
                "id": "2",
                "title": "Patch middleware behavior",
                "kind": "edit",
                "details": "",
            },
        ],
        "risks": ["Token refresh behavior may regress."],
        "test_strategy": ["Run focused auth middleware tests."],
        "confidence": 0.84,
    }
    payload.update(overrides)
    return json.dumps(payload)


def _openai_request() -> OpenAIChatRequest:
    return OpenAIChatRequest(cast(Any, {
        "model": "client-model",
        "messages": [{"role": "user", "content": "refactor auth middleware"}],
    }))


async def test_planning_processor_always_runs_and_injects_openai_chat_plan() -> None:
    fake = _FakePlannerClient(_plan_json())
    processor = PlanningRequestProcessor(
        PlanningConfig(model="planner-model"),
        client=fake,
    )
    req = _openai_request()
    ctx = ProxyContext()

    returned = await processor.process(ctx, req)

    assert returned is req
    plan = ctx.metadata[CTX_DETERMINISTIC_EXECUTION_PLAN]
    assert isinstance(plan, ExecutionPlan)
    assert plan.confidence == 0.84
    assert CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT in ctx.metadata
    assert req.body["messages"][0]["role"] == "system"
    assert "Use this precomputed execution plan" in req.body["messages"][0]["content"]
    assert fake.calls[0]["model"] == "planner-model"
    assert '"request_type": "openai_chat"' in fake.calls[0]["request_summary"]
    assert '"signals"' not in fake.calls[0]["request_summary"]


async def test_planning_processor_can_be_disabled() -> None:
    fake = _FakePlannerClient(_plan_json())
    processor = PlanningRequestProcessor(
        PlanningConfig(model="planner-model", trigger_mode=PlanningTriggerMode.DISABLED),
        client=fake,
    )
    req = _openai_request()
    ctx = ProxyContext()

    await processor.process(ctx, req)

    assert fake.calls == []
    assert CTX_DETERMINISTIC_EXECUTION_PLAN not in ctx.metadata
    assert req.body["messages"][0]["role"] == "user"


def test_parse_execution_plan_accepts_json_fence() -> None:
    plan = parse_execution_plan(f"```json\n{_plan_json()}\n```")

    assert plan.task_summary.startswith("Refactor")
    assert plan.steps[0].kind.value == "inspect"


async def test_planning_processor_fail_open_continues_without_plan() -> None:
    fake = _FakePlannerClient("not json")
    processor = PlanningRequestProcessor(
        PlanningConfig(model="planner-model"),
        client=fake,
    )
    ctx = ProxyContext()

    await processor.process(ctx, _openai_request())

    assert CTX_DETERMINISTIC_EXECUTION_PLAN not in ctx.metadata


async def test_planning_processor_fail_closed_raises() -> None:
    fake = _FakePlannerClient(RuntimeError("boom"))
    processor = PlanningRequestProcessor(
        PlanningConfig(
            model="planner-model",
            fail_open=False,
        ),
        client=fake,
    )

    with pytest.raises(PlanningError):
        await processor.process(ProxyContext(), _openai_request())


async def test_planning_processor_injects_anthropic_system_prompt() -> None:
    fake = _FakePlannerClient(_plan_json())
    processor = PlanningRequestProcessor(
        PlanningConfig(model="planner-model"),
        client=fake,
    )
    req = AnthropicChatRequest(cast(Any, {
        "model": "claude-test",
        "max_tokens": 128,
        "system": "Existing system.",
        "messages": [{"role": "user", "content": "refactor auth middleware"}],
    }))

    await processor.process(ProxyContext(), req)

    assert req.body["system"].startswith("Existing system.")
    assert "Use this precomputed execution plan" in req.body["system"]


async def test_planning_processor_injects_responses_input_string() -> None:
    fake = _FakePlannerClient(_plan_json())
    processor = PlanningRequestProcessor(
        PlanningConfig(model="planner-model"),
        client=fake,
    )
    req = ResponsesChatRequest(cast(Any, {
        "model": "gpt-test",
        "input": "refactor auth middleware",
    }))

    await processor.process(ProxyContext(), req)

    assert isinstance(req.body["input"], str)
    assert req.body["input"].startswith("Use this precomputed execution plan")
    assert "User request:\nrefactor auth middleware" in req.body["input"]
