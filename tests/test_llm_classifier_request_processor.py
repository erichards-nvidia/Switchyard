# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the experimental LLM classifier request processor."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest

from switchyard.experimental.deterministic_routing.llm_classifier import (
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
    LLMClassifierConfig,
    LLMClassifierError,
    LLMClassifierRequestProcessor,
    ReasonCode,
    RouteSignals,
    RouteTier,
    TaskType,
    parse_route_signals,
)
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.proxy_context import ProxyContext


class _FakeClassifierClient:
    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.calls: list[dict[str, str]] = []

    async def classify(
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


def _request(**body_overrides: Any) -> OpenAIChatRequest:
    body: dict[str, Any] = {
        "model": "client-model",
        "messages": [{"role": "user", "content": "debug this traceback"}],
    }
    body.update(body_overrides)
    return OpenAIChatRequest(cast(Any, body))


def _signals_json(**overrides: Any) -> str:
    payload: dict[str, Any] = {
        "task_type": "debugging",
        "complexity": "complex",
        "reasoning_depth": "multi_step",
        "tool_planning_required": False,
        "precision_requirement": "high",
        "context_dependency": "conversation",
        "structured_output_risk": "low",
        "recommended_tier": "complex",
        "confidence": 0.86,
        "reason_code": "debugging",
        "abstain": False,
    }
    payload.update(overrides)
    return json.dumps(payload)


async def test_request_processor_stamps_classifier_signals() -> None:
    fake = _FakeClassifierClient(_signals_json())
    processor = LLMClassifierRequestProcessor(
        LLMClassifierConfig(model="router-model"),
        client=fake,
    )
    req = _request()
    ctx = ProxyContext()

    returned = await processor.process(ctx, req)

    assert returned is req
    signals = ctx.metadata[CTX_DETERMINISTIC_ROUTE_SIGNALS]
    assert isinstance(signals, RouteSignals)
    assert signals.task_type is TaskType.DEBUGGING
    assert signals.recommended_tier is RouteTier.COMPLEX
    assert signals.reason_code is ReasonCode.DEBUGGING
    assert fake.calls[0]["model"] == "router-model"
    assert '"request_type": "openai_chat"' in fake.calls[0]["request_summary"]
    assert "debug this traceback" in fake.calls[0]["request_summary"]


def test_parse_route_signals_accepts_json_fence() -> None:
    signals = parse_route_signals(f"```json\n{_signals_json()}\n```")

    assert signals.task_type is TaskType.DEBUGGING
    assert signals.confidence == 0.86


async def test_request_processor_fail_open_stamps_abstain_signals() -> None:
    fake = _FakeClassifierClient("not json")
    processor = LLMClassifierRequestProcessor(
        LLMClassifierConfig(model="router-model"),
        client=fake,
    )
    ctx = ProxyContext()

    await processor.process(ctx, _request())

    signals = ctx.metadata[CTX_DETERMINISTIC_ROUTE_SIGNALS]
    assert isinstance(signals, RouteSignals)
    assert signals.abstain is True
    assert signals.confidence == 0.0
    assert signals.reason_code is ReasonCode.AMBIGUOUS


async def test_request_processor_fail_closed_raises() -> None:
    fake = _FakeClassifierClient(RuntimeError("boom"))
    processor = LLMClassifierRequestProcessor(
        LLMClassifierConfig(model="router-model", fail_open=False),
        client=fake,
    )

    with pytest.raises(LLMClassifierError):
        await processor.process(ProxyContext(), _request())


async def test_request_summary_is_truncated() -> None:
    fake = _FakeClassifierClient(_signals_json())
    processor = LLMClassifierRequestProcessor(
        LLMClassifierConfig(model="router-model", max_request_chars=256),
        client=fake,
    )

    await processor.process(
        ProxyContext(),
        _request(messages=[{"role": "user", "content": "x" * 1_000}]),
    )

    summary = fake.calls[0]["request_summary"]
    assert len(summary) <= 256
    assert summary.endswith("...<truncated>")
