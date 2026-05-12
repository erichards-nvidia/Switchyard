# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request processor that asks an LLM to extract routing signals."""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from switchyard.experimental.deterministic_routing.llm_classifier.signals import (
    CTX_DETERMINISTIC_ROUTE_SIGNALS,
    Complexity,
    ContextDependency,
    PrecisionRequirement,
    ReasonCode,
    ReasoningDepth,
    RiskLevel,
    RouteSignals,
    RouteTier,
    TaskType,
)
from switchyard.lib.chat_request.base import ChatRequest
from switchyard.lib.llm_client import OpenAILLMClient
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import RequestProcessor

log = logging.getLogger(__name__)

DEFAULT_CLASSIFIER_SYSTEM_PROMPT = """\
You are a routing classifier for an LLM proxy.

Inspect the incoming request summary and return exactly one JSON object matching
this schema:

{
  "task_type": one of ["chat", "summarization", "extraction", "translation",
    "coding", "debugging", "math", "planning", "creative_writing",
    "agentic_task", "research", "data_analysis", "other"],
  "complexity": one of ["simple", "medium", "complex", "reasoning"],
  "reasoning_depth": one of ["none", "light", "multi_step", "deep"],
  "tool_planning_required": boolean,
  "precision_requirement": one of ["low", "medium", "high"],
  "context_dependency": one of ["latest_message", "conversation",
    "external_context"],
  "structured_output_risk": one of ["low", "medium", "high"],
  "recommended_tier": one of ["simple", "medium", "complex", "reasoning"],
  "confidence": number between 0 and 1,
  "reason_code": one of ["simple_qa", "summarization", "extraction",
    "translation", "coding_simple", "coding_complex", "debugging",
    "math_reasoning", "tool_agentic", "long_context", "structured_output",
    "creative_generation", "research_synthesis", "ambiguous", "other"],
  "abstain": boolean
}

Do not include markdown, commentary, or chain-of-thought. Use "abstain": true
and reason_code "ambiguous" when the request summary is insufficient.
"""


class LLMClassifierError(RuntimeError):
    """Raised when the classifier LLM cannot produce valid route signals."""


class LLMClassifierConfig(BaseModel):
    """Configuration for :class:`LLMClassifierRequestProcessor`.

    The classifier call is OpenAI-chat-compatible by default. Tests and custom
    hosts can inject any object implementing :class:`LLMClassifierClient`.
    """

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    api_key: str | None = None
    base_url: str | None = None
    timeout_s: float | None = Field(default=None, gt=0.0)
    max_request_chars: int = Field(default=16_000, ge=256)
    fail_open: bool = True
    fallback_recommended_tier: RouteTier = RouteTier.MEDIUM
    system_prompt: str = Field(
        default=DEFAULT_CLASSIFIER_SYSTEM_PROMPT,
        min_length=1,
    )


class LLMClassifierClient(Protocol):
    """Protocol for the underlying LLM used by the classifier processor."""

    async def classify(
        self,
        *,
        model: str,
        system_prompt: str,
        request_summary: str,
    ) -> str:
        """Return a JSON string that validates as :class:`RouteSignals`."""


class OpenAIChatLLMClassifierClient:
    """OpenAI-chat-compatible implementation of :class:`LLMClassifierClient`."""

    def __init__(self, client: OpenAILLMClient) -> None:
        self._client = client

    async def classify(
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


class LLMClassifierRequestProcessor(RequestProcessor):
    """Extract semantic routing signals by calling an underlying LLM.

    The processor leaves the inbound request unchanged. It validates the
    classifier's JSON output as :class:`RouteSignals` and stores it under
    ``ctx.metadata[CTX_DETERMINISTIC_ROUTE_SIGNALS]`` for a later deterministic
    picker to consume.
    """

    def __init__(
        self,
        config: LLMClassifierConfig,
        *,
        client: LLMClassifierClient | None = None,
    ) -> None:
        self._config = config
        self._client = client or OpenAIChatLLMClassifierClient(
            OpenAILLMClient(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout_s,
            ),
        )

    async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest:
        request_summary = _summarize_request(
            request,
            max_chars=self._config.max_request_chars,
        )
        try:
            raw = await self._client.classify(
                model=self._config.model,
                system_prompt=self._config.system_prompt,
                request_summary=request_summary,
            )
            signals = parse_route_signals(raw)
        except Exception as exc:
            if not self._config.fail_open:
                raise LLMClassifierError(
                    "LLM classifier failed to produce valid route signals",
                ) from exc
            log.warning(
                "LLMClassifierRequestProcessor: classifier failed; "
                "stamping abstain signals: %s",
                exc,
            )
            signals = _fallback_signals(self._config)

        ctx.metadata[CTX_DETERMINISTIC_ROUTE_SIGNALS] = signals
        return request


def parse_route_signals(raw: str) -> RouteSignals:
    """Parse classifier JSON output into :class:`RouteSignals`."""
    stripped = _strip_markdown_fence(raw)
    try:
        return RouteSignals.model_validate_json(stripped)
    except ValidationError as exc:
        raise LLMClassifierError("classifier JSON did not match RouteSignals") from exc


def _summarize_request(request: ChatRequest, *, max_chars: int) -> str:
    body = getattr(request, "body", {})
    payload = {
        "request_type": request.request_type.value,
        "body": body,
    }
    text = json.dumps(payload, default=str, ensure_ascii=False, sort_keys=True)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 32] + "...<truncated>"


def _completion_content(result: Any) -> str:
    choices = getattr(result, "choices", None)
    if not choices:
        raise LLMClassifierError("classifier completion had no choices")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    raise LLMClassifierError("classifier completion had empty content")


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


def _fallback_signals(config: LLMClassifierConfig) -> RouteSignals:
    return RouteSignals(
        task_type=TaskType.OTHER,
        complexity=Complexity.MEDIUM,
        reasoning_depth=ReasoningDepth.LIGHT,
        tool_planning_required=False,
        precision_requirement=PrecisionRequirement.MEDIUM,
        context_dependency=ContextDependency.CONVERSATION,
        structured_output_risk=RiskLevel.MEDIUM,
        recommended_tier=config.fallback_recommended_tier,
        confidence=0.0,
        reason_code=ReasonCode.AMBIGUOUS,
        abstain=True,
    )


__all__ = [
    "DEFAULT_CLASSIFIER_SYSTEM_PROMPT",
    "LLMClassifierClient",
    "LLMClassifierConfig",
    "LLMClassifierError",
    "LLMClassifierRequestProcessor",
    "OpenAIChatLLMClassifierClient",
    "parse_route_signals",
]
