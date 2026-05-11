# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for :class:`DimensionCollector`."""

from __future__ import annotations

from typing import cast

import pytest

from switchyard.experimental.rules_routing.config import (
    DimensionScore,
    ScoringConfig,
)
from switchyard.experimental.rules_routing.dimension_collector import (
    CTX_AGENTIC_SCORE,
    CTX_DIMENSIONS,
    CTX_INPUT_TOKEN_ESTIMATE,
    DimensionCollector,
)
from switchyard.lib.chat_request.anthropic import AnthropicChatRequest
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.chat_request.openai_responses import ResponsesChatRequest
from switchyard.lib.proxy_context import ProxyContext


def _config_with_keywords() -> ScoringConfig:
    """Minimal scoring config the test suite shares."""
    return ScoringConfig(
        token_count_short=10,
        token_count_long=100,
        code_keywords=("function", "class", "async"),
        reasoning_keywords=("prove", "theorem", "derive"),
    )


def _openai_chat(user: str) -> OpenAIChatRequest:
    return OpenAIChatRequest(
        cast(
            "dict",
            {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": user}],
            },
        ),
    )


def _anthropic_chat(user: str) -> AnthropicChatRequest:
    return AnthropicChatRequest(
        cast(
            "dict",
            {
                "model": "claude-opus-4.7",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": user}],
            },
        ),
    )


def _responses_chat(user: str) -> ResponsesChatRequest:
    return ResponsesChatRequest(cast("dict", {"model": "gpt-4o", "input": user}))


# -- happy path: dimensions populated -----------------------------


async def test_collector_populates_dimensions_for_openai() -> None:
    ctx = ProxyContext()
    cfg = _config_with_keywords()

    await DimensionCollector(cfg).process(
        ctx, _openai_chat("write a python function and a class"),
    )

    dimensions = ctx.metadata[CTX_DIMENSIONS]
    by_name = {d.name: d for d in dimensions}
    # All 15 of ClawRouter's dimensions must show up.
    assert set(by_name) == {
        "tokenCount",
        "codePresence",
        "reasoningMarkers",
        "technicalTerms",
        "creativeMarkers",
        "simpleIndicators",
        "multiStepPatterns",
        "questionComplexity",
        "imperativeVerbs",
        "constraintCount",
        "outputFormat",
        "referenceComplexity",
        "negationComplexity",
        "domainSpecificity",
        "agenticTask",
    }
    assert by_name["codePresence"].score == 1.0  # function + class → high
    assert by_name["reasoningMarkers"].score == 0.0  # no reasoning kws


async def test_collector_writes_agentic_score() -> None:
    # Prompt has 3 agentic-task keywords → moderate agentic score.
    cfg = ScoringConfig(
        token_count_short=10,
        token_count_long=100,
        agentic_task_keywords=("edit", "deploy", "fix", "debug"),
    )
    ctx = ProxyContext()
    await DimensionCollector(cfg).process(
        ctx, _openai_chat("edit then deploy and fix the pipeline"),
    )
    assert ctx.metadata[CTX_AGENTIC_SCORE] == pytest.approx(0.6)


async def test_collector_writes_zero_agentic_score_when_no_keywords() -> None:
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(
        ctx, _openai_chat("what is the capital of france"),
    )
    assert ctx.metadata[CTX_AGENTIC_SCORE] == 0.0


async def test_collector_writes_token_estimate() -> None:
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(
        ctx, _openai_chat("hello"),
    )
    # "hello" = 5 chars → ceil(5/4) = 2 tokens.
    assert ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] == 2


async def test_collector_returns_same_request_object() -> None:
    request = _openai_chat("anything")
    out = await DimensionCollector(_config_with_keywords()).process(
        ProxyContext(), request,
    )
    assert out is request


# -- token count: short / long / mid ------------------------------


async def test_token_count_marks_short_text() -> None:
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(
        ctx, _openai_chat("hi"),
    )
    by_name = {d.name: d for d in ctx.metadata[CTX_DIMENSIONS]}
    assert by_name["tokenCount"].score == -1.0


async def test_token_count_marks_long_text() -> None:
    ctx = ProxyContext()
    long_prompt = "x" * 500  # 500 chars → 125 tokens > long=100
    await DimensionCollector(_config_with_keywords()).process(
        ctx, _openai_chat(long_prompt),
    )
    by_name = {d.name: d for d in ctx.metadata[CTX_DIMENSIONS]}
    assert by_name["tokenCount"].score == 1.0


# -- prompt extraction: format dispatch ---------------------------


async def test_collector_handles_anthropic_messages() -> None:
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(
        ctx, _anthropic_chat("please prove this theorem"),
    )
    by_name = {d.name: d for d in ctx.metadata[CTX_DIMENSIONS]}
    assert by_name["reasoningMarkers"].score == 1.0


async def test_collector_handles_responses_string_input() -> None:
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(
        ctx, _responses_chat("write a function please"),
    )
    by_name = {d.name: d for d in ctx.metadata[CTX_DIMENSIONS]}
    assert by_name["codePresence"].score == 0.5


async def test_collector_handles_responses_list_input() -> None:
    request = ResponsesChatRequest(
        cast(
            "dict",
            {
                "model": "gpt-4o",
                "input": [{"role": "user", "content": "write a function"}],
            },
        ),
    )
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(ctx, request)
    by_name = {d.name: d for d in ctx.metadata[CTX_DIMENSIONS]}
    assert by_name["codePresence"].score == 0.5


async def test_collector_handles_structured_content_blocks() -> None:
    # OpenAI Chat allows ``content`` to be a list of text/image blocks.
    request = OpenAIChatRequest(
        cast(
            "dict",
            {
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "prove this theorem"},
                        ],
                    },
                ],
            },
        ),
    )
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(ctx, request)
    by_name = {d.name: d for d in ctx.metadata[CTX_DIMENSIONS]}
    assert by_name["reasoningMarkers"].score == 1.0


# -- defensive defaults -------------------------------------------


async def test_collector_handles_missing_messages() -> None:
    # Empty messages list → all scorers see the empty string → all zero.
    request = OpenAIChatRequest(
        cast("dict", {"model": "gpt-4o", "messages": []}),
    )
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(ctx, request)
    dimensions: tuple[DimensionScore, ...] = ctx.metadata[CTX_DIMENSIONS]
    assert ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] == 0
    # tokenCount returns -1.0 for empty (< short=10) — that's the
    # correct behaviour: empty prompts look extremely SIMPLE.
    by_name = {d.name: d for d in dimensions}
    assert by_name["tokenCount"].score == -1.0
    assert by_name["codePresence"].score == 0.0
    assert by_name["reasoningMarkers"].score == 0.0


async def test_collector_handles_non_user_only_messages() -> None:
    request = OpenAIChatRequest(
        cast(
            "dict",
            {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "be helpful"},
                    {"role": "assistant", "content": "ok"},
                ],
            },
        ),
    )
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(ctx, request)
    # No user turn found → empty extracted prompt.
    assert ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] == 0


async def test_collector_takes_last_user_turn() -> None:
    # If multiple user turns exist, ClawRouter uses the latest. Verify
    # our port preserves that semantic — the second user message wins.
    request = OpenAIChatRequest(
        cast(
            "dict",
            {
                "model": "gpt-4o",
                "messages": [
                    {"role": "user", "content": "what is 2+2"},
                    {"role": "assistant", "content": "4"},
                    {"role": "user", "content": "now prove fermat's theorem"},
                ],
            },
        ),
    )
    ctx = ProxyContext()
    await DimensionCollector(_config_with_keywords()).process(ctx, request)
    by_name = {d.name: d for d in ctx.metadata[CTX_DIMENSIONS]}
    # Reasoning marker "prove" + "theorem" → high score on the LAST turn.
    assert by_name["reasoningMarkers"].score == 1.0


# -- keyword pre-lowercasing --------------------------------------


async def test_collector_lowercases_keywords_at_construction() -> None:
    # Config keywords arrive in mixed case; collector should still
    # match against a lower-cased user prompt.
    cfg = ScoringConfig(
        token_count_short=10,
        token_count_long=100,
        code_keywords=("FUNCTION", "Class"),
        reasoning_keywords=(),
    )
    ctx = ProxyContext()
    await DimensionCollector(cfg).process(
        ctx, _openai_chat("write a Python function"),
    )
    by_name = {d.name: d for d in ctx.metadata[CTX_DIMENSIONS]}
    assert by_name["codePresence"].score == pytest.approx(0.5)
