# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end Python tests for the Rust-backed ``DimensionCollector``.

Mirrors the coverage of the deleted
``switchyard/experimental/rules_routing/tests/test_dimension_collector.py``
against the new Rust port exposed through ``switchyard_rust.components``.
"""

from __future__ import annotations

from typing import Any, cast

from switchyard.lib.proxy_context import ProxyContext
from switchyard_rust.components import (
    ContextSignals,
    DimensionCollector,
    DimensionScore,
    ScoringConfig,
    get_context_signals,
)
from switchyard_rust.core import ChatRequest


def _request(prompt: str) -> ChatRequest:
    return ChatRequest.openai_chat(
        cast(
            Any,
            {
                "model": "client-model",
                "messages": [{"role": "user", "content": prompt}],
            },
        ),
    )


def _default_config() -> ScoringConfig:
    return ScoringConfig(
        code_keywords=["def", "class", "function"],
        reasoning_keywords=["prove", "theorem", "derive"],
        simple_keywords=["hello", "what is", "define"],
        technical_keywords=["kubernetes", "distributed", "algorithm", "protocol"],
        creative_keywords=["story", "poem", "brainstorm"],
        imperative_verbs=["build", "create", "implement"],
        constraint_indicators=["at most", "within", "no more than"],
        output_format_keywords=["json", "yaml", "csv"],
        reference_keywords=["the code above", "the api docs"],
        negation_keywords=["not", "never", "except", "unless"],
        domain_specific_keywords=["quantum", "fpga", "genomics"],
        agentic_task_keywords=["plan", "step", "tool", "execute"],
    )


async def test_dimension_collector_stamps_context_signals_into_proxy_context() -> None:
    """Hot-path assertion: ``get_context_signals`` returns the stamped record."""
    collector = DimensionCollector(_default_config())
    ctx = ProxyContext()

    await collector.process(ctx, _request("def hello(): class Foo: pass"))

    signals = get_context_signals(ctx)
    assert isinstance(signals, ContextSignals)
    assert len(signals.dimensions) == 15
    code_presence = next(d for d in signals.dimensions if d.name == "codePresence")
    assert isinstance(code_presence, DimensionScore)
    assert code_presence.score == 1.0


async def test_dimensions_are_emitted_in_canonical_order() -> None:
    """Order is a public contract for downstream estimators (e.g. weighted sums)."""
    collector = DimensionCollector(_default_config())
    ctx = ProxyContext()

    await collector.process(ctx, _request("Hello world."))

    signals = get_context_signals(ctx)
    assert signals is not None
    assert [d.name for d in signals.dimensions] == [
        "tokenCount",
        "codePresence",
        "reasoningMarkers",
        "technicalTerms",
        "creativeMarkers",
        "simpleIndicators",
        "imperativeVerbs",
        "constraintCount",
        "outputFormat",
        "referenceComplexity",
        "negationComplexity",
        "domainSpecificity",
        "multiStepPatterns",
        "questionComplexity",
        "agenticTask",
    ]


async def test_token_count_short_pushes_negative_score() -> None:
    """A bare ``hello`` should score short (chars/4 = 1 ≪ default short=50)."""
    collector = DimensionCollector(_default_config())
    ctx = ProxyContext()

    await collector.process(ctx, _request("hello"))

    signals = get_context_signals(ctx)
    assert signals is not None
    token_dim = next(d for d in signals.dimensions if d.name == "tokenCount")
    assert token_dim.score == -1.0


async def test_simple_indicators_pull_negative_for_chitchat() -> None:
    collector = DimensionCollector(_default_config())
    ctx = ProxyContext()

    await collector.process(ctx, _request("hello, what is the meaning of life?"))

    signals = get_context_signals(ctx)
    assert signals is not None
    simple_dim = next(d for d in signals.dimensions if d.name == "simpleIndicators")
    assert simple_dim.score == -1.0


async def test_agentic_score_scalar_tracks_keyword_count() -> None:
    collector = DimensionCollector(_default_config())
    ctx = ProxyContext()

    await collector.process(
        ctx,
        _request("Plan the steps, pick a tool, then execute each step in order."),
    )

    signals = get_context_signals(ctx)
    assert signals is not None
    # 4+ agentic keywords → both the dimension and the scalar saturate at 1.0.
    assert signals.agentic_score == 1.0
    agentic_dim = next(d for d in signals.dimensions if d.name == "agenticTask")
    assert agentic_dim.score == 1.0


async def test_multi_step_patterns_detect_first_then_chain() -> None:
    collector = DimensionCollector(_default_config())
    ctx = ProxyContext()

    await collector.process(ctx, _request("first do x then do y"))

    signals = get_context_signals(ctx)
    assert signals is not None
    multi = next(d for d in signals.dimensions if d.name == "multiStepPatterns")
    assert multi.score == 0.5


async def test_question_complexity_fires_above_three_questions() -> None:
    collector = DimensionCollector(_default_config())
    ctx = ProxyContext()

    await collector.process(ctx, _request("A? B? C? D? E?"))

    signals = get_context_signals(ctx)
    assert signals is not None
    questions = next(d for d in signals.dimensions if d.name == "questionComplexity")
    assert questions.score == 0.5


async def test_collector_without_keywords_uses_default_empty_config() -> None:
    """Constructor without args should still run (empty keyword sets, defaults)."""
    collector = DimensionCollector()
    ctx = ProxyContext()

    await collector.process(ctx, _request("just some text"))

    signals = get_context_signals(ctx)
    assert signals is not None
    assert len(signals.dimensions) == 15
    # With no keywords configured, only the token-count and multi-step
    # scorers can fire; everything else is 0.
    non_zero = {d.name: d.score for d in signals.dimensions if d.score != 0.0}
    assert set(non_zero.keys()).issubset({"tokenCount", "multiStepPatterns", "questionComplexity"})


async def test_get_context_signals_returns_none_when_not_stamped() -> None:
    """Reader must not fabricate a record when no collector has run."""
    ctx = ProxyContext()
    assert get_context_signals(ctx) is None
