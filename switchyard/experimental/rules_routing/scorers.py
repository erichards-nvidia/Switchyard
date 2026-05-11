# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dimension scorers — pure functions that turn a request into a score.

Direct port of the scorer functions in ``ClawRouter/src/router/rules.ts``
(MIT). Each scorer is a pure function of (lower-cased text, optional
lower-cased keyword list, scorer-specific knobs) → :class:`DimensionScore`.

Keeping scorers as pure functions (no classes, no shared state) lets the
DimensionCollector swap a Python implementation for an Aho-Corasick-backed
one without touching callers — that's the cheap mitigation arm of the
GIL-exposure plan recorded on SWITCH-369.

All 15 dimensions from ClawRouter's ``classifyByRules`` are exported.
The blog post claims 14; the actual code has 15 including
``negationComplexity``. The default weights in ``ScoringConfig`` ship
all 15 weights to match upstream.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from switchyard.experimental.rules_routing.config import DimensionScore

# Multi-step intent — patterns mirror ``scoreMultiStep`` in rules.ts.
# Inputs are already lower-cased by the caller, so no re.IGNORECASE.
_MULTI_STEP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"first.*then"),
    re.compile(r"step \d"),
    re.compile(r"\d\.\s"),
)


def score_token_count(
    estimated_tokens: int,
    *,
    short: int,
    long: int,
) -> DimensionScore:
    """Score the ``tokenCount`` dimension.

    Below ``short`` → ``-1.0`` (looks SIMPLE). Above ``long`` → ``+1.0``
    (looks COMPLEX). Otherwise ``0.0``. Mirrors ``scoreTokenCount`` in
    ``rules.ts`` verbatim.
    """
    if estimated_tokens < short:
        return DimensionScore(
            name="tokenCount",
            score=-1.0,
            signal=f"short ({estimated_tokens} tokens)",
        )
    if estimated_tokens > long:
        return DimensionScore(
            name="tokenCount",
            score=1.0,
            signal=f"long ({estimated_tokens} tokens)",
        )
    return DimensionScore(name="tokenCount", score=0.0, signal=None)


def score_keyword_match(
    lower_text: str,
    lower_keywords: Sequence[str],
    *,
    name: str,
    signal_label: str,
    low: int,
    high: int,
    score_low: float,
    score_high: float,
) -> DimensionScore:
    """Generic keyword-match scorer used by most dimensions.

    Counts how many of ``lower_keywords`` appear as substrings in
    ``lower_text``. Returns ``score_high`` once the count reaches
    ``high``, ``score_low`` once it reaches ``low``, else ``0``. Mirrors
    ``scoreKeywordMatch`` in ``rules.ts``.

    Both inputs MUST already be lower-cased. The DimensionCollector
    lower-cases the prompt once per request and the keywords once at
    config load.
    """
    matches = [kw for kw in lower_keywords if kw in lower_text]

    if len(matches) >= high:
        return DimensionScore(
            name=name,
            score=score_high,
            signal=f"{signal_label} ({', '.join(matches[:3])})",
        )
    if len(matches) >= low:
        return DimensionScore(
            name=name,
            score=score_low,
            signal=f"{signal_label} ({', '.join(matches[:3])})",
        )
    return DimensionScore(name=name, score=0.0, signal=None)


def score_code_presence(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``codePresence``: how code-shaped does the prompt look?

    Thresholds (low=1, high=2), scores (0.5 / 1.0).
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="codePresence",
        signal_label="code",
        low=1,
        high=2,
        score_low=0.5,
        score_high=1.0,
    )


def score_reasoning_markers(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``reasoningMarkers``: how proof / chain-of-thought shaped?

    Thresholds (low=1, high=2), scores (0.7 / 1.0). ``score_low`` of
    0.7 is deliberately high — one reasoning marker is a strong signal.
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="reasoningMarkers",
        signal_label="reasoning",
        low=1,
        high=2,
        score_low=0.7,
        score_high=1.0,
    )


def score_technical_terms(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``technicalTerms`` (kubernetes, distributed, algorithm, …).

    Thresholds (low=2, high=4), scores (0.5 / 1.0) — needs more
    matches than other keyword dimensions because technical jargon is
    noisier and a single hit means less.
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="technicalTerms",
        signal_label="technical",
        low=2,
        high=4,
        score_low=0.5,
        score_high=1.0,
    )


def score_creative_markers(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``creativeMarkers`` (story, poem, brainstorm, …).

    Thresholds (low=1, high=2), scores (0.5 / 0.7) — capped below the
    code / reasoning ceilings because creative requests aren't always
    complex.
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="creativeMarkers",
        signal_label="creative",
        low=1,
        high=2,
        score_low=0.5,
        score_high=0.7,
    )


def score_simple_indicators(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``simpleIndicators`` (what is, hello, define, …).

    ALWAYS negative: matches push the request toward SIMPLE rather
    than away from any other tier. Scores (-1.0 / -1.0).
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="simpleIndicators",
        signal_label="simple",
        low=1,
        high=2,
        score_low=-1.0,
        score_high=-1.0,
    )


def score_imperative_verbs(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``imperativeVerbs`` (build, create, implement, …).

    Thresholds (low=1, high=2), scores (0.3 / 0.5) — mild signal;
    imperative verbs are common across all tiers so weights are low.
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="imperativeVerbs",
        signal_label="imperative",
        low=1,
        high=2,
        score_low=0.3,
        score_high=0.5,
    )


def score_constraint_count(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``constraintCount`` (at most, within, O(), …).

    Thresholds (low=1, high=3), scores (0.3 / 0.7) — high score
    requires multiple constraints; prompts with many constraints tend
    to be COMPLEX/REASONING-tier algorithmic work.
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="constraintCount",
        signal_label="constraints",
        low=1,
        high=3,
        score_low=0.3,
        score_high=0.7,
    )


def score_output_format(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``outputFormat`` (json, yaml, table, csv, …).

    Thresholds (low=1, high=2), scores (0.4 / 0.7) — structured output
    correlates with structured tasks (parsing, transformation) which
    skew MEDIUM/COMPLEX.
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="outputFormat",
        signal_label="format",
        low=1,
        high=2,
        score_low=0.4,
        score_high=0.7,
    )


def score_reference_complexity(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``referenceComplexity`` ("the code above", "the API docs", …).

    Thresholds (low=1, high=2), scores (0.3 / 0.5) — mild signal that
    the request depends on multi-turn context.
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="referenceComplexity",
        signal_label="references",
        low=1,
        high=2,
        score_low=0.3,
        score_high=0.5,
    )


def score_negation_complexity(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``negationComplexity`` (not, never, except, unless, …).

    Thresholds (low=2, high=3), scores (0.3 / 0.5) — needs multiple
    negations to fire; many real prompts contain at least one negation
    so a single hit doesn't move the needle.
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="negationComplexity",
        signal_label="negation",
        low=2,
        high=3,
        score_low=0.3,
        score_high=0.5,
    )


def score_domain_specificity(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> DimensionScore:
    """Score ``domainSpecificity`` (quantum, FPGA, genomics, …).

    Thresholds (low=1, high=2), scores (0.5 / 0.8) — even one
    domain-specific term is a strong signal that the request needs a
    capable model.
    """
    return score_keyword_match(
        lower_text,
        lower_keywords,
        name="domainSpecificity",
        signal_label="domain-specific",
        low=1,
        high=2,
        score_low=0.5,
        score_high=0.8,
    )


def score_multi_step_patterns(lower_text: str) -> DimensionScore:
    """Score ``multiStepPatterns`` (``first…then``, ``step N``, numbered lists).

    Regex match against three patterns. Any hit → score 0.5; no hit →
    score 0.0. Mirrors ``scoreMultiStep`` in ``rules.ts``. Patterns are
    pre-compiled at module load so per-request cost is just the
    ``re.search`` calls.
    """
    if any(p.search(lower_text) for p in _MULTI_STEP_PATTERNS):
        return DimensionScore(
            name="multiStepPatterns",
            score=0.5,
            signal="multi-step",
        )
    return DimensionScore(name="multiStepPatterns", score=0.0, signal=None)


def score_question_complexity(prompt: str) -> DimensionScore:
    """Score ``questionComplexity`` — count of ``?`` characters.

    >3 questions → score 0.5 (compound multi-part request); else 0.0.
    Mirrors ``scoreQuestionComplexity`` in ``rules.ts``. Caller passes
    the raw prompt; case doesn't matter for ``?``.
    """
    count = prompt.count("?")
    if count > 3:
        return DimensionScore(
            name="questionComplexity",
            score=0.5,
            signal=f"{count} questions",
        )
    return DimensionScore(name="questionComplexity", score=0.0, signal=None)


def score_agentic_task(
    lower_text: str,
    lower_keywords: Sequence[str],
) -> tuple[DimensionScore, float]:
    """Score the agentic-task dimension AND emit a separate ``agentic_score``.

    Unlike other scorers this returns ``(DimensionScore, agentic_score)``:
    the dimension feeds the weighted-sum classifier; the
    ``agentic_score`` is a separate control-flow signal the strategy
    uses to switch profile (auto → agentic) when ``>= 0.5``. Mirrors
    ``scoreAgenticTask`` in ``rules.ts``:

    * ≥ 4 matches → score 1.0, agentic_score 1.0
    * 3 matches   → score 0.6, agentic_score 0.6
    * 1-2 matches → score 0.2, agentic_score 0.2
    * 0 matches   → score 0.0, agentic_score 0.0
    """
    matches = [kw for kw in lower_keywords if kw in lower_text]
    count = len(matches)
    head = ", ".join(matches[:3])

    if count >= 4:
        return (
            DimensionScore(
                name="agenticTask",
                score=1.0,
                signal=f"agentic ({head})",
            ),
            1.0,
        )
    if count >= 3:
        return (
            DimensionScore(
                name="agenticTask",
                score=0.6,
                signal=f"agentic ({head})",
            ),
            0.6,
        )
    if count >= 1:
        return (
            DimensionScore(
                name="agenticTask",
                score=0.2,
                signal=f"agentic-light ({head})",
            ),
            0.2,
        )
    return (
        DimensionScore(name="agenticTask", score=0.0, signal=None),
        0.0,
    )
