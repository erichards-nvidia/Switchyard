# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the rules-routing dimension scorers."""

from __future__ import annotations

import pytest

from switchyard.experimental.rules_routing.scorers import (
    score_agentic_task,
    score_code_presence,
    score_constraint_count,
    score_creative_markers,
    score_domain_specificity,
    score_imperative_verbs,
    score_keyword_match,
    score_multi_step_patterns,
    score_negation_complexity,
    score_output_format,
    score_question_complexity,
    score_reasoning_markers,
    score_reference_complexity,
    score_simple_indicators,
    score_technical_terms,
    score_token_count,
)

# -- score_token_count -------------------------------------------------


def test_token_count_short_returns_negative_one() -> None:
    s = score_token_count(20, short=50, long=500)
    assert s.name == "tokenCount"
    assert s.score == -1.0
    assert s.signal is not None and "short" in s.signal
    assert "20 tokens" in s.signal


def test_token_count_long_returns_positive_one() -> None:
    s = score_token_count(1000, short=50, long=500)
    assert s.score == 1.0
    assert s.signal is not None and "long" in s.signal
    assert "1000 tokens" in s.signal


def test_token_count_mid_range_is_neutral() -> None:
    s = score_token_count(200, short=50, long=500)
    assert s.score == 0.0
    assert s.signal is None


def test_token_count_boundary_short_inclusive() -> None:
    # ClawRouter uses ``< short`` so 50 itself is NOT short.
    assert score_token_count(50, short=50, long=500).score == 0.0
    assert score_token_count(49, short=50, long=500).score == -1.0


def test_token_count_boundary_long_inclusive() -> None:
    # ``> long`` so 500 itself is NOT long.
    assert score_token_count(500, short=50, long=500).score == 0.0
    assert score_token_count(501, short=50, long=500).score == 1.0


# -- score_keyword_match ---------------------------------------------


def test_keyword_match_no_hits_is_zero() -> None:
    s = score_keyword_match(
        "hello world",
        ["foo", "bar"],
        name="x",
        signal_label="x",
        low=1,
        high=2,
        score_low=0.5,
        score_high=1.0,
    )
    assert s.score == 0.0
    assert s.signal is None


def test_keyword_match_one_hit_is_low_score() -> None:
    s = score_keyword_match(
        "please refactor this function",
        ["function", "class"],
        name="codePresence",
        signal_label="code",
        low=1,
        high=2,
        score_low=0.5,
        score_high=1.0,
    )
    assert s.score == 0.5
    assert s.signal == "code (function)"


def test_keyword_match_high_threshold_is_high_score() -> None:
    s = score_keyword_match(
        "write a python function in a class with async support",
        ["function", "class", "async"],
        name="codePresence",
        signal_label="code",
        low=1,
        high=2,
        score_low=0.5,
        score_high=1.0,
    )
    assert s.score == 1.0
    # Up to 3 matched terms are listed in the signal.
    assert s.signal is not None and "code (" in s.signal
    for term in ("function", "class", "async"):
        assert term in s.signal


def test_keyword_match_signal_caps_at_three_terms() -> None:
    s = score_keyword_match(
        "function class async await let",
        ["function", "class", "async", "await", "let"],
        name="x",
        signal_label="x",
        low=1,
        high=2,
        score_low=0.5,
        score_high=1.0,
    )
    # All 5 keywords match but the signal only lists the first 3.
    assert s.signal is not None
    # 3 listed keywords joined by ", ", so 2 commas in the body.
    body = s.signal[len("x (") : -1]
    assert body.count(",") == 2


def test_keyword_match_is_substring_not_word() -> None:
    # ClawRouter uses ``text.includes(kw)`` — substring, not word boundary.
    # This is intentional: ``function`` matches ``functional`` etc. The
    # caller picks keyword shapes that minimise false positives.
    s = score_keyword_match(
        "functional programming",
        ["function"],
        name="x",
        signal_label="x",
        low=1,
        high=2,
        score_low=0.5,
        score_high=1.0,
    )
    assert s.score == 0.5


def test_keyword_match_assumes_lowercased_inputs() -> None:
    # Mixed case in EITHER side fails — caller is responsible for
    # lowercasing once. This is the contract that lets the collector
    # avoid per-keyword lowercasing on the hot path.
    s = score_keyword_match(
        "Write a Python Function",  # not lowercased
        ["function"],
        name="x",
        signal_label="x",
        low=1,
        high=2,
        score_low=0.5,
        score_high=1.0,
    )
    assert s.score == 0.0


# -- score_code_presence ---------------------------------------------


def test_code_presence_no_keywords_is_zero() -> None:
    s = score_code_presence("hello there", ["function", "class"])
    assert s.name == "codePresence"
    assert s.score == 0.0


def test_code_presence_one_keyword_is_half() -> None:
    s = score_code_presence("refactor this function please", ["function", "class"])
    assert s.score == 0.5
    assert s.signal == "code (function)"


def test_code_presence_two_keywords_is_one() -> None:
    s = score_code_presence(
        "write a class with a function inside",
        ["function", "class"],
    )
    assert s.score == 1.0


# -- score_reasoning_markers ---------------------------------------


def test_reasoning_markers_no_keywords_is_zero() -> None:
    s = score_reasoning_markers("what is the weather today", ["prove", "theorem"])
    assert s.name == "reasoningMarkers"
    assert s.score == 0.0


def test_reasoning_markers_one_keyword_is_seven_tenths() -> None:
    # ClawRouter sets ``score_low = 0.7`` so even one marker is a
    # strong signal — REASONING tasks need this gain to outweigh
    # ``codePresence`` and other code-heavy noise.
    s = score_reasoning_markers(
        "please derive a closed form for this recurrence",
        ["prove", "theorem", "derive"],
    )
    assert s.score == pytest.approx(0.7)


def test_reasoning_markers_two_keywords_is_one() -> None:
    s = score_reasoning_markers(
        "prove this theorem step by step",
        ["prove", "theorem", "step by step"],
    )
    assert s.score == 1.0


# -- score_technical_terms (low=2, high=4, 0.5 / 1.0) ----------


def test_technical_terms_below_low_threshold_is_zero() -> None:
    # Only 1 technical match (need 2 for low) → score 0.
    s = score_technical_terms(
        "let's discuss kubernetes basics",
        ["kubernetes", "distributed", "algorithm", "fpga"],
    )
    assert s.name == "technicalTerms"
    assert s.score == 0.0


def test_technical_terms_at_low_threshold() -> None:
    s = score_technical_terms(
        "kubernetes and distributed systems",
        ["kubernetes", "distributed", "algorithm", "fpga"],
    )
    assert s.score == pytest.approx(0.5)


def test_technical_terms_at_high_threshold() -> None:
    s = score_technical_terms(
        "kubernetes distributed algorithm and fpga",
        ["kubernetes", "distributed", "algorithm", "fpga"],
    )
    assert s.score == 1.0


# -- score_creative_markers (low=1, high=2, 0.5 / 0.7) --------


def test_creative_markers_one_keyword_low_score() -> None:
    s = score_creative_markers(
        "write me a poem about autumn",
        ["story", "poem", "brainstorm"],
    )
    assert s.score == pytest.approx(0.5)


def test_creative_markers_two_keywords_high_score() -> None:
    s = score_creative_markers(
        "write a story and brainstorm ideas",
        ["story", "poem", "brainstorm"],
    )
    assert s.score == pytest.approx(0.7)


# -- score_simple_indicators (always negative) ----------------


def test_simple_indicators_one_keyword_is_negative_one() -> None:
    s = score_simple_indicators(
        "what is the capital of france",
        ["what is", "hello", "define"],
    )
    assert s.name == "simpleIndicators"
    assert s.score == -1.0


def test_simple_indicators_two_keywords_still_negative_one() -> None:
    # ClawRouter caps both ``score_low`` and ``score_high`` at -1.0;
    # the dimension is binary in practice.
    s = score_simple_indicators(
        "hello, please define recursion",
        ["hello", "define"],
    )
    assert s.score == -1.0


# -- score_imperative_verbs (low=1, high=2, 0.3 / 0.5) --------


def test_imperative_verbs_one_match() -> None:
    s = score_imperative_verbs(
        "please build a calculator",
        ["build", "create", "implement"],
    )
    assert s.score == pytest.approx(0.3)


def test_imperative_verbs_two_matches() -> None:
    s = score_imperative_verbs(
        "build and implement a queue",
        ["build", "create", "implement"],
    )
    assert s.score == pytest.approx(0.5)


# -- score_constraint_count (low=1, high=3, 0.3 / 0.7) --------


def test_constraint_count_one_match() -> None:
    s = score_constraint_count(
        "solve this in o(n log n)",
        ["o(", "at most", "within", "no more than"],
    )
    assert s.score == pytest.approx(0.3)


def test_constraint_count_three_matches_high() -> None:
    s = score_constraint_count(
        "solve in o( log n) within 5 seconds with at most 100 nodes",
        ["o(", "at most", "within"],
    )
    assert s.score == pytest.approx(0.7)


# -- score_output_format (low=1, high=2, 0.4 / 0.7) -----------


def test_output_format_one_match() -> None:
    s = score_output_format(
        "return the result as json",
        ["json", "yaml", "csv", "table"],
    )
    assert s.score == pytest.approx(0.4)


def test_output_format_two_matches() -> None:
    s = score_output_format(
        "give me the data as a json or csv",
        ["json", "yaml", "csv", "table"],
    )
    assert s.score == pytest.approx(0.7)


# -- score_reference_complexity (low=1, high=2, 0.3 / 0.5) ----


def test_reference_complexity_one_match() -> None:
    s = score_reference_complexity(
        "modify the code above",
        ["the code above", "the api docs"],
    )
    assert s.score == pytest.approx(0.3)


def test_reference_complexity_two_matches() -> None:
    s = score_reference_complexity(
        "based on the code above and the api docs",
        ["the code above", "the api docs"],
    )
    assert s.score == pytest.approx(0.5)


# -- score_negation_complexity (low=2, high=3, 0.3 / 0.5) -----


def test_negation_complexity_one_match_is_zero() -> None:
    # Single negation is below the low threshold of 2 → score 0.
    s = score_negation_complexity(
        "do not use loops",
        ["not", "never", "except", "unless"],
    )
    assert s.score == 0.0


def test_negation_complexity_two_matches() -> None:
    s = score_negation_complexity(
        "not allowed and never use recursion",
        ["not", "never", "except", "unless"],
    )
    assert s.score == pytest.approx(0.3)


def test_negation_complexity_three_matches() -> None:
    s = score_negation_complexity(
        "not, never, unless, except for fibonacci",
        ["not", "never", "except", "unless"],
    )
    assert s.score == pytest.approx(0.5)


# -- score_domain_specificity (low=1, high=2, 0.5 / 0.8) ------


def test_domain_specificity_one_match() -> None:
    s = score_domain_specificity(
        "implement a quantum sort",
        ["quantum", "fpga", "genomics"],
    )
    assert s.score == pytest.approx(0.5)


def test_domain_specificity_two_matches() -> None:
    s = score_domain_specificity(
        "run fpga inference for genomics workloads",
        ["quantum", "fpga", "genomics"],
    )
    assert s.score == pytest.approx(0.8)


# -- score_multi_step_patterns (regex, 0.5 / 0) ---------------


def test_multi_step_first_then() -> None:
    s = score_multi_step_patterns("first parse the input then write the output")
    assert s.name == "multiStepPatterns"
    assert s.score == 0.5
    assert s.signal == "multi-step"


def test_multi_step_numbered_list() -> None:
    s = score_multi_step_patterns("here's the plan: 1. install. 2. configure.")
    assert s.score == 0.5


def test_multi_step_step_n() -> None:
    s = score_multi_step_patterns("step 1 fetch, step 2 transform")
    assert s.score == 0.5


def test_multi_step_no_pattern_is_zero() -> None:
    s = score_multi_step_patterns("just say hi")
    assert s.score == 0.0
    assert s.signal is None


# -- score_question_complexity (count, 0.5 / 0) ---------------


def test_question_complexity_three_or_fewer_is_zero() -> None:
    s = score_question_complexity("what? when? where?")
    assert s.name == "questionComplexity"
    assert s.score == 0.0


def test_question_complexity_more_than_three_fires() -> None:
    s = score_question_complexity("who? what? when? where? why?")
    assert s.score == 0.5
    assert s.signal is not None and "5 questions" in s.signal


# -- score_agentic_task (tiered, returns dim + extra score) ---


def test_agentic_task_no_matches() -> None:
    dim, agentic = score_agentic_task(
        "what is the weather",
        ["edit", "deploy", "fix", "debug"],
    )
    assert dim.score == 0.0
    assert agentic == 0.0
    assert dim.signal is None


def test_agentic_task_one_match_is_light() -> None:
    dim, agentic = score_agentic_task(
        "fix this bug",
        ["edit", "deploy", "fix", "debug"],
    )
    assert dim.score == pytest.approx(0.2)
    assert agentic == pytest.approx(0.2)
    assert dim.signal is not None and "agentic-light" in dim.signal


def test_agentic_task_three_matches_is_moderate() -> None:
    dim, agentic = score_agentic_task(
        "edit then deploy then fix the bug",
        ["edit", "deploy", "fix", "debug"],
    )
    assert dim.score == pytest.approx(0.6)
    assert agentic == pytest.approx(0.6)


def test_agentic_task_four_matches_is_full() -> None:
    dim, agentic = score_agentic_task(
        "edit, deploy, fix, and debug the pipeline",
        ["edit", "deploy", "fix", "debug"],
    )
    assert dim.score == 1.0
    assert agentic == 1.0
    # Signal lists only the first 3 matched keywords.
    assert dim.signal is not None
    listed = dim.signal[dim.signal.index("(") + 1 : -1].split(", ")
    assert len(listed) == 3
