# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for :class:`LLMBackendTuning`, :class:`ReasoningEffort`,
and :data:`OPENAI_UNSUPPORTED_REASONING_EFFORTS`."""

from __future__ import annotations

import dataclasses

import pytest

from switchyard.lib.backends.llm_backend_tuning import (
    OPENAI_UNSUPPORTED_REASONING_EFFORTS,
    LLMBackendTuning,
    ReasoningEffort,
)

# ---------------------------------------------------------------------------
# ReasoningEffort enum
# ---------------------------------------------------------------------------


class TestReasoningEffort:
    @pytest.mark.parametrize(
        "member,value",
        [
            (ReasoningEffort.DISABLED, "disabled"),
            (ReasoningEffort.LOW, "low"),
            (ReasoningEffort.MEDIUM, "medium"),
            (ReasoningEffort.HIGH, "high"),
            (ReasoningEffort.XHIGH, "xhigh"),
            (ReasoningEffort.MAX, "max"),
        ],
    )
    def test_value_strings(self, member: ReasoningEffort, value: str):
        assert member.value == value

    def test_is_str_enum(self):
        assert isinstance(ReasoningEffort.HIGH, str)
        assert ReasoningEffort.HIGH == "high"

    @pytest.mark.parametrize(
        "value", ["disabled", "low", "medium", "high", "xhigh", "max"],
    )
    def test_constructible_from_string(self, value: str):
        assert ReasoningEffort(value).value == value

    def test_unknown_value_rejected(self):
        with pytest.raises(ValueError):
            ReasoningEffort("minimal")


# ---------------------------------------------------------------------------
# OPENAI_UNSUPPORTED_REASONING_EFFORTS
# ---------------------------------------------------------------------------


class TestOpenAIUnsupportedReasoningEfforts:
    """Contract: exactly XHIGH and MAX are flagged unsupported on the
    OpenAI-compat backend.  LOW / MEDIUM / HIGH must stay valid; DISABLED
    must stay valid."""

    def test_contains_xhigh(self):
        assert ReasoningEffort.XHIGH in OPENAI_UNSUPPORTED_REASONING_EFFORTS

    def test_contains_max(self):
        assert ReasoningEffort.MAX in OPENAI_UNSUPPORTED_REASONING_EFFORTS

    @pytest.mark.parametrize(
        "valid",
        [
            ReasoningEffort.DISABLED,
            ReasoningEffort.LOW,
            ReasoningEffort.MEDIUM,
            ReasoningEffort.HIGH,
        ],
    )
    def test_other_levels_are_supported(self, valid: ReasoningEffort):
        assert valid not in OPENAI_UNSUPPORTED_REASONING_EFFORTS


# ---------------------------------------------------------------------------
# LLMBackendTuning dataclass
# ---------------------------------------------------------------------------


class TestLLMBackendTuningDefaults:
    def test_empty_tuning_is_passthrough(self):
        t = LLMBackendTuning()
        assert t.max_output_tokens is None
        assert t.reasoning_effort is None

    def test_max_output_tokens_field(self):
        t = LLMBackendTuning(max_output_tokens=16000)
        assert t.max_output_tokens == 16000
        assert t.reasoning_effort is None

    def test_reasoning_effort_field(self):
        t = LLMBackendTuning(reasoning_effort=ReasoningEffort.HIGH)
        assert t.max_output_tokens is None
        assert t.reasoning_effort is ReasoningEffort.HIGH

    @pytest.mark.parametrize(
        "effort",
        list(ReasoningEffort),
    )
    def test_all_effort_levels_accepted_by_tuning(
        self, effort: ReasoningEffort,
    ):
        """The dataclass itself accepts every level.  Backend-specific
        rejection happens downstream (see OpenAILLMBackend)."""
        t = LLMBackendTuning(reasoning_effort=effort)
        assert t.reasoning_effort is effort

    def test_both_fields(self):
        t = LLMBackendTuning(
            max_output_tokens=32000,
            reasoning_effort=ReasoningEffort.MEDIUM,
        )
        assert t.max_output_tokens == 32000
        assert t.reasoning_effort is ReasoningEffort.MEDIUM


class TestLLMBackendTuningFrozenSemantics:
    def test_max_output_tokens_immutable(self):
        t = LLMBackendTuning()
        with pytest.raises(dataclasses.FrozenInstanceError):
            t.max_output_tokens = 1000  # type: ignore[misc]

    def test_reasoning_effort_immutable(self):
        t = LLMBackendTuning()
        with pytest.raises(dataclasses.FrozenInstanceError):
            t.reasoning_effort = ReasoningEffort.HIGH  # type: ignore[misc]

    def test_equality_by_fields(self):
        t1 = LLMBackendTuning(
            max_output_tokens=16000,
            reasoning_effort=ReasoningEffort.MEDIUM,
        )
        t2 = LLMBackendTuning(
            max_output_tokens=16000,
            reasoning_effort=ReasoningEffort.MEDIUM,
        )
        assert t1 == t2

    def test_inequality_on_field_difference(self):
        t1 = LLMBackendTuning(reasoning_effort=ReasoningEffort.LOW)
        t2 = LLMBackendTuning(reasoning_effort=ReasoningEffort.HIGH)
        assert t1 != t2
