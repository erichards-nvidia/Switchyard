"""Unit tests for ReasoningEffortPolicy enum and _apply_reasoning_effort_policy.

Tests verify that the strategy correctly strips, passes through, or
overrides the ``reasoning_effort`` parameter based on the configured
``ReasoningEffortPolicy`` for each model.
"""

import pytest

from nemo_switchyard.config.nemo_switchyard_routellm_strategy_config import (
    ModelConfig,
    ReasoningEffortPolicy,
)
from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
    NemoSwitchyardRouteLLMStrategy,
)

STRONG = "strong-model"
WEAK = "weak-model"


class _FakeStrategy:
    """Minimal stand-in that reuses only _apply_reasoning_effort_policy."""

    _apply_reasoning_effort_policy = NemoSwitchyardRouteLLMStrategy._apply_reasoning_effort_policy

    def __init__(self, model_configs: dict[str, ModelConfig]):
        self._model_configs = model_configs


def _make_fake(strong_policy: ReasoningEffortPolicy, weak_policy: ReasoningEffortPolicy):
    return _FakeStrategy({
        STRONG: ModelConfig(reasoning_effort_policy=strong_policy),
        WEAK: ModelConfig(reasoning_effort_policy=weak_policy),
    })


# ---------------------------------------------------------------------------
# STRIP policy
# ---------------------------------------------------------------------------


class TestStripPolicy:
    def test_strip_removes_reasoning_effort(self):
        strat = _make_fake(ReasoningEffortPolicy.STRIP, ReasoningEffortPolicy.STRIP)
        data = {"model": STRONG, "reasoning_effort": "high"}
        strat._apply_reasoning_effort_policy(data)
        assert "reasoning_effort" not in data

    def test_strip_noop_when_absent(self):
        strat = _make_fake(ReasoningEffortPolicy.STRIP, ReasoningEffortPolicy.STRIP)
        data = {"model": STRONG}
        strat._apply_reasoning_effort_policy(data)
        assert "reasoning_effort" not in data


# ---------------------------------------------------------------------------
# PASSTHROUGH policy
# ---------------------------------------------------------------------------


class TestPassthroughPolicy:
    def test_passthrough_keeps_value(self):
        strat = _make_fake(ReasoningEffortPolicy.PASSTHROUGH, ReasoningEffortPolicy.STRIP)
        data = {"model": STRONG, "reasoning_effort": "medium"}
        strat._apply_reasoning_effort_policy(data)
        assert data["reasoning_effort"] == "medium"

    def test_passthrough_noop_when_absent(self):
        strat = _make_fake(ReasoningEffortPolicy.PASSTHROUGH, ReasoningEffortPolicy.STRIP)
        data = {"model": STRONG}
        strat._apply_reasoning_effort_policy(data)
        assert "reasoning_effort" not in data


# ---------------------------------------------------------------------------
# FORCE_* policies
# ---------------------------------------------------------------------------


class TestForcePolicies:
    @pytest.mark.parametrize(
        "policy, expected_level",
        [
            (ReasoningEffortPolicy.FORCE_HIGH, "high"),
            (ReasoningEffortPolicy.FORCE_MEDIUM, "medium"),
            (ReasoningEffortPolicy.FORCE_LOW, "low"),
        ],
    )
    def test_force_overrides_existing_value(self, policy, expected_level):
        strat = _make_fake(policy, ReasoningEffortPolicy.STRIP)
        data = {"model": STRONG, "reasoning_effort": "something_else"}
        strat._apply_reasoning_effort_policy(data)
        assert data["reasoning_effort"] == expected_level

    @pytest.mark.parametrize(
        "policy, expected_level",
        [
            (ReasoningEffortPolicy.FORCE_HIGH, "high"),
            (ReasoningEffortPolicy.FORCE_MEDIUM, "medium"),
            (ReasoningEffortPolicy.FORCE_LOW, "low"),
        ],
    )
    def test_force_sets_value_when_absent(self, policy, expected_level):
        strat = _make_fake(policy, ReasoningEffortPolicy.STRIP)
        data = {"model": STRONG}
        strat._apply_reasoning_effort_policy(data)
        assert data["reasoning_effort"] == expected_level


# ---------------------------------------------------------------------------
# Per-model routing (strong vs weak get different policies)
# ---------------------------------------------------------------------------


class TestPerModelPolicy:
    def test_strong_passthrough_weak_strip(self):
        strat = _make_fake(ReasoningEffortPolicy.PASSTHROUGH, ReasoningEffortPolicy.STRIP)

        strong_data = {"model": STRONG, "reasoning_effort": "high"}
        strat._apply_reasoning_effort_policy(strong_data)
        assert strong_data["reasoning_effort"] == "high"

        weak_data = {"model": WEAK, "reasoning_effort": "high"}
        strat._apply_reasoning_effort_policy(weak_data)
        assert "reasoning_effort" not in weak_data

    def test_strong_passthrough_weak_force_low(self):
        strat = _make_fake(ReasoningEffortPolicy.PASSTHROUGH, ReasoningEffortPolicy.FORCE_LOW)

        strong_data = {"model": STRONG, "reasoning_effort": "high"}
        strat._apply_reasoning_effort_policy(strong_data)
        assert strong_data["reasoning_effort"] == "high"

        weak_data = {"model": WEAK, "reasoning_effort": "high"}
        strat._apply_reasoning_effort_policy(weak_data)
        assert weak_data["reasoning_effort"] == "low"


# ---------------------------------------------------------------------------
# Unknown model fallback (defaults to STRIP)
# ---------------------------------------------------------------------------


class TestUnknownModelFallback:
    def test_unknown_model_strips_reasoning(self):
        strat = _make_fake(ReasoningEffortPolicy.PASSTHROUGH, ReasoningEffortPolicy.PASSTHROUGH)
        data = {"model": "unknown-model", "reasoning_effort": "high"}
        strat._apply_reasoning_effort_policy(data)
        assert "reasoning_effort" not in data
