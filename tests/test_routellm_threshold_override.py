"""Unit tests for per-request routing threshold override via extra_body.

These tests mock the RouteLLM Controller to verify that
``switchyard_router_threshold`` in ``extra_body`` correctly overrides
the configured threshold for a single request and is stripped before
forwarding.
"""

from unittest.mock import MagicMock, patch

import pytest

STRONG = "strong-model"
WEAK = "weak-model"


@pytest.fixture()
def strategy():
    """Create a strategy with a mocked Controller (no network, no model download)."""
    with patch("routellm.controller.Controller") as MockController:
        from nemo_switchyard.config.nemo_switchyard_routellm_strategy_config import (
            NemoSwitchyardRouteLLMStrategyConfig,
        )
        from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
            NemoSwitchyardRouteLLMStrategy,
        )

        mock_ctrl = MagicMock()
        MockController.return_value = mock_ctrl
        mock_ctrl.api_base = "http://fake"
        mock_ctrl.api_key = "fake-key"

        mock_router = MagicMock()
        mock_ctrl.routers = {"bert": mock_router}

        config = NemoSwitchyardRouteLLMStrategyConfig(
            strong_model=STRONG,
            weak_model=WEAK,
            threshold=0.5,
            max_routing_tokens=0,
            enable_stats=False,
        )
        strat = NemoSwitchyardRouteLLMStrategy(config)
        strat._mock_ctrl = mock_ctrl
        strat._mock_router = mock_router
        return strat


# ---------------------------------------------------------------------------
# _pop_threshold_override
# ---------------------------------------------------------------------------


class TestPopThresholdOverride:
    """Unit tests for the static _pop_threshold_override helper."""

    def test_returns_valid_float(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": 0.3}}
        result = strategy._pop_threshold_override(data)
        assert result == 0.3

    def test_strips_field_from_extra_body(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": 0.3, "other": 1}}
        strategy._pop_threshold_override(data)
        assert "switchyard_router_threshold" not in data["extra_body"]
        assert data["extra_body"] == {"other": 1}

    def test_removes_empty_extra_body(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": 0.5}}
        strategy._pop_threshold_override(data)
        assert "extra_body" not in data

    def test_returns_none_when_absent(self, strategy):
        data = {"messages": []}
        assert strategy._pop_threshold_override(data) is None

    def test_returns_none_for_no_extra_body(self, strategy):
        data = {}
        assert strategy._pop_threshold_override(data) is None

    def test_returns_none_for_non_dict_extra_body(self, strategy):
        data = {"extra_body": "not-a-dict"}
        assert strategy._pop_threshold_override(data) is None

    def test_rejects_out_of_range_high(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": 1.5}}
        assert strategy._pop_threshold_override(data) is None

    def test_rejects_out_of_range_low(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": -0.1}}
        assert strategy._pop_threshold_override(data) is None

    def test_rejects_non_numeric(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": "abc"}}
        assert strategy._pop_threshold_override(data) is None

    def test_accepts_boundary_zero(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": 0.0}}
        assert strategy._pop_threshold_override(data) == 0.0

    def test_accepts_boundary_one(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": 1.0}}
        assert strategy._pop_threshold_override(data) == 1.0

    def test_accepts_integer_one(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": 1}}
        assert strategy._pop_threshold_override(data) == 1.0

    def test_accepts_integer_zero(self, strategy):
        data = {"extra_body": {"switchyard_router_threshold": 0}}
        assert strategy._pop_threshold_override(data) == 0.0


# ---------------------------------------------------------------------------
# Routing with threshold override
# ---------------------------------------------------------------------------


class TestRoutingWithThresholdOverride:
    """Verify that the threshold override propagates to the controller."""

    def test_override_zero_forces_strong(self, strategy):
        """threshold=0.0 → score >= 0.0 always → strong model."""
        strategy._mock_router.calculate_strong_win_rate.return_value = 0.8

        model, score = strategy._classify_and_route("Hello", threshold_override=0.0)

        strategy._mock_router.calculate_strong_win_rate.assert_called_once_with("Hello")
        assert model == STRONG
        assert score == 0.8

    def test_override_one_forces_weak(self, strategy):
        """threshold=1.0 → score < 1.0 for typical values → weak model."""
        strategy._mock_router.calculate_strong_win_rate.return_value = 0.8

        model, score = strategy._classify_and_route("Hello", threshold_override=1.0)

        strategy._mock_router.calculate_strong_win_rate.assert_called_once_with("Hello")
        assert model == WEAK
        assert score == 0.8

    def test_no_override_uses_config(self, strategy):
        """Without override, the config threshold (0.5) is used."""
        strategy._mock_router.calculate_strong_win_rate.return_value = 0.6

        model, score = strategy._classify_and_route("Hello")

        strategy._mock_router.calculate_strong_win_rate.assert_called_once_with("Hello")
        assert model == STRONG
        assert score == 0.6

    def test_route_model_passes_override(self, strategy):
        """_route_model should forward threshold_override."""
        strategy._mock_router.calculate_strong_win_rate.return_value = 0.3

        model, score = strategy._route_model(
            [{"role": "user", "content": "Hi"}],
            threshold_override=1.0,
        )

        assert model == WEAK
        strategy._mock_router.calculate_strong_win_rate.assert_called_once_with("Hi")

    def test_route_model_for_responses_passes_override(self, strategy):
        """_route_model_for_responses should forward threshold_override."""
        strategy._mock_router.calculate_strong_win_rate.return_value = 0.9

        model, score = strategy._route_model_for_responses(
            "Complex question", threshold_override=0.0,
        )

        assert model == STRONG
        strategy._mock_router.calculate_strong_win_rate.assert_called_once_with(
            "Complex question",
        )


# ---------------------------------------------------------------------------
# End-to-end: process() with extra_body override
# ---------------------------------------------------------------------------


class TestProcessThresholdOverride:
    """Verify that process/aprocess extract and strip the override."""

    def test_process_uses_override_and_strips(self, strategy):
        """process() should use the override threshold and strip extra_body."""
        strategy._mock_router.calculate_strong_win_rate.return_value = 0.8
        strategy._litellm_backend.completion = MagicMock(return_value=MagicMock())

        strategy.process(
            ctx=MagicMock(),
            data={
                "messages": [{"role": "user", "content": "Hello"}],
                "extra_body": {"switchyard_router_threshold": 0.0},
            },
        )

        strategy._mock_router.calculate_strong_win_rate.assert_called_once_with("Hello")

        call_kwargs = strategy._litellm_backend.completion.call_args[1]
        assert "extra_body" not in call_kwargs

    def test_process_preserves_other_extra_body_fields(self, strategy):
        """process() should keep other extra_body fields when stripping threshold."""
        strategy._mock_router.calculate_strong_win_rate.return_value = 0.3
        strategy._litellm_backend.completion = MagicMock(return_value=MagicMock())

        strategy.process(
            ctx=MagicMock(),
            data={
                "messages": [{"role": "user", "content": "Hi"}],
                "extra_body": {
                    "switchyard_router_threshold": 1.0,
                    "custom_field": "keep-me",
                },
            },
        )

        call_kwargs = strategy._litellm_backend.completion.call_args[1]
        assert call_kwargs.get("extra_body") == {"custom_field": "keep-me"}
