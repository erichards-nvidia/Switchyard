"""Tests for :mod:`nemo_switchyard.core.cost_estimator`.

Covers the three-bucket pricing introduced for V2 (base + cached +
cache-write) with particular attention to Anthropic's 1.25× cache-
write premium — the accuracy gap V1's estimator leaves on the
table.  Backward compatibility with the old two-bucket callers is
checked by omitting ``cache_creation_tokens`` and asserting the
numbers match what the pre-upgrade code would have produced.
"""

from __future__ import annotations

import pytest

from nemo_switchyard.core.cost_estimator import (
    MODEL_PRICING,
    ModelPriceData,
    estimate_cost,
    estimate_model_cost,
    format_cost_report,
)

# ---------------------------------------------------------------------------
# estimate_model_cost — unit tests for the three-bucket math
# ---------------------------------------------------------------------------


class TestEstimateModelCostOpenAI:
    """OpenAI models have no cache-write premium; cache_write = input."""

    def test_plain_input_only(self) -> None:
        # 1000 input @ $1.75/M + 500 output @ $14/M
        # = 0.00175 + 0.007 = 0.00875
        r = estimate_model_cost("openai/openai/gpt-5.2", 1000, 500)
        assert r["base_input_cost"] == pytest.approx(0.00175, rel=1e-4)
        assert r["cached_input_cost"] == 0.0
        assert r["cache_write_cost"] == 0.0
        assert r["input_cost"] == pytest.approx(0.00175, rel=1e-4)
        assert r["output_cost"] == pytest.approx(0.007, rel=1e-4)
        assert r["total_cost"] == pytest.approx(0.00875, rel=1e-4)

    def test_with_cache_read_discount(self) -> None:
        # 1000 prompt = 700 base + 300 cached
        # base: 700 * 1.75/M = 0.001225
        # cached: 300 * 0.175/M = 0.0000525 (rounds to 0.000053 at 6dp)
        # output: 500 * 14/M = 0.007
        r = estimate_model_cost(
            "openai/openai/gpt-5.2",
            prompt_tokens=1000,
            completion_tokens=500,
            cached_tokens=300,
        )
        assert r["base_input_cost"] == pytest.approx(0.001225, rel=1e-4)
        # Absolute tolerance — 6-decimal rounding flips the last digit
        # for values under 1e-4 (Python banker's rounding).
        assert r["cached_input_cost"] == pytest.approx(0.0000525, abs=1e-6)
        # OpenAI has no write premium; cache_creation_tokens=0 anyway.
        assert r["cache_write_cost"] == 0.0


class TestEstimateModelCostAnthropic:
    """Three-bucket Anthropic math — the accuracy fix.

    Claude Opus 4.7 pricing (from
    ``docs.anthropic.com/en/docs/about-claude/pricing``):
    base $5/MTok, cache write (5m TTL) $6.25/MTok,
    cache read $0.50/MTok, output $25/MTok.
    """

    def test_all_three_input_buckets_priced_separately(self) -> None:
        # Scenario: 1000 total input = 500 base + 200 writes + 300 reads.
        # Under V1's two-bucket math (base + cached only):
        #   base     = (1000 - 300) * 5/M = 700 * 5/M = 0.0035
        #   cached   = 300 * 0.5/M = 0.00015
        #   TOTAL_V1 = 0.00365
        # Correct three-bucket math (what this module does):
        #   base     = 500 * 5/M = 0.0025
        #   write    = 200 * 6.25/M = 0.00125
        #   read     = 300 * 0.5/M = 0.00015
        #   TOTAL_V2 = 0.0039
        # Delta: 0.0039 - 0.00365 = $0.00025 per request *missed* by V1.
        # Output: 500 * 25/M = 0.0125
        r = estimate_model_cost(
            "claude-opus-4-7",
            prompt_tokens=1000,
            completion_tokens=500,
            cached_tokens=300,
            cache_creation_tokens=200,
        )
        assert r["base_input_cost"] == pytest.approx(0.0025, abs=1e-6)
        assert r["cache_write_cost"] == pytest.approx(0.00125, abs=1e-6)
        assert r["cached_input_cost"] == pytest.approx(0.00015, abs=1e-6)
        assert r["input_cost"] == pytest.approx(0.0039, abs=1e-6)
        assert r["output_cost"] == pytest.approx(0.0125, abs=1e-6)
        assert r["total_cost"] == pytest.approx(0.0164, abs=1e-6)

    def test_cache_write_premium_vs_ignored(self) -> None:
        """Ignoring ``cache_creation_tokens`` undercounts cost.

        Feeding the same totals as two-bucket vs three-bucket input
        shows the V1 gap directly: the missing $0.00025 is the 25%
        premium on the 200 cache-write tokens.
        """
        three_bucket = estimate_model_cost(
            "claude-opus-4-7",
            prompt_tokens=1000,
            completion_tokens=500,
            cached_tokens=300,
            cache_creation_tokens=200,
        )
        # Pretend V1 behaviour: cache_creation folds into "base"
        # because V1 never read the Anthropic cache_creation field.
        v1_style = estimate_model_cost(
            "claude-opus-4-7",
            prompt_tokens=1000,
            completion_tokens=500,
            cached_tokens=300,
        )
        # V1 under-counted by the 25% premium on the 200 write tokens:
        # delta = 200 * (6.25 - 5) / 1e6 = 200 * 1.25 / 1e6 = 0.00025
        assert three_bucket["total_cost"] - v1_style["total_cost"] == pytest.approx(
            0.00025, abs=1e-6,
        )

    def test_sonnet_pricing(self) -> None:
        # Claude Sonnet 4.6: base $3, write $3.75, read $0.30, output $15.
        r = estimate_model_cost(
            "claude-sonnet-4-6",
            prompt_tokens=1000,
            completion_tokens=500,
            cached_tokens=200,
            cache_creation_tokens=100,
        )
        # base = (1000 - 200 - 100) * 3 / 1e6 = 700 * 3e-6 = 0.0021
        # write = 100 * 3.75 / 1e6 = 0.000375
        # read = 200 * 0.30 / 1e6 = 0.00006
        # output = 500 * 15 / 1e6 = 0.0075
        assert r["base_input_cost"] == pytest.approx(0.0021, abs=1e-6)
        assert r["cache_write_cost"] == pytest.approx(0.000375, abs=1e-6)
        assert r["cached_input_cost"] == pytest.approx(0.00006, abs=1e-6)
        assert r["output_cost"] == pytest.approx(0.0075, abs=1e-6)

    def test_unknown_model_returns_zero_costs(self) -> None:
        r = estimate_model_cost("made-up-model-id", 1000, 500, 300, 200)
        assert r["total_cost"] == 0.0
        assert r["input_cost"] == 0.0
        assert r["output_cost"] == 0.0


class TestEstimateModelCostEdgeCases:
    def test_cached_plus_creation_exceeds_prompt_clamped_to_zero_base(self) -> None:
        """Provider bug: cached + creation > prompt.  Base clamps to 0."""
        r = estimate_model_cost(
            "claude-opus-4-7",
            prompt_tokens=500,
            completion_tokens=100,
            cached_tokens=400,
            cache_creation_tokens=200,  # 400+200 = 600 > 500
        )
        # Base should be max(500 - 400 - 200, 0) = 0, not negative.
        assert r["base_input_cost"] == 0.0
        assert r["cached_input_cost"] > 0
        assert r["cache_write_cost"] > 0

    def test_cache_write_defaults_to_zero_when_omitted(self) -> None:
        """Custom ``ModelPriceData`` without ``cache_write`` bills no premium.

        The dataclass default is ``cache_write=0.0``, so callers who
        forget the field get no cache-write cost at all — the
        previous stringly-typed fallback (silently reuse the input
        price) is gone.  Explicit ``cache_write=<input>`` is the
        correct way to match OpenAI-style "no premium" pricing.
        """
        custom = {
            "my-model": ModelPriceData(input=10.0, output=20.0, cached=1.0),
        }
        r = estimate_model_cost(
            "my-model",
            prompt_tokens=1000,
            completion_tokens=500,
            cache_creation_tokens=100,
            pricing=custom,
        )
        assert r["cache_write_cost"] == 0.0

    def test_cache_write_matches_input_when_explicit(self) -> None:
        """OpenAI-style 'no premium' pricing — set ``cache_write=input``."""
        custom = {
            "my-model": ModelPriceData(
                input=10.0, output=20.0, cached=1.0, cache_write=10.0,
            ),
        }
        r = estimate_model_cost(
            "my-model",
            prompt_tokens=1000,
            completion_tokens=500,
            cache_creation_tokens=100,
            pricing=custom,
        )
        # 100 * 10 / 1e6 = 0.001
        assert r["cache_write_cost"] == pytest.approx(0.001, abs=1e-6)


# ---------------------------------------------------------------------------
# estimate_cost — aggregation over a V2 ``models`` dict
# ---------------------------------------------------------------------------


class TestEstimateCost:
    def test_consumes_v2_models_shape_end_to_end(self) -> None:
        """The ``models`` dict from /v1/routing/stats feeds estimate_cost directly."""
        stats_models = {
            "claude-opus-4-7": {
                "tier": "strong",
                "calls": 1,
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "cached_tokens": 300,
                "cache_creation_tokens": 200,
            },
            "openai/openai/gpt-5.2": {
                "tier": "weak",
                "calls": 1,
                "prompt_tokens": 500,
                "completion_tokens": 100,
                "cached_tokens": 100,
                # cache_creation_tokens omitted — defaults to 0.
            },
        }
        result = estimate_cost(stats_models)
        # Claude Opus (verified in the model-cost test).
        assert result["models"]["claude-opus-4-7"]["total_cost"] == pytest.approx(
            0.0164, abs=1e-6,
        )
        # GPT-5.2: base=400*1.75/M=0.0007, cached=100*0.175/M=0.0000175,
        #          output=100*14/M=0.0014; total=0.0021175 (rounded to 6dp ≈ 0.002118)
        assert result["models"]["openai/openai/gpt-5.2"]["total_cost"] == pytest.approx(
            0.0021175, abs=1e-5,
        )
        assert result["total_cost"] == pytest.approx(0.0185175, abs=1e-5)

    def test_missing_cache_creation_tokens_backward_compatible(self) -> None:
        """Old callers that don't report cache_creation_tokens still work."""
        stats_models = {
            "openai/openai/gpt-5.2": {
                "prompt_tokens": 500,
                "completion_tokens": 100,
                "cached_tokens": 100,
            },
        }
        # Should not raise; cache_creation treated as 0.
        result = estimate_cost(stats_models)
        assert result["models"]["openai/openai/gpt-5.2"]["cache_write_cost"] == 0.0


# ---------------------------------------------------------------------------
# format_cost_report — human-readable rendering
# ---------------------------------------------------------------------------


class TestFormatCostReport:
    def test_includes_cache_buckets_when_present(self) -> None:
        stats = {
            "total_requests": 1,
            "total_tokens": {"prompt": 1000, "completion": 500, "total": 1500,
                             "reasoning": 0, "cached": 300, "cache_creation": 200},
            "models": {
                "claude-opus-4-7": {
                    "tier": "strong", "calls": 1,
                    "prompt_tokens": 1000, "completion_tokens": 500,
                    "total_tokens": 1500, "token_pct": 100.0,
                    "reasoning_tokens": 0, "cached_tokens": 300,
                    "cache_creation_tokens": 200,
                },
            },
        }
        report = format_cost_report(stats)
        assert "claude-opus-4-7" in report
        assert "cache-write" in report
        assert "cache-read" in report
        assert "TOTAL COST" in report

    def test_omits_cache_breakdown_on_plain_traffic(self) -> None:
        stats = {
            "total_requests": 1,
            "total_tokens": {"prompt": 1000, "completion": 500, "total": 1500,
                             "reasoning": 0, "cached": 0, "cache_creation": 0},
            "models": {
                "openai/openai/gpt-5.2": {
                    "tier": "weak", "calls": 1,
                    "prompt_tokens": 1000, "completion_tokens": 500,
                    "total_tokens": 1500, "token_pct": 100.0,
                    "reasoning_tokens": 0, "cached_tokens": 0,
                    "cache_creation_tokens": 0,
                },
            },
        }
        report = format_cost_report(stats)
        # No cache-related verbiage when neither bucket is active.
        assert "cache-write" not in report
        assert "cache-read" not in report


# ---------------------------------------------------------------------------
# MODEL_PRICING sanity checks
# ---------------------------------------------------------------------------


class TestModelPricingTable:
    @pytest.mark.parametrize("model", [
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "aws/anthropic/bedrock-claude-opus-4-7",
        "aws/anthropic/bedrock-claude-sonnet-4-6",
    ])
    def test_anthropic_entries_have_cache_write_premium(self, model: str) -> None:
        """Anthropic entries must have cache_write > input (1.25x rule)."""
        prices = MODEL_PRICING[model]
        assert prices.cache_write > prices.input, model
        # And cached should be a significant discount from input.
        assert prices.cached < prices.input * 0.2, model

    @pytest.mark.parametrize("model", [
        "openai/openai/gpt-5.2",
        "nvidia/nvidia/nemotron-3-super-v3",
    ])
    def test_openai_entries_have_no_cache_write_premium(self, model: str) -> None:
        """OpenAI-style entries: cache_write == input (no write charge)."""
        prices = MODEL_PRICING[model]
        assert prices.cache_write == prices.input, model
