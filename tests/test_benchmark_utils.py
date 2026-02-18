"""Tests for benchmark configuration, result types, and utility functions."""

import pytest

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.reporting import generate_summary_report
from benchmark.runners.hle_runner import _extract_first_number
from benchmark.utils import compare_results


def test_config_defaults(tmp_path):
    config = BenchmarkConfig(results_dir=str(tmp_path))
    assert config.endpoint_url == "http://localhost:4000/v1"
    assert config.model == "gpt-4o"
    assert config.n_concurrent == 4
    assert config.registry_path == "benchmark/registry.json"
    assert config.agent_import_path == "benchmark.custom_agent:CustomMiniSweAgent"


def test_config_api_key_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-123")
    config = BenchmarkConfig(results_dir=str(tmp_path))
    assert config.api_key == "test-key-123"


def test_config_explicit_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    config = BenchmarkConfig(api_key="explicit-key", results_dir=str(tmp_path))
    assert config.api_key == "explicit-key"


def test_benchmark_result_success():
    result = BenchmarkResult(
        benchmark=BenchmarkType.BFCL,
        model="gpt-4o",
        score=0.85,
    )
    assert result.success is True
    assert result.error is None


def test_benchmark_result_failure():
    result = BenchmarkResult(
        benchmark=BenchmarkType.BFCL,
        model="gpt-4o",
        error="something went wrong",
    )
    assert result.success is False
    assert result.score is None


def test_benchmark_result_to_dict():
    result = BenchmarkResult(
        benchmark=BenchmarkType.GAIA,
        model="gpt-4o",
        score=0.5,
        metrics={"n_trials": 10},
        duration_seconds=42.0,
    )
    d = result.to_dict()
    assert d["benchmark"] == "gaia"
    assert d["score"] == 0.5
    assert d["success"] is True
    assert d["duration_seconds"] == 42.0


def test_compare_results_computes_deltas():
    primary = BenchmarkResult(
        benchmark=BenchmarkType.BFCL,
        model="gpt-4o",
        score=0.6,
        duration_seconds=12.0,
    )
    baseline = BenchmarkResult(
        benchmark=BenchmarkType.BFCL,
        model="gpt-4o",
        score=0.5,
        duration_seconds=10.0,
    )

    comparison = compare_results(primary, baseline)

    assert comparison["score_delta"] == pytest.approx(0.1)
    assert comparison["score_delta_percent"] == pytest.approx(20.0)
    assert comparison["overhead_seconds"] == pytest.approx(2.0)
    assert comparison["overhead_percent"] == pytest.approx(20.0)


def test_generate_summary_report_handles_zero_scores():
    result = BenchmarkResult(
        benchmark=BenchmarkType.BFCL,
        model="gpt-4o",
        score=0.0,
        duration_seconds=0.0,
    )

    report = generate_summary_report([result], comparisons=None, config=None)

    assert "0.00%" in report
    assert "0.0s" in report


def test_extract_first_number_handles_missing():
    assert _extract_first_number("no numbers here") is None
    assert _extract_first_number("value=-3.14") == pytest.approx(-3.14)
