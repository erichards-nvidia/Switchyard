import pytest

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.reporting import generate_summary_report
from benchmark.runners.hle_runner import _extract_first_number
from benchmark.utils import compare_results


def test_proxy_base_url_normalization(tmp_path):
    config = BenchmarkConfig(
        proxy_url="http://localhost:4000/v1/",
        direct_url="https://api.openai.com/v1",
        results_dir=str(tmp_path),
    )
    assert config.proxy_base_url == "http://localhost:4000"

    config = BenchmarkConfig(
        proxy_url="http://localhost:4000/api/",
        direct_url="https://api.openai.com/v1",
        results_dir=str(tmp_path),
    )
    assert config.proxy_base_url == "http://localhost:4000/api"


def test_compare_results_computes_deltas():
    proxy_result = BenchmarkResult(
        benchmark=BenchmarkType.BFCL,
        model="gpt-4o",
        score=0.6,
        metrics={},
        via_proxy=True,
        duration_seconds=12.0,
    )
    baseline_result = BenchmarkResult(
        benchmark=BenchmarkType.BFCL,
        model="gpt-4o",
        score=0.5,
        metrics={},
        via_proxy=False,
        duration_seconds=10.0,
    )

    comparison = compare_results(proxy_result, baseline_result)

    assert comparison["score_delta"] == pytest.approx(0.1)
    assert comparison["score_delta_percent"] == pytest.approx(20.0)
    assert comparison["overhead_seconds"] == pytest.approx(2.0)
    assert comparison["overhead_percent"] == pytest.approx(20.0)


def test_generate_summary_report_handles_zero_scores():
    result = BenchmarkResult(
        benchmark=BenchmarkType.BFCL,
        model="gpt-4o",
        score=0.0,
        metrics={},
        via_proxy=True,
        duration_seconds=0.0,
    )

    report = generate_summary_report([result], comparisons=None, config=None)

    assert "Proxy Success Rate" in report
    assert "0.00%" in report
    assert "0.0s" in report


def test_extract_first_number_handles_missing():
    assert _extract_first_number("no numbers here") is None
    assert _extract_first_number("value=-3.14") == pytest.approx(-3.14)
