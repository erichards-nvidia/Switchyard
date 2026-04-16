"""Tests for scripts/trace_breakdown.py — the strong/weak trace analyzer."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

# Load the script as a module so we can test its helpers directly.
_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "trace_breakdown.py"


@pytest.fixture(scope="module")
def trace_breakdown():
    spec = importlib.util.spec_from_file_location("trace_breakdown", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["trace_breakdown"] = module
    spec.loader.exec_module(module)
    return module


def _write_trace(dir_: Path, name: str, payload: dict) -> None:
    (dir_ / name).write_text(json.dumps(payload))


# ------------------------------------------------------------------
# _extract_usage
# ------------------------------------------------------------------


def test_extract_usage_from_pair_response(trace_breakdown):
    trace = {
        "response": {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    }
    p, c, t, estimated = trace_breakdown._extract_usage(trace)
    assert (p, c, t) == (10, 5, 15)
    assert estimated is False


def test_extract_usage_from_top_level_token_count(trace_breakdown):
    trace = {
        "token_count": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }
    p, c, t, estimated = trace_breakdown._extract_usage(trace)
    assert (p, c, t) == (7, 3, 10)
    assert estimated is False


def test_extract_usage_falls_back_to_estimate(trace_breakdown):
    """No usage present: estimate from message content and flag as estimated."""
    trace = {
        "messages": [
            {"role": "user", "content": "hello world" * 10},
            {"role": "assistant", "content": "short reply here " * 4},
        ],
    }
    p, c, t, estimated = trace_breakdown._extract_usage(trace)
    assert estimated is True
    assert p > 0
    assert c > 0
    assert t == p + c


def test_extract_usage_estimate_on_pair_request_messages(trace_breakdown):
    trace = {
        "request": {
            "messages": [
                {"role": "user", "content": "abcd" * 20},
                {"role": "assistant", "content": "wxyz" * 5},
            ],
            "tools": [{"name": "bash", "description": "run a command"}],
        },
    }
    p, c, t, estimated = trace_breakdown._extract_usage(trace)
    assert estimated is True
    assert t == p + c
    # Tool definitions count toward prompt
    assert p > 0


# ------------------------------------------------------------------
# _extract_latency
# ------------------------------------------------------------------


def test_extract_latency_from_duration_ms(trace_breakdown):
    assert trace_breakdown._extract_latency({"duration_ms": 1234.5}) == 1234.5


def test_extract_latency_from_duration_fallback(trace_breakdown):
    assert trace_breakdown._extract_latency({"duration": 500}) == 500.0


def test_extract_latency_missing_returns_none(trace_breakdown):
    assert trace_breakdown._extract_latency({}) is None


def test_extract_latency_zero_returns_none(trace_breakdown):
    """Zero is treated as missing — no timer was running."""
    assert trace_breakdown._extract_latency({"duration_ms": 0}) is None


# ------------------------------------------------------------------
# scan()
# ------------------------------------------------------------------


def test_scan_classifies_strong_weak_unknown(trace_breakdown):
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _write_trace(d, "strong.json", {
            "routing": {"tier": "strong", "routed_model": "gpt-4o"},
            "response": {"usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}},
            "duration_ms": 1200,
        })
        _write_trace(d, "weak.json", {
            "routing": {"tier": "weak", "routed_model": "gpt-4o-mini"},
            "response": {"usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}},
            "duration_ms": 300,
        })
        _write_trace(d, "unrouted.json", {
            "response": {"usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}},
        })

        strong, weak, unknown, any_estimated = trace_breakdown.scan(d)

    assert strong.requests == 1
    assert strong.total_tokens == 150
    assert strong.latencies_ms == [1200.0]
    assert strong.models == {"gpt-4o": 1}

    assert weak.requests == 1
    assert weak.total_tokens == 30
    assert weak.latencies_ms == [300.0]

    assert unknown.requests == 1
    assert unknown.total_tokens == 6
    assert unknown.latencies_ms == []  # no duration_ms → not appended

    assert any_estimated is False


def test_scan_flags_estimation_when_no_usage(trace_breakdown):
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _write_trace(d, "no_usage.json", {
            "routing": {"tier": "strong", "routed_model": "m"},
            "messages": [
                {"role": "user", "content": "abcd" * 20},
                {"role": "assistant", "content": "wxyz" * 5},
            ],
        })
        strong, _weak, _unknown, any_estimated = trace_breakdown.scan(d)
    assert any_estimated is True
    assert strong.requests == 1
    assert strong.total_tokens > 0


def test_scan_skips_invalid_json(trace_breakdown, capsys):
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "broken.json").write_text("{not valid json")
        _write_trace(d, "ok.json", {
            "routing": {"tier": "weak", "routed_model": "m"},
            "response": {"usage": {"total_tokens": 1, "prompt_tokens": 1, "completion_tokens": 0}},
        })
        strong, weak, unknown, _ = trace_breakdown.scan(d)
    captured = capsys.readouterr()
    assert "skip broken.json" in captured.err
    assert weak.requests == 1
    assert strong.requests == 0
    assert unknown.requests == 0


def test_scan_empty_dir(trace_breakdown):
    with tempfile.TemporaryDirectory() as td:
        strong, weak, unknown, any_estimated = trace_breakdown.scan(Path(td))
    assert strong.requests == weak.requests == unknown.requests == 0
    assert any_estimated is False


# ------------------------------------------------------------------
# Bucket.add
# ------------------------------------------------------------------


def test_bucket_add_accumulates_and_tracks_models_and_latencies(trace_breakdown):
    b = trace_breakdown.Bucket()
    b.add(10, 5, 15, "gpt-4o", latency_ms=100.0)
    b.add(20, 10, 30, "gpt-4o", latency_ms=200.0)
    b.add(1, 1, 2, "other", latency_ms=None)  # None is ignored
    b.add(1, 1, 2, "other", latency_ms=0)      # 0 is also ignored (falsy)

    assert b.requests == 4
    assert b.prompt_tokens == 32
    assert b.completion_tokens == 17
    assert b.total_tokens == 49
    assert b.models == {"gpt-4o": 2, "other": 2}
    assert b.latencies_ms == [100.0, 200.0]


# ------------------------------------------------------------------
# print_report — smoke test
# ------------------------------------------------------------------


def test_print_report_no_traces(trace_breakdown, capsys):
    strong = trace_breakdown.Bucket()
    weak = trace_breakdown.Bucket()
    unknown = trace_breakdown.Bucket()
    trace_breakdown.print_report(strong, weak, unknown)
    out = capsys.readouterr().out
    assert "No traces found." in out


def test_print_report_with_data(trace_breakdown, capsys):
    strong = trace_breakdown.Bucket()
    strong.add(100, 50, 150, "gpt-4o", latency_ms=1000.0)
    strong.add(200, 100, 300, "gpt-4o", latency_ms=2000.0)
    weak = trace_breakdown.Bucket()
    weak.add(10, 5, 15, "gpt-4o-mini", latency_ms=100.0)
    unknown = trace_breakdown.Bucket()

    trace_breakdown.print_report(
        strong, weak, unknown, tokens_estimated=False, by_model=True,
    )
    out = capsys.readouterr().out
    assert "Trace Breakdown" in out
    assert "strong" in out
    assert "weak" in out
    assert "gpt-4o" in out
    assert "gpt-4o-mini" in out


def test_print_report_tokens_estimated_label(trace_breakdown, capsys):
    strong = trace_breakdown.Bucket()
    strong.add(10, 5, 15, "m", latency_ms=100.0)
    weak = trace_breakdown.Bucket()
    unknown = trace_breakdown.Bucket()
    trace_breakdown.print_report(strong, weak, unknown, tokens_estimated=True)
    out = capsys.readouterr().out
    assert "Tokens (estimated)" in out
