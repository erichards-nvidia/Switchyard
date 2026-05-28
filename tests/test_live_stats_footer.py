# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``LiveStatsFooter``'s ``planner_breakdown`` row.

The planner uses a separate HTTP client inside
:class:`PlanningRequestProcessor`, so its token spend lands in
``snapshot["planner"]["models"]`` — not ``snapshot["models"]``. Without
``planner_breakdown=True`` the live footer renders only the executor
spend, which is misleading on plan-execute sessions (the user can't see
that the strong planner is actually firing). These tests pin the
contract.
"""

from __future__ import annotations

from switchyard.cli.launchers.live_stats_footer import LiveStatsFooter
from switchyard.lib.stats_accumulator import StatsAccumulator


def _strip_ansi(text: str) -> str:
    """Strip ANSI color codes so assertions can match plain text."""
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == "\x1b" and i + 1 < len(text) and text[i + 1] == "[":
            # Skip until the terminating letter (m here, but be liberal).
            j = i + 2
            while j < len(text) and not text[j].isalpha():
                j += 1
            i = j + 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


class _StubHealth:
    """Stand-in for :class:`ProxyHealthMonitor` that never makes HTTP calls."""

    def poll(self) -> None:  # noqa: D401
        return None

    @property
    def indicator(self) -> tuple[str, int]:
        return ("●", 1)


async def _stats_with_planner_call() -> StatsAccumulator:
    """A StatsAccumulator pre-populated with one planner usage record."""
    acc = StatsAccumulator()
    await acc.record_planner_usage(
        model="azure/anthropic/claude-opus-4-6",
        prompt_tokens=3000,
        completion_tokens=400,
        cached_tokens=2000,
        latency_ms=1234.5,
    )
    return acc


async def test_planner_breakdown_off_hides_planner_row() -> None:
    stats = await _stats_with_planner_call()
    footer = LiveStatsFooter(
        stats,
        model="nvidia/nvidia/nemotron-3-super-v3",
        health=_StubHealth(),  # type: ignore[arg-type]
        planner_breakdown=False,
    )
    rows = footer.render(cols=80)
    text = "\n".join(_strip_ansi(line) for line, _w in rows)
    # Without planner_breakdown, no planner row appears even though the
    # accumulator has planner usage recorded — reproduces the bug seen in
    # production prior to the fix.
    assert "planner" not in text.lower()
    assert "claude-opus-4-6" not in text


async def test_planner_breakdown_renders_planner_row() -> None:
    stats = await _stats_with_planner_call()
    footer = LiveStatsFooter(
        stats,
        model="nvidia/nvidia/nemotron-3-super-v3",
        health=_StubHealth(),  # type: ignore[arg-type]
        planner_breakdown=True,
    )
    rows = footer.render(cols=80)
    text = "\n".join(_strip_ansi(line) for line, _w in rows)
    # The planner row labels with "planner" (mirrors the classifier's
    # "classif" label) and includes the planner model id + token counts.
    assert "planner" in text
    assert "claude-opus-4-6" in text
    assert "3,000 in" in text       # prompt tokens
    assert "400 out" in text        # completion tokens


async def test_planner_breakdown_handles_empty_planner_bucket() -> None:
    """No planner activity yet — render a blank row instead of crashing."""
    acc = StatsAccumulator()
    footer = LiveStatsFooter(
        acc,
        model="nvidia/nvidia/nemotron-3-super-v3",
        health=_StubHealth(),  # type: ignore[arg-type]
        planner_breakdown=True,
    )
    rows = footer.render(cols=80)
    # Aggregate row + one blank planner placeholder = 2 rows.
    assert len(rows) == footer.height
    assert footer.height == 2
    # Last row is the placeholder for the missing planner data.
    assert rows[-1] == ("", 0)


async def test_planner_breakdown_composes_with_per_model_rows() -> None:
    """Layout used by the plan-execute launchers: aggregate + executor + planner.

    The launcher passes ``per_model_rows=1`` (active executor row) and
    ``planner_breakdown=True``. Height should be 3 and the planner row
    should follow the executor row.
    """
    stats = await _stats_with_planner_call()
    footer = LiveStatsFooter(
        stats,
        model="nvidia/nvidia/nemotron-3-super-v3",
        health=_StubHealth(),  # type: ignore[arg-type]
        per_model_rows=1,
        planner_breakdown=True,
    )
    assert footer.height == 3
    rows = footer.render(cols=80)
    assert len(rows) == 3
    # Last row carries the planner data.
    assert "claude-opus-4-6" in _strip_ansi(rows[-1][0])


async def test_planner_breakdown_label() -> None:
    """Planner row uses the ``planner`` label, not ``classif``."""
    acc = StatsAccumulator()
    await acc.record_planner_usage(
        model="some/planner",
        prompt_tokens=10,
        completion_tokens=20,
        cached_tokens=0,
        latency_ms=100.0,
    )
    footer = LiveStatsFooter(
        acc,
        model="some/executor",
        health=_StubHealth(),  # type: ignore[arg-type]
        planner_breakdown=True,
    )
    rows = footer.render(cols=80)
    text = "\n".join(_strip_ansi(line) for line, _w in rows)
    assert "planner" in text
    # The classifier label must not appear when only the planner row is wired.
    assert "classif" not in text
