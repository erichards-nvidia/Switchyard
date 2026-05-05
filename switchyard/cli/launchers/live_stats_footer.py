# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared live token-usage footer for launcher TUI sessions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast

from switchyard.cli.launchers.proxy_health_monitor import ProxyHealthMonitor
from switchyard.lib.stats_accumulator import StatsAccumulator

TIER_BREAKDOWN_ROWS = 3
"""Footer height for random-routing sessions: aggregate + strong + weak rows."""


class LiveStatsFooter:
    """Render live Switchyard request/token stats for ``ShellTUI``.

    The footer has two stable layouts:

    * Single-backend: one aggregate row with the display model.
    * Random-routing: one aggregate row plus up to two tier rows.
    """

    def __init__(
        self,
        stats: StatsAccumulator,
        model: str,
        health: ProxyHealthMonitor,
        *,
        tier_breakdown: bool = False,
    ) -> None:
        self._stats = stats
        self._model_short = model.split("/")[-1]
        self._health = health
        self._tier_breakdown = tier_breakdown

    @property
    def height(self) -> int:
        """Number of terminal rows this footer needs."""
        return TIER_BREAKDOWN_ROWS if self._tier_breakdown else 1

    def as_footer_fn(self) -> Callable[[int], list[tuple[str, int]]]:
        """Return the callable shape expected by ``ShellTUI``."""
        return self.render

    def render(self, cols: int) -> list[tuple[str, int]]:  # noqa: ARG002
        """Render styled rows plus their visible widths."""
        self._health.poll()
        snapshot = self._stats.snapshot_sync()
        total_tokens = _mapping_value(snapshot, "total_tokens")
        request_count = _int_value(snapshot, "total_requests")
        prompt_tokens = _int_value(total_tokens, "prompt")
        completion_tokens = _int_value(total_tokens, "completion")
        cached_tokens = _int_value(total_tokens, "cached")
        h_str, h_w = self._health.indicator

        if self._tier_breakdown:
            prefix_plain = f" switchyard · {request_count:,} req"
        else:
            prefix_plain = (
                f" switchyard · {self._model_short} · {request_count:,} req"
            )
        prefix_styled = f"\x1b[2m{prefix_plain}\x1b[0m"

        in_plain = f" · {prompt_tokens:,} in"
        in_styled = f" · \x1b[96m{prompt_tokens:,}\x1b[0m in"
        out_plain = f"  {completion_tokens:,} out"
        out_styled = f"  \x1b[92m{completion_tokens:,}\x1b[0m out"

        if cached_tokens:
            cache_plain = f"  {cached_tokens:,} cached"
            cache_styled = f"  \x1b[33m{cached_tokens:,}\x1b[0m cached"
        else:
            cache_plain = cache_styled = ""

        line = " " + h_str + prefix_styled + in_styled + out_styled + cache_styled
        visible = (
            1
            + h_w
            + len(prefix_plain)
            + len(in_plain)
            + len(out_plain)
            + len(cache_plain)
        )
        rows: list[tuple[str, int]] = [(line, visible)]

        if self._tier_breakdown:
            self._append_tier_rows(rows, snapshot)
        return rows

    def _append_tier_rows(
        self,
        rows: list[tuple[str, int]],
        snapshot: Mapping[str, object],
    ) -> None:
        tiers = _mapping_value(snapshot, "tiers")
        for tier_name in ("strong", "weak"):
            tier_stats = _mapping_value(tiers, tier_name)
            if not tier_stats:
                continue
            name = _str_value(tier_stats, "model") or tier_name
            calls = _int_value(tier_stats, "calls")
            prompt_tokens = _int_value(tier_stats, "prompt_tokens")
            completion_tokens = _int_value(tier_stats, "completion_tokens")
            tier_label = tier_name.ljust(6)
            m_short = name.split("/")[-1]
            row_plain = (
                f"   {tier_label}  {m_short}  "
                f"{calls:,} req · {prompt_tokens:,} in  "
                f"{completion_tokens:,} out"
            )
            row_styled = (
                f"\x1b[2m   {tier_label}\x1b[0m  "
                f"\x1b[1m{m_short}\x1b[0m  "
                f"\x1b[2m{calls:,} req · \x1b[0m"
                f"\x1b[96m{prompt_tokens:,}\x1b[0m in  "
                f"\x1b[92m{completion_tokens:,}\x1b[0m out"
            )
            rows.append((row_styled, len(row_plain)))
            if len(rows) >= TIER_BREAKDOWN_ROWS:
                break

        while len(rows) < TIER_BREAKDOWN_ROWS:
            rows.append(("", 0))


def _mapping_value(data: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = data.get(key)
    if isinstance(value, Mapping):
        return cast(Mapping[str, object], value)
    return {}


def _int_value(data: Mapping[str, object], key: str) -> int:
    value = data.get(key)
    return value if isinstance(value, int) else 0


def _str_value(data: Mapping[str, object], key: str) -> str | None:
    value = data.get(key)
    return value if isinstance(value, str) else None
