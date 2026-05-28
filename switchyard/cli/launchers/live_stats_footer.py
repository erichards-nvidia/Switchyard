# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared live token-usage footer for launcher TUI sessions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast

from switchyard.cli.launchers.proxy_health_monitor import ProxyHealthMonitor
from switchyard.lib.middleware_registry import MiddlewareRegistry
from switchyard.lib.stats_accumulator import StatsAccumulator

TIER_BREAKDOWN_ROWS = 3
"""Footer height for random-routing sessions: aggregate + strong + weak rows."""

CLASSIFIER_BREAKDOWN_ROWS = 4
"""Footer height for deterministic-routing sessions: aggregate + strong + weak + classifier."""

PLANNER_BREAKDOWN_ROWS = 3
"""Footer height for plan-execute sessions: aggregate + executor + planner.

Composes via the ``planner_breakdown`` kwarg, which adds one row to
whichever base layout is selected (per-model, tier, or single). For the
launcher path this resolves to per-model + planner = 3 rows total.
"""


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
        classifier_breakdown: bool = False,
        planner_breakdown: bool = False,
        per_model_rows: int = 0,
        registry: MiddlewareRegistry | None = None,
    ) -> None:
        self._stats = stats
        self._default_model_short = model.split("/")[-1]
        self._health = health
        self._tier_breakdown = tier_breakdown or classifier_breakdown
        self._classifier_breakdown = classifier_breakdown
        # ``planner_breakdown`` adds one row reading ``snapshot["planner"]
        # ["models"]`` — the bucket :class:`PlanningRequestProcessor` writes
        # via ``record_planner_usage``. Used by the plan-execute launchers
        # (`launch_*_plan_execute`) so the user sees both the cheap
        # executor's spend (per-model row) and the strong planner's spend
        # (planner row) side by side, confirming the cost-asymmetry.
        self._planner_breakdown = planner_breakdown
        # When ``per_model_rows > 0`` the footer renders an aggregate row
        # (no model name) plus one indented row for the currently-active
        # OUTBOUND model — identified by which model in the snapshot's
        # ``models`` dict had a new call/error since the last render.
        # That's "the model the user is currently using", in terms of
        # where traffic is actually flowing at the backend layer.
        self._per_model_rows = per_model_rows
        # Tracks per-render `(calls + errors)` per model so we can detect
        # which model received traffic between renders. The model whose
        # count increased most is the "currently active" one.
        self._prev_per_model: dict[str, int] = {}
        # Sticky "current" model — preserved across idle frames so the row
        # doesn't go blank when no new traffic arrives.
        self._current_active_model: str | None = None
        # Optional registry — when present and ``per_model_rows == 0``, the
        # footer reads ``registry.last_looked_up`` each render to show the
        # model the user most recently picked via /model. Updated at request
        # ingress, so the label is correct even during long streaming
        # responses.
        self._registry = registry

    @property
    def height(self) -> int:
        """Number of terminal rows this footer needs.

        Per-model breakdown takes precedence over tier breakdown when both
        are set: per-model is the more general layout (every chain the
        client picked surfaces on its own line), tier breakdown only
        applies to a single random-routing chain's strong/weak split.
        ``planner_breakdown`` is additive — it appends one row on top of
        whichever base layout is selected.
        """
        if self._per_model_rows > 0:
            base = 1 + self._per_model_rows
        elif self._classifier_breakdown:
            base = CLASSIFIER_BREAKDOWN_ROWS
        elif self._tier_breakdown:
            base = TIER_BREAKDOWN_ROWS
        else:
            base = 1
        if self._planner_breakdown:
            base += 1
        return base

    def as_footer_fn(self) -> Callable[[int], list[tuple[str, int]]]:
        """Return the callable shape expected by ``ShellTUI``."""
        return self.render

    def render(self, cols: int) -> list[tuple[str, int]]:  # noqa: ARG002
        """Render styled rows plus their visible widths."""
        self._health.poll()
        snapshot = self._stats.snapshot_sync()
        total_tokens = _mapping_value(snapshot, "total_tokens")
        request_count = _int_value(snapshot, "total_requests")
        error_count = _int_value(snapshot, "total_errors")
        prompt_tokens = _int_value(total_tokens, "prompt")
        completion_tokens = _int_value(total_tokens, "completion")
        cached_tokens = _int_value(total_tokens, "cached")
        h_str, h_w = self._health.indicator
        # Surface errors inline next to the request count so the aggregate
        # numbers reconcile with the per-model rows below (a failed request
        # is counted in `total_requests` but doesn't contribute to any
        # model's `calls`, so the gap was previously invisible).
        req_label = f"{request_count:,} req"
        if error_count:
            req_label += f" ({error_count} err)"

        # Aggregate row layout depends on which breakdown is enabled.
        # `per_model_rows > 0` → no model on the aggregate (it's a sum across
        # all models; each gets its own indented row below).
        # `tier_breakdown` only → no model on the aggregate either (rows below
        # show per-tier names).
        # Otherwise → single-line footer with the currently-picked model
        # (from registry.last_looked_up, or the launch default).
        if self._per_model_rows > 0 or self._tier_breakdown:
            prefix_plain = f" switchyard · {req_label}"
        else:
            last_looked_up = (
                self._registry.last_looked_up
                if self._registry is not None
                else None
            )
            model_short = (
                last_looked_up.rsplit("/", 1)[-1]
                if last_looked_up
                else self._default_model_short
            )
            prefix_plain = (
                f" switchyard · {model_short} · {req_label}"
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

        if self._per_model_rows > 0:
            self._append_per_model_rows(rows, snapshot)
        elif self._tier_breakdown:
            self._append_tier_rows(rows, snapshot)
        if self._classifier_breakdown:
            self._append_classifier_row(rows, snapshot)
        if self._planner_breakdown:
            self._append_planner_row(rows, snapshot)
        return rows

    def _append_per_model_rows(
        self,
        rows: list[tuple[str, int]],
        snapshot: Mapping[str, object],
    ) -> None:
        """Append one indented row for the currently-active OUTBOUND model.

        "Currently active" = the model whose call/error count increased
        most since the previous render frame. Sticky across idle frames
        (preserves the row when no new traffic arrives) and updates the
        moment a new request lands at the backend. Per-model id is the
        routed-to model the backend actually saw, not the registry key the
        client picked — the aggregate row above sums every chain.
        """
        models = _mapping_value(snapshot, "models")
        per_now: dict[str, int] = {}
        for model_id, model_stats in models.items():
            if isinstance(model_stats, Mapping):
                per_now[model_id] = (
                    _int_value(model_stats, "calls")
                    + _int_value(model_stats, "errors")
                )

        # Pick whichever model's count increased most since last render. If
        # multiple changed, the one with the largest delta. If none did
        # (idle frame), keep the previous active model. If none ever, fall
        # back to whichever model has the highest cumulative count.
        deltas = {
            m: n - self._prev_per_model.get(m, 0)
            for m, n in per_now.items()
            if n > self._prev_per_model.get(m, 0)
        }
        if deltas:
            self._current_active_model = max(deltas, key=lambda m: deltas[m])
        elif self._current_active_model is None and per_now:
            self._current_active_model = max(per_now, key=lambda m: per_now[m])
        self._prev_per_model = per_now

        active = self._current_active_model
        active_stats = (
            models.get(active) if active and isinstance(models.get(active), Mapping)
            else None
        )

        target = 1 + self._per_model_rows
        if active is not None and isinstance(active_stats, Mapping):
            calls = _int_value(active_stats, "calls")
            errors = _int_value(active_stats, "errors")
            in_t = _int_value(active_stats, "prompt_tokens")
            out_t = _int_value(active_stats, "completion_tokens")
            cache_t = _int_value(active_stats, "cached_tokens")
            short = active.rsplit("/", 1)[-1]
            req_label = f"{calls:,} req"
            if errors:
                req_label += f" ({errors} err)"
            row_plain = (
                f"    {short}  {req_label} · {in_t:,} in  {out_t:,} out"
            )
            if cache_t:
                row_plain += f"  {cache_t:,} cached"
            row_styled = (
                f"\x1b[2m    \x1b[0m"
                f"\x1b[1m{short}\x1b[0m  "
                f"\x1b[2m{req_label} · \x1b[0m"
                f"\x1b[96m{in_t:,}\x1b[0m in  "
                f"\x1b[92m{out_t:,}\x1b[0m out"
            )
            if cache_t:
                row_styled += f"  \x1b[33m{cache_t:,}\x1b[0m cached"
            rows.append((row_styled, len(row_plain)))

        while len(rows) < target:
            rows.append(("", 0))

    def _append_tier_rows(
        self,
        rows: list[tuple[str, int]],
        snapshot: Mapping[str, object],
    ) -> None:
        tiers = _mapping_value(snapshot, "tiers")
        max_tier_rows = (
            CLASSIFIER_BREAKDOWN_ROWS - 1
            if self._classifier_breakdown
            else TIER_BREAKDOWN_ROWS
        )
        for tier_name in ("strong", "weak"):
            tier_stats = _mapping_value(tiers, tier_name)
            if not tier_stats:
                continue
            name = _str_value(tier_stats, "model") or tier_name
            calls = _int_value(tier_stats, "calls")
            prompt_tokens = _int_value(tier_stats, "prompt_tokens")
            completion_tokens = _int_value(tier_stats, "completion_tokens")
            rows.append(_format_breakdown_row(
                label=tier_name,
                model=name,
                calls=calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            ))
            if len(rows) >= max_tier_rows:
                break

        while len(rows) < max_tier_rows:
            rows.append(("", 0))

    def _append_classifier_row(
        self,
        rows: list[tuple[str, int]],
        snapshot: Mapping[str, object],
    ) -> None:
        classifier = _mapping_value(snapshot, "classifier")
        models = _mapping_value(classifier, "models")
        first_model_id = next(iter(models), None)
        if first_model_id is None:
            rows.append(("", 0))
            return
        model_stats = _mapping_value(models, first_model_id)
        rows.append(_format_breakdown_row(
            label="classif",
            model=first_model_id,
            calls=_int_value(model_stats, "calls"),
            prompt_tokens=_int_value(model_stats, "prompt_tokens"),
            completion_tokens=_int_value(model_stats, "completion_tokens"),
        ))

    def _append_planner_row(
        self,
        rows: list[tuple[str, int]],
        snapshot: Mapping[str, object],
    ) -> None:
        """Render the planner model's spend from ``snapshot["planner"]["models"]``.

        Mirrors :meth:`_append_classifier_row`. The planner uses a separate
        HTTP client inside :class:`PlanningRequestProcessor`, so its token
        spend never lands in ``snapshot["models"]`` — that's the executor
        bucket. Reading ``snapshot["planner"]["models"]`` is the only way
        to surface planner usage on the live footer.
        """
        planner = _mapping_value(snapshot, "planner")
        models = _mapping_value(planner, "models")
        first_model_id = next(iter(models), None)
        if first_model_id is None:
            rows.append(("", 0))
            return
        model_stats = _mapping_value(models, first_model_id)
        rows.append(_format_breakdown_row(
            label="planner",
            model=first_model_id,
            calls=_int_value(model_stats, "calls"),
            prompt_tokens=_int_value(model_stats, "prompt_tokens"),
            completion_tokens=_int_value(model_stats, "completion_tokens"),
        ))


def _format_breakdown_row(
    *,
    label: str,
    model: str,
    calls: int,
    prompt_tokens: int,
    completion_tokens: int,
) -> tuple[str, int]:
    tier_label = label.ljust(7)
    m_short = model.split("/")[-1]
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
    return (row_styled, len(row_plain))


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
