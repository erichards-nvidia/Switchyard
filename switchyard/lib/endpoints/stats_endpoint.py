# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""FastAPI endpoint module exposing V2 stats over HTTP.

Serves both ``/v1/stats`` (V2-native) and ``/v1/routing/stats`` (alias
for V1/TB-2.0 compatibility — same response body).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter

from switchyard.lib.endpoints.base import Endpoint as NemoSwitchyardEndpoint
from switchyard.lib.stats_accumulator import StatsAccumulator

if TYPE_CHECKING:
    from fastapi import FastAPI


class StatsEndpoint(NemoSwitchyardEndpoint):
    """Exposes V2 stats via ``GET /v1/stats`` (+ ``/v1/routing/stats`` alias).

    V2 counterpart of V1's :class:`RoutingStatsEndpoint`. Contributed
    automatically by :class:`StatsResponseProcessor.get_endpoint` — no
    manual wiring required.

    The ``/v1/routing/stats`` alias exists so existing consumers of the
    V1 endpoint path (``benchmark/run_terminal_bench_harbor.sh``, external
    dashboards) work against passthrough without any config change.
    """

    def __init__(self, accumulator: StatsAccumulator) -> None:
        self._accumulator = accumulator

    def register(self, app: FastAPI) -> None:
        routes = APIRouter()
        acc = self._accumulator

        async def get_stats() -> dict[str, Any]:
            """Snapshot of per-model request / token / latency / cost stats."""
            return await acc.snapshot()

        async def reset_stats() -> dict[str, str]:
            """Zero all stats counters."""
            await acc.reset()
            return {"status": "reset"}

        # V2-native path.
        routes.get("/v1/stats")(get_stats)
        routes.post("/v1/stats/reset")(reset_stats)
        # V1/TB-2.0 compatibility alias.
        routes.get("/v1/routing/stats")(get_stats)
        routes.post("/v1/routing/stats/reset")(reset_stats)

        app.include_router(routes, tags=["Stats"])
