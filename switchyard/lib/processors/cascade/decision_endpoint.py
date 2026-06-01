# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``GET /v1/cascade/decisions`` — decision-source counts and shares."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter

from switchyard.lib.endpoints.base import Endpoint as NemoSwitchyardEndpoint

if TYPE_CHECKING:
    from fastapi import FastAPI

    from switchyard.lib.processors.cascade.decision_log import CascadeDecisionLog


class CascadeDecisionEndpoint(NemoSwitchyardEndpoint):
    """Exposes :class:`CascadeDecisionLog` snapshots over HTTP."""

    def __init__(self, decision_log: CascadeDecisionLog) -> None:
        self._log = decision_log

    def register(self, app: FastAPI) -> None:
        routes = APIRouter()
        log = self._log

        async def get_decisions() -> dict[str, Any]:
            counts = log.snapshot()
            total = sum(counts.values())
            shares = (
                {k: counts[k] / total for k in counts}
                if total > 0
                else dict.fromkeys(counts, 0.0)
            )
            return {"counts": counts, "total": total, "shares": shares}

        routes.get("/v1/cascade/decisions")(get_decisions)
        app.include_router(routes, tags=["Cascade"])


__all__ = ["CascadeDecisionEndpoint"]
