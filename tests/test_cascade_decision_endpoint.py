# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end test for the cascade decision-log endpoint."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from fastapi.testclient import TestClient

from switchyard.lib.processors.cascade import (
    CascadeDecisionEndpoint,
    CascadeDecisionLog,
)


def _app(log: CascadeDecisionLog) -> FastAPI:
    app = FastAPI()
    CascadeDecisionEndpoint(log).register(app)
    return app


def test_empty_log_returns_zero_total():
    log = CascadeDecisionLog()
    client = TestClient(_app(log))
    response = client.get("/v1/cascade/decisions")
    assert response.status_code == 200
    body = response.json()
    assert body == {"counts": {}, "total": 0, "shares": {}}


def test_counts_and_shares_are_consistent():
    log = CascadeDecisionLog()
    log.record("override")
    log.record("override")
    log.record("deterministic")
    log.record("classifier")

    client = TestClient(_app(log))
    body = client.get("/v1/cascade/decisions").json()

    assert body["counts"] == {"override": 2, "deterministic": 1, "classifier": 1}
    assert body["total"] == 4
    assert body["shares"]["override"] == 0.5
    assert body["shares"]["deterministic"] == 0.25
    assert body["shares"]["classifier"] == 0.25


def test_concurrent_increments_are_thread_safe():
    """Multiple threads racing to ``record()`` must all be counted."""
    log = CascadeDecisionLog()
    n_threads = 8
    per_thread = 1000

    def hammer() -> None:
        for _ in range(per_thread):
            log.record("deterministic")

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futures = [ex.submit(hammer) for _ in range(n_threads)]
        for f in futures:
            f.result()

    body = TestClient(_app(log)).get("/v1/cascade/decisions").json()
    expected = n_threads * per_thread
    assert body["counts"]["deterministic"] == expected
    assert body["total"] == expected
    assert body["shares"]["deterministic"] == 1.0
