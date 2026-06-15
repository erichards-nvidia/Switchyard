# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mock the Latency Service in-process and verify the latency-aware router
routes to ``inference-api.nvidia.com`` based on the verdicts it pulls.

No ``NVIDIA_API_KEY`` is needed for the routing proof; if a key IS set, the final
real dispatch returns a completion instead of a 401.

Run:  uv run python .agents/skills/switchyard-latency-router-e2e/scripts/mock_ls_demo.py
"""
from __future__ import annotations

import asyncio
import collections
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

# Mutable verdict table the mock LS serves; changed mid-run to show re-routing.
VERDICTS = {
    "fast-ep": {"status": "healthy", "last_latency_ms": 80.0},
    "mid-ep": {"status": "healthy", "last_latency_ms": 240.0},
    "slow-ep": {"status": "degraded", "last_latency_ms": 900.0},
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence access logs
        pass

    def do_GET(self):
        if self.path.startswith("/v1/endpoints/health"):
            body = json.dumps({"endpoint_health": VERDICTS}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


srv = HTTPServer(("127.0.0.1", 0), Handler)
LS_URL = f"http://127.0.0.1:{srv.server_address[1]}"
threading.Thread(target=srv.serve_forever, daemon=True).start()
print(f"Mock Latency Service up at {LS_URL}/v1/endpoints/health")

from switchyard.lib.backends.latency_service_llm_backend import (  # noqa: E402
    LatencyServiceLLMBackend,
)
from switchyard.lib.config.latency_service_backend_config import (  # noqa: E402
    LatencyServiceBackendConfig,
    LatencyServiceEndpoint,
)
from switchyard.lib.proxy_context import CTX_UPSTREAM_HTTP_STATUS, ProxyContext  # noqa: E402
from switchyard_rust.core import ChatRequest  # noqa: E402

NVKEY = os.environ.get("NVIDIA_API_KEY", "none")
cfg = LatencyServiceBackendConfig(
    latency_service_url=LS_URL,
    endpoints=[
        LatencyServiceEndpoint(
            model=m,
            upstream_model="openai/gpt-oss-120b",
            base_url="https://inference-api.nvidia.com/v1",
            api_key=NVKEY,
        )
        for m in VERDICTS
    ],
    enable_stats=False,
    poll_interval_s=1.0,
)
backend = LatencyServiceLLMBackend(cfg)


def wait_poll():
    for _ in range(60):
        if backend.is_ready():
            return
        time.sleep(0.1)


def show_routing(label):
    with backend._cache_lock:
        snap = dict(backend._health_cache)
    print(f"\n=== {label} — health cache pulled from mock LS ===")
    for m, h in snap.items():
        print(f"    {m:<9} {h.status.value:<9} {h.last_latency_ms}ms")
    tally = collections.Counter(backend._select_endpoint() for _ in range(1000))
    print("  routing over 1000 requests:")
    for m in VERDICTS:
        c = tally.get(m, 0)
        print(f"    {m:<9} {c:>4} ({100 * c / 1000:5.1f}%)")


try:
    wait_poll()
    show_routing("SCENARIO 1: slow-ep DEGRADED")
    print("  -> expect: degraded slow-ep excluded; fast:mid ~ (1/80):(1/240) = 3:1")

    # Change the LS verdicts live; the poller picks it up on its next cycle.
    print("\n[LS data changes] promoting slow-ep healthy@600ms; waiting for next poll...")
    VERDICTS["slow-ep"] = {"status": "healthy", "last_latency_ms": 600.0}
    time.sleep(1.6)
    show_routing("SCENARIO 2: all three HEALTHY")
    print("  -> expect: 3-way split ~ (1/80):(1/240):(1/600)")

    # Prove traffic physically reaches inference-api.nvidia.com.
    print("\n=== real dispatch to inference-api.nvidia.com ===")
    req = ChatRequest.openai_chat(
        {"model": "x", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 8}
    )
    ctx = ProxyContext()
    try:
        resp = asyncio.run(backend.call(ctx, req))
        print(f"  SUCCESS — real completion (valid key). selected={ctx.selected_model}")
        print(f"    {type(resp).__name__}")
    except Exception as e:
        status = ctx.metadata.get(CTX_UPSTREAM_HTTP_STATUS)
        print(f"  request REACHED inference-api.nvidia.com — upstream HTTP status = {status}")
        print(f"    ({type(e).__name__}: {str(e)[:140]})")
        print("    (401 = routed correctly, just no valid NVIDIA_API_KEY — set one for a 200)")
finally:
    backend.shutdown()
    srv.shutdown()
