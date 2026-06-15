# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Poll a REAL Latency Service and show how the router routes — no LLM calls.

Run from a network that can resolve the Latency Service host (NVIDIA VPN for
internal hosts; ``inference-api.nvidia.com`` is public). Needs the ``switchyard``
package importable, so run it inside the repo venv. Makes NO LLM calls, so no
API key is required — this isolates "does the router read live status and steer
correctly?" from the upstream LLM call.

Run:
    uv run python .agents/skills/switchyard-latency-router-e2e/scripts/live_check.py \\
        https://<latency-service-host> [<endpoint-id> ...]

If no endpoint ids are given, they are discovered from the LS response.
"""
from __future__ import annotations

import collections
import sys
import time

import httpx

if len(sys.argv) < 2:
    sys.exit("usage: live_check.py <latency_service_url> [endpoint_id ...]")
LS_URL = sys.argv[1].rstrip("/")
ids = sys.argv[2:]

# --- 1. Raw poll, exactly like HealthPoller.run() does (GET, no auth header) ---
url = LS_URL + "/v1/endpoints/health"
params = [("endpoint_ids", i) for i in ids]  # empty -> discover whatever the LS returns
print(f"GET {url}  params={params or '(none — discovering all)'}")
resp = httpx.get(url, params=params, timeout=10.0)
resp.raise_for_status()
health = resp.json()["endpoint_health"]
print("\n=== live verdicts (raw, as the poller parses them) ===")
for mid, info in sorted(health.items()):
    print(f"  {mid:<44} status={str(info.get('status')):<9} last_latency_ms={info.get('last_latency_ms')}")
if not ids:
    ids = list(health.keys())
if not ids:
    sys.exit("No endpoints returned — pass endpoint ids explicitly as extra args.")

# --- 2. Build the real backend against the live LS and let its poller run ---
from switchyard.lib.backends.latency_service_llm_backend import (  # noqa: E402
    LatencyServiceLLMBackend,
)
from switchyard.lib.config.latency_service_backend_config import (  # noqa: E402
    LatencyServiceBackendConfig,
    LatencyServiceEndpoint,
)

cfg = LatencyServiceBackendConfig(
    latency_service_url=LS_URL,
    endpoints=[
        LatencyServiceEndpoint(model=i, base_url="https://placeholder.invalid/v1", api_key="none")
        for i in ids
    ],
    enable_stats=False,
)
backend = LatencyServiceLLMBackend(cfg)
try:
    for _ in range(50):  # up to ~10s for one successful live poll
        if backend.is_ready():
            break
        time.sleep(0.2)
    print(f"\npoller polled the live LS: ready={backend.is_ready()}")

    with backend._cache_lock:
        snap = dict(backend._health_cache)
    print("=== backend health cache (exactly what the router reads) ===")
    for mid, h in sorted(snap.items()):
        print(f"  {mid:<44} {h.status.value:<9} last_latency_ms={h.last_latency_ms}")

    # --- 3. Run the REAL selection 1000x and show the resulting traffic split ---
    n = 1000
    tally = collections.Counter(backend._select_endpoint() for _ in range(n))
    print(f"\n=== routing decision over {n} requests (driven by live verdicts) ===")
    for mid, c in tally.most_common():
        print(f"  {mid:<44} {c:>5} reqs ({100 * c / n:5.1f}%)   last_latency_ms={snap[mid].last_latency_ms}")
    print("\nExpect: HEALTHY endpoints get the traffic (UNKNOWN/DEGRADED only if none healthy);")
    print("within the healthy tier, ~ proportional to 1 / last_latency_ms (fastest gets the most).")
finally:
    backend.shutdown()
