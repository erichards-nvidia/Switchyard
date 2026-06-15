---
name: switchyard-latency-router-e2e
description: Use when verifying or e2e-testing the latency-aware router (`LatencyServiceLLMBackend`) — confirming it pulls health verdicts from the Latency Service and routes traffic accordingly (tier preference + inverse-latency weighting + 4xx fail-fast). Triggers on "test/verify the latency router", "is latency-aware routing still working", "mock the latency service", "does it route to inference-api based on the Latency Service", "run the latency router e2e".
---

# Switchyard Latency-Router E2E Testing

How to prove the latency-aware router (`LatencyServiceLLMBackend`) actually pulls
status from a Latency Service and steers traffic. Three tiers, cheapest first —
run the lowest tier that answers the question. The same ladder in prose lives in
`docs/latency_service_routing_design.md` (the "Testing the router" section).

## The poll contract (what "pulling status" means)

`HealthPoller` (`switchyard/lib/backends/health_poller.py`, daemon thread, every
`poll_interval_s`) does exactly:

```
GET {latency_service_url}/v1/endpoints/health?endpoint_ids=<id>&endpoint_ids=<id>…
    timeout = poll_timeout_s,  NO auth header
→ {"endpoint_health": {"<model_id>": {"status": "healthy|degraded|unknown",
                                      "last_latency_ms": <float|null>}}}
```

It writes each verdict into a lock-guarded cache (only for configured model ids).
**Any failure → every endpoint reset to `unknown`** (random-routing fallback, never
stale data). The request path reads that cache: tier `HEALTHY > UNKNOWN > DEGRADED`,
then within the tier `P(endpoint) ∝ 1 / last_latency_ms` (uniform if any latency is
null/≤0). Upstream `4xx` fail fast; `5xx`/`429`/`408`/network fail over to another
endpoint.

## Tier 1 — offline unit suite (no keys, seconds)

The routing logic is fully covered offline:

```bash
uv run pytest -p no:randomly \
  tests/test_latency_service_llm_backend.py \
  tests/test_latency_service_health_metrics.py \
  tests/test_latency_service_spans.py \
  tests/test_latency_service_stats_metrics.py \
  tests/test_session_key.py \
  tests/test_outcome_metrics.py \
  tests/test_upstream_error_passthrough.py
```

Covers selection, tiering, inverse-latency weighting, retry/fail-fast, session
affinity, the health poller, metrics, spans, and upstream-status passthrough.

## Tier 2 — in-repo integration test (real LLM calls)

`tests/e2e/test_latency_service_llm_backend.py` (marked `integration`): an
in-process mock Latency Service supplies verdicts; the LLM calls go to a real
backend (NVIDIA Inference Hub). Requires `NVIDIA_API_KEY`, else every test skips.

```bash
NVIDIA_API_KEY=nvapi-... uv run pytest tests/e2e/test_latency_service_llm_backend.py -v
```

## Tier 3 — real-world routing proof

### A. Mock LS → real `inference-api.nvidia.com` (no key needed)

`scripts/mock_ls_demo.py` stands up an in-process mock Latency Service, points a
real `LatencyServiceLLMBackend` at `inference-api.nvidia.com`, and prints: the
health cache it pulled, the routing distribution over 1000 requests (matches
`1/latency`, degraded excluded), re-routing when the mock verdicts change, and a
real dispatch to the host.

```bash
uv run python .agents/skills/switchyard-latency-router-e2e/scripts/mock_ls_demo.py
```

A keyless dispatch returns **HTTP 401** — that *confirms* the request reached
`inference-api` and that the `4xx` fail-fast fired (one attempt, no retry). With a
valid `NVIDIA_API_KEY` in the environment it returns a real completion instead.

### B. Live Latency Service poll + decision (no key needed)

`scripts/live_check.py` polls a real Latency Service exactly as `HealthPoller`
does and prints the live verdicts + the resulting routing distribution (no LLM
calls):

```bash
uv run python .agents/skills/switchyard-latency-router-e2e/scripts/live_check.py \
    https://<latency-service-host> [<endpoint-id> ...]
```

## Gotchas

- **Internal LS hosts resolve only on NVIDIA VPN.** `ih-latency-api-dev.nvidia.com`
  won't resolve off-net; `inference-api.nvidia.com` is public. Run live polls
  (Tier 3B) from a VPN-connected machine — Tier 3A works anywhere.
- **`401` from a keyless dispatch = routed correctly, no key** — not a routing bug.
- **Reading the result:** healthy endpoints should take ~all traffic (degraded only
  if there is no healthy tier), split ∝ `1 / last_latency_ms`. If every endpoint is
  `unknown`, the poll failed (host unreachable / wrong path / auth) — the poller
  resets to `unknown` on any error; check the LS URL.
- The poll sends **no auth header**. If your Latency Service requires auth, the poll
  fails and the router falls back to random routing.
