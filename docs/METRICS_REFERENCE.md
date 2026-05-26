# Switchyard Metrics Reference

Operational reference for the Prometheus exposition served by a Switchyard
deployment. Pair with [`examples/prometheus/`](https://github.com/NVIDIA-dev/switchyard/tree/main/examples/prometheus) for
a drop-in scrape config and starter alert rules.

## Endpoint

| Property | Value |
|---|---|
| Path | `GET /metrics` (HTTP path is `/metrics`, **not** `/v1/metrics`) |
| Content-Type | `text/plain; version=0.0.4; charset=utf-8` |
| Format | Prometheus text format 0.0.4 |
| Auth | None — designed as a public scrape endpoint |
| Default scrape interval | 15s (the Latency Service poll cycle is 10s by default, so finer scrape resolution captures no extra state) |

A JSON variant of the same underlying data lives at `GET /v1/stats`, with
`GET /v1/routing/stats` as a backwards-compatible alias.

## Top-line gauges (no labels)

| Metric | Type | Meaning |
|---|---|---|
| `switchyard_total_requests` | gauge | Total upstream call attempts recorded since process start. **Per-attempt**, not per-client-request — one client request that retries-then-succeeds increments by 2. |
| `switchyard_total_errors` | gauge | Total upstream call attempts that errored, including those absorbed by retry. |

## Per-endpoint counters

The `model` label is the latency-service endpoint id (`openai/gpt-5.5`,
`azure_openai/gpt-5.5`, etc.).

The `tier` label is optional — present only when a routing factory
supplied one. The `random_routing` factory emits `tier="strong"|"weak"`;
the `latency_service` factory does not.

| Metric | Type | Meaning |
|---|---|---|
| `switchyard_requests_total{model}` | counter | Successful upstream call attempts per endpoint. |
| `switchyard_errors_total{model}` | counter | Failed upstream call attempts per endpoint (any cause). |
| `switchyard_prompt_tokens_total{model}` | counter | Prompt-token billing per endpoint. |
| `switchyard_completion_tokens_total{model}` | counter | Completion-token usage per endpoint. |
| `switchyard_cached_tokens_total{model}` | counter | Cached prompt tokens per endpoint. |
| `switchyard_cache_creation_tokens_total{model}` | counter | Cache-creation tokens per endpoint. |
| `switchyard_reasoning_tokens_total{model}` | counter | Reasoning tokens per endpoint. |

## Per-endpoint latency summaries

Each summary emits `{quantile="0.5"}` and `{quantile="0.99"}` rows plus
`_sum` and `_count`.

| Metric | Type | Meaning |
|---|---|---|
| `switchyard_model_call_latency_ms{model,quantile}` | summary | Upstream LLM call duration. |
| `switchyard_total_latency_ms{model,quantile}` | summary | End-to-end request latency (request entry → response complete). For streaming responses this is full-turn time, **not** time-to-first-token. |

## Routing overhead (global, no model label)

| Metric | Type | Meaning |
|---|---|---|
| `switchyard_routing_overhead_ms{quantile}` | summary | `total_latency − backend_latency`, across all calls. Bundles format translation, endpoint selection, body mutation, response wrapping, and retry wall time. |

Healthy traffic typically sits at p50 ≈ 0.4 ms, p99 ≈ 0.6 ms.

## Latency Service state (gauges — latency-service chains only)

Published from the in-memory health cache the `LatencyServiceLLMBackend`
maintains, refreshed on each successful poll of the Latency Service.

| Metric | Type | Meaning |
|---|---|---|
| `switchyard_endpoint_status{model,status}` | gauge | Current Latency Service verdict per endpoint. `status` is one of `healthy`, `degraded`, `unknown`. Exactly one row per `model` is `1`; the rest are `0`, so `sum by (status)` gives a clean count of endpoints in each state. |
| `switchyard_endpoint_last_latency_ms{model}` | gauge | Last latency sample the Latency Service reported for this endpoint. **Absent** when the upstream reported `null` — absence is meaningful. |

## Latency Service poll health (no labels — latency-service chains only)

| Metric | Type | Meaning |
|---|---|---|
| `switchyard_latency_service_poll_ok` | gauge | `1` iff the most recent poll succeeded. `0` means the next routing decisions are based on the cache-reset-to-unknown fallback state. |
| `switchyard_latency_service_poll_age_seconds` | gauge | Monotonic seconds since the last successful poll. **Absent** before the first success — combined with `poll_ok=0`, this distinguishes "never polled" from "polled but recently failed". |
| `switchyard_latency_service_polls_total` | counter | Total successful polls since process start. |
| `switchyard_latency_service_poll_failures_total` | counter | Total failed poll attempts. Each failure resets every endpoint in the cache to `unknown`. |

## Outcome counters for error-rate ratios

The `outcome` label takes exactly three values:

* `success` = HTTP 2xx
* `retryable_error` = HTTP 429 / 500 / 504
* `other_error` = everything else (400, 401, 403, 422, …)

| Metric | Type | Meaning |
|---|---|---|
| `switchyard_client_responses_total{outcome}` | counter | HTTP responses returned to clients on the LLM-serving routes (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`). The denominator for the **router-served** error rate. |
| `switchyard_upstream_attempts_total{outcome}` | counter | Individual upstream call attempts. One client request can produce N attempts via retry. The denominator for the **direct-to-endpoint** baseline error rate. |
| `switchyard_router_retry_recovered_total` | counter | Requests whose first upstream attempt failed but a subsequent attempt succeeded — direct evidence the routing logic rescued the request. |

## Computing the success-criterion ratios

```promql
# Router error rate (the rate clients see)
router_error_rate =
  sum(rate(switchyard_client_responses_total{outcome="retryable_error"}[5m]))
  / sum(rate(switchyard_client_responses_total[5m]))

# Direct-endpoint error rate (what clients would have seen without the router)
direct_error_rate =
  sum(rate(switchyard_upstream_attempts_total{outcome="retryable_error"}[5m]))
  / sum(rate(switchyard_upstream_attempts_total[5m]))

# Headline metric: positive value means the router is reducing client errors
error_rate_reduction = direct_error_rate − router_error_rate

# Live Endpoint Routing rescue rate
rate(switchyard_router_retry_recovered_total[5m])

# Traffic share per endpoint (sanity-check inverse-latency weighting)
sum by (model) (rate(switchyard_requests_total[5m]))
  / ignoring(model) group_left sum(rate(switchyard_requests_total[5m]))
```

The ready-to-deploy alert rules implementing these expressions live in
[`examples/prometheus/switchyard.rules.yaml`](https://github.com/NVIDIA-dev/switchyard/blob/main/examples/prometheus/switchyard.rules.yaml).

## Cardinality

All labels are bounded enums — no per-request or per-user values escape
into label space.

| Label | Values | Where |
|---|---|---|
| `model` | One per configured endpoint, typically 2–6 per deployment. | All per-endpoint metrics. |
| `status` | Exactly 3: `healthy`, `degraded`, `unknown`. | `switchyard_endpoint_status` |
| `outcome` | Exactly 3: `success`, `retryable_error`, `other_error`. | Outcome counters |
| `quantile` | Exactly 2: `0.5`, `0.99`. | All summaries |
| `tier` | Small enumerated set, optional. Not emitted by latency-service chains. | Per-endpoint counters/summaries on routing chains that supply it |

For a latency-service deployment with `N` endpoints, expect roughly
`11N + 15` series — about 37 series for two endpoints. Well within
single-Prometheus capacity.

## Triage cheatsheet

| Symptom on `/metrics` | Likely cause |
|---|---|
| `model="<unknown>"` rows appear | The per-endpoint attribution wiring regressed — `ctx.selected_model` is not being set by the backend. |
| All counters at 0 after warm-up | Server just started with no traffic, or the scraper is hitting the wrong port. |
| `switchyard_latency_service_poll_ok` stuck at `0` | DNS / network unreachability to the Latency Service, **or** a schema mismatch on the LS response. Check server logs for `"Health poller: failed to reach Latency Service"`. |
| `switchyard_endpoint_last_latency_ms{...}` absent for an endpoint | The Latency Service reported `last_latency_ms: null`, or the endpoint was not returned in the most recent poll response. |
| `switchyard_routing_overhead_ms_count` stuck at `0` | The backend is not publishing `ctx.backend_call_latency_ms` (regression of the Python-backend routing-overhead wiring). |
| `switchyard_client_responses_total{outcome="retryable_error"}` rising | Either the upstream is genuinely flaky (cross-check `switchyard_endpoint_status`), or retries are exhausting (compare with `switchyard_router_retry_recovered_total` rate). |
