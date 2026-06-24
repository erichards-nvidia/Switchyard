# Latency Service Routing

The **latency-aware router** (`type: latency_service`) routes each request to one of
several equivalent endpoints, biasing traffic toward whichever endpoint a central
**Latency Service** most recently observed as healthy and fast. It is the production
routing policy for NVIDIA Inference Hub deployments, where a separate Latency Service
owns heartbeat probing and statistical latency profiling, and Switchyard consumes its
verdicts to make per-request steering decisions.

This document explains how the router works, the design choices behind it, and how to
configure and operate it.

## When to use it

Use `latency_service` when you have **multiple interchangeable endpoints** serving the
same logical model (e.g. the same model behind different providers or regions) and you
want Switchyard to:

- bias traffic toward the lowest-latency healthy endpoint,
- automatically steer away from degraded endpoints, and
- retry on a different endpoint when one fails — without the client ever seeing it.

If you only have a single backend, use `passthrough`. If you want a fixed weighted
strong/weak split for benchmarking, use [Random Routing](random_routing.md).

## Architecture

The router is implemented as a single custom `LLMBackend`,
`LatencyServiceLLMBackend` (`switchyard/lib/backends/latency_service_llm_backend.py`),
rather than a monolithic routing strategy. It slots into the standard four-role chain:

```
[RequestProcessor*] → LatencyServiceLLMBackend → [ResponseProcessor*] → TranslationEngine
```

The backend owns four things:

1. **A pool of `OpenAILLMClient` instances**, one per configured endpoint, keyed by the
   endpoint's `model` ID.
2. **A thread-safe in-memory health cache** (`dict[str, EndpointHealth]` guarded by a
   `threading.Lock`).
3. **A background `HealthPoller` daemon thread**
   (`switchyard/lib/backends/health_poller.py`) that refreshes the cache from the
   Latency Service.
4. **Endpoint-selection + retry logic** on the request hot path.

Inbound format translation (Anthropic Messages / OpenAI Responses → OpenAI Chat) is
delegated to the Rust `TranslationEngine`, so the backend transparently accepts any
inbound wire format and only ever speaks OpenAI Chat Completions upstream.

### Two-clock design: poll loop vs. hot path

The defining property of this router is that **health polling and request serving run on
separate clocks**:

- The **`HealthPoller` daemon thread** is the only thing that ever talks to the Latency
  Service. It polls on a fixed interval and *writes* verdicts into the cache.
- The **request hot path** only ever *reads* the cache (under the lock). It never makes a
  network call to the Latency Service.

This means health awareness adds **zero per-request latency** — selection is a dictionary
read and a weighted random pick. The poller is a plain daemon thread (not an asyncio
task) so its lifecycle is trivial — it starts when the backend is constructed and dies
with the process — and its synchronous `httpx.Client` never contends with the event loop
serving requests.

## The health poller

`HealthPoller` polls `{latency_service_url}/v1/endpoints/health` every `poll_interval_s`
seconds (default 10s), passing the configured endpoint IDs as `endpoint_ids` query
params. The Latency Service responds with a verdict and a latency sample per endpoint:

```json
{
  "endpoint_health": {
    "openai/gpt-5.5":       {"status": "healthy",  "last_latency_ms": 420.0},
    "azure_openai/gpt-5.5": {"status": "degraded", "last_latency_ms": 980.0}
  }
}
```

Each cache entry is an `EndpointHealth` snapshot carrying the discrete `status` and the
most recent `last_latency_ms`. The status enum is the **shared contract** between
Switchyard and the Latency Service — both sides must agree on these three string values:

| Status | Meaning |
|---|---|
| `healthy` | Endpoint is up and within latency expectations. |
| `degraded` | Endpoint is reachable but slow or partially failing. |
| `unknown` | No current verdict (warming up, or fallback after a poll failure). |

### Failure handling: fall back to UNKNOWN, not stale data

If a poll fails for any reason (DNS, network, timeout, non-2xx, or a schema mismatch on
the response), the poller **resets every endpoint in the cache to `UNKNOWN`** rather than
leaving stale verdicts in place. With every endpoint at `UNKNOWN`, the router degrades to
uniform random routing across the full pool — the safe default when health information is
unavailable. Acting on stale "healthy" data after the Latency Service has gone dark would
be strictly worse.

`last_latency_ms` is `None` before the first successful poll and whenever the Latency
Service reports it as null.

## Endpoint selection

On each request, `_select_endpoint()` picks a `model` ID from the cache in two steps:

### 1. Tier preference: `HEALTHY > UNKNOWN > DEGRADED`

Endpoints are bucketed by status, and the router picks from the **best non-empty tier**.
`UNKNOWN` is deliberately preferred over `DEGRADED`: an endpoint we have no verdict for is
a better bet than one the Latency Service explicitly flagged as degraded.

### 2. Within a tier: inverse-latency weighted random

Within the chosen tier, `_pick_by_latency()` selects an endpoint with probability
proportional to `1 / last_latency_ms` — so an endpoint the Latency Service recently saw
at 200 ms receives roughly twice the traffic of one at 400 ms. This is **weighted random,
not always-pick-the-fastest**, which spreads load and avoids stampeding a single endpoint.

The picker falls back to **uniform random** within the tier when:

- there is only one candidate, or
- any candidate's `last_latency_ms` is unknown (`None`), or
- any sample is non-positive (defensive — the Latency Service should never report ≤ 0).

This keeps behavior predictable while the poller is warming up or when the upstream
reports nulls.

### 3. Optional: session affinity (sticky routing)

By default the router picks per **turn** — every request runs the tier + latency steps
above independently. For a multi-turn conversation this interleaves endpoints, which lets
each endpoint's upstream prompt/KV cache lapse and forces expensive cache *re-writes* on
the next turn that lands there.

Set `session_affinity: true` to route per **conversation** instead: the latency-aware
picker decides only the **first** turn, then that conversation is pinned to the endpoint
that served it and every later turn reuses it (the affinity fast-path bypasses tier +
latency selection entirely). The upstream cache stays warm for the life of the
conversation.

- **Conversation identity.** A streaming proxy holds no session ID — the client re-sends
  the full history each turn. `session_key_from_body()`
  (`switchyard/lib/session_key.py`) derives a stable key by hashing the prefix the harness
  never rewrites: the system prompt + the first user message. Later turns only append, so
  every turn of one conversation hashes the same; distinct conversations differ.
- **Health overrides the pin.** A pin is reused only while its endpoint is `HEALTHY` or
  `UNKNOWN`. If it goes `DEGRADED` (or the call fails this request), the next turn
  re-routes through normal selection and re-pins to whatever serves it — locality yields
  to health, so a session is never funneled into a failing endpoint.
- **Bounded memory.** Pins live in an in-process LRU map capped at `affinity_max_sessions`
  (default `10_000`); the least-recently-used pin is evicted past the cap. The map is per
  process — a multi-worker deployment may pin the same conversation differently per
  worker; for cross-worker stickiness, front the workers with a session-affinity load
  balancer or a shared pin store.

The `switchyard.route_decision` span tags each pick with `switchyard.affinity_hit` so you
can measure the warm-reuse rate. Affinity is **off by default**: existing per-turn latency
routing is unchanged unless opted in.

The deterministic LLM-classifier route also supports `affinity_warmup_turns` to delay
when a tier becomes sticky. Latency-service routing does **not** use that knob: its
affinity objective is endpoint cache reuse, so it pins after the first successful
endpoint selection.

## Retry and failover

A single client request may try up to `1 + max_retries` endpoints (default `max_retries`
is 2, so 3 attempts). On each attempt:

1. Select an endpoint. If selection returns one already tried this request (and untried
   endpoints remain), pick uniformly at random from the **untried** set — dedup prevents
   wasting an attempt re-hitting an endpoint that just failed.
2. Stamp the endpoint's `upstream_model` into `body["model"]` and call the upstream.
3. On a **transient** failure — `429` (rate limit), `408` (request timeout), any `5xx`,
   or a network / pre-status / SDK error — log it, record the error in stats, increment
   the outcome metric, and continue to the next endpoint. These are exactly the faults a
   health-aware router should absorb by trying a different endpoint.
4. On a **4xx client error** (`400`, `401`, `403`, `404`, `409`, `413`, `415`, `422`, …)
   the loop **fails fast** — it does *not* retry. The request itself is malformed or
   unauthorized, so every replica rejects the same payload identically; retrying only adds
   latency before surfacing the same status. (Context-window overflow surfaces as a `400`
   here and is also passed straight through — the `latency_service` route does not
   participate in the chain-level evict-and-retry described in
   [Context-Window Handling](../context_window.md).)

If an attempt succeeds **after** at least one failure, the router records a
`retry_recovered` outcome — direct evidence the steering logic rescued a request that
would otherwise have failed.

Whenever the request ends on an upstream HTTP error — a fail-fast 4xx or an exhausted
retryable error (e.g. a `401` from a bad key) — the backend records the upstream status
code and body on `ctx` so the endpoint passes the real upstream status through to the
client rather than masking it as a generic `500`.

## Configuration

The router is configured entirely in a routing-profiles YAML bundle — there are no
policy-specific CLI flags. Run it with:

```bash
switchyard --routing-profiles my_routes.yaml -- serve --port 4100
```

### Config schema

`LatencyServiceBackendConfig`
(`switchyard/lib/config/latency_service_backend_config.py`):

| Field | Default | Purpose |
|---|---|---|
| `latency_service_url` | `""` | Base URL of the Latency Service. |
| `endpoints` | `[]` | The endpoints to route across (see below). At least one is required. |
| `poll_interval_s` | `10.0` | How often the background poller refreshes health. |
| `poll_timeout_s` | `5.0` | Timeout for each health API call. |
| `max_retries` | `2` | Extra endpoints to try on failure (total attempts = `1 + max_retries`). |
| `session_affinity` | `false` | Pin each conversation to one endpoint after the first turn (sticky routing — keeps the upstream cache warm). See [Endpoint selection §3](#3-optional-session-affinity-sticky-routing). |
| `affinity_max_sessions` | `10_000` | LRU cap on the in-process pin map when `session_affinity` is on. |
| `enable_stats` | `true` | Wire the stats processors + `/metrics` exposition. |

Each `LatencyServiceEndpoint`:

| Field | Required | Purpose |
|---|---|---|
| `model` | yes | **Latency Service lookup key** — must be unique across the endpoint list. Also the value stamped into `body["model"]` unless `upstream_model` is set. |
| `upstream_model` | no | Override for `body["model"]` sent upstream. Defaults to `model`. |
| `api_key` | no | API key for the backing LLM API (fallback in BYO-key mode). |
| `base_url` | no | Base URL for the backing LLM API (include `/v1`). |
| `timeout` | no | Per-request timeout in seconds. |

### Why two `model` fields?

The Latency Service registers each endpoint under an ID *it* picked (e.g.
`openai/gpt-5.5`). The upstream gateway may expect a different namespaced name for the
same destination (e.g. `openai/openai/gpt-5.5`). So:

- **`model`** is the Latency Service lookup key (and the metrics label).
- **`upstream_model`** is what gets stamped into `body["model"]` on the outbound call.

When they're equal, `upstream_model` can be omitted.

### Example

```yaml
routes:
  gpt-5.5:
    type: latency_service
    latency_service_url: https://ih-latency-api-dev.nvidia.com
    poll_interval_s: 10.0
    poll_timeout_s: 5.0
    max_retries: 2
    endpoints:
      - model: openai/gpt-5.5                   # Latency Service endpoint_id
        upstream_model: openai/openai/gpt-5.5   # upstream model name to call
        base_url: https://inference-api.nvidia.com/v1
        api_key: ${NVIDIA_API_KEY}
      - model: azure_openai/gpt-5.5
        upstream_model: azure/openai/gpt-5.5
        base_url: https://inference-api.nvidia.com/v1
        api_key: ${NVIDIA_API_KEY}
```

A runnable version of this config, with extensive inline notes, lives at
[`experiments/latency_routing.yaml`](https://github.com/NVIDIA-dev/switchyard/blob/main/experiments/latency_routing.yaml).
A production-style Kubernetes manifest lives at
[`examples/k8s/latency-aware-deployment.yaml`](https://github.com/NVIDIA-dev/switchyard/blob/main/examples/k8s/latency-aware-deployment.yaml).

### BYO-key (multi-tenant) mode

When clients send their own `Authorization: Bearer <key>` (or `x-api-key`) header, that
key is forwarded as the upstream credential for that request, and the YAML `api_key:`
becomes a fallback used only when the caller omits the header. This is the multi-tenant
deployment pattern: the manifest holds no real credential and each user supplies their
own. Precedence is **`Authorization` > `x-api-key` > YAML `api_key`**.

## Observability

When `enable_stats` is `true` (the default), `LatencyServiceProfileConfig` wires a
`StatsRequestProcessor` + `StatsResponseProcessor` pair sharing one `StatsAccumulator`.
Because `LatencyServiceLLMBackend` is a Python-only backend, profile assembly cannot wrap
it with the Rust-native `StatsLlmBackend`; instead it records success / error /
call-latency in-place into the same accumulator the response processor records token usage
into. It also sets `ctx.selected_model` and `ctx.backend_call_latency_ms` so per-endpoint
attribution and routing-overhead figures land correctly on `/metrics`.

The backend publishes its in-memory health cache and poll-loop health to `/metrics`:

| Metric | Type | Meaning |
|---|---|---|
| `switchyard_endpoint_status{model,status}` | gauge | Current verdict per endpoint; exactly one status row per model is `1`. |
| `switchyard_endpoint_last_latency_ms{model}` | gauge | Last latency sample per endpoint. Absent when the upstream reported null. |
| `switchyard_latency_service_poll_ok` | gauge | `1` iff the most recent poll succeeded. |
| `switchyard_latency_service_poll_age_seconds` | gauge | Seconds since the last successful poll. Absent before the first success. |
| `switchyard_latency_service_polls_total` | counter | Total successful polls. |
| `switchyard_latency_service_poll_failures_total` | counter | Total failed polls; each resets the cache to `unknown`. |
| `switchyard_affinity_hits_total` | counter | Turns served by an existing session-affinity pin (warm reuse). **Emitted only when `session_affinity` is on.** |
| `switchyard_affinity_misses_total` | counter | First/unpinnable turns routed by the latency-aware picker while affinity was on. Reuse rate = `hits / (hits + misses)`. **Emitted only when `session_affinity` is on.** |

See the [Metrics Reference](../metrics_reference.md) for full label semantics, PromQL recipes
(traffic share per endpoint, retry-rescue rate), and a triage cheatsheet.

### Per-event error log (Loki)

`/metrics` answers *how many* of each error code, but Prometheus stores aggregates — it
carries no per-event timestamps. For audit, replay, or a "what failed and when" panel,
each failed upstream attempt also emits one structured JSON line on the
`switchyard.upstream_errors` logger
(`switchyard/lib/endpoints/upstream_error_log.py`):

```json
{"event":"upstream_attempt_failed","timestamp":"2026-05-29T12:00:00+00:00","model":"openai/gpt-5.5","attempt":1,"status_code":429,"code":"429","outcome":"retryable_error","error_type":"APIStatusError","error":"..."}
```

`code` and `outcome` mirror the labels on `switchyard_upstream_attempts_total`, so the log
joins cleanly to the counter; `status_code` is `null` (and `code="none"`) for a non-HTTP
failure. Because the deployment uses plain-text logging, the message *is* the JSON object —
a Loki query parses it with `| json` and zero formatter config:

```logql
{app="switchyard"} | json | event="upstream_attempt_failed"
```

`is_ready()` returns `True` once the poller has completed at least one successful poll —
useful as a readiness gate during startup.

## Testing the router

Three tiers, cheapest first. The `switchyard-latency-router-e2e` skill carries the
runnable commands and helper scripts for each.

1. **Offline unit suite** (no keys): `tests/test_latency_service_*.py`,
   `tests/test_session_key.py`, `tests/test_outcome_metrics.py`, and
   `tests/test_upstream_error_passthrough.py` — full coverage of selection, tiering,
   inverse-latency weighting, retry/fail-fast, session affinity, the health poller,
   metrics, and spans.
2. **In-repo integration** (`tests/e2e/test_latency_service_llm_backend.py`, marked
   `integration`): an in-process mock Latency Service feeds verdicts while the LLM
   calls hit a real backend. Requires `NVIDIA_API_KEY` (skips without it).
3. **Real-world**: point a real backend at a mock or live Latency Service and confirm
   it routes. A mock LS pointed at `inference-api.nvidia.com` proves the
   poll → tier → weighting path with no API key — a keyless dispatch returns `401`,
   which confirms traffic reached the host. Internal Latency Service hosts (e.g.
   `ih-latency-api-dev.nvidia.com`) resolve only on NVIDIA VPN.

## Source map

| File | Responsibility |
|---|---|
| `switchyard/lib/backends/latency_service_llm_backend.py` | Selection, session-affinity pins, retry, stats/metrics emission, per-attempt error log. |
| `switchyard/lib/session_key.py` | `session_key_from_body()` — stable per-conversation key for session affinity. |
| `switchyard/lib/endpoints/upstream_error_log.py` | Structured per-attempt failure log (`switchyard.upstream_errors`, Loki). |
| `switchyard/lib/backends/health_poller.py` | `EndpointHealthStatus`, `EndpointHealth`, `HealthPoller` daemon. |
| `switchyard/lib/config/latency_service_backend_config.py` | `LatencyServiceEndpoint`, `LatencyServiceBackendConfig`. |
| `switchyard/lib/profiles/latency_service.py` | `LatencyServiceProfileConfig` — profile assembly + stats wiring. |
| `tests/test_latency_service_llm_backend.py` | Selection, retry, tier-preference tests. |
| `tests/test_latency_service_health_metrics.py` | Poller and metrics tests. |
