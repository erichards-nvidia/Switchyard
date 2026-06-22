# Datadog Routing Spans

Switchyard's latency-aware router (`LatencyServiceLLMBackend`) emits custom
**Datadog APM spans** around the two hot-path decisions a proxy operator cares
about: *which endpoint did we route to*, and *what happened on the upstream
call*. They make per-request routing behaviour visible in APM — complementing
the aggregate Prometheus counters (see [metrics_reference.md](metrics_reference.md))
and the per-event Loki failure log (see [error_events_loki.md](error_events_loki.md)).

This page is the integration guide for the proxy that embeds Switchyard.

## TL;DR

1. Install the optional extra so `ddtrace` is present:

   ```bash
   pip install "switchyard[tracing]"
   # or
   uv add "switchyard[tracing]"
   ```

2. Run the proxy with Datadog tracing enabled as you already do (e.g.
   `ddtrace-run python -m your_proxy`, or however your service initializes
   `ddtrace`). **No Switchyard-specific wiring is required.**

3. The routing spans appear as **child spans of your existing request span** in
   the APM flame graph, tagged as described below.

That's it. Switchyard uses the process-global `ddtrace` tracer, so its spans
nest under whatever span your proxy has active when it calls into Switchyard —
context propagation is automatic.

## Zero-dependency by default

`ddtrace` is **optional**. When it is not installed, `switchyard.lib.tracing`
degrades to a complete no-op with no overhead, and the routing path behaves
exactly as before. So:

- `pip install switchyard` (no extra) → no spans, no `ddtrace` dependency.
- `pip install "switchyard[tracing]"` → spans are emitted when a Datadog tracer
  is active in the process.

There is no feature flag to manage: presence of `ddtrace` + an active tracer is
the switch.

## Spans

Two spans are created per upstream attempt. On a request that retries, you will
see one pair per attempt.

| Operation name | Wraps |
|---|---|
| `switchyard.route_decision` | Endpoint selection (health-tier choice + inverse-latency pick + retry dedup) |
| `switchyard.upstream_attempt` | A single upstream LLM call and its outcome |

## Tag reference

### `switchyard.route_decision`

| Tag | Type | Meaning |
|---|---|---|
| `switchyard.model` | string | The model the client requested (the routing key), not the endpoint chosen. |
| `switchyard.candidate_endpoints` | string | Comma-separated endpoint IDs the picker chose among (the winning health tier). |
| `switchyard.selected_endpoint` | string | The endpoint ID selected for this attempt. |
| `switchyard.was_fastest_selected` | bool | Whether the selected endpoint had the lowest known `last_latency_ms` among the candidates. `false` when no candidate has a latency sample (selection was uniform), a retry dedup forced a different pick, or the endpoint came from a session-affinity pin (latency weighting was bypassed). |
| `switchyard.affinity_hit` | bool | Whether the endpoint was reused from a session-affinity pin (a prior turn of this conversation) rather than chosen by the latency-aware picker. Always `false` when `session_affinity` is disabled. |
| `switchyard.latency_service_poll_age_ms` | float | Milliseconds since the last successful Latency Service health poll. **Omitted** before the first successful poll (stale-health signal). |

### `switchyard.upstream_attempt`

| Tag | Type | Meaning |
|---|---|---|
| `switchyard.model` | string | The client-requested model (same as above). |
| `switchyard.selected_endpoint` | string | The endpoint this attempt called. |
| `switchyard.retry_count` | int | 0-based attempt index (`0` = first try, `1` = first retry, …). |
| `switchyard.outcome` | string | `success`, `retryable_error` (HTTP 429/500/504 or a non-HTTP failure), or `other_error` (other 4xx/5xx). |
| `switchyard.upstream_status_code` | int | Upstream HTTP status (`200` on success). **Omitted** for non-HTTP failures (network error, pre-status timeout). |
| `switchyard.error_code` | string | The upstream status rendered as a label (`"429"`, `"500"`, …), or `"none"` for a non-HTTP failure. **Absent** on success. |

The `outcome` / `error_code` values use the same classification as the
`switchyard_upstream_attempts_total` Prometheus metric, so dashboards and traces
line up.

## Using it in Datadog APM

- The spans show up under the operation names above, parented to your proxy's
  request span — open a trace and they appear inline in the flame graph.
- Useful facets: `switchyard.outcome`, `switchyard.selected_endpoint`,
  `switchyard.was_fastest_selected`, `switchyard.retry_count`.
- Example questions you can now answer:
  - *Which endpoint is absorbing retries?* group `switchyard.upstream_attempt`
    by `switchyard.selected_endpoint`, filter `switchyard.retry_count:>0`.
  - *How often does inverse-latency steering pick the front-runner?* ratio of
    `switchyard.was_fastest_selected:true` over all `switchyard.route_decision`
    spans.
  - *Are routing verdicts stale?* watch `switchyard.latency_service_poll_age_ms`
    climb when the Latency Service is unreachable.

## Scope

These spans cover the **latency-aware router** path
(`LatencyServiceLLMBackend`). Other backends are not instrumented by this
feature.
