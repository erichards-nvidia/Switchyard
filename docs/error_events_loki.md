# Shipping Upstream Error Events to Loki

Switchyard's `/metrics` endpoint answers *how many* of each error code, but the
Prometheus data model stores aggregates — it carries no per-event timestamps. For
audit, replay, or a "what failed and when" panel, Switchyard also emits a structured
**per-event error log**: one JSON line per failed upstream attempt. This page is the
hand-off for whoever wires those events into Loki and builds the Grafana panels.

See also the observability section of the
[Latency Service Routing](routing_algorithms/latency_service_routing.md) and the
[Metrics Reference](metrics_reference.md) for the aggregate counter this log joins to.

## The data contract

Each failed upstream attempt logs one JSON object, on stdout, on the
`switchyard.upstream_errors` logger:

```json
{"event":"upstream_attempt_failed","timestamp":"2026-05-29T05:47:23.699695+00:00","model":"openai/gpt-5.5","attempt":1,"status_code":429,"code":"429","outcome":"retryable_error","error_type":"APIStatusError","error":"rate limited"}
```

| Field | Type | Notes |
|---|---|---|
| `event` | string | Always `upstream_attempt_failed`; filter on this. |
| `timestamp` | string | RFC3339 / ISO-8601, **UTC**, microsecond precision — the event time. |
| `model` | string | Endpoint id that failed. |
| `attempt` | int | 1-based attempt number within the request's retry loop. |
| `status_code` | int \| null | Raw upstream HTTP status; `null` for a non-HTTP failure (network, pre-status timeout). |
| `code` | string | `status_code` as a string, `"none"` for non-HTTP, or a clamped `"Nxx"` class. Mirrors the `code` label on `switchyard_upstream_attempts_total`. |
| `outcome` | string | `success` / `retryable_error` / `other_error` — same bucketing as the metric. |
| `error_type` | string | Exception class name. |
| `error` | string | Error message, capped at 500 characters. |

`code` and `outcome` deliberately mirror the metric labels, so an event in Loki joins
cleanly to a series in `switchyard_upstream_attempts_total`.

!!! note "Why the line is raw JSON"
    The message **is** a JSON object rather than a human sentence with structured fields,
    because Switchyard configures plain-text logging (`logging.basicConfig`) with no JSON
    formatter. Emitting the document as the message is what lets a Loki `| json` query
    parse it with zero deployment-side formatter config.

## Use the emitted timestamp (the important part)

There are **two** timestamps in play:

- **Loki entry time** — when the collector scraped/received the line. The default.
- **The `timestamp` field** — when the failure actually happened, stamped by Switchyard.

By default Loki's time axis uses the entry time, so the dashboard shows *scrape* time, not
*failure* time. To make the time axis (and event ordering, for audit/replay) reflect the
real event time, add a `timestamp` stage to the collector pipeline that parses the
`timestamp` field as `RFC3339Nano`.

### Promtail

```yaml
pipeline_stages:
  - json:
      expressions:
        event: event
        ts: timestamp
  - timestamp:
      source: ts
      format: RFC3339Nano   # parses microseconds + the +00:00 offset
```

### Grafana Alloy

```hcl
loki.process "switchyard" {
  forward_to = [loki.write.default.receiver]

  stage.json {
    expressions = { event = "event", ts = "timestamp" }
  }
  stage.timestamp {
    source = "ts"
    format = "RFC3339Nano"
  }
}
```

## Panel queries (LogQL)

Replace `{job="switchyard"}` with whatever stream selector identifies Switchyard in your
deployment (`container=`, `app=`, `namespace=` / `pod=`, …):

```logql
# Per-event error table. With the timestamp stage above, the time column is the
# actual failure time, not the scrape time.
{job="switchyard"} | json | event = "upstream_attempt_failed"

# Filter to a single status code.
{job="switchyard"} | json | event = "upstream_attempt_failed" | code = "429"

# Event count over time, by code — a log-derived panel.
sum by (code) (count_over_time({job="switchyard"} | json | event="upstream_attempt_failed" [$__auto]))
```

## Two things to get right

1. **Do not promote `model` or `error` to stream labels.** They are high-cardinality and
   will blow up Loki's index. Parse them at query time with `| json` (or use structured
   metadata). Only `timestamp` needs handling in the ingestion pipeline.
2. **For rates and distributions, prefer the Prometheus counter** —
   `sum by (code) (rate(switchyard_upstream_attempts_total{code!="200"}[5m]))` is cheaper
   and purpose-built (see the [Metrics Reference](metrics_reference.md)). Use this Loki log
   for *per-event detail* — exact timestamp, error message, audit/replay — not as the
   primary rate source.
