# Latency Routing Strategy Design Doc

**Latency-Aware Endpoint Routing for Redundant LLM Backends**
Version: 1.2

## 1. Purpose

Route requests across 1-to-N OpenAI-compatible endpoints serving the **same model**. Track per-endpoint latency, steer traffic away from slow or failing endpoints, and retry on error.

This is the **only strategy** in the Switchyard stack — it owns the full request lifecycle from intake to LLM call to response.

### Motivating scenario

Multiple endpoints serve the same model (e.g., vLLM instances across regions). At any time, one may be slow due to load or throttling. This strategy observes real request latencies, picks a healthy endpoint, and retries transparently on failure.

## 2. Design Goals

1. Route to healthy endpoints, avoid degraded ones.
2. React fast — one bad request is enough to steer away.
3. Support both streaming and non-streaming.
4. Recover automatically when a degraded endpoint improves.
5. Retry on error — the caller shouldn't see failures that another backend could have served.
6. Keep it simple.

### Non-goals

1. Different models across endpoints — use `RouteLLMStrategy` for that.
2. Active health checks — decisions based solely on observed latencies.

## 3. Architecture

```
Request → [LatencyRoutingStrategy] → Response
                   |
            ┌──────┼──────┐
            v      v      v
         Endpoint Endpoint Endpoint
            A       B       C
         (same model, different hosts)
```

Each endpoint is an `OpenAILLMClient` with its own `base_url`. All interchangeable.

## 4. Endpoint Health Model

Each endpoint is in one of three states (see `EndpointHealth` enum):

| State | Meaning | How to enter | How to leave |
|-------|---------|--------------|--------------|
| **UNKNOWN** | No data, or stale data | Initial state; or last measurement older than `staleness_threshold_s` | Receive a fresh measurement |
| **HEALTHY** | Recent measurement, within thresholds | Latency within both absolute and relative thresholds | Latency exceeds a threshold, or measurement goes stale |
| **DEGRADED** | Recent measurement exceeded thresholds, or error | Latency exceeds `degradation_threshold_s` or `relative_factor * best`; or any request error | Probe returns a good measurement after `probe_interval_s` |

### Why last-latency, not EMA

EMA smooths out spikes — that's exactly what we don't want. If an endpoint suddenly takes 15 seconds, we want to avoid it **immediately on the next request**. Last-latency gives the fastest possible reaction. The downside (one unlucky slow request taints an endpoint) is mitigated by the recovery mechanism.

### Degradation detection

An endpoint is marked `DEGRADED` when either check triggers:

1. **Absolute**: latency exceeds `degradation_threshold_s` (default 10s)
2. **Relative**: latency exceeds `relative_factor` (default 3x) times the best observed latency across all endpoints

Errors (timeouts, connection failures, HTTP 5xx) immediately mark `DEGRADED`.

### Staleness

An endpoint whose last measurement is older than `staleness_threshold_s` (default 120s) reverts to `UNKNOWN`. A stale "healthy" label is untrustworthy — we need fresh data. Staleness is resolved lazily at selection time, not by a background timer.

### Recovery

**From DEGRADED**: After `probe_interval_s` (default 60s), the next real user request is routed to the degraded endpoint as a probe. Good response → `HEALTHY`. Bad response → reset timer, stay `DEGRADED`.

**From UNKNOWN**: Probe candidate immediately — no waiting period. Preferred over `DEGRADED` endpoints.

## 5. Routing Behavior

On each request, the strategy resolves effective health for all endpoints, then selects one using this priority:

1. **Healthy pool**: Pick one at random. Random distributes load evenly and keeps measurements fresh across all endpoints (avoids funneling all traffic to a single "best" endpoint).
2. **Unknown probe**: If no healthy endpoints, pick an `UNKNOWN` endpoint (prefer never-measured ones for warmup).
3. **Degraded probe**: If a `DEGRADED` endpoint is due for probe (elapsed > `probe_interval_s`), pick it.
4. **All degraded fallback**: Pick the one with the lowest last-observed latency.

During **warmup** (fewer than `warmup_requests` per endpoint), all endpoints are `UNKNOWN` and get round-robin traffic to seed initial measurements.

## 6. Retry on Error

When a request fails (timeout, connection error, HTTP 5xx):

1. Mark the failed endpoint `DEGRADED`.
2. Re-run endpoint selection (failed endpoint now excluded).
3. Retry on the new endpoint.
4. Repeat up to `max_retries` (default 2) times.
5. If all retries exhausted, raise the last exception.

**Streaming caveat**: Retry only applies before any chunks have been yielded. Once the first chunk is sent, the response is committed — a mid-stream failure surfaces to the caller as-is.

## 7. Streaming

For non-streaming requests, total round-trip time is recorded after the response returns. For streaming, the response is wrapped in `LatencyMeasuringStream`, which records time-to-first-byte (TTFB) when the first chunk arrives. TTFB reflects endpoint responsiveness; total stream time is mostly a function of output length and is not useful for routing decisions.

## 8. Key Classes

| Class | Location | Role |
|-------|----------|------|
| `NemoSwitchyardLatencyRoutingStrategy` | `strategy/nemo_switchyard_latency_routing_strategy.py` | Main strategy — endpoint selection, latency recording, retry loop |
| `NemoSwitchyardLatencyRoutingStrategyConfig` | `config/nemo_switchyard_latency_routing_strategy_config.py` | Configuration dataclass |
| `EndpointHealth` | `strategy/nemo_switchyard_latency_routing_strategy.py` | Tri-state health enum |
| `EndpointState` | `strategy/nemo_switchyard_latency_routing_strategy.py` | Per-endpoint tracking data |
| `LatencyMeasuringStream` | `strategy/nemo_switchyard_latency_routing_strategy.py` | Async iterator wrapper for TTFB measurement |

### Configuration defaults

| Parameter | Default | Description |
|-----------|---------|-------------|
| `degradation_threshold_s` | 10.0 | Absolute latency ceiling |
| `relative_factor` | 3.0 | Degrade if > Nx the best |
| `probe_interval_s` | 60.0 | Seconds before probing a degraded endpoint |
| `staleness_threshold_s` | 120.0 | Revert to UNKNOWN if no measurement within this |
| `max_retries` | 2 | Retry on different endpoint up to N times |
| `warmup_requests` | 2 | Requests before an endpoint can be marked degraded |

## 9. Backend Integration — NVIDIA Inference Hub

Switchyard is deployed as a service within NVIDIA Inference Hub. It exposes a single endpoint to callers and internally fans out to multiple Inference Hub backend endpoints serving the same model.

```
Caller → [Auth Gateway] → [Switchyard @ Inference Hub] → Inference Hub Endpoint A
                                                       → Inference Hub Endpoint B
                                                       → Inference Hub Endpoint C
```

### Auth token handling

1. **Inbound auth**: Validated **before** the request reaches Switchyard. Inference Hub's existing auth gateway handles this — Switchyard does not perform token validation.

2. **Outbound auth**: Two options:
   - **Pass-through**: Forward the caller's original auth token to the backend.
   - **Service credential** (preferred): Switchyard uses its own service-level token to call backend endpoints, bypassing per-user auth. Decouples caller identity from backend access.

### Initial deployment targets

1. **Claude Opus 4.6 endpoints** — High demand from coding workloads. Multiple Inference Hub instances serve Opus 4.6; latency routing smooths out per-instance load spikes.

2. **GPT-series endpoints** — Broad usage across chat and agent workloads. Latency routing plus automatic retry gives immediate reliability improvement.
