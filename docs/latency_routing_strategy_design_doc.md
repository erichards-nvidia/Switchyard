# Latency Routing Strategy Design Doc

**Latency-Aware Endpoint Routing for Redundant LLM Backends**
Version: 1.0

## 1. Purpose

This strategy routes requests across 1-to-N OpenAI-compatible endpoints that serve the **same underlying model**. It tracks per-endpoint latency and steers traffic away from slow endpoints.

Implemented as a `NemoSwitchyardStrategy` subclass. Slots into the strategy chain in the same position as `NemoSwitchyardOpenAIClientStrategy`. All surrounding strategies work unchanged.

### Motivating scenario

Multiple endpoints serve the same model (e.g., vLLM instances across regions). At any time, one may be slow due to load or throttling. This strategy observes real request latencies and picks the fastest healthy endpoint for the next request.

## 2. Design Goals

1. Route to the lowest-latency endpoint among equivalent backends.
2. React fast to degradation — one bad request is enough to steer away.
3. Support both streaming and non-streaming.
4. Recover automatically when a degraded endpoint improves.
5. On error, automatically retry on a different endpoint — the caller shouldn't see failures that another backend could have served.
6. Keep it simple — no stats endpoints, no percentile tracking, no complex math.

### Non-goals

1. Different models across endpoints — use `RouteLLMStrategy` for that.
2. Active health checks — decisions based solely on observed latencies.

## 3. Architecture

```
Request -> [LatencyRoutingStrategy] -> Response
                   |
            ┌──────┼──────┐
            v      v      v
         Endpoint Endpoint Endpoint
            A       B       C
         (same model, different hosts)
```

Each endpoint is an `OpenAILLMClient` with its own `base_url`. All interchangeable.

## 4. Latency Tracking

### What to measure

- **Non-streaming**: Total round-trip time.
- **Streaming**: Time to first byte (TTFB). TTFB reflects endpoint responsiveness; total stream time is mostly a function of output length.

### Per-endpoint state

Minimal. Last measured latency, a health status enum, and a timestamp:

```python
class EndpointHealth(enum.Enum):
    HEALTHY = "healthy"      # Recent measurement, within thresholds
    DEGRADED = "degraded"    # Recent measurement exceeded thresholds, or error
    UNKNOWN = "unknown"      # No data yet, or last measurement is stale

@dataclass
class EndpointState:
    last_latency_s: float = 0.0       # Most recent latency measurement
    last_measured_at: float = 0.0     # time.monotonic() of last measurement
    health: EndpointHealth = EndpointHealth.UNKNOWN
    degraded_at: float = 0.0          # time.monotonic() when marked degraded
    request_count: int = 0            # Total requests (for warmup)
```

### Staleness

An endpoint whose last measurement is older than `staleness_threshold_s` (default 120s) reverts to `UNKNOWN`. This covers cases where traffic patterns shift and an endpoint simply stops receiving requests — its old "healthy" label becomes stale and untrustworthy.

`UNKNOWN` endpoints are treated as lower priority than `HEALTHY` but higher priority than `DEGRADED`: the strategy prefers known-good endpoints, but will probe unknowns before falling back to known-bad ones.

### Why last-latency, not EMA

EMA smooths out spikes — that's exactly what we don't want. If an endpoint suddenly takes 15 seconds, we want to avoid it **immediately on the next request**, not wait for the average to drift up over several requests. Last-latency gives the fastest possible reaction to degradation.

The downside (one unlucky slow request taints an endpoint) is mitigated by the probe/recovery mechanism: within `probe_interval_s`, we'll recheck it.

### Degradation detection

An endpoint is marked degraded when its last measured latency exceeds a threshold. Two checks, either triggers:

1. **Absolute**: `last_latency_s > degradation_threshold_s` (e.g., > 10s)
2. **Relative**: `last_latency_s > relative_factor * best_latency` (e.g., > 3x the fastest endpoint)

Errors (timeouts, connection failures, HTTP 5xx) immediately mark the endpoint as `DEGRADED`.

### Recovery

**From DEGRADED**: After `probe_interval_s` (default 60s), route one request to the degraded endpoint. If it responds within threshold, mark `HEALTHY`. If not, reset the timer and stay `DEGRADED`.

**From UNKNOWN**: Treated as a probe candidate immediately — no waiting period. The next time the strategy needs to look beyond its healthy pool, it picks an `UNKNOWN` endpoint before a `DEGRADED` one.

## 5. Routing Algorithm

On each request, resolve effective health first (applying staleness), then pick:

1. **Resolve health**: For each endpoint, if `now - last_measured_at > staleness_threshold_s`, override its health to `UNKNOWN` regardless of stored value.
2. **Warmup**: Endpoints with fewer than `warmup_requests` (default 2) requests stay `UNKNOWN`. Round-robin across them to seed initial measurements.
3. **Healthy pool**: Among `HEALTHY` endpoints, pick one at random. Always funneling traffic to the single lowest-latency endpoint would starve others of fresh measurements and risk overloading the "best" one. Random selection across the healthy pool keeps measurements fresh on all endpoints and distributes load evenly.
4. **Unknown probe**: If no healthy endpoints (or as an opportunistic probe), pick an `UNKNOWN` endpoint — prefer one that has never been measured, then lowest `last_latency_s`.
5. **Degraded probe**: If a `DEGRADED` endpoint is due for a probe (elapsed > `probe_interval_s`), pick it.
6. **All degraded fallback**: If everything is `DEGRADED` and none are due for probe, pick the one with the lowest `last_latency_s`.

## 6. Retry on Error

When a request to the selected endpoint fails (timeout, connection error, HTTP 5xx), the strategy:

1. Marks the failed endpoint as `DEGRADED`.
2. Re-runs `_select_endpoint()` to pick a different one (the just-degraded endpoint is now excluded).
3. Retries the same request on the new endpoint.
4. Repeats up to `max_retries` times (default 2). Each failure degrades another endpoint and narrows the pool.
5. If all retries are exhausted, raises the last exception to the caller.

This is capped at `max_retries`, not `len(endpoints)`. With 10 endpoints you don't want to try all 10 — if 2 consecutive endpoints fail, something systemic is likely wrong.

**Streaming caveat**: Retry only applies before any chunks have been yielded to the caller. Once the first chunk is sent, the response is committed — a mid-stream failure surfaces to the caller as-is. This avoids the complexity of splicing partial responses from different endpoints.

## 7. Streaming Support

### Non-streaming

```python
start = time.perf_counter()
response = await client.acompletion(**request_data)
self._record(endpoint_id, time.perf_counter() - start)
```

### Streaming

Wrap the async iterator to record TTFB on the first chunk:

```python
class LatencyMeasuringStream:
    def __init__(self, inner, callback, start_time):
        self._inner = inner
        self._callback = callback
        self._start = start_time
        self._recorded = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        chunk = await self._inner.__anext__()
        if not self._recorded:
            self._callback(time.perf_counter() - self._start)
            self._recorded = True
        return chunk
```

Transparent to downstream strategies — they see a normal async iterator.

## 8. Configuration

No new endpoint config class. Each endpoint is described by an existing `NemoSwitchyardOpenAIClientStrategyConfig`, which already carries `base_url`, `api_key`, `model`, `timeout`, and `default_max_tokens`. The strategy accepts a list of them.

Endpoints are identified by their `base_url` (used as the key in the latency map). Since all endpoints serve the same model, `model` should either be set identically on each or set once on the strategy config and inherited.

```python
@dataclass
class NemoSwitchyardLatencyRoutingStrategyConfig:
    # 1-to-N backend endpoints, each an existing OpenAI client config.
    endpoints: list[NemoSwitchyardOpenAIClientStrategyConfig]

    # Model override — applied to all endpoints if their own model is None.
    model: str | None = None

    # Degradation thresholds (either or both can be set)
    degradation_threshold_s: float = 10.0   # Absolute: degrade if latency > this
    relative_factor: float = 3.0            # Relative: degrade if > factor * best

    # Recovery
    probe_interval_s: float = 60.0     # Seconds before probing a degraded endpoint

    # Staleness
    staleness_threshold_s: float = 120.0  # Revert to UNKNOWN if no measurement within this

    # Retry
    max_retries: int = 2              # Retry on different endpoint up to N times on error

    # Warmup
    warmup_requests: int = 2           # Requests before an endpoint can be degraded
```

## 9. Implementation Sketch

```python
class NemoSwitchyardLatencyRoutingStrategy(
    RequestPreparationMixin,
    NemoSwitchyardStrategy,
):
    def __init__(self, config: NemoSwitchyardLatencyRoutingStrategyConfig) -> None:
        self._config = config
        self._clients: dict[str, OpenAILLMClient] = {}
        self._state: dict[str, EndpointState] = {}
        self._lock = threading.Lock()
        self._warmup_index = 0

        for ep_cfg in config.endpoints:
            key = ep_cfg.base_url  # base_url is the endpoint identity
            self._clients[key] = OpenAILLMClient(
                api_key=ep_cfg.api_key,
                base_url=ep_cfg.base_url,
                timeout=ep_cfg.timeout,
            )
            self._state[key] = EndpointState()

    def _effective_health(self, eid: str, now: float) -> EndpointHealth:
        s = self._state[eid]
        if s.request_count < self._config.warmup_requests:
            return EndpointHealth.UNKNOWN
        if s.health == EndpointHealth.DEGRADED:
            return EndpointHealth.DEGRADED
        if (now - s.last_measured_at) > self._config.staleness_threshold_s:
            return EndpointHealth.UNKNOWN
        return s.health

    def _select_endpoint(self) -> str:
        with self._lock:
            now = time.monotonic()
            ids = list(self._state.keys())

            healthy, unknown, degraded = [], [], []
            for eid in ids:
                h = self._effective_health(eid, now)
                if h == EndpointHealth.HEALTHY:
                    healthy.append(eid)
                elif h == EndpointHealth.UNKNOWN:
                    unknown.append(eid)
                else:
                    degraded.append(eid)

            # 1. Prefer healthy — random to spread load and keep measurements fresh
            if healthy:
                return random.choice(healthy)

            # 2. Probe unknowns — prefer never-measured, then lowest latency
            if unknown:
                never_measured = [eid for eid in unknown if self._state[eid].request_count == 0]
                if never_measured:
                    pick = never_measured[self._warmup_index % len(never_measured)]
                    self._warmup_index += 1
                    return pick
                return min(unknown, key=lambda eid: self._state[eid].last_latency_s)

            # 3. Probe degraded if interval elapsed
            for eid in degraded:
                s = self._state[eid]
                if (now - s.degraded_at) >= self._config.probe_interval_s:
                    return eid

            # 4. All degraded, none due for probe — pick least-bad
            return min(degraded, key=lambda eid: self._state[eid].last_latency_s)

    def _record(self, endpoint_id: str, latency_s: float) -> None:
        with self._lock:
            now = time.monotonic()
            s = self._state[endpoint_id]
            s.last_latency_s = latency_s
            s.last_measured_at = now
            s.request_count += 1

            best = min(
                (st.last_latency_s for st in self._state.values() if st.request_count > 0),
                default=latency_s,
            )
            abs_bad = latency_s > self._config.degradation_threshold_s
            rel_bad = latency_s > self._config.relative_factor * best if best > 0 else False

            if abs_bad or rel_bad:
                s.health = EndpointHealth.DEGRADED
                s.degraded_at = now
            else:
                s.health = EndpointHealth.HEALTHY

    def _record_error(self, endpoint_id: str) -> None:
        with self._lock:
            now = time.monotonic()
            s = self._state[endpoint_id]
            s.health = EndpointHealth.DEGRADED
            s.degraded_at = now

    async def aprocess(self, ctx: ProxyContext, data: Any) -> Any:
        request_data = self._prepare_request(data)
        is_streaming = request_data.get("stream", False)
        last_exc: Exception | None = None

        for attempt in range(1 + self._config.max_retries):
            endpoint_id = self._select_endpoint()
            client = self._clients[endpoint_id]

            start = time.perf_counter()
            try:
                response = await client.acompletion(**request_data)
            except Exception as exc:
                self._record_error(endpoint_id)
                last_exc = exc
                continue

            ctx.metadata["_proxy_actual_model"] = request_data.get("model")
            ctx.metadata["_proxy_routed_endpoint"] = endpoint_id

            if is_streaming:
                return LatencyMeasuringStream(
                    response,
                    lambda latency: self._record(endpoint_id, latency),
                    start,
                )
            else:
                self._record(endpoint_id, time.perf_counter() - start)
                return response

        raise last_exc  # All retries exhausted

    def process(self, ctx: ProxyContext, data: Any) -> Any:
        # Mirror of aprocess, sync path
        ...
```

## 10. Usage Example

```python
from nemo_switchyard import NemoSwitchyard
from nemo_switchyard.strategy import NemoSwitchyardLatencyRoutingStrategy
from nemo_switchyard.config import (
    NemoSwitchyardLatencyRoutingStrategyConfig,
    NemoSwitchyardOpenAIClientStrategyConfig,
)

config = NemoSwitchyardLatencyRoutingStrategyConfig(
    model="qwen-72b",
    endpoints=[
        NemoSwitchyardOpenAIClientStrategyConfig(
            base_url="https://us-east.api.example.com/v1",
            api_key="key-a",
        ),
        NemoSwitchyardOpenAIClientStrategyConfig(
            base_url="https://eu-west.api.example.com/v1",
            api_key="key-b",
        ),
        NemoSwitchyardOpenAIClientStrategyConfig(
            base_url="https://ap-south.api.example.com/v1",
            api_key="key-c",
        ),
    ],
)

proxy = NemoSwitchyard(
    strategies=[NemoSwitchyardLatencyRoutingStrategy(config)],
)

# Non-streaming
response = await proxy.acompletion(
    messages=[{"role": "user", "content": "Hello"}],
    model="qwen-72b",
)

# Streaming
response = await proxy.acompletion(
    messages=[{"role": "user", "content": "Hello"}],
    model="qwen-72b",
    stream=True,
)
async for chunk in response:
    print(chunk)
```

## 11. File Layout

```
nemo_switchyard/
├── config/
│   └── nemo_switchyard_latency_routing_strategy_config.py
├── strategy/
│   └── nemo_switchyard_latency_routing_strategy.py
tests/
└── test_latency_routing_strategy.py
```

## 12. Testing Plan

| Test | Description |
|------|-------------|
| `test_single_endpoint` | One endpoint — all requests go to it |
| `test_picks_lowest_latency` | Pre-seed states, verify selection |
| `test_degradation_immediate` | One slow request triggers degradation |
| `test_degraded_endpoint_skipped` | Degraded endpoint skipped when healthy ones exist |
| `test_all_degraded_fallback` | All degraded — picks least-bad |
| `test_probe_after_interval` | Degraded endpoint gets probed after interval |
| `test_recovery_on_good_probe` | Successful probe clears degraded flag |
| `test_error_degrades_immediately` | Exception marks endpoint degraded |
| `test_retry_on_error` | First endpoint fails, retries on a different one and succeeds |
| `test_retry_exhausted` | All retries fail, raises last exception |
| `test_retry_skips_failed_endpoint` | Failed endpoint excluded from next selection within same request |
| `test_warmup_round_robin` | During warmup, round-robins across endpoints |
| `test_staleness_reverts_to_unknown` | Healthy endpoint reverts to UNKNOWN after staleness threshold |
| `test_unknown_probed_before_degraded` | UNKNOWN endpoints preferred over DEGRADED for probing |
| `test_streaming_ttfb` | TTFB recorded on first chunk |

## 13. Backend Integration — NVIDIA Inference Hub

Switchyard is deployed as a service within NVIDIA Inference Hub. It exposes a single endpoint to callers and internally fans out to multiple Inference Hub backend endpoints serving the same model. The latency routing strategy picks the healthiest backend for each request.

```
Caller → [Auth Gateway] → [Switchyard @ Inference Hub] → Inference Hub Endpoint A
                                                       → Inference Hub Endpoint B
                                                       → Inference Hub Endpoint C
```

### Auth token handling

Two concerns: authenticating the caller, and authenticating Switchyard's outbound requests to backends.

1. **Inbound auth**: The caller's auth token should be validated **before** the request reaches Switchyard. Inference Hub's existing auth gateway handles this — Switchyard itself does not perform token validation. By the time a request arrives, it is already authenticated.

2. **Outbound auth**: When Switchyard forwards a request to a backend endpoint, it needs credentials that the backend accepts. Two options:
   - **Pass-through**: Forward the caller's original auth token to the backend. Simple, but ties Switchyard's backend access to the caller's permissions.
   - **Service credential**: Switchyard uses its own service-level token to call backend endpoints, bypassing per-user auth. This decouples caller identity from backend access and allows Switchyard to hit internal endpoints that don't require user tokens. Preferred approach — Switchyard acts as a trusted intermediary.

### Initial deployment targets

Start with high-traffic model families where redundant endpoints already exist and latency variance is most impactful:

1. **Claude Opus 4.6 endpoints** — High demand from coding workloads (OpenCode, Claude Code). Multiple Inference Hub instances serve Opus 4.6; latency routing across them smooths out per-instance load spikes.

2. **GPT-series endpoints** — Broad usage across chat and agent workloads (GPT5.3). Multiple backend instances are common; latency routing plus automatic retry gives immediate reliability improvement.
