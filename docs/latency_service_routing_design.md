# Design Doc: Latency Service Routing for Inference Hub

**Author:** Lin Jia
**Date:** 2026-04-09
**Status:** Draft

---

## 1. Motivation

Today, Switchyard's `NemoSwitchyardLatencyRoutingStrategy` measures latency inline — each request doubles as a probe, and degradation decisions are made locally from TTFB measurements. This works well for a single Switchyard instance but falls short in the Inference Hub deployment model:

- **Multiple Switchyard replicas** route traffic to the same pool of LLM endpoints. Local-only measurements create inconsistent health views across replicas.
- **Heartbeat-based probing** is a better fit for infrastructure-grade health assessment than piggybacking on user requests. User requests vary in payload size and complexity; a dedicated heartbeat produces cleaner, more comparable signals.
- **Statistical rigor** is needed. Rather than comparing a single latency sample against a fixed threshold, the system should build a per-endpoint latency distribution profile and flag outliers against that profile (e.g., > p95). This catches gradual degradation that absolute thresholds miss.

This design introduces a centralized **Latency Service** within Inference Hub that owns heartbeat probing, statistical profiling, and health classification. Switchyard gets a new lightweight strategy that queries this service for health verdicts and routes accordingly.

---

## 2. System Overview

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                                      Inference Hub                                       │
│                                                                                          │
│  ┌────────────────────────────┐       ┌─────────────────────────────────────────────┐    │
│  │         Switchyard          │       │              Latency Service                 │    │
│  │                            │       │                                             │    │
│  │  ┌──────────────────────┐  │       │  ┌────────────────┐  ┌────────────────┐     │    │
│  │  │ LatencyService       │  │  GET  │  │                │  │                │     │    │
│  │  │ RoutingStrategy      │──┼──────►│  │   Heartbeat    │  │     Stats      │     │    │
│  │  │                      │  │health │  │     Loop       │  │    Profiler    │     │    │
│  │  │                      │◄─┼───────│  │                │  │                │     │    │
│  │  │  1. query health     │  │ enums │  └───────┬────────┘  └───────┬────────┘     │    │
│  │  │  2. pick healthy ep  │  │       │          │ probes            │ profiles     │    │
│  │  │  3. forward request  │  │       │          │ each ep           │ updates      │    │
│  │  └──────────┬───────────┘  │       │          ▼                   ▼              │    │
│  │             │              │       │  ┌─────────────────────────────────────┐    │    │
│  └─────────────┼──────────────┘       │  │       In-Memory State (RAM)         │    │    │
│                │                      │  │                                     │    │    │
│                │                      │  │  ┌───────────────────────────────┐  │    │    │
│                │                      │  │  │ Health Map                    │  │    │    │
│                │                      │  │  │  "ep-A" ──► HEALTHY          │  │    │    │
│                │                      │  │  │  "ep-B" ──► DEGRADED         │  │    │    │
│                │                      │  │  │  "ep-C" ──► UNKNOWN          │  │    │    │
│                │                      │  │  └───────────────────────────────┘  │    │    │
│                │                      │  │                                     │    │    │
│                │                      │  │  ┌───────────────────────────────┐  │    │    │
│                │                      │  │  │ Profile Store                 │  │    │    │
│                │                      │  │  │  "ep-A" ──► LatencyProfile{} │  │    │    │
│                │                      │  │  │  "ep-B" ──► LatencyProfile{} │  │    │    │
│                │                      │  │  └──────────────┬────────────────┘  │    │    │
│                │                      │  │                 │                   │    │    │
│                │                      │  └─────────────────┼───────────────────┘    │    │
│                │                      │                    │ save / load             │    │
│                │                      └────────────────────┼────────────────────────┘    │
│                │                                           │                             │
│                ▼                                           ▼                             │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐ │
│  │    Endpoint       │  │    Endpoint       │  │    Endpoint       │  │   Remote Disk    │ │
│  │     "ep-A"        │  │     "ep-B"        │  │     "ep-C"        │  │  (S3/GCS/NFS)    │ │
│  │                   │  │                   │  │                   │  │                  │ │
│  │   LLM Backend     │  │   LLM Backend     │  │   LLM Backend     │  │  Distribution    │ │
│  │                   │  │                   │  │                   │  │  profiles per    │ │
│  └──────────────────┘  └──────────────────┘  └──────────────────┘  │  endpoint         │ │
│                                                                     └──────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

**Data flow:**

1. **Heartbeat Loop** periodically probes each registered endpoint with a lightweight request.
2. **Stats Profiler** maintains a latency distribution profile per endpoint. New heartbeat samples update the profile — but only if they are not themselves outliers (to prevent contamination).
3. The profiler compares each new sample against the current profile. If the sample exceeds the outlier threshold (e.g., > p95), the endpoint is marked degraded in the **Health Map**.
4. **Switchyard's Latency Service Strategy** queries the Health Map via a read API, retrieves health enums for its set of endpoints, and routes the request to a healthy one.

---

# Part I: Switchyard Side

The Switchyard strategy is intentionally thin — all health intelligence lives in the Latency Service. Switchyard's only job is to poll for health verdicts and route accordingly.

## 3. Shared Contract: Health Enum

This enum is the interface between the two systems. Both Switchyard and the Latency Service must agree on these values.

```python
class EndpointHealthStatus(enum.Enum):
    HEALTHY = "healthy"        # Latency within normal distribution profile
    DEGRADED = "degraded"      # Latency outlier (> p95), error, or unreachable
    UNKNOWN = "unknown"        # No profile established yet / insufficient data
```

Three states are sufficient. Both "slow" and "down" endpoints should be deprioritized the same way by Switchyard — the distinction between a timeout and a p95 outlier does not change the routing decision. The Latency Service can track finer-grained failure reasons internally for observability without exposing them in the health enum.

## 4. Latency Service Read API (Switchyard consumes this)

```
GET /v1/endpoints/health?endpoint_ids=ep-A&endpoint_ids=ep-B&endpoint_ids=ep-C
```

**Response:**

```json
{
  "endpoint_health": {
    "ep-A": { "status": "healthy",  "last_latency_ms": 142.5  },
    "ep-B": { "status": "degraded", "last_latency_ms": 1250.8 },
    "ep-C": { "status": "unknown",  "last_latency_ms": null   }
  }
}
```

Switchyard routes purely on the `status` field. Additional fields are informational.

## 5. Phased Implementation Plan

### Phase 1: Strategy Config and Skeleton

Add the config dataclass and a minimal strategy that compiles and can be wired into the chain but routes round-robin (no Latency Service call yet).

**Files:**
- `nemo_switchyard/config/latency_service_routing.py`
- `nemo_switchyard/strategy/latency_service_routing.py`

```python
# nemo_switchyard/config/latency_service_routing.py

@dataclass
class LatencyServiceEndpoint:
    """Maps a Latency Service endpoint ID to an LLM client config."""
    endpoint_id: str                                        # Must match Latency Service registration
    client: NemoSwitchyardOpenAIClientStrategyConfig        # LLM backend connection details


@dataclass
class NemoSwitchyardLatencyServiceRoutingStrategyConfig:
    """Configuration for NemoSwitchyardLatencyServiceRoutingStrategy.

    Attributes:
        latency_service_url: Base URL of the Latency Service
            (e.g., "http://latency-service.inference-hub.svc:8080").
        endpoints: Mapping of Latency Service endpoint IDs to LLM client configs.
        model: Model override applied to all endpoints.
        poll_interval_s: How often to refresh health from the Latency Service.
            Health is cached between polls.
        poll_timeout_s: Timeout for the health API call.
        max_retries: On error, retry on a different endpoint up to this many times.
    """
    latency_service_url: str
    endpoints: list[LatencyServiceEndpoint] = field(default_factory=list)
    model: str | None = None
    poll_interval_s: float = 10.0
    poll_timeout_s: float = 5.0
    max_retries: int = 2
```

**Deliverables:** Config dataclass, strategy skeleton with `process()` / `aprocess()` that round-robins across endpoints, exports from `__init__.py`.

### Phase 2: Background Health Poller and Health-Aware Routing

The key design decision: **the request hot path must never block on a Latency Service call.** A background daemon thread periodically polls the Latency Service and updates an in-memory health map. The strategy's `aprocess()` / `process()` only ever reads from this map — a lock-guarded dict lookup with effectively zero overhead.

```
                  ┌──────────────────────────────────────────────┐
                  │     NemoSwitchyardLatencyServiceRoutingStrategy│
                  │                                              │
   request ──►   │  aprocess() / process()                      │
                  │    │                                          │
                  │    │ read (lock-guarded)                      │
                  │    ▼                                          │
                  │  ┌──────────────────────┐                    │
                  │  │  _health_cache (RAM)  │◄──── write (lock) │
                  │  │  ep → HealthEnum      │         │         │
                  │  └──────────────────────┘         │         │
                  │                            ┌──────┴───────┐ │
                  │                            │  Background   │ │
                  │                            │  Poller       │ │
                  │                            │  (daemon      │ │
                  │                            │   thread)     │ │
                  │                            └──────┬───────┘ │
                  └───────────────────────────────────┼─────────┘
                                                      │ GET /v1/endpoints/health
                                                      ▼
                                               Latency Service
```

**Why a daemon thread instead of an asyncio task?**
- The strategy must work in both the sync (`process()`) and async (`aprocess()`) paths.
- A daemon thread has simple lifecycle semantics: it starts in `__init__` and dies when the process exits. No need to hook into an event loop or manage task cancellation.
- The polling HTTP call uses `httpx.Client` (sync) inside the thread, avoiding event loop contention.

```python
# nemo_switchyard/strategy/latency_service_routing.py

class _HealthPoller(threading.Thread):
    """Background daemon thread that periodically polls the Latency Service
    and updates the strategy's in-memory health cache.

    Runs independently of the request path — requests never wait on a poll.
    """

    def __init__(
        self,
        latency_service_url: str,
        endpoint_ids: list[str],
        health_cache: dict[str, EndpointHealthStatus],
        cache_lock: threading.Lock,
        poll_interval_s: float,
        poll_timeout_s: float,
        fallback_mode: str,
    ) -> None:
        super().__init__(daemon=True, name="latency-health-poller")
        self._url = latency_service_url.rstrip("/") + "/v1/endpoints/health"
        self._endpoint_ids = endpoint_ids
        self._health_cache = health_cache
        self._cache_lock = cache_lock
        self._poll_interval_s = poll_interval_s
        self._fallback_mode = fallback_mode
        self._http_client = httpx.Client(timeout=poll_timeout_s)
        self._stop_event = threading.Event()
        self._poll_count = 0              # For is_ready() — nonzero after first success

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                resp = self._http_client.get(
                    self._url,
                    params=[("endpoint_ids", eid) for eid in self._endpoint_ids],
                )
                resp.raise_for_status()
                data = resp.json()
                with self._cache_lock:
                    for eid, info in data["endpoint_health"].items():
                        if eid in self._health_cache:
                            self._health_cache[eid] = EndpointHealthStatus(info["status"])
                self._poll_count += 1
            except Exception:
                logger.warning("Health poller: failed to reach Latency Service")
                if self._fallback_mode == "round_robin":
                    with self._cache_lock:
                        for eid in self._health_cache:
                            self._health_cache[eid] = EndpointHealthStatus.UNKNOWN
                # "last_known" fallback: do nothing, keep existing cache
            self._stop_event.wait(timeout=self._poll_interval_s)

    @property
    def has_polled(self) -> bool:
        return self._poll_count > 0

    def stop(self) -> None:
        self._stop_event.set()


class NemoSwitchyardLatencyServiceRoutingStrategy(NemoSwitchyardStrategy):
    """Routes requests to healthy endpoints based on Latency Service health verdicts.

    On construction, starts a background daemon thread that polls the Latency Service
    every `poll_interval_s` seconds and updates an in-memory health map. The request
    path (`aprocess` / `process`) only reads this map — it never waits on a network call.
    """

    def __init__(self, config: NemoSwitchyardLatencyServiceRoutingStrategyConfig) -> None:
        if not config.endpoints:
            raise ValueError("At least one endpoint must be configured")

        self._config = config
        self._clients: dict[str, OpenAILLMClient] = {}
        self._health_cache: dict[str, EndpointHealthStatus] = {}
        self._cache_lock = threading.Lock()

        for ep in config.endpoints:
            self._clients[ep.endpoint_id] = OpenAILLMClient(
                api_key=ep.client.api_key,
                base_url=ep.client.base_url,
                timeout=ep.client.timeout,
            )
            self._health_cache[ep.endpoint_id] = EndpointHealthStatus.UNKNOWN

        # Start background poller — daemon thread, dies with the process
        self._poller = _HealthPoller(
            latency_service_url=config.latency_service_url,
            endpoint_ids=list(self._clients.keys()),
            health_cache=self._health_cache,      # Shared reference
            cache_lock=self._cache_lock,           # Shared lock
            poll_interval_s=config.poll_interval_s,
            poll_timeout_s=config.poll_timeout_s,
            fallback_mode=config.fallback_on_service_unavailable,
        )
        self._poller.start()

    # -- Endpoint selection (reads from cache, never blocks on network) -----

    def _select_endpoint(self) -> str:
        """Priority: HEALTHY > UNKNOWN > DEGRADED. Random within tier."""
        with self._cache_lock:
            by_health: dict[EndpointHealthStatus, list[str]] = {h: [] for h in EndpointHealthStatus}
            for eid, health in self._health_cache.items():
                by_health[health].append(eid)
        for tier in [EndpointHealthStatus.HEALTHY, EndpointHealthStatus.UNKNOWN,
                     EndpointHealthStatus.DEGRADED]:
            if by_health[tier]:
                return random.choice(by_health[tier])
        return random.choice(list(self._clients.keys()))

    # -- Request processing (hot path — no Latency Service call) ------------

    async def aprocess(self, ctx: ProxyContext, data: Any) -> Any:
        request_data = self._prepare_request(data)
        last_exc: Exception | None = None
        tried: set[str] = set()
        for _attempt in range(1 + self._config.max_retries):
            endpoint_id = self._select_endpoint()
            if endpoint_id in tried and len(tried) < len(self._clients):
                remaining = [eid for eid in self._clients if eid not in tried]
                endpoint_id = random.choice(remaining)
            tried.add(endpoint_id)
            try:
                response = await self._clients[endpoint_id].acompletion(**request_data)
                ctx.metadata["_latency_service_endpoint"] = endpoint_id
                return response
            except Exception as exc:
                logger.warning("Endpoint %s failed (attempt %d): %s",
                               endpoint_id, _attempt + 1, exc)
                last_exc = exc
        raise last_exc  # type: ignore[misc]

    def process(self, ctx: ProxyContext, data: Any) -> Any:
        request_data = self._prepare_request(data)
        last_exc: Exception | None = None
        tried: set[str] = set()
        for _attempt in range(1 + self._config.max_retries):
            endpoint_id = self._select_endpoint()
            if endpoint_id in tried and len(tried) < len(self._clients):
                remaining = [eid for eid in self._clients if eid not in tried]
                endpoint_id = random.choice(remaining)
            tried.add(endpoint_id)
            try:
                response = self._clients[endpoint_id].completion(**request_data)
                ctx.metadata["_latency_service_endpoint"] = endpoint_id
                return response
            except Exception as exc:
                logger.warning("Endpoint %s failed (attempt %d): %s",
                               endpoint_id, _attempt + 1, exc)
                last_exc = exc
        raise last_exc  # type: ignore[misc]

    def is_ready(self) -> bool:
        """Ready once the background poller has completed at least one successful poll."""
        return self._poller.has_polled
```

**Key design properties:**

- **Zero request-path overhead from health polling.** `aprocess()` / `process()` read `_health_cache` behind a lock — no network call, no await, no blocking. The background thread writes to the same dict on its own schedule.
- **Shared mutable state via `_health_cache` + `_cache_lock`.** The poller and the strategy hold references to the same dict and lock. The lock is held only for the duration of a dict read or write — microseconds.
- **Daemon thread lifecycle.** Starts in `__init__` and is automatically killed when the process exits. No explicit shutdown is needed, though `_stop_event` is available for graceful teardown in tests.
- **Fallback on poll failure.** If the Latency Service is unreachable, the poller either keeps the last-known state (`"last_known"`) or resets all endpoints to `UNKNOWN` (`"round_robin"`). The request path is unaffected either way — it reads whatever is in the cache.
- **`is_ready()` gates on first successful poll.** The `/ready` endpoint returns 503 until the poller has fetched health at least once, preventing traffic from arriving before any health data exists.

**Deliverables:** Strategy with background `_HealthPoller` thread, tiered selection, retry with dedup, fallback modes, `is_ready()`, metadata propagation.

### Phase 3: Tests

Unit tests with mocked Latency Service responses using `respx`.

**Test cases:**
- Health polling updates the cache correctly.
- Tiered endpoint selection: HEALTHY is preferred over UNKNOWN, over DEGRADED.
- Retry avoids re-selecting the same endpoint.
- Fallback behavior when the Latency Service is unreachable (`last_known` vs `round_robin`).
- `is_ready()` returns `False` before the first poll and `True` after.
- Config validation: empty endpoints raises `ValueError`.

**File:** `tests/test_latency_service_routing_strategy.py`

### Phase 4: Recipe and CLI Integration

Add a recipe method and optionally a CLI subcommand for Inference Hub deployment.

```python
# In recipes.py
@staticmethod
def inference_hub_latency_routing_recipe(
    latency_service_url: str,
    endpoints: list[LatencyServiceEndpoint],
    model: str | None = None,
) -> NemoSwitchyard:
    strategy = NemoSwitchyardLatencyServiceRoutingStrategy(
        NemoSwitchyardLatencyServiceRoutingStrategyConfig(
            latency_service_url=latency_service_url,
            endpoints=endpoints,
            model=model,
        )
    )
    return NemoSwitchyard(strategies=[strategy])
```

**Deliverables:** Recipe method, exports, optional CLI subcommand.

### Strategy Chain Integration

The strategy slots into the chain wherever an LLM-call strategy would normally go:

```
Request --> [RequestBuffer] --> [LatencyServiceRouting] --> Response
                                        |
                                        +-- queries Latency Service
                                        +-- calls selected endpoint
```

It composes with other strategies as usual:

```
Request --> [AnthropicToOpenAI] --> [RequestBuffer] --> [LatencyServiceRouting] --> [StreamingDataLogging] --> Response
```

---

# Part II: Inference Hub Side — Latency Service

> The Latency Service is **not** implemented in the Switchyard repo. This section provides the general design and class structure so that both teams can develop against a shared understanding.

## 6. Core Concepts

### 6.1 Endpoint Identity

Each endpoint in Inference Hub is identified by a unique **endpoint string** (e.g., `"nim-llama-70b-us-east-1"`). This string is the shared key between the Latency Service and Switchyard.

### 6.2 Latency Distribution Profile

Each endpoint has a statistical profile that characterizes its "normal" latency behavior, stored as a **ring buffer of raw latency samples**:

```python
@dataclass
class LatencyProfile:
    endpoint_id: str
    samples: list[float]          # Ring buffer of non-outlier latency_ms values
    max_samples: int = 500        # Fixed capacity
    _cursor: int = 0              # Next write position
    created_at: str = ""          # ISO 8601
    updated_at: str = ""          # ISO 8601

    def record(self, latency_ms: float) -> None:
        """Append a sample. Old data ages out when buffer wraps."""
        if len(self.samples) < self.max_samples:
            self.samples.append(latency_ms)
        else:
            self.samples[self._cursor % self.max_samples] = latency_ms
        self._cursor += 1

    def percentile(self, p: float) -> float:
        """Exact percentile from sorted samples."""
        s = sorted(self.samples)
        idx = int(len(s) * p / 100.0)
        return s[min(idx, len(s) - 1)]

    def is_outlier(self, latency_ms: float, threshold_percentile: float = 95.0) -> bool:
        """True if the sample exceeds the threshold percentile of the current profile."""
        if len(self.samples) < 30:    # Warmup — not enough data
            return False
        return latency_ms > self.percentile(threshold_percentile)
```

**Why a ring buffer instead of histograms:**
- No bucket boundaries to configure or tune per endpoint.
- Exact percentiles — no interpolation needed.
- Old data naturally ages out as the buffer wraps, so the profile always reflects recent behavior.
- Serialization is trivial: `{"endpoint_id": "ep-A", "samples": [142.1, 138.5, ...]}` (~500 floats = ~4KB per endpoint).
- **Outlier samples are excluded** from the buffer (see 7.2).

## 7. Heartbeat System

### 7.1 Heartbeat Loop

A background async task that probes each registered endpoint at a configurable interval with a lightweight request (e.g., `max_tokens: 1` chat completion).

```python
@dataclass
class HeartbeatConfig:
    interval_s: float = 30.0
    timeout_s: float = 10.0
    max_consecutive_failures: int = 3   # Failures before marking DEGRADED
```

### 7.2 Outlier Detection and Profile Protection

This is the critical correctness property: **outlier samples must not be folded into the profile**; otherwise, the profile drifts to accommodate degraded performance.

```
              probe endpoint
                   |
                   v
          ┌────────────────┐
          │    Success?     │
          └───┬─────────┬──┘
              | yes     | no
              v         v
        ┌──────────┐  increment failure counter
        │latency_ms│  if failures >= max: mark DEGRADED
        └────┬─────┘
             v
     ┌───────────────────┐
     │ Is outlier vs     │
     │ current profile?  │
     └──┬────────────┬───┘
        | no         | yes (> p95)
        v            v
  Update profile   DO NOT update profile
  (append to       Mark endpoint DEGRADED
   ring buffer)    (preserves profile integrity)
  Mark HEALTHY
```

**Cold start:** During warmup (`len(samples) < 30`), `is_outlier()` always returns False — all samples are accepted into the ring buffer unconditionally. Endpoint stays `UNKNOWN` until warmup completes.

**Recovery:** The heartbeat continues probing degraded endpoints at the same interval. When subsequent samples fall within the normal range, the endpoint is promoted back to `HEALTHY` and those samples resume flowing into the profile.

**Why this matters:** Without outlier exclusion, degraded samples enter the ring buffer, gradually shift p95 upward (520 -> 600 -> 700 ms), and create a positive feedback loop that normalizes poor performance.

### 7.3 Profile Persistence

Profiles are saved to **remote disk** (S3/GCS/NFS) periodically so that the Latency Service can load existing profiles on restart instead of cold-starting.

```python
@dataclass
class ProfilePersistenceConfig:
    storage_uri: str                    # e.g., "s3://inference-hub/latency-profiles/"
    save_interval_s: float = 300.0      # Flush every 5 minutes
    load_on_init: bool = True
    profile_ttl_s: float = 86400.0      # Discard profiles older than 24 hours
```

The persistence format is one JSON file per endpoint: `{"endpoint_id": "ep-A", "samples": [142.1, 138.5, ...], "updated_at": "..."}`. The ring buffer contains only non-outlier data by construction, since outlier exclusion happens before `record()` is called.

## 8. General Class Design

```python
# --- models.py ---

class EndpointHealthStatus(enum.Enum): ...   # HEALTHY, DEGRADED, UNKNOWN

class LatencyProfile:
    """Ring buffer of non-outlier latency samples. ~500 floats per endpoint."""
    samples: list[float]
    max_samples: int = 500
    def record(self, latency_ms: float) -> None: ...          # Append to ring buffer
    def percentile(self, p: float) -> float: ...               # Exact, from sorted samples
    def is_outlier(self, latency_ms: float, p: float) -> bool: ...
    def to_dict(self) -> dict: ...                             # {"endpoint_id", "samples", ...}
    @classmethod
    def from_dict(cls, data: dict) -> LatencyProfile: ...

class EndpointHealthInfo:
    status: EndpointHealthStatus
    last_latency_ms: float | None
    last_probe_at: str | None


# --- heartbeat.py ---

class HeartbeatProber:
    """Periodically probes endpoints, updates health map and profiles."""
    def __init__(self, endpoints, config, health_store, profile_store): ...
    async def run(self) -> None: ...                    # Main loop, runs forever
    async def _probe_endpoint(self, endpoint) -> None: ...


# --- health_store.py ---

class HealthStateStore:
    """Thread-safe in-memory endpoint -> health map. Backed by RAM."""
    def get_health(self, endpoint_ids: list[str]) -> dict[str, EndpointHealthInfo]: ...
    def set_health(self, endpoint_id: str, status: EndpointHealthStatus, ...) -> None: ...


# --- profile_store.py ---

class ProfileStore:
    """In-memory profiles with periodic save/load to remote disk."""
    def __init__(self, config: ProfilePersistenceConfig): ...
    async def load_profiles(self) -> dict[str, LatencyProfile]: ...  # From remote disk on init
    async def save_profiles(self) -> None: ...                        # Flush to remote disk
    def get_profile(self, endpoint_id: str) -> LatencyProfile | None: ...
    def update_profile(self, endpoint_id: str, latency_ms: float) -> None: ...
```

## 9. API Summary

| API | Method | Path | Consumer | Purpose |
|-----|--------|------|----------|---------|
| Get Health | GET | `/v1/endpoints/health?endpoint_ids=...` | Switchyard | Bulk health query |
| Get Profile | GET | `/v1/endpoints/{id}/profile` | Dashboard / Debug | Inspect distribution |
| Register | POST | `/v1/endpoints` | Admin / Deployment | Add endpoint to monitor |
| Deregister | DELETE | `/v1/endpoints/{id}` | Admin / Deployment | Remove endpoint |
| List | GET | `/v1/endpoints` | Admin / Dashboard | List monitored endpoints |

---

## 10. Failure Modes and Mitigations

| Failure | Impact | Mitigation |
|---------|--------|------------|
| Latency Service is down | No fresh health data | Switchyard falls back to `last_known` cache or `round_robin` |
| All endpoints degraded | No healthy target | Strategy falls through priority tiers: HEALTHY > UNKNOWN > DEGRADED; always routes somewhere |
| Profile contaminated by outliers | Threshold drift, reduced sensitivity | Outlier exclusion by construction — samples > p95 are never recorded into the ring buffer |
| Remote disk unavailable on init | No pre-loaded profiles | Cold-start warmup activates; profiles are built from scratch |
| Heartbeat unrepresentative | Health does not reflect real workload | Probe payload should be tuned to approximate production TTFB; percentile threshold is configurable |

## 11. Comparison with Existing Latency Routing Strategy

| Aspect | Current (`LatencyRoutingStrategy`) | Proposed (`LatencyServiceRoutingStrategy`) |
|--------|------------------------------------|--------------------------------------------|
| Health source | Self-measured (inline TTFB) | External Latency Service (heartbeat-based) |
| Profile model | Last-sample comparison | Ring buffer of recent samples (exact percentiles) |
| Outlier detection | Absolute threshold + relative factor | Percentile-based against distribution profile |
| Multi-replica consistency | None (per-instance state) | Shared via centralized Latency Service |
| Cold start | UNKNOWN until first request | Profiles loaded from remote disk |
| Probe mechanism | Real user requests | Dedicated lightweight heartbeat |
| Dependency | None (self-contained) | Requires Latency Service infrastructure |

The two strategies serve different deployment models. The existing strategy is ideal for single-instance or development setups. The proposed strategy is designed for production Inference Hub deployments where centralized health intelligence is available.
