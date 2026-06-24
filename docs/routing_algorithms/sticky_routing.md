# Sticky Routing

By default, routing is recomputed on every request, so a single task can hop
between models mid-conversation — which throws away the upstream prompt/KV cache
and, on the classifier router, pays for an LLM classifier call every turn.

**Sticky routing** pins the routing decision for a conversation and reuses it
for later turns, so a task stays on one model/tier. The route config field is
`session_affinity`, and deterministic LLM-classifier routes can optionally delay
that pin for a fixed number of warmup turns before committing to a tier.

## How a conversation is identified

No client session ID is required. A conversation is keyed by hashing the prefix
an agent harness never rewrites — the **system prompt + the first user
message** — so every turn of one task maps to the same key while distinct tasks
differ. The key is derived per request and the pin store is a bounded
(least-recently-used) in-process map.

## Configuration

Opt in with `session_affinity: true` on the route. `affinity_max_sessions`
(default `10000`) caps the number of pinned conversations.

For deterministic routes, `affinity_warmup_turns` controls how many initial
turns remain non-sticky. The default is `0`, which preserves the historical
"pin the first confident verdict" behavior.

### Deterministic (LLM-classifier) router

```yaml
routes:
  llm-classifier:
    type: deterministic
    profile: coding_agent
    session_affinity: true          # pin a confident tier per conversation
    affinity_max_sessions: 10000
    affinity_warmup_turns: 2        # turns 1-2 classify normally; turn 3 can pin
    fallback_target_on_evict: strong
    classifier:
      model: nvidia/nvidia/llama-3.3-nemotron-super-49b-v1.5
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
    strong:
      model: nvidia/moonshotai/kimi-k2.5
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
    weak:
      model: nvidia/nvidia/nemotron-nano-9b-v2
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
```

The first **confident** classifier verdict after the warmup period is pinned and
reused. With `affinity_warmup_turns: 2`, turns 1 and 2 route normally and cannot
read or write a pin; turn 3 is the first turn that can commit a confident tier.
Once pinned, the classifier **skips its LLM call entirely** — it runs only until
the route has a committed tier for the task. Fallback decisions (abstain / low
confidence) are never pinned, so a transient classifier failure can't lock the
task to the default tier.

### Latency-service backend

```yaml
routes:
  latency-affinity:
    type: latency_service
    latency_service_url: http://latency-service.inference-hub.svc:8080
    session_affinity: true          # pin each conversation to the endpoint that served it
    affinity_max_sessions: 10000
    endpoints:
      - model: nvidia/moonshotai/kimi-k2.5
        api_key: ${NVIDIA_API_KEY}
        base_url: https://inference-api.nvidia.com/v1
      - model: nvidia/nvidia/nemotron-nano-9b-v2
        api_key: ${NVIDIA_API_KEY}
        base_url: https://inference-api.nvidia.com/v1
```

The first turn is routed by the latency-aware picker; the conversation is then
pinned to the endpoint that served it. The pin is broken only when that endpoint
becomes `DEGRADED` or a call fails — locality yields to health.

`affinity_warmup_turns` is not a latency-service knob. Latency-service affinity
still pins the first successful endpoint because the warm-cache objective is
endpoint reuse, not delayed task classification.

## Behavior notes

- **Off by default.** With `session_affinity: false`, routing is recomputed per
  turn as before.
- **Warmup is deterministic-only.** `affinity_warmup_turns: N` means turns
  `1..N` stay non-sticky; the first eligible commit is turn `N + 1`.
- **`affinity_max_sessions: 0` with affinity on is rejected** at config load — a
  zero-capacity store retains nothing and would silently disable stickiness.
- **In-process, per-worker.** Pins live in memory and are not shared across
  workers or restarts.
- **Degrades safe.** Affinity assumes the system + first-user prefix is stable
  across a task's turns. If a harness injects per-turn churn there, the key
  changes each turn and routing simply reverts to per-turn behavior — no lock,
  no error.
