# Cascade Routing

Cascade routing picks one of two tiers (`weak` / `strong`) per request based on
tool-result history stamped onto the conversation. The strong tier handles
exploration and error recovery; the weak tier handles the mechanical
implementation phase.

The picker composes three layers in order:

1. **Hard overrides** — high-confidence signal-derived shortcuts that bypass
   the scorer (critical severity, clean tests passed).
2. **Weighted scorer** — a linear combination of normalised
   `ToolResultSignal` dimensions; produces a score in `[-1, +1]` (positive ⇒
   STRONG, negative ⇒ WEAK) and a confidence `= |score|`. Returned as the
   dimensions verdict when `confidence ≥ confidence_threshold`.
3. **Optional LLM classifier** — consulted only when the scorer is
   ambiguous (`confidence < confidence_threshold`). Fails open to the
   picker's default tier on any error.

The YAML exposes one knob (`confidence_threshold`) plus an optional
classifier sub-block. Scorer weights and hard-override thresholds live in
code as calibrated defaults — research engineers override them by passing
`weights=...` to `score()` directly.

---

## How it fits the v2 profile path

```
CascadeProfile
  -> extract ToolResultSignal from the request
  -> pick weak or strong
  -> rewrite request.model to the selected target model
  -> call the selected native target backend
```

`CascadeProfile` uses the same Rust `ToolResultSignal` extractor as the legacy
chain path: severity, write/edit/read counts, recent-window slices,
pure-bash streak, tests-passed, and turn depth. The profile keeps the routing
decision as typed per-call state, records the decision source in
`/v1/stats.routing_decisions.cascade`, and buckets model/tier usage through the
standard stats accumulator.

If the selected backend returns a context-window overflow, the profile retries
once against `fallback_target_on_evict`. A second overflow returns
`ContextPoolExhausted`.

---

## Pickers

Names describe **the default tier** — the verdict returned when the scorer
is ambiguous and no classifier verdict is available.

- **`cascade_strong_default`** — STRONG is the default. WEAK only when the
  scorer is confidently negative or the classifier says WEAK. Quality-first.
- **`cascade_weak_default`** — WEAK is the default. STRONG only when the
  scorer is confidently positive or the classifier says STRONG. Cost-first.

Both share the same override path and scorer math; only the default tier
differs.

### Hard overrides

Applied *before* the scorer, in this order. Any match short-circuits.

| Override | Condition | Verdict |
|---|---|---|
| Critical severity | `signal.severity ≥ SEVERITY_CRITICAL` (1.0) | STRONG |
| Clean completion | `signal.tests_passed AND signal.turn_depth ≥ CLEAN_TESTS_MIN_TURN_DEPTH (10) AND signal.write_count ≤ CLEAN_TESTS_MAX_WRITES (1)` | WEAK |

Thresholds are module-level constants in the Rust cascade profile; retune in
one place.

### Scorer

Weighted linear sum over `CodingAgentDimensions` (a normalised view of
`ToolResultSignal`). Weights are calibrated defaults in
`switchyard/lib/processors/cascade/scorer.py::DEFAULT_WEIGHTS`; override
via `weights=...` for research. The raw sum is clipped to `[-1, +1]` and
confidence is `abs(clipped)`. Magnitudes are sized so a single high-impact
axis at maximum value (`stuck_exploring = 1.0`, `tests_passed = 1.0`, …)
clears the default `0.7` threshold on its own.

### Classifier (optional)

When `confidence < confidence_threshold` and the YAML includes a
`classifier:` sub-block, the picker calls the configured model with a
short JSON-output prompt and asks for `{"tier": "strong" | "weak"}`. On
any failure — timeout, malformed JSON, network — the picker falls back to
its default tier (recorded as `fall_open`).

The Rust classifier uses the same compact JSON-output prompt as the legacy
Python cascade classifier and fails open to the picker default on timeout,
network errors, malformed JSON, or an unexpected tier.

---

## Tuning `confidence_threshold`

The threshold is the **only** dial users touch. Its effect is monotone:
raising it shifts work from the dimensions scorer to the classifier
(or, if no classifier is configured, to the picker's default tier).

| `confidence_threshold` | Include `classifier:` block? | Typical use |
|---|---|---|
| `0.0` | no | Cost/latency-sensitive. Every scorer verdict is accepted; no per-turn LLM call. The hard-override path still catches critical errors. |
| `0.7` (default) | yes | Balanced. Single high-impact axis clears the threshold through dimensions; everyday mixed signals go to the classifier. |
| `0.9` – `1.0` | yes (required) | Classifier-driven. Trust the LLM's semantic awareness over the calibrated scorer. `1.0` is equivalent to the legacy `coding_agent` profile. |

The dimensions-vs-llm-classifier split is dataset-dependent — measure it in
production via `routing_decisions.cascade` on `/v1/stats` rather than relying on
priors from this doc.

### Rate-limit isolation (production caveat)

If the classifier model shares an NVIDIA Inference Hub API key with the
weak tier model, the classifier doubles the QPS hitting the same
rate-limit bucket. Production deployments **must** set
`${SWITCHYARD_CLASSIFIER_API_KEY}` to a key distinct from
`${SWITCHYARD_WEAK_API_KEY}` (or skip the classifier sub-block entirely
on key-constrained deployments). Co-locating the two on one key produces
sustained 429 storms at scale.

---

## v2 YAML schema

```yaml
endpoints:
  nvidia:
    base_url: https://inference-api.nvidia.com/v1
    api_key: ${NVIDIA_API_KEY}

targets:
  strong:
    endpoint: nvidia
    model: nvidia/moonshotai/kimi-k2.6
    format: openai
  weak:
    endpoint: nvidia
    model: nvidia/nvidia/nemotron-nano-9b-v2
    format: openai

profiles:
  smart-cascade:
    type: cascade
    picker: cascade_strong_default        # or cascade_weak_default
    confidence_threshold: 0.7              # default; range [0.0, 1.0]
    signal_recent_window: 3                # Rust sliding-window for recent_* counts
    fallback_target_on_evict: strong       # required; see Context-Window Handling
    strong: strong                         # target id
    weak: weak                             # target id
    classifier:                            # optional
      model: nvidia/nvidia/nemotron-nano-9b-v2
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
      timeout_secs: 30.0
      recent_turn_window: 3
    enable_stats: true                     # default true
```

`fallback_target_on_evict` is required and must reference one of the
declared target ids. See [Context-Window Handling](context_window.md) for
exception types and error envelopes.

---

## Observability

### Per-tier token / cost stats (standard)

```bash
curl http://localhost:4000/v1/stats
```

Returns the `StatsAccumulator` snapshot — per-model calls, tokens,
latency, cost. Bucketed by `ctx.selected_model`; the `tier` field comes
from `ctx.selected_target`. The same shape lands in
`routing_stats_final.json` for batch runs.

### Decision-source metadata (cascade-specific)

The profile records decision-source counts under
`routing_decisions.cascade` in the stats JSON. The possible values are:

| Source | When |
|---|---|
| `override` | Hard override fired (critical severity, clean tests). |
| `dimensions` | Scorer crossed `confidence_threshold`. |
| `llm-classifier` | Scorer was ambiguous and the classifier returned a verdict. |
| `fall_open` | Scorer was ambiguous and the classifier failed or wasn't configured. Default tier used. |

Harness writers snapshot stats with:

```bash
curl -s http://localhost:4000/v1/stats > routing_stats_final.json
```

---

## When *not* to use cascade

- **Single-model deployments.** Use
  `PassthroughProfileConfig(...).build()` wrapped by `ProfileSwitchyard`.
- **Probabilistic A/B splits.** Use a v2 `type: random-routing` profile —
  the cascade's signals are wasted on a fixed traffic ratio.
- **No tool-result history.** Cascade needs meaningful tool-call traffic to
  populate `ToolResultSignal`. For pure chat-completion workloads every
  ambiguous request lands on the picker's default tier.

---

## Related

- [Architecture](ARCHITECTURE.md) — the four-role chain and where
  `CascadeRequestProcessor` slots in.
- [Metrics Reference](METRICS_REFERENCE.md) — Prometheus labels for
  per-tier request and token rates.
