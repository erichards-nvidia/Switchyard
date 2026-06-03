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
   deterministic verdict when `confidence ≥ confidence_threshold`.
3. **Optional LLM classifier** — consulted only when the scorer is
   ambiguous (`confidence < confidence_threshold`). Fails open to the
   picker's default tier on any error.

The YAML exposes one knob (`confidence_threshold`) plus an optional
classifier sub-block. Scorer weights and hard-override thresholds live in
code as calibrated defaults — research engineers override them by passing
`weights=...` to `score()` directly.

---

## How it fits the chain

```
DimensionCollector → CascadeRequestProcessor → MultiLlmBackend(weak, strong) → TranslationEngine
       ↓                         ↓
   ToolResultSignal       ctx.selected_target  ∈ {"weak", "strong"}
                          ctx.selected_model   = full model id
                          ctx.metadata["cascade_decision_source"] ∈ {
                              "override", "deterministic", "classifier",
                              "fall_open", "no_signal" }
```

`DimensionCollector` stamps a `ToolResultSignal` onto `ProxyContext`
(severity, write/edit/read counts, recent-window slices, pure-bash streak,
turn depth). `CascadeRequestProcessor` runs the picker, sets
`selected_target` + `selected_model`, and counts the decision source in a
`CascadeDecisionLog`. `MultiLlmBackend` dispatches; the standard
`StatsResponseProcessor` buckets tokens and cost per model without any
cascade-specific plumbing. The request body is never mutated.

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

Thresholds are module-level constants in `picker.py`; retune in one place.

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

The classifier prompt lives in
`switchyard/lib/processors/cascade/prompts/tier_classifier.md` (loaded
once at import via `importlib.resources`), so editing it is a markdown
change, not a code change.

---

## Tuning `confidence_threshold`

The threshold is the **only** dial users touch. Its effect is monotone:
raising it shifts work from the deterministic scorer to the classifier
(or, if no classifier is configured, to the picker's default tier).

| `confidence_threshold` | Include `classifier:` block? | Typical use |
|---|---|---|
| `0.0` | no | Cost/latency-sensitive. Every scorer verdict is accepted; no per-turn LLM call. The hard-override path still catches critical errors. |
| `0.7` (default) | yes | Balanced. Single high-impact axis clears the threshold deterministically; everyday mixed signals go to the classifier. |
| `0.9` – `1.0` | yes (required) | Classifier-driven. Trust the LLM's semantic awareness over the calibrated scorer. `1.0` is equivalent to the legacy `coding_agent` profile. |

The deterministic-vs-classifier split is dataset-dependent — measure it
in production via `GET /v1/cascade/decisions` rather than relying on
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

## YAML schema

```yaml
routes:
  my-cascade:
    type: cascade
    picker: cascade_strong_default        # or cascade_weak_default
    confidence_threshold: 0.7              # default; range [0.0, 1.0]
    signal_recent_window: 3                # Rust sliding-window for recent_* counts
    fallback_target_on_evict: strong       # required; see Context-Window Handling
    strong:                                # required
      id: strong
      model: aws/anthropic/bedrock-claude-opus-4-7
      api_key: ${SWITCHYARD_STRONG_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
      format: anthropic
    weak:                                  # required
      id: weak
      model: nvidia/deepseek-ai/evals-deepseek-v4-pro
      api_key: ${SWITCHYARD_WEAK_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
      format: openai
    classifier:                            # optional
      model: nvidia/deepseek-ai/deepseek-v4-flash
      api_key: ${SWITCHYARD_CLASSIFIER_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
      timeout_secs: 30.0
      recent_turn_window: 3
    enable_stats: true                     # default true
```

`weak.id` and `strong.id` must be `"weak"` and `"strong"` so the stats
accumulator labels tiers consistently. See `cascade_recipe` for embedding
the same shape into a Python `Switchyard` directly.

`fallback_target_on_evict` is required and must reference one of the
declared target ids. It feeds the chain executor's
router-agnostic evict-and-retry behavior — see
[Context-Window Handling](context_window.md) for the full mechanism,
exception types, and error envelopes.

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

### Decision-source split (cascade-specific)

```bash
curl http://localhost:4000/v1/cascade/decisions
```

Returns:

```json
{
  "counts": {"override": 18, "deterministic": 46, "classifier": 67,
             "fall_open": 2, "no_signal": 0},
  "total": 133,
  "shares": {"override": 0.135, "deterministic": 0.346,
             "classifier": 0.504, "fall_open": 0.015, "no_signal": 0.0}
}
```

The five sources cover every possible code path through the picker:

| Source | When |
|---|---|
| `override` | Hard override fired (critical severity, clean tests). |
| `deterministic` | Scorer crossed `confidence_threshold`. |
| `classifier` | Scorer was ambiguous and the classifier returned a verdict. |
| `fall_open` | Scorer was ambiguous and the classifier failed or wasn't configured. Default tier used. |
| `no_signal` | `ToolResultSignal` not stamped on the context (first request, or pipeline misconfigured). Default tier used. |

The same source is also written to
`ctx.metadata["cascade_decision_source"]` on every request, so per-trial
inspection is possible. Harness writers fetch both endpoints and merge:

```bash
curl -s http://localhost:4000/v1/stats > routing_stats_final.json
curl -s http://localhost:4000/v1/cascade/decisions > cascade_decisions.json
jq -s '.[0] + {cascade: .[1]}' \
  routing_stats_final.json cascade_decisions.json > merged.json
```

---

## When *not* to use cascade

- **Single-model deployments.** Use
  `SwitchyardRecipes.passthrough_recipe` (in `switchyard/lib/recipes.py`).
- **Probabilistic A/B splits.** Use `random_routing_recipe`
  (in `switchyard/lib/factories/random_routing/factory.py`) —
  the cascade's signals are wasted on a fixed traffic ratio.
- **No tool-result history.** Cascade needs `DimensionCollector` upstream
  and meaningful tool-call traffic to populate `ToolResultSignal`. For
  pure chat-completion workloads every request lands on the picker's
  default tier — no value over a single-model recipe.

---

## Related

- [Architecture](ARCHITECTURE.md) — the four-role chain and where
  `CascadeRequestProcessor` slots in.
- [Metrics Reference](METRICS_REFERENCE.md) — Prometheus labels for
  per-tier request and token rates.
