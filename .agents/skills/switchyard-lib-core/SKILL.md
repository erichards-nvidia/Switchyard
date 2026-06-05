---
name: switchyard-lib-core
description: Use when adding, modifying, refactoring, renaming, restructuring, deprecating, or reviewing anything under `switchyard/lib/` — new factories, request/response processors, backends, translators, recipes, stats collection, intake, telemetry, observability, routing decisions, or CLI wiring that builds a chain. Triggers on phrases like "add a factory", "new processor", "new backend", "wire stats", "add a recipe", "add a preset", "track per-tier …", "intake telemetry", "rename random_routing", "refactor the recipe", "replace the factory", or any edit to `switchyard/lib/recipes.py`, `factories/`, `processors/`, `backends/`, `translators/`, or `registry.py`. Random routing is the golden design standard — load this skill BEFORE renaming or restructuring anything in `lib/factories/random_routing/` or `recipes.py`.
---

# Switchyard Lib Core

## Overview

Random routing is the golden design standard for `switchyard/lib/`: every new
component lands as a typed `MiddlewareFactory` subclass that emits a
`MiddlewareBundle`, the factory is composed through `SwitchyardRecipes`, and
the chain shape stays
`RequestProcessor* → LLMBackend → ResponseProcessor* → TranslationEngine`.
Reuse the chain executor and the existing stats stack; do not re-implement them.

Pair this skill with [`switchyard-codebase-exploration`](../switchyard-codebase-exploration/SKILL.md)
**before** editing to build an impact map, and with
[`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md) **after** to pick
the right validation set. If the change is driven by a launcher need, also
read [`switchyard-coding-agent-launchers`](../switchyard-coding-agent-launchers/SKILL.md).

## Quick Reference

| I want to add or change… | Start here |
|---|---|
| A new factory | Subclass `BaseMiddlewareFactory[YourConfig]` in `switchyard/lib/factories/<name>/factory.py`; copy the shape of `RandomRoutingFactory` at `switchyard/lib/factories/random_routing/factory.py:129`. Call `register(YourFactory())` at module bottom (see `factory.py:230`). |
| A new request processor | Subclass the Rust-owned `RequestProcessor` re-exported from `switchyard/lib/roles.py:25`; live under `switchyard/lib/processors/<snake_case>.py`. Wire it into a factory's `build_request_pipeline` — see `factory.py:189`. |
| A new response processor | Subclass the Rust-owned `ResponseProcessor` re-exported from `switchyard/lib/roles.py:25`; mirror the wiring at `factory.py:197`. |
| A new backend | Subclass the Rust-owned `LLMBackend` re-exported from `switchyard/lib/roles.py:25`; place under `switchyard/lib/backends/`. Declare `supported_request_types` so the translation engine knows how to normalize. Wire via `build_backend` like `factory.py:203`. |
| Direct Rust component bindings | Add concrete PyO3 classes under `crates/switchyard-py/src/component_bindings/`, keep config bindings near the component binding that consumes them, and expose them lazily from `switchyard_rust/components.py`. Do not keep growing `core_bindings.rs` or `switchyard_rust/core.py` with concrete component classes. |
| A new recipe | Add a `@staticmethod` to `SwitchyardRecipes` in `switchyard/lib/recipes.py`; build a config, call `MiddlewareBundle.from_factory(...)`, return `_bundle_to_switchyard(bundle)`. The random-routing recipe at `recipes.py:267` is the template. |
| Stats / telemetry | Reuse the Rust-owned `StatsRequestProcessor` (`switchyard/lib/processors/stats_request_processor.py:6`), `StatsResponseProcessor` (`stats_response_processor_accumulator.py:6`), `StatsLlmBackend` (`switchyard/lib/backends/stats_llm_backend.py:6`), and the shared `StatsAccumulator` (`switchyard/lib/stats_accumulator.py:6`). Do not write a parallel collector. |
| Per-endpoint attribution on `/metrics` for a Python backend that can't be wrapped by `StatsLlmBackend` | Set `ctx.selected_model = endpoint_id` before returning the response — the Rust `StatsResponseProcessor` reads this to label tokens + total-latency per endpoint. Also set `ctx.backend_call_latency_ms = upstream_call_ms` so the response processor can compute `routing_overhead_ms = total - backend`. `LatencyServiceLLMBackend.call` (`switchyard/lib/backends/latency_service_llm_backend.py:288-293`) is the reference; without `selected_model`, tokens bucket to `model="<unknown>"`; without `backend_call_latency_ms`, `routing_overhead_ms` summary stays at `count=0`. |
| State metrics on `/metrics` (LS verdicts, poll-loop health, in-process state not derived from request flow) | Register a `PrometheusEmitter` via `switchyard.lib.endpoints.prometheus_emitter.register(...)` and unregister on `shutdown()`. The emitter returns Prometheus exposition lines and is composed into the same `/metrics` scrape as the accumulator block. See `LatencyServiceLLMBackend._render_prometheus_lines` for the reference shape. **This is not a parallel collector** — the accumulator stays the home for request-flow metrics; the emitter is only for *state* the backend itself owns. |
| Error-rate / retry-recovery counters on `/metrics` (`switchyard_client_responses_total{outcome}`, `switchyard_upstream_attempts_total{outcome,code}`, `switchyard_router_retry_recovered_total`) | Use `switchyard.lib.endpoints.outcome_metrics`. Client-side recording is auto-wired by the FastAPI middleware in `build_switchyard_app` for the three LLM routes. Backends record per-attempt outcomes via `outcome_metrics.record_upstream_attempt(status_or_None)` and `outcome_metrics.record_retry_recovered()` on a successful retry. Bucket map: 2xx → `success`; 429/500/504 → `retryable_error`; everything else → `other_error`. `upstream_attempts` also carries a `code` label (raw HTTP status; `code="none"` for non-HTTP failures; unknown codes clamped to `Nxx`) so the error-code distribution is plottable — this is safe because `code` is **bounded** (`code_label` allowlist + class buckets) and `outcome` stays derivable from it, so ratio queries just `sum()` over it. **Do not add a `model` label** — those counters are deliberately layer-aggregate so error-rate ratios are computable; per-model breakdown stays on `switchyard_requests_total{model=...}` / `switchyard_errors_total{model=...}`. |
| Per-event error log (timestamps, audit, "what failed and when") — the thing `/metrics` *cannot* do (Prometheus stores aggregates, no per-event timestamps) | Call `switchyard.lib.endpoints.upstream_error_log.log_upstream_attempt_failure(model=, attempt=, status_code=, error=)` on the failure path (see `LatencyServiceLLMBackend.call`). It emits one JSON line per failed attempt on the dedicated `switchyard.upstream_errors` logger; `code`/`outcome` mirror the metric labels so the log joins to `switchyard_upstream_attempts_total`. The message **is** a JSON object (not human text + `extra`) because the app uses plain-text `logging.basicConfig` with no JSON formatter — that is what makes Loki `\| json` work with zero deployment config. **Do not try to put per-event timestamps on `/metrics`** — explicit Prometheus sample timestamps break `rate()` and staleness; events belong in logs/traces. |
| CLI launcher integration | Have the launcher call a recipe (`SwitchyardRecipes.random_routing_recipe(...)` or `llm_target_recipe(...)`) and hand the result to `build_switchyard_app`. See `switchyard/cli/launchers/claude_code_launcher.py:133` for the canonical wiring. |
| A new preset for an existing factory | Add a `@staticmethod` to `RandomRoutingPresets` (`switchyard/lib/factories/random_routing/random_routing_presets.py:180+`) and append the id to `RECIPES` (line 150). Presets fix the model pair + backend formats; only connectivity and the coin bias are tunable. |

## Golden Pattern: Random Routing

Random routing is the reference implementation because it exercises every
moving part of the lib: typed config, all four `build_*` hooks, stats sharing,
preset dispatch, and recipe composition. Walk it in this order when designing
something new:

1. **Typed config (pydantic, frozen).**
   `RandomRoutingConfig` at `switchyard/lib/factories/random_routing/factory.py:54`
   uses `ConfigDict(frozen=True)` and `field_validator`s so misuse fails at
   construction rather than during the first request. Bundle every knob your
   factory needs into one model — strong/weak tiers, `strong_probability`,
   `enable_stats`, `rng_seed`, `preset`. Hosts (NMP IGW, CLI, tests) all hand
   you the same shape.

2. **Factory inherits `BaseMiddlewareFactory[ConfigT]`.**
   `RandomRoutingFactory` at `factory.py:129` declares `name` and
   `config_class` as `ClassVar`s, implements `validate()` to coerce
   dict/BaseModel into the typed config (`factory.py:157`), and overrides
   only the part-builders that produce real values. Pure-middleware factories
   inherit the `return None` defaults for `build_backend` /
   `build_translator` from `BaseMiddlewareFactory`
   (`switchyard/lib/registry.py:90`).

3. **`build_request_pipeline` — stamp time, run pre-routing hooks, route.**
   `factory.py:189` prepends `StatsRequestProcessor()` (only when
   `enable_stats` is true), then user-supplied `pre_routing_request_processors`,
   then the router itself (`RandomRoutingRequestProcessor`). The order matters:
   stats must see the request before any router mutates `body["model"]`.

4. **`build_response_pipeline` — record after the call.**
   `factory.py:197` appends `StatsResponseProcessor(self._stats_accumulator(config))`.
   The accumulator is shared with `StatsLlmBackend` via the per-config cache
   near the backend builder, so token counts, backend latency, and routing
   overhead land in one bucket.

5. **`build_backend` — return the routing backend, wrap with stats.**
   `factory.py:203` constructs Rust `MultiLlmBackend` target dispatch from
   the strong/weak `LlmTarget` values, then conditionally wraps it in
   `StatsLlmBackend` so backend-call counters and `routing_overhead_ms` are
   recorded. The wrap is the only correct way to add backend-call metrics —
   `StatsLlmBackend` (`switchyard/lib/backends/stats_llm_backend.py:6`) is
   transparent to the chain (it forwards `supported_request_types`).

6. **`build_translator` — `TranslationEngine` unless you need bespoke.**
   `factory.py:215` returns `TranslationEngine()`. Do the same; a
   bespoke translator is rare and warrants role-contract review.

7. **Register at import.**
   `factory.py:230` calls `register(RandomRoutingFactory())`. Importing the
   module is the only side-effect needed to make the factory discoverable
   via `lookup("random_routing")`.

8. **Compose through `SwitchyardRecipes.random_routing_recipe`.**
   `switchyard/lib/recipes.py:267` builds a `MiddlewareBundle.from_factory(...)`
   and unwraps it via `_bundle_to_switchyard` (`recipes.py:45`). The recipe
   is the single source of truth for "how do I get a runnable Switchyard for
   this config" — CLI launchers, tests, and embedded Python users all call
   the same method.

9. **Expose named profiles through `RandomRoutingPresets`.**
   `random_routing_presets.py:180+` ships strict factories
   (`opus_nemotron_super`, `opus_kimi`, …) that fix the model pair and backend
   format. Callers vary only connectivity and the coin bias; everything else
   is part of the preset's identity.
   `RandomRoutingPresets.get(recipe_id)` (line 161) gives CLI tooling a
   typed dispatch.

## Anti-Patterns

The following patterns keep showing up in MRs and have a single correct
alternative each. Pick the alternative — the existing code already solves
the problem.

| Anti-pattern | What to do instead |
|---|---|
| Writing a new "MyStatsCollector" / "MyMetricsRecorder" alongside the existing stats stack. | Reuse `StatsRequestProcessor` (`switchyard/lib/processors/stats_request_processor.py:6`) + `StatsResponseProcessor` (`switchyard/lib/processors/stats_response_processor_accumulator.py:6`) + `StatsLlmBackend` (`switchyard/lib/backends/stats_llm_backend.py:6`) sharing one `StatsAccumulator` (`switchyard/lib/stats_accumulator.py:6`). They already cover prompt/completion/cached/reasoning tokens, backend latency, total latency, routing overhead, cost estimation, and per-tier rollups for routing factories. A second collector double-counts and drifts; the live-collector variant (`stats_response_processor_live_collector.py:41`) exists for the live-stats endpoint case only — reuse it, do not fork it. |
| Adding concrete Rust-backed processors/backends directly to `switchyard_rust/core.py` or one giant Rust file. | Put concrete bindings in `crates/switchyard-py/src/component_bindings/<area>.rs` and export through `switchyard_rust.components`. `core_bindings` is for chain primitives: context, role traits, request/response values, and streams. |
| A CLI launcher assembling the chain piecewise (constructing processors + backend + translator + `Switchyard(...)` directly). | Call a `SwitchyardRecipes` method and hand the result to `build_switchyard_app`. `switchyard/cli/launchers/claude_code_launcher.py:133` shows the canonical wiring (`SwitchyardRecipes.llm_target_recipe(...)`). When the launcher needs new shape, add a recipe in `recipes.py` first. Why: keeping the launcher a one-call site is how CLI, embedded Python, and the NMP IGW shim get the same chain — divergence here ships as a per-host bug. |
| A new factory implementing the `MiddlewareFactory` protocol from scratch — re-declaring `build_backend` / `build_translator` returning `None`, hand-rolling `validate`, skipping `BaseMiddlewareFactory`. | Subclass `BaseMiddlewareFactory[YourConfig]` from `switchyard/lib/registry.py:90` and override only the part-builders you actually contribute. Pure-middleware factories ship just the two pipeline builders; full-chain factories override all four like `RandomRoutingFactory` (`switchyard/lib/factories/random_routing/factory.py:129`). Why: the `return None` defaults are how IGW hosts opt out of backend/translator without each factory restating the boilerplate — hand-rolled factories drift away from that contract. |
| A new role-shaped class invented outside the Rust-owned roles — e.g. a `PreProcessor` that runs "between" `RequestProcessor` and `LLMBackend`, or a wrapper that mutates the response post-translation. | Stay inside the chain shape declared in `switchyard/lib/roles.py:6`. Pre-LLM work belongs in a `RequestProcessor`; post-LLM work in a `ResponseProcessor`; backend swap-outs go through `LLMBackend.supported_request_types` and the translation engine; final wire-format conversion is the `TranslationEngine`'s job. Adding a fifth role-type fragments the executor (`switchyard/lib/switchyard.py`) and breaks every host that walks the chain. |
| Bespoke chain wiring — constructing `RequestPipeline` / `ResponsePipeline` ad-hoc, or calling `Switchyard(...)` directly in product code, instead of going through `MiddlewareBundle` and a recipe. | Build with `MiddlewareBundle.from_factory(factory, config)` (`switchyard/lib/middleware_bundle.py:67`) and surface as a recipe in `SwitchyardRecipes`. The bundle's named slots (`request_pipeline`, `response_pipeline`, optional `backend`/`translator`) are what hosts like NMP IGW key off; bespoke wiring bypasses that contract and silently breaks the host-owns-backend path. Tests that need a raw `Switchyard` for unit checks are the only valid exception. |

## When Something Genuinely Doesn't Fit

If you have studied random routing and `MiddlewareFactory` carefully and the
change still does not fit, the rule from `AGENTS.md`'s "Ask first" list
applies: **ask before touching the chain shape, Rust-owned role classes, public API
exports, HTTP endpoints, or new dependencies.** Bring the smallest concrete
delta you can describe (a one-line role addition is easier to discuss than a
new role hierarchy).

Before asking, exhaust the existing extension points:

- **Need new request-side behavior** — write a `RequestProcessor` and add it
  to a factory's `build_request_pipeline` (or thread it through
  `pre_routing_request_processors` like `RandomRoutingFactory` does at
  `factory.py:176`).
- **Need new response-side behavior** — write a `ResponseProcessor` and
  append it in `build_response_pipeline`.
- **Need new routing logic** — write an `LLMBackend` and let the factory
  build it. The translation engine already handles OpenAI ↔ Anthropic ↔
  Responses normalization, so declare `supported_request_types` and let it
  do its job.
- **Need new shared state** — put it in the Rust-owned `ProxyContext.metadata`
  re-exported by `switchyard/lib/proxy_context.py`, using a module-level
  `CTX_*` constant. Do not invent a parallel context object.

The chain shape (`RequestProcessor* → LLMBackend → ResponseProcessor* → TranslationEngine`)
is load-bearing: every host (`switchyard/lib/switchyard.py`, the FastAPI app
factory, the NMP IGW shim) assumes it. Extending the shape is a project, not
a patch — make the case in the MR description and wait for review.

## Related Skills

- [`switchyard-codebase-exploration`](../switchyard-codebase-exploration/SKILL.md) — run **before** any change here to map importers, factories, and tests, so the edit lands in the right files and exports.
- [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md) — run **after** to pick the smallest local validation set that mirrors CI for the surface you touched.
