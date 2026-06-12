---
name: switchyard-coding-agent-launchers
description: Use when editing `switchyard launch claude` / `switchyard launch codex` / `switchyard launch openclaw` or anything under `switchyard/cli/launchers/`, `switchyard/cli/launch_command.py`, `switchyard/cli/routing/`, `switchyard/cli/model_catalog/`, or `switchyard/cli/config/user_config.py`. Triggers on "modify the claude launcher", "wire codex to a new model", "add an openclaw launcher flag", "saved user defaults", "routing profiles", or "first-run configure".
---

# Switchyard Coding-Agent Launchers

## Overview

CLI launchers are **thin shells over `SwitchyardRecipes`**. The launcher surface is intentionally minimal:

- `switchyard launch {claude,codex}` (no flags) — **implicit deterministic default**. LLM-classifier strong/weak routing using the validated coding-agent trio (Claude Opus 4.7 Bedrock + Nemotron-3 Super v3 + Gemini 3.5 Flash classifier from `DeterministicRoutingPresets.coding_agent_default`). Override tiers with `--weak-model` / `--classifier-model` / `--profile` / `--classifier-min-confidence`.
- `switchyard launch {claude,codex,openclaw} --model X` (single-model passthrough — opts out of deterministic default on claude/codex).
- `switchyard --routing-profiles FILE -- launch {claude,codex,openclaw}` — YAML bundle via the global flag (opts out of deterministic default on claude/codex). The `--` separator is optional but recommended for clarity.
- `switchyard launch openclaw --deterministic` (opt-in deterministic on openclaw only; claude/codex no longer have this flag).

`--routing-profiles` is a **global switchyard flag** (before the subcommand); `--model` stays on the launcher subcommand. They are mutually exclusive — passing both raises `SystemExit` at the start of each `cmd_launch_*` handler. Pure routing policies that don't have a CLI shorthand (plan-execute, random, RouteLLM, latency-aware, passthrough, noop) live **only** in routing-profile YAML — plan-execute via a `type: plan_execute` route.

Chain assembly, stats wiring, routing backends, translators, and endpoint URLs all live under `switchyard/lib/`. See [Anti-Patterns](#anti-patterns) for what `cli/` does not own.

Pair with [`switchyard-codebase-exploration`](../switchyard-codebase-exploration/SKILL.md) before editing and [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md) after.

## Quick Reference

| You need to… | Command / file pointer |
|---|---|
| Launch claude with the default deterministic trio | `switchyard launch claude` (no flags — zero-config; uses `DeterministicRoutingPresets.coding_agent_default`) |
| Launch codex with the default deterministic trio | `switchyard launch codex` (no flags) |
| Launch claude with a single model (opts out of deterministic) | `switchyard launch claude --model nvidia/moonshotai/kimi-k2.5` |
| Launch claude with a YAML route bundle (opts out of deterministic) | `switchyard --routing-profiles ~/.config/switchyard/profiles.yaml -- launch claude` |
| Launch codex with a single model | `switchyard launch codex --model nvidia/moonshotai/kimi-k2.5` |
| Override individual deterministic-tier models | `switchyard launch claude --weak-model X --classifier-model Y --profile Z` (no `--model` — that opts out entirely) |
| Launch openclaw with a single model | `switchyard launch openclaw --model nvidia/moonshotai/kimi-k2.5` (spawns `openclaw chat` — alias for `openclaw tui --local` — against a transient `OPENCLAW_STATE_DIR`) |
| Opt openclaw into LLM-classifier deterministic routing | `switchyard launch openclaw --deterministic` (still opt-in for openclaw; baked TB-Lite trio) — override with `--model` / `--weak-model` / `--classifier-model` / `--profile` / `--classifier-min-confidence` |
| Add a plan-execute route to YAML | `type: plan_execute` (alias `plan`) in a `--routing-profiles` bundle (no launcher flag). Fields `planner` / `executor` (target specs) / `cadence_n` / `disable_reasoning` / `fail_open` / `enable_stats`; omitting `planner` / `executor` defaults to the shipping preset (Azure Opus 4.6 planner + Nemotron 3 Super v3 executor, cadence_n=2). Builder `_plan_execute_switchyard` in `switchyard/cli/route_bundle.py`. |
| Standalone proxy server (no agent) | `switchyard --routing-profiles routes.yaml -- serve --port 4000` |
| Add a CLI flag that affects routing | Almost always wrong — push the change into the YAML schema (`switchyard/cli/route_bundle.py`) instead. The launcher CLI is frozen at `--model` (on the launcher subcommand) and `--routing-profiles` (global flag; plus `--deterministic` on openclaw and deterministic override knobs on claude/codex). |
| Add a plan-execute preset (planner/executor pair) | Edit `switchyard/lib/factories/plan_execute/plan_execute_presets.py` — add a `@staticmethod` on `PlanExecutePresets` that returns a fully-specified `PlanExecuteConfig`. `coding_agent_default` (strong planner + weak executor) is the default a `type: plan_execute` YAML route falls back to when `planner` / `executor` are omitted. Future presets can land beside it. |
| Add a deterministic-routing trio | Edit `switchyard/lib/factories/deterministic_routing/deterministic_routing_presets.py` — add a `@staticmethod` on `DeterministicRoutingPresets` that returns a fully-specified `DeterministicRoutingConfig`. The claude/codex implicit default and openclaw's `--deterministic` flag are both bound to `coding_agent_default` today; future presets can land beside it. |
| Modify the codex launcher | Edit `switchyard/cli/launchers/codex_cli_launcher.py`; shared Codex model-catalog helpers live in `switchyard/cli/launchers/codex_model_catalog.py`. Keep chain assembly inside `_build_codex_switchyard` / `launch_codex_deterministic_routing`, both of which delegate to `SwitchyardRecipes` |
| Modify the openclaw launcher | Edit `switchyard/cli/launchers/openclaw_launcher.py` — keep chain assembly inside `_build_switchyard` / `launch_openclaw_deterministic_routing`, both of which delegate to `SwitchyardRecipes`. Configuration is a transient `openclaw.json` written before spawn (`_build_openclaw_config` + `_write_openclaw_workspace`), pointed at via `OPENCLAW_STATE_DIR` / `OPENCLAW_HOME` / `OPENCLAW_CONFIG_PATH` env vars (`_openclaw_env`). |
| Look up which model goes where | Read `switchyard/cli/model_catalog/model_discovery.py` (`fetch_model_ids`), `switchyard/cli/route_bundle.py` (`build_registry_from_bundle`), and `switchyard/lib/registry_builders.py` — also see [Model Registration Map](#model-registration-map) |
| Inspect saved defaults | Run `switchyard configure --show` (reads `switchyard/cli/config/user_config.py`; renders via `render_status` in `switchyard/cli/status.py`) |
| Persist a routing-profile YAML bundle | `switchyard --routing-profiles PATH -- configure` — parses YAML and stores the dict under `UserConfig.routing_profiles`. Used by `switchyard serve` (when `--routing-profiles` is omitted) and `switchyard launch claude/codex` (when neither `--model` nor `--routing-profiles` is on the CLI). |
| Serve from saved bundle | `switchyard serve --port 4000` — no `--routing-profiles` needed if `switchyard --routing-profiles PATH -- configure` ran earlier. Global `--routing-profiles` flag wins when present. |
| Add an LLM-classifier deterministic route to YAML | `type: deterministic` (alias `llm_classifier`). Wires `LLMClassifierRequestProcessor → SignalTierSelectorRequestProcessor → DeterministicRoutingLLMBackend`. Profiles: `general`, `coding_agent`, `openclaw`. Builder lives in `_deterministic_switchyard` in `switchyard/cli/route_bundle.py`. |
| Dry-run a launch (no proxy spawn) | Run `switchyard launch claude --dry-run --model X` |

## The Launcher Pattern

### `switchyard launch claude` end-to-end

1. **CLI parse.** `switchyard/cli/switchyard_cli.py` defines a **global** `--routing-profiles` flag on the top-level parser. The `launch claude` subparser only owns `--model`, `--base-url`, `--api-key`, `--port`, `--timeout`, `--dry-run`, the deterministic override flags (`--weak-model` / `--classifier-model` / `--profile` / `--classifier-min-confidence`, added via `_add_launch_deterministic_override_args`), and intake flags. **There is no `--deterministic` flag on `launch claude` / `launch codex` anymore** — deterministic is the implicit default when no `--model` or `--routing-profiles` is given. The `main()` entry point strips the first `--` from argv so `switchyard --routing-profiles f.yaml -- launch claude` parses cleanly. Dispatches to `cmd_launch_claude` in `switchyard/cli/launch_command.py`.
2. **Bootstrap defaults.** `maybe_bootstrap_launch_config` (`switchyard/cli/launch_command.py`) consults `load_user_config()` / `load_user_credentials()` from `switchyard/cli/config/user_config.py`. `launch_requirements_satisfied` now defers to `_is_deterministic_launch` — when claude/codex are about to use deterministic mode (no model, no routing-profiles configured), only an API key is required and bootstrap stays out of the way.
3. **Legacy-config check.** `_warn_if_legacy_random_config` rejects saved configs with `route.type == "random"` and tells the user to migrate to `--routing-profiles`. The saved-config schema still has those fields for backwards-load compatibility and for the deterministic CLI override knobs, but the launcher refuses to act on a saved random route.
4. **Resolve route + routing-profiles.** `route_from_launch_args` merges `--model` onto the persisted `LaunchRouteConfig`. `_resolve_routing_profiles(args)` returns the effective YAML path: global `--routing-profiles` wins; otherwise the saved bundle in `UserConfig.routing_profiles` is materialized to a tempfile **only when `--model` is also absent on the CLI** (passing `--model X` alone is treated as an explicit single-model opt-in, and the saved bundle is *not* injected on top). `_is_deterministic_launch(target="claude"|"codex", args=…, route=…, routing_profiles=…)` then decides: `True` iff `route.model is None` (no CLI `--model`, no configured single-model) AND `routing_profiles is None` (no global flag, no saved bundle). When deterministic, the launcher proceeds with the preset trio + override knobs.
5. **Build the chain.** `launch_claude` (`switchyard/cli/launchers/claude_code_launcher.py`) calls `_build_claude_switchyard` (`SwitchyardRecipes.llm_target_recipe`) to produce a single-chain `Switchyard`. When `--routing-profiles` is set, the launcher wraps that chain in a `MiddlewareRegistry` keyed by `--model`, then merges every YAML route on top via `load_route_bundle_registry`. The shared `StatsAccumulator` threads into both the launcher's chain and the YAML loader.
6. **App build + uvicorn handoff.** `_run_claude_with_switchyard` calls `_spawn_proxy_thread`, which wraps `build_switchyard_app` (`switchyard/server/switchyard_app.py`) and runs uvicorn in a daemon thread. After `_wait_ready`, the supervisor injects `ANTHROPIC_BASE_URL` / `ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_MODEL` and spawns `claude` either inside `ShellTUI` or as a plain subprocess.

### `switchyard launch codex` — diffs only

`switchyard/cli/launchers/codex_cli_launcher.py` mirrors the claude path with three structural differences:

- Codex talks `POST /v1/responses`, so the single-tier chain pins `BackendFormat.OPENAI` instead of `AUTO` — no native-Anthropic probe.
- Codex's `openai` provider ignores `OPENAI_BASE_URL`. The launcher injects a transient `switchyard` provider via repeated `-c` flags rather than env vars; `~/.codex/config.toml` is never touched.
- The `/model` picker in Codex is populated by a temporary JSON catalog file (`_write_codex_model_catalog` in `switchyard/cli/launchers/codex_model_catalog.py`) cloned from `codex debug models --bundled`, not env vars.

### `switchyard launch openclaw` — diffs only

`switchyard/cli/launchers/openclaw_launcher.py` is closer to codex than to claude — the transient-config approach — but the override mechanism is a **file**, not `-c` flags:

- OpenClaw talks `POST /v1/chat/completions` to the proxy via its `api: "openai-completions"` provider, so the single-tier chain pins `BackendFormat.OPENAI` (same as codex). No native-Anthropic probe.
- OpenClaw has **no** per-invocation `--model` / `--base-url` / `--api-key` / `-c key=value` overrides. Endpoint and credential selection live exclusively in `~/.openclaw/openclaw.json` (JSON5). The launcher writes a transient `openclaw.json` to `tempfile.mkdtemp(prefix="switchyard-openclaw-")` declaring a `models.providers.switchyard` block (`baseUrl` → proxy, `apiKey: "${SWITCHYARD_API_KEY}"`, `api: "openai-completions"`, `models[]` catalog) and pins `agents.defaults.model.primary` to `switchyard/<model>`. Builders: `_build_openclaw_config` + `_write_openclaw_workspace`.
- Three env vars point openclaw at the transient workspace (`_openclaw_env`): `OPENCLAW_STATE_DIR` (relocates state root — user's `~/.openclaw/` sessions / channels / plugins stay untouched), `OPENCLAW_HOME` (same precedence as `$HOME` inside `openclaw.mjs`), and `OPENCLAW_CONFIG_PATH` (explicit pointer at the transient JSON5). Plus `OPENCLAW_HIDE_BANNER=1` (we render our own banner) and `SWITCHYARD_API_KEY=switchyard` (the placeholder interpolated into the JSON5's `apiKey` template).
- The launcher spawns `openclaw chat` — alias for `openclaw tui --local`, OpenClaw's interactive local-terminal-UI subcommand bound to the embedded agent runtime that reads our transient `openclaw.json`. Trailing `--` args land after `chat` so users can pass openclaw-native flags (`--message`, `--thinking`, `--session`, etc.) without colliding with our env-var injection. **Do not switch to `openclaw agent`** — that subcommand is a non-interactive one-shot turn (requires `-m/--message` and a session selector) and is reserved for the `launch openclaw --smoke` path (`switchyard/server/verify.py::_run_openclaw_prompt`).
- Cleanup: the `finally` block in `_run_openclaw_with_switchyard` calls `_remove_openclaw_workspace` (`shutil.rmtree`) on the tempdir, including on Ctrl-C.
- The `/model` picker is populated by the same JSON5 `models[]` + `agents.defaults.models` aliases — no separate catalog file (codex pattern), no env-var registration (claude pattern). YAML-registered routes from `--routing-profiles` extend `catalog_entries` so they surface in the picker.

All three launchers route through `SwitchyardRecipes` — every chain decision lives there or in the YAML route-bundle parser.

## Model Registration Map

Which Switchyard surfaces register multiple models (and how a client picks one via `body["model"]`) vs which run a single chain that ignores the requested model id:

| Surface | Entry | Builds | Registers under |
|---|---|---|---|
| `switchyard launch claude --model X` (no `--routing-profiles`) | `_build_claude_switchyard` → `SwitchyardRecipes.llm_target_recipe` | `Switchyard` (one chain) | n/a — every request hits the same chain |
| `switchyard launch claude --model X --routing-profiles FILE` | `_build_claude_switchyard` + `MiddlewareRegistry` wrap + merge | `MiddlewareRegistry` | `X` (launcher chain) + every route from FILE (YAML wins on id conflict) |
| `switchyard launch claude --routing-profiles FILE` (no `--model`) | first YAML route id becomes the launcher's `--model`; then same as the row above | `MiddlewareRegistry` | every route from FILE |
| `switchyard launch codex --model X` / `--routing-profiles` | mirrors the claude rows above via `_build_codex_switchyard` | `Switchyard` or `MiddlewareRegistry` | same shape as claude |
| `switchyard launch openclaw --model X` / `--routing-profiles` | mirrors the claude rows above via `_build_switchyard` in `openclaw_launcher.py` | `Switchyard` or `MiddlewareRegistry` | same shape as claude / codex |
| `switchyard --routing-profiles X.yaml -- serve` | `load_route_bundle_registry(path)` → `build_registry_from_bundle` | `MiddlewareRegistry` | one entry per YAML route key, plus tier passthroughs for `random_routing` routes, plus catalog entries discovered from each tier's `GET /v1/models`. `type: noop` routes use `SwitchyardRecipes.noop_recipe` under the hood. |

**Single shared path for model-dispatch surfaces.** `switchyard --routing-profiles FILE -- launch claude/codex` and `switchyard --routing-profiles FILE -- serve` all converge on `load_route_bundle_registry` → `build_registry_from_bundle(bundle: RouteBundle)` in `switchyard/cli/route_bundle.py`. The differences are upstream of that call:

- **YAML** parses a file into a dict, then `_parse_route_bundle_dict` converts it to a `RouteBundle`.
- **Launchers** construct a single-chain `Switchyard` from `--model`, then wrap it in a `MiddlewareRegistry` if `--routing-profiles` was passed, and merge the YAML routes on top.

### `RouteBundle` shape

```python
@dataclass(frozen=True)
class RouteBundle:
    defaults: Mapping[str, Any]                       # YAML's top-level `defaults:` block
    routes: Mapping[str, Mapping[str, Any]]           # model_id → route dict
    stats_accumulator: StatsAccumulator | None = None # shared accumulator across chains
```

`pre_routing_request_processors` and `extra_response_processors` are passed as keyword arguments to `build_registry_from_bundle` (not bundle fields).

### Route kinds

- **`type: model`** — pure alias. Registers only under the route's YAML key; `target.model` is what the backend calls upstream, not a separate registry entry.
- **`type: passthrough`** — single-tier. Registers the YAML route key (aliased to the tier's chain when `target.model` differs) plus every catalog entry from `GET /v1/models`.
- **`type: random_routing`** — registers the routing-policy virtual id under the route's YAML key **first**, then tier passthroughs (strong and weak as direct entries) and each tier's `GET /v1/models` catalog.
- **`type: plan_execute`** (alias `plan`) — strong-planner / weak-executor chain. Fields: `planner`, `executor` (each a target spec — string or `{model, api_key, base_url, format, …}`), `cadence_n` (default 2), optional `disable_reasoning`, `fail_open`, `enable_stats`. Omitting `planner` / `executor` defaults each to the shipping preset (`PlanExecutePresets.coding_agent_default` — planner `azure/anthropic/claude-opus-4-6`, executor `nvidia/nvidia/nemotron-3-super-v3`, cadence 2), reproducing the retired `--plan-execute` launcher flag. Validates against `PlanExecuteConfig` and calls `SwitchyardRecipes.plan_execute_recipe`. Builder lives in `_plan_execute_switchyard` (helper `_plan_execute_target`) in `switchyard/cli/route_bundle.py`. The executor is surfaced in the `/model` picker alongside the virtual `switchyard-plan-execute-<hash>` routing id (`build_plan_execute_registry` in `switchyard/lib/registry_builders.py`); the planner is routing logic, not a destination.
- **`type: routellm`, `latency_service`, `noop`** — one entry per route key.

### Where to add models

- **A user wants the zero-config recommended path** → `switchyard launch claude` or `switchyard launch codex` with just `NVIDIA_API_KEY`. Deterministic LLM-classifier routing fires implicitly.
- **A user wants to register a fixed set of models** → write a YAML route bundle and run `switchyard --routing-profiles routes.yaml -- serve`.
- **A user wants single-model launch** → `switchyard launch claude/codex --model X` (also opts out of the deterministic default).
- **A user wants the launcher *plus* extra routes from YAML** → pass `--routing-profiles PATH` as a global flag. The launcher's `--model` chain registers under the model id; YAML entries merge on top (YAML wins on id conflict). `--model` is optional when `--routing-profiles` is given; the first YAML route becomes the initial agent model.

### `type: plan_execute` route — diffs only

Plan-execute is **no longer a launcher flag** — the removed `--plan-execute` flag is replaced entirely by a `type: plan_execute` (alias `plan`) route in a `--routing-profiles` YAML bundle. Structural details:

- Builder: `_plan_execute_switchyard` (helper `_plan_execute_target`) in `switchyard/cli/route_bundle.py`. It maps the route onto a `PlanExecuteConfig`, defaulting `planner` / `executor` to `PlanExecutePresets.coding_agent_default` (cached as `_PLAN_EXECUTE_DEFAULTS`) when omitted, then calls `SwitchyardRecipes.plan_execute_recipe`. A minimal route (no planner/executor) reproduces the retired flag's baked Azure Opus 4.6 planner + Nemotron 3 Super v3 executor, cadence_n=2.
- Recipe + factory live under `switchyard/lib/factories/plan_execute/`. The factory mirrors `deterministic_routing/` (`config.py`, `factory.py`, `plan_execute_presets.py`). With stats enabled, the chain shape is `[StatsRequestProcessor, ReasoningEffortNormalizer, _ExecutorStatsTargetProcessor, PlanningRequestProcessor] → executor LLMBackend (+ StatsLlmBackend) → [StatsResponseProcessor] → TranslationEngine`; without stats, the stats request/marker/response processors are omitted. The planner LLM call lives **inside** `PlanningRequestProcessor` (separate HTTP client wired to `config.planner`), not as a separate backend tier.
- Route fields (mapped onto `PlanExecuteConfig`): `planner`, `executor` (target specs), `cadence_n` (default 2), `disable_reasoning`, `fail_open`, `enable_stats`. Credentials / format / timeout cascade from the bundle and route `defaults` onto whichever tier is unspecified.
- The planner is *not* registered as a user-selectable tier (it's the routing logic, not a destination). Only the executor model is surfaced in the `/model` picker as a direct passthrough alongside the virtual `switchyard-plan-execute-<hash>` routing id (`build_plan_execute_registry` in `switchyard/lib/registry_builders.py`).

### Deterministic LLM-classifier routing — diffs only

For `launch claude` and `launch codex`, deterministic routing is the **implicit default** when no `--model` and no `--routing-profiles` (CLI or saved bundle) is in play. For `launch openclaw`, deterministic is still **opt-in via `--deterministic`**. Structural details:

- CLI flags (claude/codex): `--weak-model`, `--classifier-model`, `--profile` (choices: `general` / `coding_agent` / `openclaw`), `--classifier-min-confidence`. Defined in `_add_launch_deterministic_override_args` at `switchyard/cli/switchyard_cli.py`. **No `--deterministic` toggle** — passing `--model X` or `--routing-profiles FILE` is the opt-out path.
- CLI flags (openclaw): keep the original `_add_launch_deterministic_args` helper — `--deterministic` (boolean opt-in) plus the same four override knobs.
- Dispatch branch in `cmd_launch_claude` / `cmd_launch_codex` (`switchyard/cli/launch_command.py`): `_is_deterministic_launch(target=…, args=…, route=…, routing_profiles=…)` returns `True` iff `route.model is None` and `routing_profiles is None`. The launcher then calls `build_deterministic_routing_config` (in `switchyard/cli/routing/route_builder.py`) which starts from `DeterministicRoutingPresets.coding_agent_default(...)` and layers any user overrides on top, then invokes `launch_{claude,codex}_deterministic_routing` (`switchyard/cli/launchers/{claude_code,codex_cli}_launcher.py`). Openclaw still routes through `_deterministic_mode_requested(args)` which just reads `args.deterministic`.
- Recipe + factory live under `switchyard/lib/factories/deterministic_routing/`. The factory mirrors `random_routing/` (`config.py`, `factory.py`, `deterministic_routing_presets.py`). The chain shape is `[StatsRequestProcessor, LLMClassifierRequestProcessor, SignalTierSelectorRequestProcessor] → DeterministicRoutingLLMBackend (per-tier StatsLlmBackend) → [StatsResponseProcessor] → TranslationEngine`. Default trio: strong = `aws/anthropic/bedrock-claude-opus-4-7`, weak = `nvidia/nvidia/nemotron-3-super-v3`, classifier = `gcp/google/gemini-3.5-flash`.
- Mutual exclusion: irrelevant on claude/codex (impossible by construction — `--model` or `--routing-profiles` is what opts out). On openclaw, `--deterministic` still rejects `--routing-profiles` so the error can quote the user's flag combo.
- Known MCP-cap risk: Bedrock enforces a 64-char `toolSpec.name` cap; Claude Code's MCP bridge injects names like `mcp__plugin_microsoft_docs_microsoft_learn__microsoft_code_sample_search` (72 chars). Until a tool-name rewriter lands in the chain, real Claude Code MCP sessions hit `BedrockException` 400s on tool-bearing requests. Users can swap with `--model azure/anthropic/claude-opus-4-6` or a routing-profile YAML.
- Persistence: ephemeral only. `LaunchRouteType` accepts `"deterministic"` defensively but `switchyard configure` doesn't ask about it and the launcher never writes it to `~/.config/switchyard/`. A user who runs `switchyard configure` and saves a single-model default implicitly opts out of the deterministic default.
- The classifier model is *not* registered as a user-selectable tier (it's the routing logic, not a destination). Strong + weak are surfaced in the `/model` picker as direct passthrough overrides exactly like the random-routing path.

## Anti-Patterns

| Anti-pattern | What to do instead | Why |
|---|---|---|
| Adding a new launcher flag for a routing policy (`--routing`, `--weak-model`, `--strong-probability`, `--preset`, etc.) | Add it as a route field in the YAML schema (`switchyard/cli/route_bundle.py`). The launcher CLI is intentionally frozen at `--model` (launcher subcommand) / `--routing-profiles` (global switchyard flag). | The CLI was deliberately collapsed to those two shapes to keep the launcher surface from drifting per-policy. Every new routing policy lives in YAML where users compose them. |
| Building `Switchyard(request_processors=…, backend=…, response_processors=…, translator=…)` inline in a launcher | Call `SwitchyardRecipes.llm_target_recipe` (`switchyard/lib/recipes.py`) for one target, or use `build_registry_from_bundle` for multi-route assembly. | Recipes are the **only** sanctioned chain-assembly site. Hand-rolling skips factory-managed wiring (stats accumulator sharing, intake processor ordering) and silently desyncs from the YAML server path. |
| Writing a new stats collector or hand-wiring `StatsRequestProcessor` / `StatsResponseProcessor` / `StatsLlmBackend` in the launcher | Pass a `StatsAccumulator` into the recipe call (`enable_stats=True`, `stats_accumulator=stats`). The plumbing already lives in `switchyard/lib/backends/stats_llm_backend.py` and `switchyard/lib/processors/`. | A second stats path double-counts tokens in `/v1/routing/stats` and breaks `LiveStatsFooter`'s per-model rows (`switchyard/cli/launchers/live_stats_footer.py`). |
| Implementing a new routing backend inside `switchyard/cli/launchers/` | Add it under `switchyard/lib/backends/` or `crates/switchyard-components/src/backends/` and expose it through a factory under `switchyard/lib/factories/`, then surface a recipe on `SwitchyardRecipes` and a YAML `type: …` in `route_bundle.py`. | Backends in `cli/` are invisible to `switchyard serve`, the embedded-Python users, and the slim-install smoke gate. Keeping them in `lib/` / Rust components keeps the CLI and the server in lockstep. |
| Writing request/response translation logic in the launcher | Put format conversion in the Rust `TranslationEngine` path or the `switchyard/lib/processors/format_translate.py` processors, then let a recipe wire it. | Launchers do not own chain behavior. The chain already has a terminal `TranslationEngine`. |
| Hard-coding model lists, endpoint URLs, or shipping presets in the launcher | Endpoint discovery: call `fetch_model_ids` (`switchyard/cli/model_catalog/model_discovery.py`). Saved defaults: read from `LaunchRouteConfig` via `load_user_config` (`switchyard/cli/config/user_config.py`). Shipping pairs: ship a routing-profile YAML preset under `presets/` and document `--routing-profiles presets/foo.yaml`. | The user_config module is the single source of truth for per-user defaults; YAML is the single source of truth for shipping route bundles. Duplicating either in the launcher means the next change drifts. |
| Importing heavy packages (`openai`, `anthropic`, `uvicorn`, `fastapi`, `routellm`, factory modules) at module top-level in a launcher | Lazy-import inside the function that needs them. The cmd dispatchers in `switchyard/cli/launch_command.py` import `launch_claude` / `launch_codex` lazily for exactly this reason. | The slim-install smoke gate asserts heavy packages stay absent from a bare `uv pip install .` and that `switchyard launch claude --help` works in that environment. A top-level import in a launcher module pulled in by argparse will fail the help-regression check. |

## Testing Launcher Changes

Defer to [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md) for the broad gates (ruff, mypy, package-code suite). The launcher-specific files to add to that gate (the `test_launch_*_plan_execute.py` trio now asserts `--plan-execute` is **gone** from each launcher; `test_route_bundle.py` covers the replacement `type: plan_execute` YAML route):

```bash
uv run pytest tests/test_launch_claude.py tests/test_launch_codex.py \
  tests/test_launch_openclaw.py tests/test_launch_openclaw_deterministic.py \
  tests/test_launch_claude_plan_execute.py \
  tests/test_launch_codex_plan_execute.py \
  tests/test_launch_openclaw_plan_execute.py \
  tests/test_plan_execute_recipe.py \
  tests/test_launch_route_builder.py tests/test_user_config.py \
  tests/test_model_discovery.py tests/test_verify.py \
  tests/test_route_bundle.py -v --no-x
```

When a change touches `uv pip install .` deps or anything imported at module top of `switchyard/cli/`, run the slim-install smoke gate. The decisive assertion is that the trimmed launcher help still works on a bare install — check **all three** launchers since they each pull in their own private import graph:

```bash
for harness in claude codex openclaw; do
  /tmp/switchyard-slim-smoke/bin/switchyard launch "$harness" --help >/dev/null \
    || { echo "FAIL: launch $harness --help broken on slim install"; exit 1; }
done
```

See [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md#slim-install-smoke-gate) for the full script.

## Related Skills

- [`switchyard-lib-core`](../switchyard-lib-core/SKILL.md) — the golden pattern that `cli/` consumes. Read this before adding a new recipe, factory, or chain component; the launcher reuses whatever lands there.
- [`switchyard-codebase-exploration`](../switchyard-codebase-exploration/SKILL.md) — run the impact map before editing any CLI file so you catch every importer, test, and saved-config path the change reaches.
- [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md) — picks the smallest validation set after the edit, owns the slim-install smoke gate.
