---
name: switchyard-coding-agent-launchers
description: Use when editing `switchyard launch claude` / `switchyard launch codex` or anything under `switchyard/cli/launchers/`, `switchyard/cli/launch_command.py`, `switchyard/cli/routing/`, `switchyard/cli/model_catalog/`, or `switchyard/cli/config/user_config.py`. Triggers on "modify the claude launcher", "wire codex to a new model", "add a preset", "add a CLI flag for routing", "fix --preset help", "saved user defaults", or "first-run configure".
---

# Switchyard Coding-Agent Launchers

## Overview

CLI launchers are **thin shells over `SwitchyardRecipes`**. They translate user intent — `--preset`, `--model`, `--routing`, `--weak-model`, saved defaults from `~/.config/switchyard/`, env vars, `secrets.json` — into one of three recipe calls (`passthrough_recipe`, `llm_target_recipe`, `random_routing_recipe`), bind the resulting `Switchyard` to a FastAPI app via `build_switchyard_app`, then spawn `claude` / `codex` against that app and supervise it. Chain assembly, stats wiring, new routing backends, new translators, and endpoint URLs all live under `switchyard/lib/` — see [Anti-Patterns](#anti-patterns) for what cli/ does not own.

Pair with [`switchyard-codebase-exploration`](../switchyard-codebase-exploration/SKILL.md) before editing and [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md) after.

## Quick Reference

| You need to… | Command / file pointer |
|---|---|
| Launch claude with a preset | `switchyard launch claude --preset opus_kimi --strong-probability 0.5` |
| Launch claude with a custom model | `switchyard launch claude --model nvidia/moonshotai/kimi-k2.5` |
| Launch codex (single model) | `switchyard launch codex --model nvidia/moonshotai/kimi-k2.5` |
| Launch codex random routing | `switchyard launch codex --routing random --weak-model <id> --strong-probability 0.5` |
| Add a new shipping preset | Edit `switchyard/lib/factories/random_routing/random_routing_presets.py` — append the id to `RECIPES` and add a `@staticmethod` factory; leave the CLI alone |
| Add a new CLI flag that affects routing | Thread it through `switchyard/cli/launch_command.py` → `LaunchRouteConfig` in `switchyard/cli/config/user_config.py` → `switchyard/cli/routing/route_builder.py`; the launcher stays recipe-bound |
| Modify the codex launcher | Edit `switchyard/cli/launchers/codex_cli_launcher.py` — keep chain assembly inside `_build_switchyard` / `build_random_routing_switchyard`, both of which delegate to `SwitchyardRecipes` |
| Look up which model goes where | Read `switchyard/cli/model_catalog/model_discovery.py` (`fetch_model_ids`) and `switchyard/cli/launchers/model_routing.py` (`build_passthrough_registry`) |
| Inspect saved defaults | Run `switchyard status` (reads `switchyard/cli/config/user_config.py`) |
| Check slim-install `--preset` help regression | Run `switchyard launch claude --help 2>&1 \| grep -q -- '--preset'` — see [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md#slim-install-smoke-gate) |
| Dry-run a launch (no proxy spawn) | Run `switchyard launch claude --dry-run --preset opus_kimi` |

## The Launcher Pattern

### `switchyard launch claude` end-to-end

1. **CLI parse.** `switchyard/cli/switchyard_cli.py:1148` defines `launch claude`'s argparse subparser, declares `--model` / `--preset` / `--routing` / `--weak-model` / `--strong-probability` / `--dry-run`, then dispatches to `_cmd_launch_claude` (`switchyard/cli/switchyard_cli.py:235`). Mutual-exclusion checks (`--model` vs `--preset`) live in `switchyard/cli/launch_command.py:339`, not in argparse, so the error can quote the user's flag combo.
2. **Bootstrap defaults.** `maybe_bootstrap_launch_config` (`switchyard/cli/launch_command.py:143`) consults `load_user_config()` / `load_user_credentials()` from `switchyard/cli/config/user_config.py`. If anything is missing it shells into `cmd_configure` for first-run setup.
3. **Resolve route.** `route_from_launch_args` (`switchyard/cli/launch_command.py:215`) merges one-off flags onto the persisted `LaunchRouteConfig`. Connectivity per tier comes from `resolve_route_tier_connectivity` (`switchyard/cli/launch_command.py:274`).
4. **Preset path.** When `--preset` is set, `RandomRoutingPresets.get(args.preset)` (`switchyard/lib/factories/random_routing/random_routing_presets.py:161`) returns the factory, called with `api_key` / `base_url` / `strong_probability` only — the preset locks model identities and backend formats. The resulting `RandomRoutingConfig` flows into `launch_claude_random_routing` (`switchyard/cli/launchers/claude_code_launcher.py:470`).
5. **Recipe call.** `build_random_routing_switchyard` (`switchyard/cli/launchers/model_routing.py:61`) delegates straight to `SwitchyardRecipes.random_routing_recipe`. The single-tier path uses `_build_claude_switchyard` (`switchyard/cli/launchers/claude_code_launcher.py:133`) which calls `SwitchyardRecipes.llm_target_recipe`. There is no other chain-assembly site in the launcher.
6. **Model registry.** `build_random_routing_registry` (`switchyard/cli/launchers/model_routing.py:226`) hydrates the strong/weak tiers, hits each tier's `GET /v1/models` via `fetch_model_ids` (`switchyard/cli/model_catalog/model_discovery.py`), and layers the random virtual model on top so Claude Code's `/model` picker can override the policy.
7. **App build + uvicorn handoff.** `_run_claude_with_switchyard` (`switchyard/cli/launchers/claude_code_launcher.py:303`) calls `spawn_proxy_thread` (`switchyard/cli/launchers/launcher_runtime.py`), which under the hood wraps `build_switchyard_app` (`switchyard/server/switchyard_app.py:36`) and runs uvicorn in a daemon thread. After `_wait_ready`, the supervisor injects `ANTHROPIC_BASE_URL` / `ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_MODEL` / custom-model env vars (see `_claude_env`, `switchyard/cli/launchers/claude_code_launcher.py:173`) and spawns `claude` either inside `ShellTUI` or a plain subprocess.

### `switchyard launch codex` — diffs only

`switchyard/cli/launchers/codex_cli_launcher.py` mirrors the claude path with three structural differences:

- Codex talks `POST /v1/responses`, so the single-tier chain pins `BackendFormat.OPENAI` instead of `AUTO` (`switchyard/cli/launchers/codex_cli_launcher.py:150`) — no native-Anthropic probe.
- Codex's `openai` provider ignores `OPENAI_BASE_URL`. The launcher injects a transient `switchyard` provider via repeated `-c` flags (`switchyard/cli/launchers/codex_cli_launcher.py:346`) rather than env vars; `~/.codex/config.toml` is never touched.
- The `/model` picker in Codex is populated by a temporary JSON catalog file (`_write_codex_model_catalog`, `switchyard/cli/launchers/codex_cli_launcher.py:273`) cloned from `codex debug models --bundled`, not by env vars.

Both launchers route through `SwitchyardRecipes` — every chain decision lives there or in the random-routing factory.

## Anti-Patterns

| Anti-pattern | What to do instead | Why |
|---|---|---|
| Building `Switchyard(request_processors=…, backend=…, response_processors=…, translator=…)` inline in a launcher | Call `SwitchyardRecipes.llm_target_recipe` (`switchyard/lib/recipes.py:157`) for one target, `random_routing_recipe` (`switchyard/lib/recipes.py:263`) for two targets, or `passthrough_recipe` (`switchyard/lib/recipes.py:101`) for the unconfigured default. | Recipes are the **only** sanctioned chain-assembly site. Hand-rolling skips factory-managed wiring (stats accumulator sharing, intake processor ordering, pre-routing slots) and silently desyncs from the server CLI's behavior. |
| Writing a new stats collector or hand-wiring `StatsRequestProcessor` / `StatsResponseProcessor` / `StatsLlmBackend` in the launcher | Pass a `StatsAccumulator` into the recipe call (`enable_stats=True`, `stats_accumulator=stats`). The plumbing already lives in `switchyard/lib/backends/stats_llm_backend.py`, `switchyard/lib/processors/stats_request_processor.py`, and `switchyard/lib/processors/stats_response_processor_accumulator.py`. | A second stats path double-counts tokens in `/v1/routing/stats` and breaks `LiveStatsFooter`'s tier breakdown (`switchyard/cli/launchers/live_stats_footer.py`). |
| Implementing a new routing backend inside `switchyard/cli/launchers/` | Add it under `switchyard/lib/backends/` or `crates/switchyard-components/src/backends/` and expose it through a factory under `switchyard/lib/factories/` (sibling of `switchyard/lib/factories/random_routing/factory.py:1`), then surface a recipe on `SwitchyardRecipes`. | Backends in `cli/` are invisible to the standalone `switchyard random-routing` and `switchyard passthrough` server commands, the embedded-Python users, and the slim-install smoke gate. Keeping them in `lib/` / Rust components keeps the CLI and the server in lockstep. |
| Writing request/response translation logic in the launcher | Put format conversion in the Rust `TranslationEngine` path or the `switchyard/lib/processors/format_translate.py` processors, then let a recipe wire it. | Launchers do not own chain behavior. The chain already has a terminal `TranslationEngine`, and IGW-style processor translation exists for hosts that own the backend. |
| Hard-coding model lists, endpoint URLs, or preset-specific model/backend choices in the launcher | Endpoint discovery: call `fetch_model_ids` (`switchyard/cli/model_catalog/model_discovery.py`). Saved defaults: read from `LaunchRouteConfig` via `load_user_config` (`switchyard/cli/config/user_config.py`). New shipping pair: add a preset to `switchyard/lib/factories/random_routing/random_routing_presets.py:150`. | The preset module is the single source of truth for shipping model pairs and backend formats; the user_config module is the single source of truth for per-user defaults. Duplicating either in the launcher means the next pair or URL change has to be made twice and will drift. |
| Adding a route translator or routing backend without surfacing it through `SwitchyardRecipes` | Add a static factory on `SwitchyardRecipes` in `switchyard/lib/recipes.py:79` and route the launcher through that, mirroring `random_routing_recipe`. | Without a recipe entry the new chain has no Python-API surface, no `switchyard <subcommand>` parity, no slim-install smoke coverage, and no migration path for embedded users. |
| Importing heavy packages (`openai`, `anthropic`, `uvicorn`, `fastapi`, `routellm`, factory modules) at module top-level in a launcher | Lazy-import inside the function that needs them. The cmd dispatchers in `switchyard/cli/launch_command.py:339` import `launch_claude` / `launch_claude_random_routing` lazily for exactly this reason; mirror the pattern. | The slim-install smoke gate (`switchyard-testing-ci` SKILL, "Slim-install smoke gate") asserts heavy packages stay absent from a bare `uv pip install .` and that `switchyard launch claude --help` works in that environment. A top-level import in a launcher module pulled in by argparse will fail the help-regression check. |
| Wiring `--preset` resolution against a hand-maintained dict of preset names | Use `RandomRoutingPresets.get` (`switchyard/lib/factories/random_routing/random_routing_presets.py:161`) and `RandomRoutingPresets.RECIPES` for the argparse `choices=` list (already done at `switchyard/cli/switchyard_cli.py:1187`). | The class is the registry; a parallel CLI dict will desync the moment a new preset lands. |

## Testing Launcher Changes

Defer to [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md) for the broad gates (ruff, mypy, package-code suite). The launcher-specific files to add to that gate:

```bash
uv run pytest tests/test_launch_claude.py tests/test_launch_codex.py \
  tests/test_launch_route_builder.py tests/test_user_config.py \
  tests/test_model_discovery.py tests/test_verify.py \
  tests/test_random_routing_presets.py -v --no-x
```

When a change touches `uv pip install .` deps or anything imported at module top of `switchyard/cli/`, run the slim-install smoke gate. The decisive line is the `--preset` help regression assertion:

```bash
/tmp/switchyard-slim-smoke/bin/switchyard launch claude --help 2>&1 \
  | grep -q -- '--preset' || { echo 'FAIL: --preset flag missing from help'; exit 1; }
```

See [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md#slim-install-smoke-gate) for the full script.

## Related Skills

- [`switchyard-lib-core`](../switchyard-lib-core/SKILL.md) — the golden pattern that `cli/` consumes. Read this before adding a new recipe, factory, or chain component; the launcher reuses whatever lands there.
- [`switchyard-codebase-exploration`](../switchyard-codebase-exploration/SKILL.md) — run the impact map before editing any CLI file so you catch every importer, test, and saved-config path the change reaches.
- [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md) — picks the smallest validation set after the edit, owns the slim-install smoke gate and the `--preset` help regression check.
