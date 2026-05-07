---
name: switchyard-codebase-exploration
description: Dynamic read-before-edit workflow for the Switchyard repository. Use this skill whenever modifying, debugging, reviewing, or planning Switchyard work, even if the user only mentions a symptom, test failure, CLI flag, endpoint, model route, or file path. It builds a fresh impact map with scripts/codebase_map.py for four-role chain components, CLI/server ingress, FastAPI endpoints, factories, recipes, translation, routing backends, stats/intake, public exports, optional dependencies, tests, and CI traps so agents do not edit from stale static memory.
---

# Switchyard Codebase Exploration

## Operating Rule

Read the current checkout before editing. Do not rely on a memorized architecture map: branch state,
factory wiring, exports, tests, and optional dependency boundaries move often.

Before making a code change, be able to name:

- the client ingress path: CLI, FastAPI endpoint, Python API, or factory host
- the chain slot touched: `RequestProcessor`, `LLMBackend`, `ResponseProcessor`, `ResponseTranslator`, or wiring only
- the wire formats involved: OpenAI Chat, Anthropic Messages, OpenAI Responses, streaming/non-streaming
- the factory/recipe/export path that exposes the behavior
- the focused tests and the broad validation gate to run

## Dynamic Map First

From the repo root, run the helper every time the branch, diff, or task changes:

```bash
python .agents/skills/switchyard-codebase-exploration/scripts/codebase_map.py --changed \
  | tee /tmp/switchyard-codebase-map.md
```

If there is no diff yet, pass likely owners explicitly:

```bash
python .agents/skills/switchyard-codebase-exploration/scripts/codebase_map.py \
  --path switchyard/lib/recipes.py \
  --path switchyard/cli/switchyard_cli.py \
  --symbol SwitchyardRecipes \
  --limit 20
```

Use JSON when scripting impact checks:

```bash
python .agents/skills/switchyard-codebase-exploration/scripts/codebase_map.py \
  --changed --format json > /tmp/switchyard-codebase-map.json
```

The script scans all `switchyard/`, `tests/`, and `examples/` Python files, classifies code areas, lists role and
factory implementations, and reports importers/symbol users/likely tests for focused paths. It
ignores generated docs build artifacts so local dirty workspaces do not dominate the map.


## Examples

Input: `fix the --preset help regression in launch claude`
Output: Run the map with `--symbol RandomRoutingPresets` and CLI launcher paths, then inspect CLI
parser, launcher wiring, slim-smoke command, and launch/verify tests before editing.

Input: `this responses streaming test is failing`
Output: Map the touched test or `ResponsesApiStreamingChatResponse`, then read response types,
translation engine, SSE helpers, endpoint code, and focused streaming tests before changing shapes.

## Decompose the Exploration

Use these packets independently, then merge the findings into one edit plan.

### 1. Scope Packet

```bash
git status -sb
git diff --stat
python .agents/skills/switchyard-codebase-exploration/scripts/codebase_map.py --changed
```

Classify the task as one or more of:

- chain-core: `roles.py`, `switchyard.py`, request/response pipelines, `ProxyContext`
- wire-types/translation: `chat_request/`, `chat_response/`, `translation/`, `translators/`
- backend/routing: `backends/`, route processors, health polling, tier config
- factory/recipe: `factories/`, `registry.py`, `middleware_bundle.py`, `recipes.py`
- ingress: `cli/`, `server/`, `lib/endpoints/`
- observability/state: stats, live stats, intake, metadata, resource cache, cost estimator
- public/package: `switchyard/__init__.py`, `pyproject.toml`, optional extras, entry points
- tests/docs/skills: `tests/`, `.agents/skills/`, docs, CI-only validation

### 2. Runtime Path Packet

Trace the request end-to-end for the affected surface. Prefer `rg` over guessing:

```bash
rg -n "<class-or-function>|<route>|<flag>|<config-field>" switchyard tests docs AGENTS.md
rg -n "SwitchyardRecipes|MiddlewareBundle|build_switchyard_app|app.state.switchyard" switchyard tests
```

Read the nearest owner files plus their call sites. For runtime behavior, include at least one
upstream entry point and one downstream test.

### 3. Role Contract Packet

When touching any chain component, reread:

- `switchyard/lib/roles.py`
- `switchyard/lib/switchyard.py`
- `switchyard/lib/request_pipeline.py`
- `switchyard/lib/response_pipeline.py`
- `switchyard/lib/proxy_context.py`

Keep the shape fixed: `RequestProcessor* → LLMBackend → ResponseProcessor* → ResponseTranslator`.
All role methods are async. Use `ctx.metadata` for cross-component state.

### 4. Wiring Packet

For behavior exposed outside a unit test, inspect each applicable wiring layer:

- public API: `switchyard/__init__.py` and `__all__`
- recipes: `switchyard/lib/recipes.py`
- factories: `switchyard/lib/factories/*/factory.py`
- registry bundle: `switchyard/lib/registry.py`, `switchyard/lib/middleware_bundle.py`
- server: `switchyard/server/switchyard_app.py`, `switchyard/server/server_util.py`
- endpoints: `switchyard/lib/endpoints/*.py`
- CLI: `switchyard/cli/switchyard_cli.py`, `switchyard/cli/launch_command.py`, launcher/config modules
- packaging: `pyproject.toml` extras and `project.scripts`

Do not add a class without checking whether it needs an import/export, factory registration,
recipe argument, CLI flag, endpoint mount, or test fixture update.

### 5. Test Packet

Use the dynamic map's likely tests, then search by symbol to catch indirect coverage:

```bash
python .agents/skills/switchyard-codebase-exploration/scripts/codebase_map.py --path <touched-file>
rg -n "<symbol>|<module-stem>" tests switchyard
```

Run focused tests first. Use hermetic broad tests by default:

```bash
uv run pytest tests/test_<area>.py -v --no-x
uv run pytest tests/ -v -m "not integration"
```

Run live `tests/e2e/` only when the user explicitly wants provider calls and credentials are
intentionally available.

## Path-Specific Read Rings

Use these rings as starting points, not replacements for dynamic search.

- CLI launch/config: `switchyard/cli/switchyard_cli.py`, `launch_command.py`, `launchers/*`,
  `config/user_config.py`, `server/server_util.py`, plus `tests/test_launch_*`,
  `tests/test_user_config.py`, `tests/test_model_discovery.py`.
- FastAPI endpoints/server: `server/switchyard_app.py`, `lib/endpoints/*`, request/response
  types, translators, `tests/test_switchyard_app_factory.py`, `tests/test_endpoint_state_contract.py`,
  endpoint-specific tests.
- Translation: `lib/translation/request_engine.py`, `response_engine.py`, provider conversion
  modules, `lib/translators/default_response_translator.py`, translation chaos tests.
- Routing/backends: `backend_tier.py`, `backend_format_resolver.py`, concrete backend,
  `multi_llm_backend.py`, stats wrapper, processor/factory for that router, routing tests.
- Factories/recipes: factory config model, part-builders, `MiddlewareBundle`, registry tests,
  recipe tests, public exports.
- Stats/intake: request processor, response processor, accumulator/live collector/client, stats
  endpoint, intake factory, metadata tests.
- Skills/docs-only: parse frontmatter/YAML, run `git diff --check`, check SPDX on Python helper
  scripts, and remember `.agents` is gitignored so use `git add -f` when publishing.

## Common Traps

- `switchyard` is the package and CLI name; do not reintroduce `nemo_switchyard` imports or docs.
- Do not change role ABCs, chain shape, public API exports, HTTP endpoints, or dependencies without
  explicit user intent.
- Keep optional heavy/server/CLI/intake dependencies out of top-level imports and default install
  paths. Lazy imports in factories and `switchyard/__init__.__getattr__` are deliberate.
- Backends should declare `supported_request_types` and normalize with the translation engine rather
  than assuming OpenAI Chat input.
- Endpoints read `request.app.state.switchyard`; it may be a `Switchyard` or `MiddlewareRegistry`.
- Random routing uses `strong_probability` (`rng.random() < strong_probability`); do not revive the
  old inverted threshold semantics.
- Stats paths often require a shared `StatsAccumulator` across request/response processors and
  `StatsLLMBackend`.
- Pytest has `addopts = "-x"`; use `--no-x` when triaging all failures.
- Generated docs artifacts and local virtualenvs are not CI inputs; remove them or keep them out of
  local validation.

## Edit Plan Output

Before editing, write a compact internal plan with:

```text
Change: <one sentence>
Ingress: <CLI/server/Python/factory>
Chain slots: <roles touched>
Files to read: <source + tests>
Files to edit: <minimal set>
Validation: <focused tests + broad gate>
Risk: <optional deps/live calls/public API/streaming/stats>
```

After editing, report exactly what ran and whether live provider calls were involved. For full CI
selection and failure triage, use the repository's `switchyard-testing-ci` skill if available.
