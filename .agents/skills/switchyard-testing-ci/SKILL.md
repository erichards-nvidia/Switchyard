---
name: switchyard-testing-ci
description: Run and debug Switchyard's repository validation gates. Use when validating changes before a PR, fixing GitHub Actions or local CI failures, choosing the right pytest/ruff/mypy/SPDX/slim-install commands, or mapping Switchyard test, lint, typecheck, packaging, dependency, or optional-extra failures to fixes.
---

# Switchyard Testing and CI

Use this skill to validate Switchyard changes and turn CI failures into targeted fixes.

Switchyard's hard CI gates are defined in `.github/workflows/ci.yml` and `pyproject.toml`:

- `uv run ruff check .`
- SPDX header check for every tracked Python file
- `uv run pytest tests/ -v` on Python 3.10, 3.11, and 3.12
- slim-install smoke test: `pip install .`, import checks, heavy-package absence, then `pip install .[cli,server]` CLI import checks
- `uv run mypy switchyard` is currently a CI signal job (`continue-on-error`) but should still be run for code changes that touch types, public APIs, request/response models, factories, or backends.

## Start Here

1. Resolve the repo root and inspect the diff before running broad commands:

   ```bash
   cd "$(git rev-parse --show-toplevel)"
   git status -sb
   git diff --stat
   ```

2. Confirm the change category:

   - Python package code under `switchyard/` → run ruff, mypy, and relevant pytest first; run full pytest before PR.
   - CLI/server/config changes → also run launcher/config/status/verify tests plus CLI `--help` smoke tests.
   - Packaging/dependency/public import changes → run slim-install smoke locally.
   - Tests only → run the touched tests, then full pytest when practical.
   - Docs or `.agents/skills/` only → validate frontmatter/markdown and run `git diff --check`; ruff/pytest are optional unless code snippets or scripts changed.

3. Use `uv` commands from the repo root. Do not run live provider tests unless credentials are intentionally available.

   ```bash
   uv sync
   ```

4. If a local docs build or docs virtualenv exists, keep it out of validation. These generated artifacts are not present in a clean CI checkout and can create thousands of third-party lint failures:

   ```bash
   uv run ruff check . --exclude docs/.venv-docs --exclude docs/_build
   ```

   Prefer deleting generated docs artifacts if they are not needed: `rm -rf docs/.venv-docs docs/_build`.

## Standard Validation Commands

### Fast local loop

Run the narrowest relevant test while iterating:

```bash
uv run pytest tests/test_<area>.py -v
uv run pytest tests/test_<area>.py::test_name -v
uv run ruff check .
uv run mypy switchyard
```

The project sets `addopts = "-x"`, so pytest stops at the first failure by default. When triaging CI or looking for all failures, override it:

```bash
uv run pytest tests/ -v --no-x --maxfail=10
```

### Pre-PR package-code gate

```bash
uv run ruff check .
uv run mypy switchyard
uv run pytest tests/ -v
```

Expected behavior: integration tests under `tests/e2e/` skip when `NVIDIA_API_KEY` is absent. Do not treat those skips as failures.

### Hermetic-only test run

Use this when you need to avoid any live provider calls even if credentials exist:

```bash
uv run pytest tests/ -v -m "not integration"
```

### Integration/e2e run

Only run this when the user wants live validation and accepts upstream API calls:

```bash
NVIDIA_API_KEY=... uv run pytest tests/e2e/ -v -m integration --no-x --maxfail=10
```

`tests/e2e/conftest.py` owns the skip behavior and credentials resolution for live tests.

### Slim-install smoke test

Run this after touching `pyproject.toml`, dependency groups/extras, top-level imports, `switchyard/__init__.py`, optional server/CLI exports, or anything that might import heavyweight packages from the default install:

```bash
python -m venv /tmp/switchyard-slim-smoke
/tmp/switchyard-slim-smoke/bin/python -m pip install --upgrade "pip>=25"
/tmp/switchyard-slim-smoke/bin/python -m pip install .
/tmp/switchyard-slim-smoke/bin/python - <<'PY'
import importlib.util
import switchyard
print('import OK, version:', switchyard.__version__)
from switchyard.lib.factories.random_routing import RandomRoutingPresets
print('preset import OK:', sorted(RandomRoutingPresets.RECIPES))
forbidden = [
    'torch', 'transformers', 'huggingface_hub', 'routellm', 'litellm',
    'datasets', 'tokenizers', 'safetensors', 'pyarrow', 'agents', 'mcp', 'docx',
]
extras = [m for m in forbidden if importlib.util.find_spec(m) is not None]
if extras:
    raise SystemExit(f'FAIL: heavy packages pulled into slim install: {extras}')
print('OK: heavy packages absent')
PY
/tmp/switchyard-slim-smoke/bin/python -m pip install -q ".[cli,server]"
/tmp/switchyard-slim-smoke/bin/switchyard launch claude --help >/dev/null
/tmp/switchyard-slim-smoke/bin/switchyard passthrough --help >/dev/null
```

Delete `/tmp/switchyard-slim-smoke` after inspection if needed.

### Skill/docs-only validation

For `.agents/skills/` changes, validate the skill shape and whitespace:

```bash
python - <<'PY'
from pathlib import Path
for p in Path('.agents/skills').glob('*/SKILL.md'):
    text = p.read_text(encoding='utf-8')
    assert text.startswith('---\n'), f'{p}: missing frontmatter start'
    end = text.find('\n---\n', 4)
    assert end != -1, f'{p}: missing frontmatter end'
    fm = text[4:end]
    assert '\nname:' in '\n' + fm, f'{p}: missing name'
    assert '\ndescription:' in '\n' + fm, f'{p}: missing description'
print('OK: skill frontmatter present')
PY
git diff --check
```

## Failure Map

### Ruff failures

Typical causes: import ordering, unused imports, Python-version modernization (`UP`), bugbear (`B`), comprehensions (`C4`), or simple `E/F/W` errors.

If failures are under `docs/.venv-docs/`, `docs/_build/`, `site/_build/`, or another generated tree, do not fix vendored/generated files. Remove the generated artifact or exclude it for the local run; a clean CI checkout should not contain it.

Fix loop:

```bash
uv run ruff check --fix .
uv run ruff check .
```

Inspect autofixes before committing. Do not accept unrelated mass formatting.

### SPDX header failures

CI requires this exact two-line header in every Python file, after an optional shebang:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

Fix with the repo hook:

```bash
python .hooks/add_spdx_headers.py path/to/file.py
# or, for a broad cleanup:
python .hooks/add_spdx_headers.py
```

Re-run `uv run ruff check .` after adding headers because imports may shift.

### Pytest failures

First classify the failure:

- `ModuleNotFoundError` for optional packages (`routellm`, `torch`, `fastapi`, `prompt_toolkit`) → a default import probably pulled optional extras too early. Move imports behind the feature path, use lazy `__getattr__`, or ensure the test installs the right extra.
- Network call in a unit test → mock with `respx`, `httpx.ASGITransport`, or a fake backend. Default tests should not require API keys.
- Integration skip unexpectedly became failure → inspect `tests/e2e/conftest.py` and credentials. Live tests should skip cleanly when `NVIDIA_API_KEY` is absent.
- Streaming assertion failure → inspect `switchyard/lib/chat_response/streaming_response_accumulator.py`, endpoint SSE helpers, and translation-stream tests before changing response shapes.
- Translation mismatch → run the focused translation tests before editing broad request/response plumbing:

  ```bash
  uv run pytest tests/test_anthropic_openai_translation.py tests/test_responses_openai_translation.py tests/test_translation_engine_chaos.py -v --no-x
  ```

- CLI/config regression → run the focused launcher/config/model tests:

  ```bash
  uv run pytest tests/test_launch_claude.py tests/test_launch_codex.py tests/test_launch_route_builder.py tests/test_user_config.py tests/test_model_discovery.py tests/test_verify.py -v --no-x
  ```

- Routing/stats regression → run random-routing and RouteLLM tests separately to avoid conflating light random-routing logic with optional GPU/RouteLLM paths:

  ```bash
  uv run pytest tests/test_random_routing_config.py tests/test_random_routing_llm_backend.py tests/test_random_routing_presets.py tests/test_random_routing_recipe.py -v --no-x
  uv run pytest tests/test_routellm_config.py tests/test_routellm_factory.py tests/test_routellm_llm_backend.py tests/test_routellm_request_processor.py tests/test_routellm_resource_cache_integration.py -v --no-x
  ```

### Mypy failures

Mypy runs strict on `switchyard/` and ignores tests. Common fixes:

- Prefer concrete `ChatRequest` / `ChatResponse` subclasses after `isinstance` narrowing.
- Keep public config models typed with Pydantic-compatible annotations.
- Use `TYPE_CHECKING` imports for circular or optional types.
- Keep optional extras out of top-level imports; use narrow local imports where the extra is required.
- If a function returns translated wire data, use the aliases in `switchyard/lib/roles.py` rather than broad `Any`.

Do not silence errors with broad `# type: ignore` unless the incompatibility is external and localized. Include the error code if a targeted ignore is truly needed.

### Slim-install failures

The default install must stay small. CI fails if the default wheel imports heavyweight packages:

- `torch`, `transformers`, `huggingface_hub`, `routellm`, `litellm`, `datasets`, `tokenizers`, `safetensors`, `pyarrow`, `agents`, `mcp`, `docx`

Fixes:

- Keep heavyweight packages in optional extras or dev dependency groups, not `[project.dependencies]`.
- Avoid importing optional modules from `switchyard/__init__.py`, package `__init__.py` files, or always-loaded factory modules.
- Use lazy optional imports and clear runtime errors for missing extras.
- Preserve the lazy server exports in `switchyard/__init__.py` for FastAPI-dependent objects.
- Re-run the slim-install smoke test after changing imports or dependencies.

### Dependency and lockfile failures

Before editing dependencies, check `AGENTS.md`: dependency changes require explicit user intent. If dependencies change:

```bash
uv lock
uv sync
uv run pytest tests/ -v
```

Keep dev tools in `[dependency-groups].dev`. Do not move pytest, ruff, mypy, docs/reporting, or benchmark-only packages into default dependencies.

### CLI stale-name failures

This repo was renamed from `nemo-switchyard` to `switchyard`. If stale-name tests fail:

- Use `switchyard` for the package, console command, docs, and public examples.
- Do not reintroduce `nemo_switchyard` imports in source or docs unless the test explicitly permits legacy context.
- Check `tests/test_cli_stale_names.py`, `tests/test_no_stale_module_paths.py`, and `tests/test_version_package_name.py`.

## Repository Anchors

Use these files to understand or fix validation failures:

- CI: `.github/workflows/ci.yml`
- Tool config: `pyproject.toml`
- Pre-commit hooks: `.pre-commit-config.yaml`
- SPDX updater: `.hooks/add_spdx_headers.py`
- Public exports and lazy optional imports: `switchyard/__init__.py`
- Chain role types: `switchyard/lib/roles.py`
- Recipes/factory assembly: `switchyard/lib/recipes.py`, `switchyard/lib/factories/`
- Translation engines: `switchyard/lib/translation/`
- CLI parser: `switchyard/cli/switchyard_cli.py`
- Server app/verify: `switchyard/server/`
- Live integration behavior: `tests/e2e/conftest.py`

## Stop and Ask Before

- Adding, removing, or moving default dependencies.
- Renaming/removing public API exports from `switchyard/__init__.__all__`.
- Changing the four-role chain shape or ABC methods in `switchyard/lib/roles.py`.
- Adding new HTTP endpoints.
- Making live API calls if the task can be validated hermetically.

## PR Validation Summary

When reporting validation, include exactly what ran and whether live calls were involved:

```markdown
Validation:
- `uv run ruff check .` — pass
- `uv run mypy switchyard` — pass / not run (docs-only change)
- `uv run pytest tests/ -v` — pass / not run (docs-only change)
- Slim install smoke — pass / not run (no packaging/import changes)
- Live provider tests — not run
```
