# Python Package Publication

How `nemo-switchyard` gets built into a wheel and published to NVIDIA's internal PyPI registries, what triggers it, and how downstream users install the result.

The whole pipeline is tag-driven: bump the version, push a tag, CI does the rest. There is no manual `twine` step in the normal flow.

---

## Pipeline overview

`.gitlab-ci.yml` defines four stages:

```
lint  →  test  →  build  →  publish
```

The publish work is owned by the [nemo-artifact](https://gitlab-master.nvidia.com/dl/ai-services/gitlab-components/nemo-artifact) GitLab component family. Two components are wired in:

- `nemo-artifact/build-docker@5.3.2` — builds the `nemo-switchyard` Docker image (job prefix `switchyard`, output `${CI_REGISTRY_IMAGE}/nemo-switchyard`).
- `nemo-artifact/python-publish@7.1` — builds the Python wheel and uploads it to the configured PyPI destinations.

Component reference docs:
`https://gitlab-master.nvidia.com/dl/ai-services/gitlab-components/nemo-artifact/-/blob/main/templates/python-publish/docs.md`

### What runs when

| Event | `lint` | `test` | `slim-install-smoke` | `switchyard:docker` | `switchyard:publish` |
|-------|--------|--------|----------------------|---------------------|----------------------|
| Open MR | yes | yes | yes | only on relevant file changes | no |
| Push to `main` | yes | yes | yes | yes | no |
| Push tag (`vX.Y.Z`) | yes | yes | yes | yes | **yes** |

`lint` and `test` are marked `allow_failure: true` — they are progress signals, not release gates, so a tag push will still publish even if they go red. The `slim-install-smoke` job is a hard regression guard for the default install: it asserts `pip install .` does not drag in `torch`, `transformers`, `routellm`, `litellm`, `openai-agents`, etc., and that `nemo-switchyard launch claude --help` works without them.

`switchyard:publish` `needs: [switchyard:docker, lint, test]`, so the wheel publish runs only after the Docker image build and the test/lint stages have completed.

### Publish destinations

The `python-publish` component fans the wheel out to two registries:

| Destination | URL | Auth |
|-------------|-----|------|
| GitLab project package registry (project ID `223051`) | `https://gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi` | `CI_JOB_TOKEN` (component default) |
| nv-shared Artifactory | `https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local` | `$ARTIFACTORY_USERNAME` / `$ARTIFACTORY_PASSWORD` (Vault, see `pypi_dests` in `.gitlab-ci.yml`) |

The Vault-backed credentials are only available on the `nemollm-common` runner pool, which the `python-publish` component selects automatically.

---

## How to publish a release

There are exactly four steps. Do them in order.

### 1. Bump the version

Update both files — they must agree, and the `slim-install-smoke` job reads `nemo_switchyard.__version__`:

- `pyproject.toml`:
  ```toml
  [project]
  version = "X.Y.Z"
  ```
- `nemo_switchyard/__init__.py`:
  ```python
  __version__ = "X.Y.Z"
  ```

For pre-release builds use PEP 440 dev/rc suffixes (e.g. `0.3.0.dev1`, `0.3.0rc1`). Do not reuse a version that has already been published — the registries reject duplicate uploads.

### 2. Run the local pre-flight

```bash
uv sync --extra dev
uv run ruff check .                                       # must be zero
uv run pytest tests/ -v --ignore=tests/offline_production_tests
uv build                                                  # sanity build into dist/
```

`uv run ruff check .` is the pre-commit gate — CI runs the same command and fails noisily.

### 3. Commit and push the bump

```bash
git add pyproject.toml nemo_switchyard/__init__.py
git commit -m "chore: bump version to X.Y.Z"
git push
```

Wait for the `main` pipeline to go green (or at least for the `slim-install-smoke` and `switchyard:docker` jobs to pass — those are the non-`allow_failure` jobs).

### 4. Tag and push

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

The tag push fires a new pipeline that includes `switchyard:publish`. Watch it at:

```
https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard/-/pipelines
```

When `switchyard:publish` finishes green, the wheel is live in both registries.

### Verifying the publish

GitLab project registry (browser):
`https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard/-/packages`

Artifactory (browser):
`https://urm.nvidia.com/ui/repos/tree/General/nv-shared-pypi-local/nemo-switchyard`

Or from a terminal (against the public-facing index):
```bash
pip index versions nemo-switchyard \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

---

## Tag and version conventions

- Tag format is `vX.Y.Z` (the leading `v` is what the workflow rules match on via `$CI_COMMIT_TAG`).
- The version inside `pyproject.toml` is the bare PEP 440 string (`X.Y.Z`, no `v`).
- Pre-releases follow PEP 440: `X.Y.Z.devN`, `X.Y.ZrcN`, `X.Y.ZaN`, `X.Y.ZbN`. Tag them the same way (`v0.3.0.dev1`).
- Once a version has been published, **do not re-tag it** — bump the version instead. Both registries reject duplicate uploads, and silently re-tagging an existing version desynchronises the source from what users have installed.

---

## When CI is not the right path

You should almost always publish via tag. Manual `twine` uploads are reserved for the case where CI itself is broken and a release cannot wait. Even then, prefer to fix CI.

If you absolutely need to publish manually:

```bash
rm -rf dist/
uv build
python -m twine upload \
  --repository-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local \
  --username "$ARTIFACTORY_USERNAME" \
  --password "$ARTIFACTORY_PASSWORD" \
  dist/*
```

For the GitLab project registry, swap in `https://gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi` with a personal access token that has the `api` scope.

A manual upload skips the `slim-install-smoke` regression guard, so verify by hand that `pip install nemo-switchyard==X.Y.Z` in a clean venv does not pull in `torch`, `routellm`, etc. before announcing the release.

---

## Installing the published package

Once a release tag has shipped, downstream users install with plain `pip`. The package name on the registry is `nemo-switchyard` (importable as `nemo_switchyard`).

### From nv-shared Artifactory (recommended)

This is the registry most NVIDIA developers already have credentials for, and it carries the same wheels as the GitLab registry.

One-shot install:

```bash
pip install nemo-switchyard \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

Pin a specific version:

```bash
pip install nemo-switchyard==0.3.0 \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

Persist the index in `~/.config/pip/pip.conf` so plain `pip install nemo-switchyard` works:

```ini
[global]
extra-index-url = https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

### From the GitLab project registry

```bash
pip install nemo-switchyard \
  --index-url https://<USER>:<TOKEN>@gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi/simple \
  --extra-index-url https://pypi.org/simple
```

Generate `<TOKEN>` at `https://gitlab-master.nvidia.com/-/user_settings/personal_access_tokens` with `read_api` scope (or `api` for write access).

### Optional extras

The default install is intentionally slim (no `torch`, no `routellm`, no `openai-agents`). Heavier feature sets live behind extras:

```bash
pip install "nemo-switchyard[gpu]" \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
# extras: gpu | agents | v1 | benchmark | langgraph | dev
```

Use `pip>=25` — older `pip` versions mis-parse the wheel's `METADATA` file (`InvalidVersion: 'gpu'`). The `slim-install-smoke` CI job pins to `pip>=25` for the same reason.

### Verifying the install

```bash
python -c "import nemo_switchyard; print(nemo_switchyard.__version__)"
nemo-switchyard passthrough --help
nemo-switchyard launch claude --help
```

---

## Quick reference

| Item | Value |
|------|-------|
| Package name | `nemo-switchyard` |
| Import name | `nemo_switchyard` |
| GitLab project | `aire/agents/nemo-switchyard` (ID `223051`) |
| GitLab PyPI URL | `https://gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi` |
| nv-shared Artifactory URL | `https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local` |
| Publish trigger | git tag `vX.Y.Z` pushed to the repo |
| Publish component | `nemo-artifact/python-publish@7.1` |
| Publish job | `switchyard:publish` |
| Required runner | `nemollm-common` (Vault credentials) |
| Version files | `pyproject.toml` and `nemo_switchyard/__init__.py` (must agree) |
| Pipelines page | `https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard/-/pipelines` |
