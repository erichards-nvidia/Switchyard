---
name: publish-package
description: Build and publish the nemo-switchyard Python package (wheel) to NVIDIA's internal PyPI registries. Use this skill when asked to publish, release, build the wheel, upload the package, or push to PyPI.
---

# Publish nemo-switchyard Package

Build the Python wheel and publish to NVIDIA's internal PyPI registries (project GitLab PyPI + nv-shared Artifactory).

## Overview

There are two publish paths:

1. **CI/CD (preferred)** — push a git tag, CI handles everything automatically
2. **Manual** — build locally and upload with twine (for dev/test releases)

---

## Path 1: CI/CD Publish (preferred for releases)

The `.gitlab-ci.yml` uses the `nemo-artifact` GitLab component which publishes on git tags.

### Steps

1. **Update version** in `pyproject.toml`:
   ```python
   version = "X.Y.Z"
   ```

2. **Also update** `nemo_switchyard/__init__.py`:
   ```python
   __version__ = "X.Y.Z"
   ```

3. **Commit and push** the version bump:
   ```bash
   git add pyproject.toml nemo_switchyard/__init__.py
   git commit -m "chore: bump version to X.Y.Z"
   git push
   ```

4. **Tag and push** (this triggers the publish pipeline):
   ```bash
   git tag vX.Y.Z
   git push --tags
   ```

5. **Verify** the pipeline ran successfully:
   ```
   https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard/-/pipelines
   ```

### What CI does

The `nemo-artifact` component (`python-publish@7.1`) automatically:
- Builds the wheel with `python -m build`
- Publishes to **GitLab PyPI** (project 223051) using `CI_JOB_TOKEN`
- Publishes to **nv-shared Artifactory** (`https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local`) using Vault-managed credentials

### CI trigger rules

| Event | lint | test | publish |
|-------|------|------|---------|
| Push / MR | yes | yes | no |
| Git tag (e.g. `v0.1.0`) | yes | yes | **yes** |

### CI requirements

- Publish jobs run on `nemollm-common` runners (for Vault access to Artifactory credentials)
- Ref docs: `https://gitlab-master.nvidia.com/dl/ai-services/gitlab-components/nemo-artifact/-/blob/main/templates/python-publish/docs.md`
- Component template: `https://gitlab-master.nvidia.com/dl/ai-services/gitlab-components/nemo-artifact/-/blob/main/templates/python-publish/template.yml`

---

## Path 2: Manual Publish (for dev/test releases)

Use this when you need to test the package before a formal release.

### Prerequisites

```bash
pip install build twine
# or
uv pip install build twine
```

### Steps

1. **Set a dev version** in `pyproject.toml` (never overwrite a released version):
   ```python
   version = "X.Y.Z.devN"   # e.g. "0.1.0.dev2"
   ```

2. **Build the wheel**:
   ```bash
   rm -rf dist/
   uv build
   # or: python -m build
   ```
   This creates `dist/nemo_switchyard-X.Y.Z.devN-py3-none-any.whl` and `.tar.gz`.

3. **Upload to GitLab PyPI** (project registry):
   ```bash
   python -m twine upload \
     --repository-url https://gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi \
     --username <GITLAB_USERNAME> \
     --password <PERSONAL_ACCESS_TOKEN> \
     dist/*
   ```

   The personal access token needs `api` scope. Create one at:
   `https://gitlab-master.nvidia.com/-/user_settings/personal_access_tokens`

4. **Upload to nv-shared Artifactory** (optional, for company-wide access):
   ```bash
   python -m twine upload \
     --repository-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local \
     --username <ARTIFACTORY_USERNAME> \
     --password <ARTIFACTORY_API_KEY> \
     dist/*
   ```

   Generate an Artifactory API key at: `https://urm.nvidia.com/ui/admin/artifactory/user_profile`

5. **Test the install** from the registry:
   ```bash
   pip install nemo-switchyard==X.Y.Z.devN \
     --index-url https://<USER>:<TOKEN>@gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi/simple \
     --extra-index-url https://pypi.org/simple
   ```

6. **Revert the dev version** — don't commit dev versions to main:
   ```
   version = "X.Y.Z"
   ```

---

## How Users Install

### From nv-shared Artifactory (recommended)

```bash
pip install nemo-switchyard \
  --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

Or persist in `~/.config/pip/pip.conf`:

```ini
[global]
extra-index-url = https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple
```

Then: `pip install nemo-switchyard`

### From GitLab PyPI

```bash
pip install nemo-switchyard \
  --index-url https://<USER>:<TOKEN>@gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi/simple \
  --extra-index-url https://pypi.org/simple
```

---

## Key Details

| Item | Value |
|------|-------|
| Package name | `nemo-switchyard` |
| GitLab project | `aire/agents/nemo-switchyard` |
| GitLab project ID | `223051` |
| GitLab PyPI URL | `https://gitlab-master.nvidia.com/api/v4/projects/223051/packages/pypi` |
| nv-shared Artifactory URL | `https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local` |
| nemo-artifact component | `$CI_SERVER_FQDN/dl/ai-services/gitlab-components/nemo-artifact/python-publish@7.1` |
| CI runners | `nemollm-common` (required for Vault secrets) |
| Version locations | `pyproject.toml` (`version`) + `nemo_switchyard/__init__.py` (`__version__`) |

## Validation Checklist

Before publishing a release:
1. All tests pass: `pytest tests/ -v --ignore=tests/offline_production_tests`
2. Lint clean: `ruff check .`
3. Version bumped in both `pyproject.toml` and `__init__.py`
4. Wheel builds successfully: `uv build` or `python -m build`
5. Install works in a clean venv from the built wheel
6. `nemo-switchyard --help` (V2) and `nemo-switchyard-v1 recipe claude-code --help` (V1) work from the installed package
