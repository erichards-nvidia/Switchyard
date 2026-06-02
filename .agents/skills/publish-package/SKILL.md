---
name: publish-package
description: Build and publish Switchyard packages through the correct public or internal release channel. Use when asked to publish, release, ship, tag, cut a version, or prepare an internal Artifactory release.
---

# Publish Switchyard

Switchyard has separate public and internal package release channels. Never mix their tags,
credentials, or CI systems.

| Channel | Tag namespace | CI owner | Destination | Runbook |
|---|---|---|---|---|
| Public | `vX.Y.Z` | GitHub Actions `.github/workflows/publish.yml` | Public PyPI and GitHub Release | `docs/internal/public_package_release.md` |
| Internal | `internal/vX.Y.Z[-alpha.N|-beta.N|-rc.N]` | GitLab mirror `.gitlab-ci.yml` | Internal Artifactory | `docs/internal/internal_package_release.md` |

For internal releases, read `docs/internal/internal_package_release.md` before giving commands. That doc is
the source of truth for the current SWITCH-553 rollout state, GitLab variables, tag commands,
pipeline checks, and Artifactory install verification.

## Current Internal Path

As of June 2, 2026, PR #148 validated the internal Python release flow with GitLab pipeline
`53446185` and test tag `internal/v0.1.1-alpha.2026060208`. The next real release step is:

1. Merge PR #148 after required review.
2. Wait for the GitLab mirror to sync GitHub `main`.
3. Create a fresh protected `internal/v*` tag on the GitLab remote only.
4. Watch the GitLab tag pipeline through `verify:python-install`.
5. Verify the package from a temporary directory so local checkout imports cannot shadow the wheel.

Do not treat the previous test tag as the formal candidate unless the user explicitly chooses that
version. Do not retag or force-push a version that has already published to Artifactory.

## Internal Guardrails

- Do not push internal releases as root `v*` tags.
- Do not store Artifactory credentials in GitHub.
- Do not create GitHub Releases for internal artifacts.
- Do not publish internal artifacts from GitHub Actions.
- Use protected GitLab tags matching `internal/v*`.
- Keep release publish and verify jobs as hard gates; do not mark them `allow_failure`.

## Required GitLab Setup

The GitLab mirror project must have:

- Pull mirror from `ssh://git@github.com/NVIDIA-dev/switchyard.git`.
- Protected tag pattern `internal/v*`.
- Protected, masked Artifactory variables:
  - `SWITCHYARD_CI_ARTIFACTORY_PYPI_URL`
  - `SWITCHYARD_CI_ARTIFACTORY_PYPI_SIMPLE_URL`
  - `SWITCHYARD_CI_ARTIFACTORY_USER`
  - `SWITCHYARD_CI_ARTIFACTORY_KEY`
- Optional Cargo variable:
  - `SWITCHYARD_CI_ARTIFACTORY_CARGO_URL`

For the current Python Artifactory repo, the simple index is:

```text
https://artifactory.nvidia.com/artifactory/api/pypi/sw-nemo-switchyard-pypi-local/simple
```

The current service user is:

```text
svc-sw-nemo-switchyard-pypi-local-cicd
```

Use the complete Artifactory access token as `SWITCHYARD_CI_ARTIFACTORY_KEY`. Leave "expand
variable reference" disabled.

For manual local installs, the user does not need the CI service user. Artifactory accepts a
personal NVIDIA username/password when VPN access and repo permissions are in place. Keep the
service user token for GitLab CI.

## Internal Tag Format

Use raw SemVer after the `internal/v` prefix:

```text
internal/v0.1.1
internal/v0.1.1-alpha.20260602
internal/v0.1.1-beta.2
internal/v0.1.1-rc.1
```

`scripts/release/set_internal_version.py` maps internal tags to package metadata:

| Tag | Python version | Cargo version |
|---|---|---|
| `internal/v0.1.1` | `0.1.1` | `0.1.1` |
| `internal/v0.1.1-alpha.20260602` | `0.1.1a20260602` | `0.1.1-alpha.20260602` |
| `internal/v0.1.1-beta.2` | `0.1.1b2` | `0.1.1-beta.2` |
| `internal/v0.1.1-rc.1` | `0.1.1rc1` | `0.1.1-rc.1` |

## Commands To Prefer

Create a real internal candidate after the PR is merged and mirrored:

```bash
git fetch origin main
git fetch gitlab main
sha="$(git rev-parse origin/main)"
git merge-base --is-ancestor "${sha}" gitlab/main
git tag internal/v0.1.1-rc.1 "${sha}"
git push gitlab refs/tags/internal/v0.1.1-rc.1
```

Verify an internal package from Artifactory:

```bash
cd "$(mktemp -d)"

UV_INDEX_SWITCHYARD_INTERNAL_USERNAME="<nvidia_username>" \
UV_INDEX_SWITCHYARD_INTERNAL_PASSWORD="<nvidia_password_or_artifactory_token>" \
uv run --isolated --no-project \
  --index "switchyard-internal=https://artifactory.nvidia.com/artifactory/api/pypi/sw-nemo-switchyard-pypi-local/simple" \
  --with "switchyard==0.1.1rc1" \
  python -c "import switchyard; print(switchyard.__version__); print(switchyard.__file__)"
```

If the command prints `0.1.0`, it imported the repository checkout. Run from a temporary directory.

## Local Preflight For Release-Infrastructure Changes

When editing `.gitlab-ci.yml`, release scripts, package metadata, package release docs, or this
skill, run:

```bash
uv run ruff check .
uv run pytest tests/test_internal_release_versioning.py -v
python scripts/release/set_internal_version.py internal/v0.1.1-rc.1 --print-python-version
python scripts/release/set_internal_version.py internal/v0.1.1-rc.1 --print-cargo-version
git diff --check
```

For docs changes under `docs/`, also run the strict MkDocs build when practical:

```bash
cd docs
make publish
```

## Failure Map

| Symptom | Fix |
|---|---|
| GitLab mirror reports `Permission denied (publickey)` | Add the GitLab mirror public key as a read-only GitHub deploy key or use an authorized mirror credential |
| GitLab rejects `pull_policy` | Do not set image `pull_policy`; NVIDIA GitLab runners may not support it |
| `cargo fmt` is missing in GitLab | Keep `rustup component add rustfmt clippy` in `.release-base` |
| Artifactory install gets `401 Unauthorized` | Export `UV_INDEX_SWITCHYARD_INTERNAL_USERNAME` and `UV_INDEX_SWITCHYARD_INTERNAL_PASSWORD` in verify |
| Verify import cannot find `switchyard_rust._switchyard_rust` | Run install verification from outside the repository checkout |
| Local install prints `0.1.0` | The local checkout shadowed the installed package; rerun from `mktemp -d` |

## References

- Channel index: `docs/internal/python_package_publication.md`
- Internal runbook: `docs/internal/internal_package_release.md`
- Public runbook: `docs/internal/public_package_release.md`
- Internal GitLab pipeline: `.gitlab-ci.yml`
- Internal version helper: `scripts/release/set_internal_version.py`
- Public GitHub publish workflow: `.github/workflows/publish.yml`
