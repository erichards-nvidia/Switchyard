---
name: publish-package
description: Build and publish Switchyard packages through the correct public or internal release channel. Use when asked to publish, release, ship, tag, cut a version, or prepare an internal Artifactory release.
---

# Publish Switchyard

Switchyard has two release channels. Keep them separate:

| Channel | Tag namespace | CI owner | Destination |
|---|---|---|---|
| Public | `vX.Y.Z` | GitHub Actions `.github/workflows/publish.yml` | Public PyPI + GitHub Release |
| Internal | `internal/vX.Y.Z[-alpha.N|-beta.N|-rc.N]` | GitLab mirror `.gitlab-ci.yml` | Internal Artifactory |

Internal releases are the normal path for private validation candidates. They must not expose
Artifactory credentials or artifacts in GitHub.

## Internal Release Guardrails

- Do **not** push internal releases as root `v*` tags.
- Do **not** store Artifactory credentials in GitHub.
- Do **not** create GitHub Releases for internal artifacts.
- Do **not** retag or force-push an already published version.
- Use protected GitLab tags matching `internal/v*`.
- Release publish and verify jobs are hard gates; do not mark them `allow_failure`.

## Internal Release Tag Format

Use raw SemVer after the `internal/v` prefix:

```text
internal/v0.1.1
internal/v0.1.1-alpha.20260601
internal/v0.1.1-beta.2
internal/v0.1.1-rc.3
```

`scripts/release/set_internal_version.py` maps those tags to package metadata:

| Tag | Python version | Cargo version |
|---|---|---|
| `internal/v0.1.1` | `0.1.1` | `0.1.1` |
| `internal/v0.1.1-alpha.20260601` | `0.1.1a20260601` | `0.1.1-alpha.20260601` |
| `internal/v0.1.1-beta.2` | `0.1.1b2` | `0.1.1-beta.2` |
| `internal/v0.1.1-rc.3` | `0.1.1rc3` | `0.1.1-rc.3` |

Internal release CI rewrites `pyproject.toml`, `switchyard/__init__.py`, and Rust crate manifests
before building artifacts. A committed version bump is not required for every internal candidate.

## Required GitLab Setup

The GitLab mirror project must have:

- Pull mirror from `ssh://git@github.com/NVIDIA-dev/switchyard.git`.
- Protected tag pattern `internal/v*`.
- Protected/masked variables:
  - `SWITCHYARD_CI_ARTIFACTORY_PYPI_URL`
  - `SWITCHYARD_CI_ARTIFACTORY_PYPI_SIMPLE_URL`
  - `SWITCHYARD_CI_ARTIFACTORY_USER`
  - `SWITCHYARD_CI_ARTIFACTORY_KEY`
- Optional Cargo variables:
  - `SWITCHYARD_CI_ARTIFACTORY_CARGO_URL`

Cargo publishing is opt-in. The Cargo jobs run only when the Cargo URL and token are configured.

## Internal Release Procedure

1. Ensure the target commit is merged to GitHub `main`.
2. Wait for the GitLab mirror to sync.
3. Confirm the commit is present on GitLab:

   ```bash
   git fetch gitlab main
   git merge-base --is-ancestor <sha> gitlab/main
   ```

4. Create the internal tag on GitLab only:

   ```bash
   git tag internal/v0.1.1-alpha.20260601 <sha>
   git push gitlab refs/tags/internal/v0.1.1-alpha.20260601
   ```

5. Watch the GitLab tag pipeline.
6. Verify the install from Artifactory:

   ```bash
   pip install switchyard==0.1.1a20260601 \
     --index-url https://urm.nvidia.com/artifactory/api/pypi/<repo>/simple
   python -c "import switchyard; print(switchyard.__version__)"
   ```

## Local Preflight For Release-Infrastructure Changes

When editing `.gitlab-ci.yml`, release scripts, package metadata, or this skill, run:

```bash
uv run ruff check .
uv run pytest tests/test_internal_release_versioning.py -v
python scripts/release/set_internal_version.py internal/v0.1.1-rc.1 --print-python-version
python scripts/release/set_internal_version.py internal/v0.1.1-rc.1 --print-cargo-version
git diff --check
```

For broader release-readiness, also run:

```bash
uv run pytest tests/ -v
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
uv build
```

## Public Release Procedure

Use public root `v*` tags only when the release is intended for public PyPI and public GitHub
Release publication:

```bash
git tag vX.Y.Z <sha>
git push origin vX.Y.Z
```

Public releases should still follow the normal version-bump PR flow if the committed source version
needs to match the published public artifact.

## References

- Internal/public pipeline doc: `docs/python_package_publication.md`
- Internal GitLab pipeline: `.gitlab-ci.yml`
- Internal version helper: `scripts/release/set_internal_version.py`
- Public GitHub publish workflow: `.github/workflows/publish.yml`
