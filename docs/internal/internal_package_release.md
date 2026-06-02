# Internal Package Release Runbook

Audience: Switchyard maintainers publishing internal-only Python packages to NVIDIA Artifactory.

Prerequisites:

- GitLab project `aire/agents/nemo-switchyard` is a pull mirror of GitHub repository
  `NVIDIA-dev/switchyard`.
- GitLab protected tag pattern `internal/v*` exists.
- GitLab CI variables are configured as protected, masked, and hidden where GitLab allows it.
- Artifactory access works on VPN.

This runbook is for internal artifacts only. Do not create GitHub Releases, root `v*` tags, or
GitHub-hosted Artifactory secrets for this path.

## Current State

As of June 2, 2026, PR #148 contains the GitLab CI fixes required for internal Python publication:

- GitLab runner image pull policy uses the runner default.
- Rust validation installs `rustfmt` and `clippy`.
- `verify:python-install` authenticates to the Artifactory simple index.
- `verify:python-install` runs from a temporary directory so it imports the installed wheel instead
  of the repository checkout.

Validation evidence:

- Fix PR: `https://github.com/NVIDIA-dev/switchyard/pull/148`
- Passing GitLab test pipeline: `https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard/-/pipelines/53446185`
- Test tag: `internal/v0.1.1-alpha.2026060208`
- Verified package version: `0.1.1a2026060208`

Use that test tag as evidence only. For a real candidate, create a fresh `internal/v*` tag after
PR #148 is merged and mirrored.

## Required GitLab Variables

Set these on the GitLab mirror project. Mark them protected. Mark secrets masked and hidden. Leave
"expand variable reference" disabled.

```text
SWITCHYARD_CI_ARTIFACTORY_PYPI_URL=https://artifactory.nvidia.com/artifactory/api/pypi/sw-nemo-switchyard-pypi-local
SWITCHYARD_CI_ARTIFACTORY_PYPI_SIMPLE_URL=https://artifactory.nvidia.com/artifactory/api/pypi/sw-nemo-switchyard-pypi-local/simple
SWITCHYARD_CI_ARTIFACTORY_USER=svc-sw-nemo-switchyard-pypi-local-cicd
SWITCHYARD_CI_ARTIFACTORY_KEY=<complete Artifactory access token>
```

`SWITCHYARD_CI_ARTIFACTORY_KEY` should use the complete access token, not a reference token. The
token belongs to the service user above.

These CI variables should use the service user. Do not use a personal NVIDIA username/password for
GitLab CI, because the pipeline would depend on a person's account and password lifecycle.

Optional Cargo publishing remains disabled unless these variables are also configured:

```text
SWITCHYARD_CI_ARTIFACTORY_CARGO_URL=<cargo registry URL>
```

## Tag Format

Use raw SemVer after the `internal/v` prefix:

```text
internal/v0.1.1
internal/v0.1.1-alpha.20260602
internal/v0.1.1-beta.2
internal/v0.1.1-rc.1
```

The release helper maps tags to package metadata:

| Tag | Python version | Cargo version |
|---|---|---|
| `internal/v0.1.1` | `0.1.1` | `0.1.1` |
| `internal/v0.1.1-alpha.20260602` | `0.1.1a20260602` | `0.1.1-alpha.20260602` |
| `internal/v0.1.1-beta.2` | `0.1.1b2` | `0.1.1-beta.2` |
| `internal/v0.1.1-rc.1` | `0.1.1rc1` | `0.1.1-rc.1` |

Do not force-push, retag, or reuse a version after Artifactory publish succeeds.

## What Needs To Happen Now

1. Merge PR #148 after required review.
2. Wait for the GitLab mirror to pull the merged `main` commit.
3. Pick a fresh internal tag for the real candidate. Prefer `internal/v0.1.1-rc.1` for an RC, or a
   new alpha suffix if this is still a smoke candidate.
4. Push the tag to GitLab only.
5. Watch the GitLab tag pipeline.
6. Verify install from Artifactory from outside the repository checkout.
7. Share the GitLab pipeline link and installed version in the Linear issue.

## Create The Internal Tag

Run this from the repository checkout after PR #148 is merged:

```bash
git fetch origin main
git fetch gitlab main

sha="$(git rev-parse origin/main)"
git merge-base --is-ancestor "${sha}" gitlab/main

git tag internal/v0.1.1-rc.1 "${sha}"
git push gitlab refs/tags/internal/v0.1.1-rc.1
```

If the `merge-base` command fails, GitLab has not mirrored the commit yet. Wait for the mirror
sync, then retry the check. Do not push the release tag at a different SHA to make the command pass.

## Watch The Pipeline

Find the pipeline:

```bash
glab api 'projects/aire%2Fagents%2Fnemo-switchyard/pipelines?ref=internal%2Fv0.1.1-rc.1'
```

The required Python path is:

```text
validate:internal-release
  -> build:python
  -> publish:python
  -> verify:python-install
```

`publish:cargo` and `verify:cargo` run only when Cargo Artifactory variables are configured.

## Verify The Installed Package

Run the install check from a temporary directory. If you run it from the repository checkout,
Python can import local `./switchyard` and print the checkout version instead of the installed
package version.

```bash
cd "$(mktemp -d)"

UV_INDEX_SWITCHYARD_INTERNAL_USERNAME="<nvidia_username>" \
UV_INDEX_SWITCHYARD_INTERNAL_PASSWORD="<nvidia_password_or_artifactory_token>" \
uv run --isolated --no-project \
  --index "switchyard-internal=https://artifactory.nvidia.com/artifactory/api/pypi/sw-nemo-switchyard-pypi-local/simple" \
  --with "switchyard==0.1.1rc1" \
  python -c "import switchyard; print(switchyard.__version__); print(switchyard.__file__)"
```

For manual verification, Artifactory accepts personal NVIDIA credentials when VPN access and repo
permissions are in place. The service user token also works, but it is not required for a local
manual install check.

Expected version for `internal/v0.1.1-rc.1`:

```text
0.1.1rc1
```

If the command prints `0.1.0`, you are importing the local checkout. Change to a temporary
directory and rerun.

## Failure Map

| Symptom | Likely cause | Fix |
|---|---|---|
| GitLab mirror says `Permission denied (publickey)` | GitLab pull mirror key is not allowed to read the GitHub repo | Add the GitLab mirror public key as a read-only GitHub deploy key or use an authorized machine/user key |
| `pull_policy` is rejected by GitLab CI | The NVIDIA GitLab runner version does not support that image syntax | Do not set `pull_policy`; rely on the runner default |
| `cargo fmt` is missing | `rust:<version>-bookworm` image does not ship every rustup component | Keep `rustup component add rustfmt clippy` in `.release-base` |
| Artifactory install returns `401 Unauthorized` | Verify job lacks simple-index credentials | Use `UV_INDEX_SWITCHYARD_INTERNAL_USERNAME` and `UV_INDEX_SWITCHYARD_INTERNAL_PASSWORD` |
| Verify imports `switchyard` but no Rust extension is found | Python imported the repository checkout instead of the installed wheel | Run verify from a temporary directory before importing |
| Local install prints `0.1.0` | Command ran from the repository checkout | Run `cd "$(mktemp -d)"` before the install check |

## Cleanup

Deleting a Git tag does not delete the package already published to Artifactory. Treat every
published version as immutable unless the Artifactory owner explicitly removes it.

Test tags created during validation can be deleted after they are no longer useful as evidence, but
do not delete or reuse a formal RC/release tag.

## Staleness Risks

Update this runbook when GitLab project names, Artifactory repository names, protected tag patterns,
CI variable names, or release job names change. The "Current State" section is intentionally dated
and should be refreshed after SWITCH-553 is closed or the release flow changes.
