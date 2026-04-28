---
name: publish-package
description: Build and publish the nemo-switchyard Python package by driving the tag-triggered CI pipeline. Two-phase flow — open the version-bump MR, then tag after merge. Takes a target version and an optional commit SHA. Use when asked to publish, release, ship, tag, or cut a version of nemo-switchyard.
---

# Publish nemo-switchyard

`main` is protected — direct pushes are rejected. Publishing therefore happens in two phases:

```
Phase 1: open MR  →  human review + merge  →  Phase 2: tag main + push tag  →  CI publishes
```

The skill is **re-entrant**: invoke it once to open the bump MR, then again after the MR merges to do the tagging. State detection at the top picks the right phase.

Full pipeline reference: `docs/python_package_publication.md`.

---

## Invocation

`/publish-package <version> [<sha>]`

- `<version>` — required. PEP 440 (`0.3.0`, `0.3.0.dev1`, `0.3.0rc1`). Strip a leading `v` if the user typed one — the `v` belongs on the tag.
- `<sha>` — optional. If present, force Phase 2 against that commit. Useful when the merge commit isn't `origin/main`'s tip (e.g. unrelated commits landed after the bump merge).

If invoked without a version, ask for one and stop.

---

## Step 0 — Detect which phase to run

Run all three in parallel:
- `git fetch origin`
- `git show origin/main:pyproject.toml | grep -E '^version = '`
- `git show origin/main:nemo_switchyard/__init__.py | grep -E '^__version__'`

Decision:

| `origin/main` carries `<version>`? | `<sha>` arg? | Phase |
|---|---|---|
| no | (any) | Phase 1 — open the bump MR |
| yes | none | Phase 2 — tag `origin/main` HEAD |
| (any) | given | Phase 2 — tag `<sha>` |

If the two version files on `origin/main` disagree, stop. That's a bug to fix on its own MR before any release.

---

## Phase 1 — Open the version-bump MR

### 1.1 Sanity checks (read-only, parallel)

- `git status --porcelain` → must be empty. If not, stop. Tell the user to stash or commit elsewhere; do not auto-stash.
- `git tag -l "v<version>"` → must be empty locally.
- `git ls-remote --tags origin "refs/tags/v<version>"` → must be empty on origin. Never re-tag.
- `git ls-remote --heads origin "release/v<version>"` → if non-empty, the branch already exists on origin (someone may have started this). Surface and ask before continuing.

### 1.2 Create the release branch

```bash
git checkout main
git pull origin main
git checkout -b release/v<version>
```

If `release/v<version>` already exists locally, check it out (`git checkout release/v<version>`) and tell the user it's being reused.

### 1.3 Edit both version files

Use the `Edit` tool — one call per file:

- `pyproject.toml` — set the `version = "..."` line under `[project]` to `"<version>"`.
- `nemo_switchyard/__init__.py` — set `__version__ = "<version>"`.

The two must agree — `slim-install-smoke` reads `nemo_switchyard.__version__` and compares it to the wheel's `METADATA`.

### 1.4 Pre-flight

Run sequentially:

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest tests/ -v --ignore=tests/offline_production_tests
rm -rf dist/
uv build
```

- `ruff` and `pytest` are `allow_failure: true` in CI. If either fails, surface and ask the user before proceeding — they may already know about the existing debt and want to ship anyway.
- `uv build` failure is a hard stop. A broken wheel will not publish.

### 1.5 Confirmation gate

Pre-flight is done; nothing has touched `origin` yet. Surface a summary and wait for an explicit yes before the first network op:

> Pre-flight passed. About to commit the version bump on `release/v<version>`, push the branch to `origin`, and open an MR against `main`. Reviewers will need to approve and merge before the publish pipeline can fire. Proceed?

Never skip this gate. Pushing the branch and opening the MR are the first externally-visible steps in the flow.

### 1.6 Commit and push the branch

```bash
git add pyproject.toml nemo_switchyard/__init__.py
git commit -m "chore: bump version to <version>"
git push -u origin release/v<version>
```

Use the standard `Co-Authored-By` trailer in the commit message per default.

If a pre-commit hook fails, fix the underlying issue and commit again. Do not pass `--no-verify`.

### 1.7 Open the MR

If `glab` is on `$PATH` (`command -v glab`):

```bash
glab mr create \
  --title "chore: bump version to <version>" \
  --description "Release v<version>. After merge, run /publish-package <version> to tag and trigger publish." \
  --target-branch main \
  --source-branch "release/v<version>" \
  --remove-source-branch
```

Otherwise print the GitLab "new MR" URL for the user to open in a browser:

```
https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard/-/merge_requests/new?merge_request%5Bsource_branch%5D=release/v<version>&merge_request%5Btarget_branch%5D=main
```

### 1.8 Stop and hand off to the dev

Surface the MR URL and the next-step checklist for the dev:

> Phase 1 complete. Next steps for the dev (manual):
>
> 1. Request reviewer approval on the MR.
> 2. Once approved, merge the MR into `main` via the GitLab UI.
> 3. Re-run `/publish-package <version>` to drive Phase 2 — tag the merge commit and trigger the publish pipeline.
>
> Do **not** advance to Phase 2 in this same invocation; the MR must merge into `main` first. Tagging an unmerged commit would publish a wheel that doesn't exist on `main`.

---

## Phase 2 — Tag the merge commit and push the tag

### 2.1 Sanity checks

If `<sha>` was given, verify it directly:

```bash
git cat-file -p <sha>:pyproject.toml | grep -E '^version = '
git cat-file -p <sha>:nemo_switchyard/__init__.py | grep -E '^__version__'
git merge-base --is-ancestor <sha> origin/main
```

- The two `grep`s must show `"<version>"`.
- The `merge-base` check must exit 0 — only tag commits reachable from `origin/main`.

If `<sha>` was not given:

```bash
git checkout main
git pull origin main
```

Local `main` is now the merge commit. Step 0 already verified the version files on `origin/main` carry `<version>`.

In both cases:

```bash
git tag -l "v<version>"
git ls-remote --tags origin "refs/tags/v<version>"
```

Both must be empty. Never re-tag.

### 2.2 Confirmation gate

Surface a summary and wait for an explicit yes:

> About to tag `<short-sha>` (`<commit subject>`) as `v<version>` and push the tag to `origin`. This fires `switchyard:publish` and ships the wheel to nv-shared Artifactory and the GitLab project registry. Proceed?

Never skip this gate. The version arg authorised *what* to ship, not *whether*.

### 2.3 Tag and push

If `<sha>` was given:
```bash
git tag v<version> <sha>
```

Otherwise:
```bash
git tag v<version>
```

Then:
```bash
git push origin v<version>
```

### 2.4 Surface the pipeline

Print:

```
https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard/-/pipelines
```

If `glab` is on `$PATH`, also run:

```bash
glab ci status -R aire/agents/nemo-switchyard --branch "refs/tags/v<version>"
```

Remind the user:
- Publish job is `switchyard:publish`.
- It runs after `switchyard:docker`, `lint`, and `test`.
- On green, install with `pip install nemo-switchyard==<version> --extra-index-url https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple`.

---

## Hard rules

- **Never** push directly to `main`. The branch is protected; bumps go through an MR.
- **Never** re-tag (`git tag -f`) or force-push a tag (`git push -f`). Both registries reject duplicate uploads, and silent overwrites desync source from installed wheels.
- **Never** skip the confirmation gate in Phase 2.
- **Never** advance to Phase 2 in the same invocation that opened the MR.
- **Never** patch the contents at `<sha>` to make Phase 2 verification pass. If the SHA is wrong, stop and ask.
- **Never** fall back to manual `twine` upload. It exists in `docs/python_package_publication.md` only as a CI-broken escape hatch and is a deliberate, separate decision.

---

## References

- Pipeline doc: `docs/python_package_publication.md`
- CI config: `.gitlab-ci.yml` (job `switchyard:publish`)
- Publish component: `nemo-artifact/python-publish@7.1`
- Pipelines page: `https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard/-/pipelines`
