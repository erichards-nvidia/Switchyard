---
name: switchyard-docs
description: Use when adding or editing pages on the published Switchyard MkDocs site (`docs/`, `mkdocs.yml`, `.github/workflows/docs.yaml`), wiring a new page into the nav, debugging a `mkdocs build --strict` failure, previewing the site locally, or reviewing changes to the docs CI workflow. Triggers on phrases like "add a docs page", "the docs site is broken", "mkdocs strict is failing", "preview docs locally", "the docs preview job failed", or any edit under `docs/**` that should reach docs.switchyard.ai.
---

# Switchyard Docs Site

## Overview

**The published site is a deliberately small subset of `docs/`.** Most files under `docs/` are internal design notes; only the pages listed in `mkdocs.yml`'s `nav:` (and not in `exclude_docs`) ship to the public site. When in doubt, prefer not to publish — add a file as internal first, then promote it once the content is stable.

**Strict mode is the contract.** `mkdocs build --strict` runs in CI (`.github/workflows/docs.yaml`) and locally via `make publish`. Any warning — missing link target, unrecognized anchor, ambiguous file reference — fails the build. If you broke strict, fix the warning rather than relaxing the gate.

If you are touching the docs CI workflow itself, also re-read the [CI hygiene](#ci-hygiene) section below before editing `.github/workflows/docs.yaml`.

## Quick Reference

| Situation | Command |
|---|---|
| Bootstrap local docs venv (one-time) | `cd docs && make env` |
| Live-reload preview at http://127.0.0.1:8000 | `cd docs && make live` |
| One-shot strict build (mirrors CI) | `cd docs && make publish` |
| Plain incremental build | `cd docs && make html` |
| Tear down venv + site | `cd docs && make clean` |
| List published pages | `grep -A20 "^nav:" mkdocs.yml` |
| List excluded `docs/*.md` | `grep -A10 "^exclude_docs:" mkdocs.yml` |

The MkDocs config and the workflow live at the repo root; `docs/Makefile` cd's there for you.

## File Map

| Path | Purpose |
|---|---|
| `mkdocs.yml` | Site config — `nav`, `exclude_docs`, theme, plugins. Single source of truth for what publishes. |
| `docs/index.md` | Landing page. Cross-links to the rest of the published nav. |
| `docs/GETTING_STARTED.md` | Install + first request walkthrough. Examples must be runnable against the current public API. |
| `docs/ARCHITECTURE.md` | Four-role chain explainer. Cite the real ABCs in `switchyard/lib/roles.py` and the executor in `switchyard/lib/switchyard.py`. |
| `docs/claude_code_routing.md` | Cost-aware routing recipe for Claude Code. |
| `docs/README.md` | Build instructions for contributors. Excluded from the published site. |
| `docs/Makefile` | `env / html / publish / live / clean`. Excluded from the published site. |
| `docs/requirements-mkdocs.txt` | Pinned floor versions for `mkdocs`, `mkdocs-material`, `watchdog`. Used by `make env` and by the CI cache key. |
| `docs/stylesheets/nvidia.css` | NVIDIA brand color overrides — `#76B900` primary/accent. |
| `.github/workflows/docs.yaml` | Build on every PR/main push to `docs/**`; deploy to GitHub Pages on `main`; preview branch on PRs from same-repo branches. |

Anything else under `docs/` (e.g. `python_package_publication.md`) is internal — keep it out of `nav:` and add it to `exclude_docs` so strict builds don't flag it as an orphan.

## Adding a Page

1. **Decide whether it's public or internal.** Internal design notes stay out of `nav` and go into `exclude_docs`. Don't ship anything that isn't stable enough to read cold.
2. **Place the file under `docs/`.** Use existing naming: lower_snake or UPPER_SNAKE — match the surrounding pages on the same topic.
3. **Wire it into `mkdocs.yml`** in two places:
   - Add the entry under `nav:` with a human-readable title.
   - Remove it from `exclude_docs` if a stale entry exists.
4. **Use relative links between published pages** (e.g. `[Architecture](ARCHITECTURE.md)`). MkDocs strict mode resolves these against `docs_dir`. Do **not** write `../README.md` — that points outside `docs_dir` and breaks strict.
5. **Link to repo files that aren't published with absolute GitHub URLs.** Example: `[CONTRIBUTING.md](https://github.com/NVIDIA-dev/switchyard/blob/main/CONTRIBUTING.md)`. The starter pages already follow this pattern — keep it consistent.
6. **Run `make publish` locally** before pushing. CI runs `mkdocs build --strict`; reproduce that locally.
7. **Code samples in docs are tested by reading.** They are not executed by CI, so the burden is on the author. Verify imports resolve from `switchyard/__init__.py`'s `__all__` (anything else is an internal path that may move).

## CI Hygiene

The docs workflow (`.github/workflows/docs.yaml`) follows the same conventions as the rest of Switchyard's GitHub Actions. Preserve these when editing:

- **Path-filtered triggers** on `docs/**`, `mkdocs.yml`, `README.md`, and the workflow file itself — keeps unrelated PRs out of the docs job graph.
- **Read-only default permissions** at the workflow level (`permissions: contents: read`). Each job re-declares the scopes it actually needs (`contents: write` for the Pages deploy, `pull-requests: write` for the preview comment).
- **SHAs pinned with a version comment** for every third-party action (`uses: org/action@<full-sha>  # vN`). Don't downgrade to a floating tag — Dependabot can bump SHAs with the comment preserved.
- **`concurrency:` group keyed on PR number or ref** so concurrent runs don't race on the `gh-pages` branch. `cancel-in-progress: false` — we want the latest run to win without aborting in-flight deploys.
- **Pip cache via `actions/setup-python`** with `cache: pip` + `cache-dependency-path: docs/requirements-mkdocs.txt`. The lockfile-style anchor invalidates the cache only when the requirements file actually changes.
- **Preview job gated to same-repo PRs.** `GITHUB_TOKEN` from a fork PR has no write scope on `gh-pages`, so we guard with `github.event.pull_request.head.repo.full_name == github.repository`. Don't switch to `pull_request_target` to "fix" this — that runs untrusted PR code with write secrets.
- **Strict mode in CI**, not just locally. The build step is `mkdocs build --strict`; the local equivalent is `make publish`.
- **Single artifact handoff between jobs.** The `build` job uploads `site/`; `deploy` and `preview` download it. Don't duplicate the build inside either downstream job — it diverges from what was validated.

If the workflow ever needs a new job (e.g. link checking, spell check), keep it inside this file and gate it on the same path filter so it doesn't fan out to unrelated PRs.

## Failure → Fix Map

| Symptom | Fix |
|---|---|
| `WARNING - A reference to 'X.md' is included in the 'nav' configuration ... is not found in the documentation files` | The nav points at a file that doesn't exist under `docs/`. Add the file or drop the nav entry. |
| `WARNING - Doc file 'X.md' contains a link 'Y.md', but the doc does not exist` | Bad relative link. If `Y` is a published page, use its `docs/`-relative path. If it lives at the repo root (e.g. `README.md`), use the absolute GitHub URL. |
| `WARNING - Doc file 'X.md' is excluded from the build but its 'nav' entry references it` | The file is both in `nav:` and in `exclude_docs:`. Pick one. |
| `WARNING - The following pages exist in the docs directory, but are not included in the "nav" configuration` | Either add the page to `nav:` (publish it) or add it to `exclude_docs:` (hide it). The "do nothing" option doesn't exist under strict. |
| Preview job fails with `Permission to NVIDIA-dev/switchyard.git denied to github-actions[bot]` on a fork PR | Expected — the preview job is gated to same-repo PRs. If the gate is firing on a same-repo PR, check that `github.event.pull_request.head.repo.full_name` resolves correctly. |
| GitHub Pages site loses PR previews after a `main` deploy | Confirm `keep_files: true` on the `peaceiris/actions-gh-pages` step. The main deploy must not wipe `pr-preview/*`. |
| `make env` fails with `python3: command not found` or wrong Python | The Makefile uses the system `python3`. On Ubuntu CI runners that's 3.10+; locally use `pyenv` or install Python 3.10+. |

## Anti-Patterns

These have come up before — don't reintroduce them:

- **Publishing internal design notes** — `STRONG_TYPES.md`, `V2_REFACTOR.md`, `random_routing_v2_design.md`, etc. should never land in `nav:`. They drift faster than the public surface and confuse users who land on them from search.
- **Relative parent links (`../README.md`)** in published pages. They worked on GitHub's blob view but break in the rendered site. Use absolute GitHub URLs for repo-root files; use docs-relative links for published pages only.
- **Disabling `strict: true`** to make a CI failure go away. The warning is the bug. The two legitimate fixes are: fix the broken reference, or add the file to `exclude_docs`.
- **Importing internal symbols in `docs/GETTING_STARTED.md`.** Examples must import from `switchyard` (the public API). `from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest` is a private path; `from switchyard import OpenAIChatRequest` is the documented one.
- **Adding a non-docs file pattern to the workflow's `paths:` filter.** That re-runs docs CI on unrelated PRs and bloats run time. If a new doc input lives outside `docs/`, add it to `paths:` explicitly.
- **Switching the preview job to `pull_request_target`** to make fork previews work. That trades a missing preview for a real supply-chain risk. The current `if:` gate is the right answer.
- **Using floating tags (`@v4`) for third-party actions.** Always pin to the full SHA with a `# v4` comment; that's the only way Dependabot can keep us current without losing the audit trail.
- **`pip install` without the cache anchor.** The `cache: pip` + `cache-dependency-path` pair is what makes the docs job fast. Don't drop one half.

## References

- `mkdocs.yml` — published-site config
- `docs/README.md` — local build instructions
- `docs/Makefile` — `env / html / publish / live / clean`
- `.github/workflows/docs.yaml` — build + deploy + preview pipeline
- [`switchyard-testing-ci`](../switchyard-testing-ci/SKILL.md) — broader CI/validation guidance (ruff, mypy, pytest gates)
- [`switchyard-codebase-exploration`](../switchyard-codebase-exploration/SKILL.md) — load before editing docs that cite specific symbols, file paths, or APIs, so the citations stay accurate
