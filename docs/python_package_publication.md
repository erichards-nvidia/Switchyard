# Python Package Publication

Switchyard has two release channels with separate tag namespaces:

- **Public**: GitHub Actions publishes public releases from root `v*` tags.
- **Internal**: GitLab CI publishes internal-only releases from protected `internal/v*` tags.

Do not mix the channels. Internal releases must not create GitHub Releases, publish to public
PyPI, or expose Artifactory credentials to GitHub.

## Public Release Channel

The public path is owned by `.github/workflows/publish.yml`.

```text
git tag vX.Y.Z
git push origin vX.Y.Z
```

That workflow:

1. Runs lint and tests.
2. Builds the Python distribution.
3. Publishes to public PyPI.
4. Creates a public GitHub Release with `dist/*`.

Use this path only when the release is intended to be public.

## Internal Release Channel

The internal path is owned by `.gitlab-ci.yml` in the GitLab mirror. It runs only for tags matching:

```text
internal/vX.Y.Z
internal/vX.Y.Z-alpha.N
internal/vX.Y.Z-beta.N
internal/vX.Y.Z-rc.N
```

The GitLab project should be a pull mirror of the GitHub repository, with internal release tags
created on GitLab only. This keeps internal release metadata out of the GitHub public release path.

### Version Mapping

The CI helper `scripts/release/set_internal_version.py` derives package versions from the tag:

| Tag | Python version | Cargo version |
|---|---|---|
| `internal/v0.1.1` | `0.1.1` | `0.1.1` |
| `internal/v0.1.1-alpha.20260601` | `0.1.1a20260601` | `0.1.1-alpha.20260601` |
| `internal/v0.1.1-beta.2` | `0.1.1b2` | `0.1.1-beta.2` |
| `internal/v0.1.1-rc.3` | `0.1.1rc3` | `0.1.1-rc.3` |

For internal releases, CI rewrites package metadata before building the artifacts. A committed
version bump is not required for every internal candidate.

### Required GitLab Setup

Configure the GitLab mirror project with:

- Pull mirror from `ssh://git@github.com/NVIDIA-dev/switchyard.git`.
- Protected tag pattern: `internal/v*`.
- Artifactory variables marked protected and masked:
  - `SWITCHYARD_CI_ARTIFACTORY_PYPI_URL`
  - `SWITCHYARD_CI_ARTIFACTORY_PYPI_SIMPLE_URL`
  - `SWITCHYARD_CI_ARTIFACTORY_USER`
  - `SWITCHYARD_CI_ARTIFACTORY_KEY`
- Optional Cargo variables, only if Rust crate publishing is enabled:
  - `SWITCHYARD_CI_ARTIFACTORY_CARGO_URL`

Do not store these Artifactory credentials in GitHub.

### GitLab Pipeline

For `internal/v*` tags, `.gitlab-ci.yml` runs:

```text
validate:internal-release
  -> build:python
  -> publish:python
  -> verify:python-install
```

The validation job runs:

```bash
uv sync --locked
uv run ruff check .
uv run pytest tests/ -v
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

The Python build job runs the internal version helper and then `uv build`. The publish job uploads
`dist/*` to the configured Artifactory PyPI endpoint with `uv publish`. The verify job installs the
published version from the Artifactory simple index and imports `switchyard`.

Cargo publishing is opt-in. `publish:cargo` and `verify:cargo` run only when
`SWITCHYARD_CI_ARTIFACTORY_CARGO_URL` is configured alongside
`SWITCHYARD_CI_ARTIFACTORY_KEY`.

## Internal Release Procedure

1. Merge the release candidate code to GitHub `main`.
2. Wait for the GitLab mirror to sync the target commit.
3. Confirm the target SHA exists in GitLab:

   ```bash
   git fetch gitlab main
   git merge-base --is-ancestor <sha> gitlab/main
   ```

4. Create and push a GitLab-only internal tag:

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

## Guardrails

- Never push an internal release as a root `v*` tag.
- Never force-push or retag an already published version.
- Never publish internal artifacts from GitHub Actions.
- Never put Artifactory credentials in GitHub.
- Keep `internal/v*` protected in GitLab.
- Keep public `v*` protected in GitHub.
- Do not make release publish or verify jobs `allow_failure`.

## Optional Extras

The default install is intentionally slim. Heavier feature sets live behind extras:

```bash
pip install "switchyard[server]"   # FastAPI / Uvicorn endpoints
pip install "switchyard[cli]"      # Interactive CLI / launchers
pip install "switchyard[gpu]"      # RouteLLM support
pip install "switchyard[all]"      # Everything above
```
