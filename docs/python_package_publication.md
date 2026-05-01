# Python Package Publication

How `nemo-switchyard` gets built into a wheel and published to PyPI.

The pipeline is tag-driven: bump the version, push a tag, GitHub Actions builds and publishes the wheel to PyPI.

## How to publish a release

There are exactly four steps. Do them in order.

### 1. Bump the version

Update both files — they must agree:

- `pyproject.toml`:
  ```toml
  [project]
  version = "X.Y.Z"
  ```
- `nemo_switchyard/__init__.py`:
  ```python
  __version__ = "X.Y.Z"
  ```

For pre-release builds use PEP 440 dev/rc suffixes (e.g. `0.3.0.dev1`, `0.3.0rc1`). Do not reuse a version that has already been published — PyPI rejects duplicate uploads.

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

Wait for the `main` branch CI to pass.

### 4. Tag and push

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

The tag push triggers the GitHub Actions publish workflow. Watch the progress at the [Actions tab](https://github.com/NVIDIA/nemo-switchyard/actions).

When the workflow finishes green, the wheel is live on [PyPI](https://pypi.org/project/nemo-switchyard/).

## Tag and version conventions

- Tag format is `vX.Y.Z` (the leading `v` is what the publish workflow matches on).
- The version inside `pyproject.toml` is the bare PEP 440 string (`X.Y.Z`, no `v`).
- Pre-releases follow PEP 440: `X.Y.Z.devN`, `X.Y.ZrcN`, `X.Y.ZaN`, `X.Y.ZbN`. Tag them the same way (`v0.3.0.dev1`).
- Once a version has been published, **do not re-tag it** — bump the version instead. PyPI rejects duplicate uploads.

## Installing the published package

Once a release tag has shipped, downstream users install with plain `pip`:

```bash
pip install nemo-switchyard
```

Pin a specific version:

```bash
pip install nemo-switchyard==X.Y.Z
```

### Optional extras

The default install is intentionally slim (no `torch`, no `routellm`). Heavier feature sets live behind extras:

```bash
pip install "nemo-switchyard[gpu]"        # RouteLLM support
pip install "nemo-switchyard[langgraph]"  # V2 LangGraph orchestrator
pip install "nemo-switchyard[benchmark]"  # Benchmarking suite
pip install "nemo-switchyard[gpu,langgraph,benchmark]"  # Everything
```
