# Contributing to Nemo Switchyard

Thank you for your interest in contributing! This document outlines the development workflow, testing practices, and code standards.

## Setup

See [DEVELOPMENT.md](DEVELOPMENT.md) for full setup instructions.

Quick start:

```bash
git clone https://github.com/NVIDIA/nemo-switchyard.git
cd nemo-switchyard
./setup.sh --dev
source .venv/bin/activate
```

## Development Workflow

### 1. Branch naming

Use one of these prefixes for clarity:

- `feature/...` — new functionality
- `fix/...` — bug fixes
- `docs/...` — documentation updates
- `refactor/...` — non-functional code changes
- `test/...` — test additions or improvements

Example: `feature/add-new-router-backend` or `fix/async-context-leak`

### 2. Code standards

All code must pass these gates before a PR is merged:

```bash
# Linting — zero errors required
uv run ruff check .

# Type checking — strict mode
uv run mypy nemo_switchyard

# Tests — no failures
uv run pytest tests/ -v
```

These commands run in CI on every push. **Fix linting errors locally before pushing:**

```bash
uv run ruff check --fix .
```

### 3. Commit messages

Use clear, imperative messages:

- ✓ `fix: Handle async context cleanup in ProxyContext`
- ✓ `feat: Add RouteLLM backend wrapper`
- ✗ `Fixed stuff` / `Updated code`

Start with one of:

- `feat:` — new feature
- `fix:` — bug fix
- `docs:` — documentation
- `refactor:` — code structure (no behavior change)
- `test:` — test additions
- `perf:` — performance improvement
- `chore:` — tooling, dependencies, CI

### 4. Pull request process

1. **Create a feature branch** off `main`:
   ```bash
   git checkout -b feature/your-feature
   ```

2. **Write tests** for new functionality or bug fixes. Tests live in `tests/`:
   - Unit tests: `tests/test_*.py`
   - Integration tests: `tests/offline_production_tests/`
   - V2-specific: `tests/v2/`

3. **Run the full test suite locally** before pushing:
   ```bash
   uv run ruff check .
   uv run mypy nemo_switchyard
   uv run pytest tests/ -v
   ```

4. **Push and open a PR** on GitHub. Include:
   - Clear description of the change and why
   - Link to any related issues (e.g., "Closes #42")
   - Test coverage notes

5. **Address review feedback** — push additional commits (don't force-push unless explicitly asked).

6. **Squash and merge** when approved. One commit per feature keeps history clean.

## Testing

### Unit tests (fast, no API keys)

```bash
uv run pytest tests/ -v
```

### Integration tests (requires API keys)

Integration tests hit live LLM APIs. Before running:

```bash
export NVIDIA_API_KEY="your-key"
# or configure secrets.json:
cp secrets/secrets.template.json secrets/secrets.json
# edit to add credentials
```

Then:

```bash
uv run pytest tests/offline_production_tests/ -v
```

See [tests/offline_production_tests/README.md](tests/offline_production_tests/README.md) for details.

## Architecture

See [AGENTS.md](AGENTS.md) for the full architecture guide. Key points:

- **V2 only** — all new features go in `nemo_switchyard/foundation/`
- **Typed requests/responses** — use `ChatRequest` and `ChatResponse` subtypes
- **Four-role chain** — `RequestProcessor` → `LLMBackend` → `ResponseProcessor` → `ResponseTranslator`
- **Recipes** — pre-built chains in `foundation/infra/recipes.py`

When adding a new component:

1. Decide the role: RequestProcessor, LLMBackend, ResponseProcessor, or ResponseTranslator
2. Subclass the ABC from `foundation/infra/roles.py`
3. Put implementation in `foundation/infra/` or under `foundation/usage_cases/<feature>/`
4. Add tests in `tests/` or `tests/v2/`
5. Export from `__init__.py` and update `__all__`

## Documentation

- **Code comments** — explain the *why*, not the *what*. One line max unless complex.
- **Docstrings** — include for public APIs. Format: one-line summary, blank line, details, examples.
- **README** — keep in sync with CLI surface (commands, flags, new subcommands).
- **docs/** — architecture, design decisions, advanced usage.

## Questions?

- **Setup issues?** See [DEVELOPMENT.md](DEVELOPMENT.md)
- **Architecture questions?** See [AGENTS.md](AGENTS.md)
- **Design docs?** See [docs/](docs/)
- **Report a bug?** [Open an issue](https://github.com/NVIDIA/nemo-switchyard/issues)

## Code of Conduct

We are committed to providing a welcoming and inclusive environment. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Signing Your Work

* We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

  * Any contribution which contains commits that are not Signed-Off will not be accepted.

* To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:

  ```bash
  $ git commit -s -m "Add cool feature."
  ```

  This will append the following to your commit message:

  ```
  Signed-off-by: Your Name <your@email.com>
  ```

* Full text of the DCO (https://developercertificate.org/):

  ```
    Developer Certificate of Origin
    Version 1.1

    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

    Everyone is permitted to copy and distribute verbatim copies of this
    license document, but changing it is not allowed.


    Developer's Certificate of Origin 1.1

    By making a contribution to this project, I certify that:

    (a) The contribution was created in whole or in part by me and I
        have the right to submit it under the open source license
        indicated in the file; or

    (b) The contribution is based upon previous work that, to the best
        of my knowledge, is covered under an appropriate open source
        license and I have the right under that license to submit that
        work with modifications, whether created in whole or in part
        by me, under the same open source license (unless I am
        permitted to submit under a different license), as indicated
        in the file; or

    (c) The contribution was provided directly to me by some other
        person who certified (a), (b) or (c) and I have not modified
        it.

    (d) I understand and agree that this project and the contribution
        are public and that a record of the contribution (including all
        personal information I submit with it, including my sign-off) is
        maintained indefinitely and may be redistributed consistent with
        this project or the open source license(s) involved.
  ```

