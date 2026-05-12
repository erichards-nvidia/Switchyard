# Switchyard Documentation Site

## Quick start

```bash
cd docs
make env     # uv sync --only-group docs
make live    # live-reload server at http://127.0.0.1:8000
```

`uv` must be installed; see project Setup in `AGENTS.md`.

## Commands

| Command | Description |
|---------|-------------|
| `make env` | Sync the `docs` dependency group via `uv sync --only-group docs` |
| `make html` | Build HTML site to `../site/` |
| `make publish` | Strict build — fails on warnings (used in CI) |
| `make live` | Live-reload dev server at http://127.0.0.1:8000 |
| `make clean` | Remove `../site/` |

## Published pages

The published nav is the mature starter set:

- `GETTING_STARTED.md`
- `ARCHITECTURE.md`
- `claude_code_routing.md`

`mkdocs.yml` controls navigation and excludes the remaining design notes from the public site.
