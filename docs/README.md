# Switchyard Documentation Site

## Quick start

```bash
cd docs
make env     # create .venv-mkdocs and install dependencies (one-time)
make live    # live-reload server at http://127.0.0.1:8000
```

## Commands

| Command | Description |
|---------|-------------|
| `make env` | Create virtualenv and install requirements |
| `make html` | Build HTML site to `../site/` |
| `make publish` | Strict build — fails on warnings (used in CI) |
| `make live` | Live-reload dev server at http://127.0.0.1:8000 |
| `make clean` | Remove `../site/` and `.venv-mkdocs/` |

## Published pages

This PR intentionally publishes the mature starter set first:

- `GETTING_STARTED.md`
- `ARCHITECTURE.md`
- `claude_code_routing.md`

`mkdocs.yml` controls navigation and excludes the remaining design notes until they are ready for the public docs site.
