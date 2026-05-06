# Dev Folder Index

Complete inventory of development tools, scripts, and resources in `dev/`.

## Structure Overview

```
dev/
├── setup.sh                          # Quick development environment setup
├── Dockerfile                        # Docker image for local development
├── docker-compose.yml               # Local Docker Compose environment
├── .env.example                     # Environment variables template
├── README.md                        # Getting started guide (START HERE)
├── INDEX.md                         # This file
│
├── scripts/                         # Utility scripts
│   ├── run-tests.sh                # Run unit/integration tests
│   ├── run-server.sh               # Start development server
│   └── lint.sh                     # Code quality checks (ruff + mypy)
│
├── docs/                           # Development documentation
│   └── DEVELOPMENT_SETUP.md        # Detailed setup & troubleshooting guide
│
├── benchmarks/                     # Performance benchmarking templates
│   └── latency_benchmark.py        # Latency measurement script
│
└── offline_production_tests/       # Integration tests (requires API keys)
    ├── TODO.md                     # Move back to tests/ when CI ready
    ├── conftest.py                 # Pytest fixtures and setup
    ├── _helpers.py                 # Test utilities
    ├── test_*.py                   # Integration tests (13 files)
    ├── mock_mcp_server.py          # Mock MCP server for testing
    ├── mcp_http_server.py          # MCP HTTP server implementation
    ├── run_claude_trace.sh         # Claude trace test script
    ├── opencode_integration_tests.json  # OpenCode test traces
    └── README.md                   # Integration test documentation
```

## Quick Reference

### Getting Started

1. **First time setup**: `bash dev/setup.sh`
2. **Read the guide**: `dev/README.md`
3. **Detailed setup**: `dev/docs/DEVELOPMENT_SETUP.md`

### Running Things

| Task | Command |
|------|---------|
| Setup environment | `bash dev/setup.sh` |
| Run unit tests | `bash dev/scripts/run-tests.sh unit` |
| Run integration tests | `bash dev/scripts/run-tests.sh integration` |
| Check code quality | `bash dev/scripts/lint.sh all` |
| Start dev server | `bash dev/scripts/run-server.sh passthrough` |
| Docker setup | `docker-compose up` |

### File Descriptions

#### `setup.sh`
Automated development environment setup.
- Checks OS and dependencies
- Installs `uv` package manager
- Creates virtual environment
- Installs all dependencies

**Usage**: `bash dev/setup.sh`

#### `Dockerfile`
Docker image for running Switchyard in a container.
- Based on Python 3.12 slim
- Installs uv and dependencies
- Configurable recipe selection

**Usage**: `docker build -f dev/Dockerfile -t nemo-switchyard:dev .`

#### `docker-compose.yml`
Multi-service Docker Compose setup for local development.
- Switchyard server with hot reload
- Support for passthrough, random_routing, routellm recipes
- Health checks and volume mounts
- Optional test client service

**Usage**: `docker-compose up` or `SWITCHYARD_RECIPE=random_routing docker-compose up`

#### `.env.example`
Environment variables template for developers.
- API key placeholders (OpenAI, Anthropic, NVIDIA)
- Server configuration
- Model selection
- Debug flags

**Usage**: Copy to `.env.local` and fill in your credentials

#### `README.md`
Developer quick start guide.
- Installation options
- Script usage examples
- Docker setup
- Testing instructions
- Code quality requirements
- Common workflows

**Best for**: Getting oriented quickly

#### `docs/DEVELOPMENT_SETUP.md`
Comprehensive development guide.
- Detailed installation steps
- Environment configuration
- Test running and coverage
- IDE setup (VS Code, PyCharm)
- API testing examples
- Troubleshooting

**Best for**: In-depth reference, troubleshooting

#### `scripts/run-tests.sh`
Test runner with options.
```bash
bash dev/scripts/run-tests.sh unit          # Unit tests only
bash dev/scripts/run-tests.sh integration   # Integration tests
bash dev/scripts/run-tests.sh all -v        # All tests, verbose
```

#### `scripts/run-server.sh`
Development server launcher.
```bash
bash dev/scripts/run-server.sh passthrough              # Basic
bash dev/scripts/run-server.sh random_routing --reload  # With auto-reload
bash dev/scripts/run-server.sh routellm --port 5000     # Custom port
```

#### `scripts/lint.sh`
Code quality checker.
```bash
bash dev/scripts/lint.sh check  # Check for errors
bash dev/scripts/lint.sh fix    # Auto-fix
bash dev/scripts/lint.sh all    # Ruff + mypy (strict)
```

#### `benchmarks/latency_benchmark.py`
Performance benchmarking template.
- Measures end-to-end latency
- Warmup and benchmark runs
- Per-request timing
- Percentile reporting (p50, p95, etc.)

**Usage**: `OPENAI_API_KEY=... uv run python dev/benchmarks/latency_benchmark.py`

#### `offline_production_tests/`
Integration test suite (requires API keys).

**Contents**:
- `conftest.py` — Pytest fixtures
- `_helpers.py` — Test utilities
- `test_*.py` — 13 integration test files
- `mock_mcp_server.py` — Mock MCP service
- `mcp_http_server.py` — MCP HTTP implementation
- `run_claude_trace.sh` — Claude trace tests
- `opencode_integration_tests.json` — Test data
- `TODO.md` — Note to move back to tests/ when CI ready
- `README.md` — Integration test guide

**Note**: Temporarily in `dev/` (see `TODO.md` for when to move back)

**Usage**: `OPENAI_API_KEY=... bash dev/scripts/run-tests.sh integration`

## Workflows

### Local Development Loop

```bash
# 1. Setup
bash dev/setup.sh
source .venv/bin/activate

# 2. Make changes
# Edit nemo_switchyard/...

# 3. Check code quality (required before commit)
bash dev/scripts/lint.sh all

# 4. Run tests
bash dev/scripts/run-tests.sh unit

# 5. Start server (optional, for manual testing)
bash dev/scripts/run-server.sh passthrough
```

### Before Committing

```bash
# Required checks
bash dev/scripts/lint.sh check      # Must pass with 0 errors
bash dev/scripts/run-tests.sh unit  # All unit tests must pass

# Optional but recommended
bash dev/scripts/run-tests.sh all   # Full test suite
```

### Docker Development

```bash
# Setup
cp dev/.env.example .env.local
# Edit .env.local with your API keys

# Run
docker-compose up

# In another terminal
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}'
```

## When to Use Each Tool

| Scenario | Use |
|----------|-----|
| First time setup | `dev/setup.sh` |
| Running tests locally | `dev/scripts/run-tests.sh` |
| Checking code quality | `dev/scripts/lint.sh` |
| Starting server for manual testing | `dev/scripts/run-server.sh` |
| Docker-based development | `docker-compose` |
| Performance testing | `dev/benchmarks/latency_benchmark.py` |
| Detailed setup help | `dev/docs/DEVELOPMENT_SETUP.md` |
| Integration test setup | `dev/offline_production_tests/README.md` |

## Important Notes

### Integration Tests (in `dev/offline_production_tests/`)

⚠️ **Currently in `dev/` folder** (temporary location)

- Require external API keys (OpenAI, Anthropic, NVIDIA)
- Will be **moved back to `tests/offline_production_tests/`** when CI/CD is ready
- See `dev/offline_production_tests/TODO.md` for migration plan

### Code Quality Requirements

**Must pass before any commit**:
- `bash dev/scripts/lint.sh check` → 0 errors
- `uv run pytest tests/ -v` → all tests pass

This is enforced by pre-commit hooks (optional but recommended to set up).

### API Keys

Required for:
- Running the server (`dev/scripts/run-server.sh`)
- Integration tests (`dev/scripts/run-tests.sh integration`)
- Docker Compose (`docker-compose up`)

Set via `.env.local` or environment variables:
```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export NVIDIA_API_KEY=nvapi-...
```

## Troubleshooting Quick Links

See `dev/docs/DEVELOPMENT_SETUP.md` for:
- Import errors in IDE
- mypy not found
- Tests fail with API errors
- Docker permission denied
- Pre-commit hook failures

## Related Documentation

- **README.md** — Quick start for developers
- **../README.md** — User-facing documentation
- **../CONTRIBUTING.md** — Contribution guidelines
- **../docs/ARCHITECTURE.md** — System architecture
- **../docs/V2_REFACTOR.md** — V2 design details
- **../docs/STRONG_TYPES.md** — Type system guide

## Support

- **Questions about setup**: See `dev/docs/DEVELOPMENT_SETUP.md`
- **Questions about architecture**: See `../docs/`
- **Bug reports**: Create GitHub issue
- **Contributing**: Read `../CONTRIBUTING.md`
