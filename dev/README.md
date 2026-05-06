# Nemo Switchyard Development Guide

This directory contains development tools, utilities, and documentation for contributing to Nemo Switchyard.

## Quick Start

### 1. Install Development Dependencies

```bash
# From the repository root
bash dev/setup.sh
source .venv/bin/activate
```

Or use `uv` directly:

```bash
uv sync --all-extras
```

### 2. Configure API Keys

Copy the environment template and add your credentials:

```bash
cp dev/.env.example .env.local
# Edit .env.local with your API keys
```

### 3. Run the Development Server

```bash
bash dev/scripts/run-server.sh passthrough
# Or: random_routing, routellm
```

The server will start on `http://localhost:4000`.

## Scripts

### `dev/scripts/run-tests.sh`
Run the test suite:

```bash
bash dev/scripts/run-tests.sh unit          # Unit tests only
bash dev/scripts/run-tests.sh integration   # Integration tests (requires API keys)
bash dev/scripts/run-tests.sh all           # All tests
bash dev/scripts/run-tests.sh unit -v       # Verbose output
```

### `dev/scripts/lint.sh`
Check and fix code style:

```bash
bash dev/scripts/lint.sh check  # Check for errors (fails if found)
bash dev/scripts/lint.sh fix    # Auto-fix errors
bash dev/scripts/lint.sh all    # Ruff + mypy (strict mode)
```

### `dev/scripts/run-server.sh`
Start the development server:

```bash
bash dev/scripts/run-server.sh passthrough              # Single backend
bash dev/scripts/run-server.sh random_routing           # Two models
bash dev/scripts/run-server.sh routellm                 # Intelligent routing
bash dev/scripts/run-server.sh passthrough --port 5000 # Custom port
bash dev/scripts/run-server.sh routellm --reload        # Auto-reload
```

## Docker Development

### Quick Start with Docker

```bash
# Passthrough mode (default)
docker-compose up

# Random routing
SWITCHYARD_RECIPE=random_routing docker-compose up

# RouteLLM
SWITCHYARD_RECIPE=routellm docker-compose up

# Custom model selection
STRONG_MODEL=gpt-4o WEAK_MODEL=gpt-4o-mini docker-compose up
```

The server will be available at `http://localhost:4000`.

### Build and Run Manually

```bash
docker build -f dev/Dockerfile -t nemo-switchyard:dev .
docker run -p 4000:4000 \
  -e OPENAI_API_KEY=$OPENAI_API_KEY \
  nemo-switchyard:dev
```

## Testing

### Run Unit Tests

```bash
bash dev/scripts/run-tests.sh unit
# or
uv run pytest tests/ -v
```

### Run Integration Tests

Requires API keys (OpenAI, Anthropic, or NVIDIA).

**Note**: Integration tests are currently in `dev/offline_production_tests/` (temporary). When CI is ready to run them, they'll be moved back to `tests/offline_production_tests/` and integrated into the GitHub Actions pipeline. See `dev/offline_production_tests/TODO.md`.

```bash
bash dev/scripts/run-tests.sh integration
# or
OPENAI_API_KEY=... uv run pytest dev/offline_production_tests/ -v
```

### Run Specific Test

```bash
uv run pytest tests/test_switchyard_v2.py::test_passthrough_recipe -v
```

## Code Quality

### Linting

Code must pass `ruff` checks before commit:

```bash
bash dev/scripts/lint.sh check
# or
uv run ruff check nemo_switchyard tests
```

Auto-fix where possible:

```bash
bash dev/scripts/lint.sh fix
# or
uv run ruff check --fix nemo_switchyard tests
```

### Type Checking

Full type checking with mypy (strict mode):

```bash
bash dev/scripts/lint.sh all
# or
uv run mypy nemo_switchyard
```

## Common Workflows

### Add a New RequestProcessor

1. Create `nemo_switchyard/foundation/<feature>/<feature>_request_processor.py`
2. Subclass `RequestProcessor` from `foundation.infra.roles`
3. Implement `async process(ctx: ProxyContext, request: ChatRequest) -> ChatRequest`
4. Add tests in `tests/test_<feature>_request_processor.py`
5. Wire into a recipe in `foundation/infra/recipes.py`

### Add a New ResponseProcessor

1. Create `nemo_switchyard/foundation/<feature>/<feature>_response_processor.py`
2. Subclass `ResponseProcessor` from `foundation.infra.roles`
3. Implement `async process(ctx: ProxyContext, response: ChatResponse) -> ChatResponse`
4. Add tests in `tests/test_<feature>_response_processor.py`
5. Wire into a recipe in `foundation/infra/recipes.py`

### Add a New LLMBackend

1. Create `nemo_switchyard/foundation/usage_cases/<feature>/<feature>_llm_backend.py`
2. Subclass `LLMBackend` from `foundation.infra.roles`
3. Implement `async call(ctx: ProxyContext, request: ChatRequest) -> ChatResponse`
4. Add tests in `tests/test_<feature>_llm_backend.py`
5. Create a factory in `foundation/routing/<feature>_recipe.py`

## Project Structure

```
nemo_switchyard/              # Core library
├── foundation/               # V2 stack (typed, async-first)
│   ├── infra/               # Chain executor, role ABCs, built-in backends
│   ├── routing/             # Recipe factories (passthrough, random_routing, routellm)
│   ├── processors/          # Request/response processors
│   ├── backends/            # LLM backends
│   ├── translators/         # Response translators
│   ├── chat_request/        # Typed request hierarchy
│   ├── chat_response/       # Typed response hierarchy
│   └── translation/         # Format translation engines
└── ...

tests/                        # Test suite
├── test_*.py               # Unit tests
└── offline_production_tests/ # Integration tests (requires API keys)

dev/                         # Development tools
├── setup.sh                # Setup script
├── docker-compose.yml      # Local Docker environment
├── Dockerfile              # Docker image
├── scripts/                # Utility scripts
├── docs/                   # Design docs & references
└── benchmarks/             # Benchmark templates
```

## Resources

- **Architecture**: See `../docs/ARCHITECTURE.md`
- **V2 Design**: See `../docs/V2_REFACTOR.md`
- **Type System**: See `../docs/STRONG_TYPES.md`
- **Contributing**: See `../CONTRIBUTING.md`

## Troubleshooting

### "mypy is not found"
Install dev dependencies: `uv sync --all-extras`

### "Tests fail with API key error"
Set credentials: `export OPENAI_API_KEY=...` or `export ANTHROPIC_API_KEY=...`

### "Docker build fails"
Ensure you're in the repo root: `cd /path/to/switchyard && docker-compose up`

### "Pre-commit hook fails"
Run `bash dev/scripts/lint.sh fix` before committing.

## Getting Help

- **Architecture questions**: See `AGENTS.md` and `CLAUDE.md`
- **Bug reports**: Open an issue on GitHub
- **Contributing**: See `../CONTRIBUTING.md`
