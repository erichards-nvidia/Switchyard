# Development Setup Guide

Complete guide for setting up your development environment.

## Prerequisites

- **Python 3.10+** (3.12 recommended)
- **Git**
- **uv** package manager (installed automatically by setup.sh)

## Installation

### Option 1: Automated Setup (Recommended)

```bash
bash dev/setup.sh
source .venv/bin/activate
```

This will:
1. Check OS and dependencies (Xcode for macOS, etc.)
2. Verify Python 3.10+ is installed
3. Install `uv` if not present
4. Create a virtual environment
5. Install all dependencies including dev tools

### Option 2: Manual with uv

```bash
# Basic dependencies
uv sync

# With dev tools (tests, linting, type checking)
uv sync --all-extras
```

### Option 3: Docker

```bash
# Start dev environment
docker-compose up

# Or run a command
docker-compose run --rm switchyard bash
```

## Environment Configuration

### Create .env.local

```bash
cp dev/.env.example .env.local
```

Then edit `.env.local` with your credentials:

```bash
# OpenAI
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1

# Or Anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Or NVIDIA
NVIDIA_API_KEY=nvapi-...
```

### Development Mode Flags

```bash
# Enable debug logging
DEBUG=true

# Specific log level
LOG_LEVEL=debug

# Custom port
SWITCHYARD_PORT=5000
```

## Running Tests

### All Tests

```bash
bash dev/scripts/run-tests.sh all
# or
uv run pytest tests/ tests/offline_production_tests/ -v
```

### Unit Tests Only (No API Keys Required)

```bash
bash dev/scripts/run-tests.sh unit
# or
uv run pytest tests/ -v
```

### Integration Tests (Requires API Keys)

**Note**: Currently in `dev/offline_production_tests/` (temporary location until CI is ready).

```bash
bash dev/scripts/run-tests.sh integration
# or
OPENAI_API_KEY=... uv run pytest dev/offline_production_tests/ -v
```

### Single Test

```bash
uv run pytest tests/test_switchyard_v2.py::test_passthrough_recipe -v
```

### Test Coverage

```bash
uv run pytest tests/ --cov=nemo_switchyard --cov-report=html
# Opens htmlcov/index.html in browser
```

## Code Quality

### Linting

Required before every commit:

```bash
bash dev/scripts/lint.sh check
```

Auto-fix where possible:

```bash
bash dev/scripts/lint.sh fix
```

### Type Checking

Full type checking (mypy, strict mode):

```bash
bash dev/scripts/lint.sh all
# or
uv run mypy nemo_switchyard
```

### Pre-commit Hooks

Optional: Set up git hooks to auto-check before commits:

```bash
uv run pre-commit install
# Now `git commit` will check lint + types automatically
```

## Running the Development Server

### Basic Usage

```bash
bash dev/scripts/run-server.sh passthrough
```

Server runs at `http://localhost:4000`.

### With Different Recipes

```bash
bash dev/scripts/run-server.sh random_routing
bash dev/scripts/run-server.sh routellm
```

### With Auto-Reload

```bash
bash dev/scripts/run-server.sh passthrough --reload
```

Changes to `nemo_switchyard/` trigger automatic restart.

### Custom Configuration

```bash
bash dev/scripts/run-server.sh passthrough --port 5000 --debug
```

## Testing API Calls

### Using curl

```bash
# OpenAI Chat Completions format
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello"}]
  }'

# Anthropic Messages format
curl -X POST http://localhost:4000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-3-5-sonnet-20241022",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Hello"}]
  }'

# OpenAI Responses API format
curl -X POST http://localhost:4000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "modalities": ["text"],
    "input": [{"type": "text", "text": "Hello"}]
  }'
```

### Using Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:4000/v1", api_key="dummy")
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

## IDE Setup

### VS Code

Install extensions:
- Python (ms-python.python)
- Pylance (ms-python.vscode-pylance)
- Ruff (charliermarsh.ruff)

Add to `.vscode/settings.json`:

```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python",
  "python.linting.pylintEnabled": false,
  "python.linting.flake8Enabled": false,
  "[python]": {
    "editor.formatOnSave": true,
    "editor.codeActionsOnSave": {
      "source.fixAll": true
    }
  }
}
```

### PyCharm

1. Go to **Settings** → **Project** → **Python Interpreter**
2. Click gear icon → **Add**
3. Select **Existing Environment**
4. Choose `.venv/bin/python`

## Troubleshooting

### Import errors in IDE

```bash
# Reinstall with IDE's Python interpreter
uv sync --python $(which python3.12)
```

### "mypy not found" in pre-commit

```bash
uv sync --all-extras
uv run pre-commit run --all-files
```

### Tests fail with API errors

Ensure API keys are set:

```bash
echo "OPENAI_API_KEY: $OPENAI_API_KEY"
echo "ANTHROPIC_API_KEY: $ANTHROPIC_API_KEY"
```

### Docker permission denied

```bash
# Run without sudo, or add user to docker group
sudo usermod -aG docker $USER
newgrp docker
```

## Next Steps

1. **Run tests**: `bash dev/scripts/run-tests.sh unit`
2. **Start server**: `bash dev/scripts/run-server.sh passthrough`
3. **Check code quality**: `bash dev/scripts/lint.sh all`
4. **Read docs**: `../docs/V2_REFACTOR.md`, `../docs/ARCHITECTURE.md`
5. **Make changes**: Pick an issue, create a branch, submit PR

See `../CONTRIBUTING.md` for pull request guidelines.
