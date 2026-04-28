# Nemo Switchyard — Development Guide

Setup, testing, project layout, and contribution conventions for hacking on
Nemo Switchyard itself. If you only want to **use** the package, see
[README.md](README.md).

For deeper architectural docs, see [AGENTS.md](AGENTS.md),
[docs/V2_REFACTOR.md](docs/V2_REFACTOR.md), and
[docs/STRONG_TYPES.md](docs/STRONG_TYPES.md).

## Setup

Clone the repo and run `setup.sh`, which installs [uv](https://github.com/astral-sh/uv)
if needed and creates a `.venv`:

```bash
git clone https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard.git
cd nemo-switchyard

./setup.sh
source .venv/bin/activate
```

### Setup Options

```bash
./setup.sh              # Basic installation
./setup.sh --dev        # Development (pytest, ruff, mypy)
./setup.sh --test       # Dev + Claude CLI + OpenCode CLI
./setup.sh --python 3.12 --dev  # Specify Python version
```

### Direct uv Commands

```bash
uv sync                 # Basic install (creates .venv)
uv sync --extra dev     # Development dependencies
```

## Project Structure

```
nemo-switchyard/
├── nemo_switchyard/
│   ├── __init__.py                        # Public API exports
│   ├── core/                              # V1 core library (no server dependencies)
│   │   ├── nemo_switchyard.py             # Main NemoSwitchyard class
│   │   ├── proxy_context.py               # Shared context for strategy chain
│   │   ├── exceptions.py                  # Custom exceptions
│   │   ├── recipes.py                     # Pre-built strategy configurations
│   │   ├── llm_client.py                  # LLM client abstractions
│   │   ├── cost_estimator.py              # Token-cost bookkeeping
│   │   └── router_plugin.py               # Abstract router plugin interface
│   ├── config/                            # V1 strategy configuration dataclasses
│   │   ├── openai_client.py
│   │   ├── routellm.py
│   │   └── ...
│   ├── server/
│   │   ├── server.py                      # FastAPI app factory and uvicorn launcher
│   │   ├── run_server.py                  # Unified V1 CLI: nemo-switchyard-v1
│   │   ├── endpoint_sets.py               # InboundFormat enum + build_endpoints()
│   │   └── endpoints/
│   │       ├── openai_endpoint.py         # /v1/chat/completions
│   │       ├── openai_responses_endpoint.py # /v1/responses
│   │       ├── anthropic_endpoint.py      # /v1/messages
│   │       └── ...                        # health, models, routing stats
│   ├── foundation/                        # V2 typed chain, CLI, launchers, recipes
│   │   ├── chat_request/                  # Typed request containers
│   │   ├── chat_response/                 # Typed response containers
│   │   ├── translation/                   # Request/response conversion engines
│   │   ├── cli/
│   │   │   ├── switchyard_v2_cli.py       # V2 CLI: nemo-switchyard
│   │   │   ├── config/user_config.py      # User-level defaults + credentials
│   │   │   ├── model_catalog/             # GET /models discovery + default selection
│   │   │   └── tui/                       # Interactive model/config selection
│   │   ├── launchers/                     # Claude Code and Codex supervisors
│   │   ├── infra/                         # SwitchyardV2 roles, backends, endpoints
│   │   ├── server/                        # V2 app factory and shared server plumbing
│   │   └── usage_cases/                   # Production V2 wirings
│   ├── strategy/                          # V1 strategy implementations
│   └── log_format/
│       ├── log_entry.py                   # Abstract base
│       ├── message_history.py             # Conversation history format
│       └── pair.py                        # Request-response pair format
├── examples/                              # Usage examples
├── tests/
│   ├── test_*.py                          # Unit tests
│   └── offline_production_tests/          # End-to-end integration tests
├── benchmark/                             # Benchmark suite (BFCL, HLE, GAIA, etc.)
├── secrets/                               # API keys (git-ignored)
├── setup.sh
└── pyproject.toml
```

## Development Workflow

```bash
./setup.sh --dev
source .venv/bin/activate

# Run unit tests
pytest tests/ -v

# Lint and type check
ruff check .
mypy nemo_switchyard
```

> **Pre-commit gate:** `uv run ruff check .` must pass with zero errors before
> any commit or push. The CI lint job runs the same command.

## Integration Tests

Integration tests run the full server flow with real API calls against the
NVIDIA inference API.

```bash
# Set credentials
export NVIDIA_API_KEY="your-key"
# Or use secrets file:
cp secrets/secrets.template.json secrets/secrets.json

# Run integration tests
pytest tests/offline_production_tests/ -v

# Install test CLI dependencies (Claude CLI, OpenCode CLI)
./setup.sh --test
```

See [tests/offline_production_tests/README.md](tests/offline_production_tests/README.md)
for details.

## Benchmarks

```bash
./setup.sh --benchmark
source .venv/bin/activate

# List available benchmarks
nemo-switchyard-benchmark --list

# Run a specific benchmark
nemo-switchyard-benchmark --benchmark bfcl

# Run all benchmarks
nemo-switchyard-benchmark --all

# Compare against a baseline
nemo-switchyard-benchmark --benchmark bfcl --compare-baseline ./benchmark/results/baseline.json
```

See [benchmark/readme.md](benchmark/readme.md) for details.

## Human-AI Development Convention

This project uses a structured human-AI collaboration model. The table below
defines who leads each phase of work depending on the type of task.

| Task Type | What to do (architecture) | How to do (details, APIs) | Do it (coding) |
|-----------|---------------------------|---------------------------|----------------|
| **Core infra** (pipeline, abstract base classes) | Human Lead | Human Lead | AI Lead |
| **General classes** (e.g. logging processor) | Human Lead | Human <-> AI Co-lead | AI Lead |
| **Testing** (unit, integration) | Human <-> AI Co-lead | AI Lead | AI Lead |
| **General improvement** (grounded in usage cases) | Human Lead | Human <-> AI Co-lead | AI Lead |
| **Bug fixing** (critical logic bugs) | Human <-> AI Co-lead | AI Lead | AI Lead |

**Definitions:**

- **Human Lead** — Human makes the decision. AI may provide information, but the human owns the outcome.
- **Human <-> AI Co-lead** — Human prompts AI, reviews the response, and makes a quick judgment call. Both contribute, but human has final say.
- **AI Lead** — AI drives the work autonomously. Leverage agents to iterate directly on the repo; human reviews the result.
