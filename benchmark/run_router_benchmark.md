# Run Router Benchmark

Step-by-step guide to benchmark the NemoSwitchyard router (RouteLLM) on TerminalBench 2.0.

The router dynamically routes each LLM request to either a strong (expensive) or weak (cheap) model based on query complexity. This benchmark measures whether routing preserves task completion quality compared to always using the strong model.

## Architecture

```
tb run (Terminus-2 agent)
  |
  | OPENAI_BASE_URL=http://localhost:4000/v1
  v
Switchyard Router Server (:4000)
  |
  | RouteLLM Controller scores query complexity
  |
  +---> Strong Model API  (complex queries)
  +---> Weak Model API    (simple queries)
```

TerminalBench runs tasks in Docker containers. The Terminus-2 agent makes LLM calls via `OPENAI_BASE_URL`. The switchyard router server sits at that URL and routes each request to the appropriate model.

## Prerequisites

### 1. Install nemo-switchyard

```bash
cd nemo-switchyard
uv pip install -e ".[dev]"
```

This installs the core library including `routellm[serve]`, `fastapi`, `uvicorn`, and `openai`.

### 2. Install Terminal-Bench CLI

```bash
uv tool install terminal-bench
```

Verify:

```bash
tb --version
```

### 3. Docker

Docker must be installed and running (TerminalBench tasks run in containers).

```bash
docker info
```

### 4. Git

```bash
git --version
```

### 5. API Keys

The router server resolves API credentials in this order:

1. CLI args (`--api-key`, `--api-base`)
2. `secrets/secrets.json` (auto-loaded if present)
3. Environment variables (`OPENAI_API_KEY`)

**Option A: secrets.json (recommended)**

If `secrets/secrets.json` exists, the router server loads `api_key` and `base_url` from it automatically. No env vars needed.

```json
{
  "nvidia": {
    "api_key": "sk-...",
    "base_url": "https://inference-api.nvidia.com/v1",
    "model": "nvidia/openai/gpt-oss-120b"
  }
}
```

**Option B: environment variables**

```bash
export OPENAI_API_KEY="sk-..."
```

---

## Workflow 1: Single-Command Automated (Recommended)

A single command that handles everything: starts the router server, runs TerminalBench 2.0, prints results, saves results, and stops the server.

### Smoke test (~2 min)

```bash
python run_proxy_benchmark.py \
  --benchmark terminalbench2 \
  --recipe routellm \
  --strong-model gpt-4o \
  --weak-model gpt-4o-mini \
  --threshold 0.3 \
  --smoke-test
```

### Full TerminalBench 2.0 run (~2-6 hours)

```bash
python run_proxy_benchmark.py \
  --benchmark terminalbench2 \
  --recipe routellm \
  --strong-model gpt-4o \
  --weak-model gpt-4o-mini \
  --threshold 0.3
```

### Compare router vs direct strong model

```bash
python run_proxy_benchmark.py \
  --benchmark terminalbench2 \
  --recipe routellm \
  --strong-model gpt-4o \
  --weak-model gpt-4o-mini \
  --threshold 0.3 \
  --compare-baseline
```

### With a custom API base (e.g. NVIDIA NIM endpoint)

```bash
python run_proxy_benchmark.py \
  --benchmark terminalbench2 \
  --recipe routellm \
  --strong-model gpt-4o \
  --weak-model gpt-4o-mini \
  --api-base https://inference-api.nvidia.com/v1 \
  --threshold 0.3
```

### What happens under the hood

1. Starts the router server as a subprocess on port 4000
2. The router server loads API credentials from `secrets/secrets.json` (or env vars)
3. Polls `/health` until the server is ready
4. Runs `tb run --agent terminus-2` with `OPENAI_BASE_URL=http://127.0.0.1:4000/v1`
5. Parses and prints results to stdout
6. Saves results to `benchmark/results/`
7. Stops the server and cleans up

### Sweep across thresholds

To understand the quality/cost tradeoff, run at multiple thresholds:

```bash
for threshold in 0.0 0.3 0.5 0.7 1.0; do
  echo "=== Threshold: $threshold ==="
  python run_proxy_benchmark.py \
    --benchmark terminalbench2 \
    --recipe routellm \
    --strong-model gpt-4o \
    --weak-model gpt-4o-mini \
    --threshold $threshold \
    --smoke-test
done
```

- `threshold=0.0` -- all requests go to strong model (baseline score)
- `threshold=1.0` -- all requests go to weak model (lower bound)
- Values in between show the router's quality preservation at reduced cost

---

## Workflow 2: Two-Terminal Manual Approach (Recommended)

For full real-time progress visibility and the ability to restart either side independently.

> **See also:** [docs/terminal_bench_testing.md](../docs/terminal_bench_testing.md) for a detailed step-by-step guide and troubleshooting.

### Terminal 1: Start the router server

Use the helper script, which handles dependency checks, credential resolution, health waiting, and prints the exact `tb run` command to copy-paste:

```bash
cd nemo-switchyard

# Default configuration (reads secrets/secrets.json automatically)
python run_routellm_server.py

# Custom models and threshold
python run_routellm_server.py \
  --strong-model gpt-4o \
  --weak-model gpt-4o-mini \
  --threshold 0.5

# Explicit port
python run_routellm_server.py --port 4001
```

Or start the server module directly (no dependency checks or ready banner):

```bash
python -m nemo_switchyard.server.run_router_server \
  --strong-model gpt-4o \
  --weak-model gpt-4o-mini \
  --router-type bert \
  --threshold 0.3 \
  --port 4000
```

Wait for the log line:

```
INFO: NemoSwitchyard server ready with strategies: [...]
INFO: Uvicorn running on http://0.0.0.0:4000
```

Verify:

```bash
curl http://localhost:4000/health
# {"status": "ok"}
```

### Terminal 2: Run TerminalBench

```bash
cd nemo-switchyard

export OPENAI_BASE_URL="http://127.0.0.1:4000/v1"
export OPENAI_API_KEY="dummy"   # tb needs this set, but the server handles actual auth
```

Smoke test (single task, ~2 min):

```bash
tb run \
  --dataset terminal-bench-core==head \
  --agent terminus-2 \
  --model openai/gpt-4o \
  --task-id hello-world
```

Full TerminalBench 2.0 run (~2-6 hours):

```bash
tb run \
  --dataset terminal-bench-core==head \
  --agent terminus-2 \
  --model openai/gpt-4o
```

The `--model` name is passed to the server, but the RouteLLM strategy overrides it with the router -- the server decides which actual model to use.

### Read results

TerminalBench prints results to stdout after completion:

```
Passed: 45/89
Score: 50.6%
```

Results are also saved by `tb` in its default output directory. Check `tb run --help` for the `--output-dir` flag.

### Stop the server

Press `Ctrl+C` in Terminal 1, or:

```bash
kill $(lsof -t -i:4000)
```

---

## Configuration Reference

### `run_proxy_benchmark.py` arguments

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--benchmark` | (required) | Benchmark to run: `terminalbench`, `terminalbench2`, `swebench`, `bfcl`, `hle`, `gaia`, `all` |
| `--recipe` | `openai` | Switchyard recipe: `routellm`, `openai`, `anthropic` |
| `--strong-model` | `gpt-4o` | Strong model for complex queries (routellm recipe only) |
| `--weak-model` | `gpt-4o-mini` | Weak model for simple queries (routellm recipe only) |
| `--router-type` | `bert` | Router algorithm (routellm recipe only) |
| `--threshold` | `0.3` | Routing threshold 0.0-1.0 (routellm recipe only) |
| `--api-base` | (none) | Custom API base URL, passed to the router server |
| `--api-key` | `OPENAI_API_KEY` | API key (falls back to env var) |
| `--port` | `4000` | Server port |
| `--smoke-test` | off | Run minimal samples for quick validation |
| `--compare-baseline` | off | Also run against direct OpenAI API for comparison |

### `run_router_server.py` arguments

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--strong-model` | `gpt-4o` | Model for complex queries |
| `--weak-model` | `gpt-4o-mini` | Model for simple queries |
| `--router-type` | `bert` | Router algorithm (`bert`, `causal_llm`, `mf`, `sw_ranking`) |
| `--threshold` | `0.3` | Routing threshold (0.0 = always strong, 1.0 = always weak) |
| `--api-key` | auto | Falls back to `secrets/secrets.json`, then `OPENAI_API_KEY` env var |
| `--api-base` | auto | Falls back to `secrets/secrets.json` |
| `--port` | `4000` | Server port |

### Router types

- **`bert`** (recommended): Local BERT classifier. No extra API calls for routing. Fast.
- **`causal_llm`**: Local causal LM for routing.
- **`mf`**: Matrix factorization. Requires `OPENAI_API_KEY` for embeddings.
- **`sw_ranking`**: SW ranking. Requires `OPENAI_API_KEY` for embeddings.

### Threshold tuning

- `0.0` -- all requests go to strong model (baseline, highest quality, highest cost)
- `0.3` -- recommended for coding/agentic tasks (~70-80% strong)
- `0.5` -- balanced routing
- `0.7` -- aggressive cost saving (~25% strong)
- `1.0` -- all requests go to weak model (lowest quality, lowest cost)

## Troubleshooting

### "terminal-bench not installed"

```bash
uv tool install terminal-bench
```

### "Docker daemon not running"

```bash
# macOS
open -a Docker

# Linux
sudo systemctl start docker
```

### Server fails to start

Check if port 4000 is already in use:

```bash
lsof -i :4000
```

Use a different port:

```bash
python -m nemo_switchyard.server.run_router_server --port 4001
```

### RouteLLM model download

On first run, the `bert` router downloads a small classifier model (~100MB). This is one-time and cached.

### LiteLLM model not found

Ensure the model names are valid LiteLLM identifiers:
- OpenAI: `gpt-4o`, `gpt-4o-mini`, `gpt-4-turbo`
- Anthropic: `anthropic/claude-sonnet-4-20250514`
- Custom: prefix with `openai/` and set `--api-base`
