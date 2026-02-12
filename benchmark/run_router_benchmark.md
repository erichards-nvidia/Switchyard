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

Set the API key for the model provider your strong/weak models use:

```bash
# For OpenAI models (gpt-4o, gpt-4o-mini, etc.)
export OPENAI_API_KEY="sk-..."

# For Anthropic models (if using as strong/weak)
export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## Workflow 1: Single-Command Automated (Recommended)

A single command that handles everything: starts the router server, runs TerminalBench, prints results, saves results, and stops the server.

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

### What happens under the hood

1. Starts the router server as a subprocess on port 4000
2. Polls `/health` until the server is ready
3. Runs `tb run` with `OPENAI_BASE_URL=http://127.0.0.1:4000/v1`
4. Parses and prints results to stdout
5. Saves results to `benchmark/results/`
6. Stops the server and cleans up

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

## Workflow 2: Two-Terminal Manual Approach

For debugging, development, or when you want full control over each component.

### Terminal 1: Start the router server

```bash
cd nemo-switchyard

# Default: bert router, gpt-4o (strong), gpt-4o-mini (weak), threshold 0.3
python -m nemo_switchyard.server.run_router_server

# Or with custom configuration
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
export OPENAI_API_KEY="your-key"   # tb needs this even though the server handles auth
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

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--strong-model` | `gpt-4o` | Model for complex queries |
| `--weak-model` | `gpt-4o-mini` | Model for simple queries |
| `--router-type` | `bert` | Router algorithm (`bert`, `causal_llm`, `mf`, `sw_ranking`) |
| `--threshold` | `0.3` | Routing threshold (0.0 = always strong, 1.0 = always weak) |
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
- Custom: prefix with `openai/` and set `api_base`
