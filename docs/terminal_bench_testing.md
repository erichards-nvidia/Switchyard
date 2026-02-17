# TerminalBench Testing Guide

How to run TerminalBench against the RouteLLM router to measure task completion quality under cost-saving routing.

## Architecture

```
Terminal 2: ./run_terminal_bench.sh
  |
  | runs tb with OPENAI_BASE_URL=http://127.0.0.1:4000/v1
  | prints routing stats when done
  v
Terminal 1: python run_routellm_server.py (:4000)
  |
  | BERT classifier scores query complexity
  |
  +--> Strong Model API  (complex queries)
  +--> Weak Model API    (simple queries)
```

TerminalBench runs tasks inside Docker containers. The Terminus-2 agent makes LLM calls via `OPENAI_BASE_URL`. The RouteLLM router server sits at that URL and routes each request to either the strong or weak model based on query complexity.

You run the server in one terminal and `run_terminal_bench.sh` in another. This way you get full real-time progress output from `tb` and can restart either side independently.

## Prerequisites

### 1. Python environment

```bash
cd nemo-switchyard
uv pip install -e ".[dev]"
```

### 2. Terminal-Bench CLI

```bash
uv tool install terminal-bench
```

### 3. Docker

Docker must be installed and running (TerminalBench tasks run in containers).

```bash
docker info
```

### 4. API keys

The router server resolves credentials in this order:

1. CLI flags (`--api-key`, `--api-base`)
2. `secrets/secrets.json` (auto-loaded if present)
3. Environment variables (`NVIDIA_API_KEY`, `OPENAI_API_KEY`)

**Recommended:** copy the template and fill in your key:

```bash
cp secrets/secrets.template.json secrets/secrets.json
# edit secrets/secrets.json
```

## Quick Start

### Step 1: Start the server

```bash
python run_routellm_server.py
```

Wait for the banner that says **"Server is ready!"**. The script prints the exact `tb run` commands to copy-paste.

### Step 2: Run TerminalBench (in a separate terminal)

Use the helper script `run_terminal_bench.sh` which handles environment setup, pre-flight checks, and prints routing stats after the run.

**Smoke test** (single task, ~2 min):

```bash
./run_terminal_bench.sh --smoke
```

**Full run** (~2-6 hours):

```bash
./run_terminal_bench.sh
```

**Specific task:**

```bash
./run_terminal_bench.sh --task-id my-task
```

The script automatically sets `OPENAI_BASE_URL` and `OPENAI_API_KEY`, resets routing stats before the run, and prints a stats summary when done.

<details>
<summary>Manual tb commands (without the helper script)</summary>

```bash
OPENAI_BASE_URL=http://127.0.0.1:4000/v1 \
OPENAI_API_KEY=dummy \
tb run \
  --dataset terminal-bench-core==0.1.1 \
  --agent terminus-2 \
  --model openai/gpt-4o \
  --task-id hello-world
```

Full run:

```bash
OPENAI_BASE_URL=http://127.0.0.1:4000/v1 \
OPENAI_API_KEY=dummy \
tb run \
  --dataset terminal-bench-core==0.1.1 \
  --agent terminus-2 \
  --model openai/gpt-4o
```

- `OPENAI_API_KEY=dummy` -- required by `tb` but the router server handles actual authentication.
- `--model openai/gpt-4o` -- cosmetic; the RouteLLM router overrides this and routes to the strong/weak model based on query complexity.

</details>

### Step 3: Read the results

`tb` prints per-task pass/fail as it runs and a final summary when done:

```
Passed: 45/89
Score: 50.6%
```

When using `run_terminal_bench.sh`, routing statistics are printed automatically after the run finishes (the script resets stats before the run so the numbers reflect only this run).

### Step 4: Check routing stats (optional)

If you need to check stats mid-run, or are running `tb` manually without the helper script, you can query the stats endpoint at any time:

```bash
curl -s http://127.0.0.1:4000/v1/routing/stats | python -m json.tool
```

Example output:

```json
{
    "total_requests": 142,
    "total_tokens": {
        "prompt": 385200,
        "completion": 94800,
        "total": 480000,
        "reasoning": 31200,
        "cached": 54000
    },
    "strong": {
        "model": "openai/aws/anthropic/claude-opus-4-5",
        "request_count": 98,
        "request_pct": 69.01,
        "prompt_tokens": 290000,
        "completion_tokens": 72000,
        "total_tokens": 362000,
        "token_pct": 75.42,
        "reasoning_tokens": 31200,
        "cached_tokens": 42000
    },
    "weak": {
        "model": "openai/nvidia/nvidia/nemotron-super-3-preview",
        "request_count": 44,
        "request_pct": 30.99,
        "prompt_tokens": 95200,
        "completion_tokens": 22800,
        "total_tokens": 118000,
        "token_pct": 24.58,
        "reasoning_tokens": 0,
        "cached_tokens": 12000
    }
}
```

Key fields:
- `request_pct` -- percentage of requests routed to each model
- `token_pct` -- percentage of total tokens consumed by each model
- `prompt_tokens` -- all input tokens (user/system messages, tool definitions, tool results, cached tokens)
- `completion_tokens` -- all output tokens (text content, tool-call arguments, reasoning/thinking tokens)
- `reasoning_tokens` -- subset of `completion_tokens` used for thinking/reasoning (0 if provider doesn't report it)
- `cached_tokens` -- subset of `prompt_tokens` served from prompt cache (0 if provider doesn't report it)

To reset counters mid-run (e.g., between threshold sweeps):

```bash
curl -s -X POST http://127.0.0.1:4000/v1/routing/stats/reset
```

### Step 5: Stop the server

Press `Ctrl+C` in Terminal 1.

## Server Options

`run_routellm_server.py` accepts the following flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--strong-model` | `openai/aws/anthropic/claude-opus-4-5` | Model for complex queries |
| `--weak-model` | `openai/nvidia/nvidia/nemotron-super-3-preview` | Model for simple queries |
| `--router-type` | `bert` | Router algorithm: `bert`, `causal_llm`, `mf`, `sw_ranking` |
| `--threshold` | `0.5` | Routing threshold (0.0 = always strong, 1.0 = always weak) |
| `--port` | `4000` | Server port |
| `--host` | `127.0.0.1` | Server bind address |
| `--api-key` | auto | Override API key (otherwise from secrets/env) |
| `--api-base` | auto | Override API base URL |
| `--agent` | `terminus-2` | Agent name shown in the copy-paste command |
| `--dataset` | `terminal-bench-core==0.1.1` | Dataset shown in the copy-paste command |

## Script Options

`run_terminal_bench.sh` accepts the following flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--smoke` | | Run smoke test only (hello-world task, ~2 min) |
| `--task-id ID` | | Run a specific task instead of the full suite |
| `--port PORT` | `4000` | Router server port (must match the server) |
| `--agent AGENT` | `terminus-2` | Agent: `terminus` or `terminus-2` |
| `--dataset DATASET` | `terminal-bench-core==0.1.1` | Dataset identifier |
| `--model MODEL` | `openai/aws/anthropic/claude-opus-4-5` | Model name (cosmetic, router overrides) |

The script performs pre-flight checks (tb CLI, Docker, server health), resets routing stats, runs `tb`, and prints a routing stats summary when done.

## Threshold Tuning

The threshold controls how aggressively the router sends requests to the weak (cheap) model:

| Threshold | Behavior | Use case |
|-----------|----------|----------|
| `0.0` | All requests go to strong model | Baseline score (highest quality, highest cost) |
| `0.3` | Conservative – most traffic to strong | Quality-first when cost is secondary |
| `0.5` | Balanced routing (default) | Good starting point for agentic/coding workloads |
| `0.7` | Aggressive – most traffic to weak | Cost-saving exploration |
| `1.0` | All requests go to weak model | Lower bound score |

> **Note on the BERT router and long prompts:** The BERT classifier has a
> ~512-token input window.  If your agent framework wraps every request in a
> large system-style preamble inside the `user` message, the classifier may
> only see the instructions and never reach the actual task.  The
> `--max-routing-tokens` flag (default 128) mitigates this by sending only
> the **tail** of the prompt to the classifier — where the task description
> typically lives.  Truncation is done in token-space using the router's own
> tokenizer so it never cuts words and handles all languages correctly.
> If routing still skews toward strong, try a higher threshold (0.7+).

To sweep across thresholds:

```bash
for threshold in 0.0 0.3 0.5 0.7 1.0; do
  echo "=== Threshold: $threshold ==="
  python run_routellm_server.py --threshold $threshold --port 4000 &
  SERVER_PID=$!
  sleep 30  # wait for server startup

  ./run_terminal_bench.sh --smoke

  kill $SERVER_PID
  wait $SERVER_PID 2>/dev/null
done
```

The script resets stats and prints a summary for each threshold, so you can compare the strong/weak split across thresholds.

## Router Types

| Type | Description | Extra requirements |
|------|-------------|--------------------|
| `bert` (recommended) | Local BERT classifier. No extra API calls. Fast. | None (model auto-downloaded on first run) |
| `causal_llm` | Local causal LM for routing | None |
| `mf` | Matrix factorization | `OPENAI_API_KEY` for embeddings |
| `sw_ranking` | SW ranking | `OPENAI_API_KEY` for embeddings |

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

### Server fails to start / port in use

```bash
lsof -i :4000
# Kill the existing process, or use a different port:
python run_routellm_server.py --port 4001
```

Update the script to match: `./run_terminal_bench.sh --port 4001`.

### BERT model download on first run

The `bert` router downloads a ~100MB classifier model on first start. This is cached in the HuggingFace cache directory (`~/.cache/huggingface/`) and reused on subsequent runs.

If the model re-downloads unexpectedly, ensure you are using the project venv Python (the script handles this automatically).

### No API key found

Check that one of these exists:
- `secrets/secrets.json` with an `api_key` field
- `NVIDIA_API_KEY` or `OPENAI_API_KEY` environment variable
- `--api-key` flag

### Docker restarts break a running bench

If Docker restarts mid-run, `tb` will fail on the current task. Stop `tb` with `Ctrl+C`, restart Docker, and re-run `tb`. The server does not need to be restarted -- it stays healthy independently of Docker.

### Server log

The server writes its log to `/tmp/routellm_server_<port>.log`. Check it for errors:

```bash
tail -f /tmp/routellm_server_4000.log
```

## See Also

- [benchmark/run_router_benchmark.md](../benchmark/run_router_benchmark.md) -- automated benchmark workflow via `run_proxy_benchmark.py`
- [tests/offline_production_tests/README.md](../tests/offline_production_tests/README.md) -- offline production integration tests
- [secrets/README.md](../secrets/README.md) -- secrets setup and format
