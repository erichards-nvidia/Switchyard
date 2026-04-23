# TerminalBench Testing Guide

How to run TerminalBench 2.0 against the V2 SwitchyardV2 random-routing server to measure task completion quality under cost-saving routing.

## Architecture

```
Terminal 2: ./benchmark/run_terminal_bench_harbor.sh
  |
  | runs harbor with OPENAI_BASE_URL=http://127.0.0.1:4000/v1
  | prints routing stats + cost breakdown when done
  v
Terminal 1: nemo-switchyard-v2 random-routing --port 4000
  |
  | RandomRoutingLLMBackend flips a weighted coin:
  |   rng.random() < strong_probability  ->  strong tier
  |   else                                ->  weak tier
  |
  +--> Strong model (tier wire format: openai | anthropic)
  +--> Weak   model (tier wire format: openai | anthropic)
```

TerminalBench runs tasks inside Docker containers. The Terminus-2 agent makes LLM calls via `OPENAI_BASE_URL`. The V2 random-routing server sits at that URL and routes each request to the strong or weak tier via a weighted coin toss — simple, deterministic, no RouteLLM Controller, no HuggingFace download, no LiteLLM dependency.

You run the server in one terminal and `run_terminal_bench_harbor.sh` in another. This way you get full real-time progress output from `harbor` and can restart either side independently.

## Prerequisites

### 1. Python environment

```bash
cd nemo-switchyard
uv pip install -e ".[dev]"
```

This installs `nemo-switchyard-v2` on your PATH via the entry point declared in `pyproject.toml`.

### 2. Harbor

Harbor comes from the `benchmark` extra:

```bash
uv pip install -e ".[benchmark]"
# or as a standalone tool
uv tool install harbor
```

Verify:

```bash
harbor --help
```

### 3. Docker

Docker must be installed and running (TerminalBench tasks run in containers).

```bash
docker info
```

### 4. API keys

The server resolves credentials in this order (see `foundation/server/server_util.py::resolve_config_with_secrets`):

1. CLI flags (`--api-key`, `--base-url`, or per-tier `--strong-api-key` / `--strong-api-base` / `--weak-api-key` / `--weak-api-base`)
2. Environment variables (`NVIDIA_API_KEY` → `OPENAI_API_KEY`, `NVIDIA_BASE_URL` → `OPENAI_BASE_URL`)
3. `secrets/secrets.json` (auto-loaded if present; `nvidia` section checked first)

**Recommended:** copy the template and fill in your key:

```bash
cp secrets/secrets.template.json secrets/secrets.json
# edit secrets/secrets.json
```

## Quick Start

### Step 1: Start the server

```bash
nemo-switchyard-v2 random-routing \
    --strong-model openai/openai/openai/gpt-5.2 \
    --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
    --strong-probability 0.5 \
    --port 4000
```

Wait for the Uvicorn banner (`Application startup complete.`). The server serves OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages inbound formats on the same port, and contributes `GET /v1/routing/stats` + `POST /v1/routing/stats/reset` automatically.

### Step 2: Run TerminalBench (in a separate terminal)

Use the helper script `benchmark/run_terminal_bench_harbor.sh`, which handles environment setup, pre-flight checks, resets routing stats, runs Harbor, and prints a stats + cost summary after the run.

**Smoke test** (hello-world dataset, ~2 min):

```bash
./benchmark/run_terminal_bench_harbor.sh --smoke
```

**Full run** (~2-6 hours):

```bash
./benchmark/run_terminal_bench_harbor.sh
```

**Specific task:**

```bash
./benchmark/run_terminal_bench_harbor.sh --task-id nginx-request-logging
```

**Subset of tasks** (using harbor flags directly):

```bash
export OPENAI_BASE_URL="http://127.0.0.1:4000/v1"
export OPENAI_API_KEY=dummy

# Run 10 random tasks
harbor run --dataset terminal-bench@2.0 --agent terminus-2 --model openai/gpt-5.2 --n-tasks 10

# Run specific tasks by name (supports glob patterns)
harbor run --dataset terminal-bench@2.0 --agent terminus-2 --model openai/gpt-5.2 \
    -t "build-pov-ray" -t "qemu-startup" -t "build-*"

# Exclude specific tasks
harbor run --dataset terminal-bench@2.0 --agent terminus-2 --model openai/gpt-5.2 \
    -x "compile-compcert" -x "make-doom-*"
```

The script automatically sets `OPENAI_BASE_URL` and `OPENAI_API_KEY`, resets routing stats before the run, and prints a stats summary when done.

### Step 3: Read the results

Harbor prints per-task pass/fail as it runs and a final summary when done:

```
Passed: 45/89
Score: 50.6%
```

When using `run_terminal_bench_harbor.sh`, routing statistics are printed automatically after the run finishes (the script resets stats before the run so the numbers reflect only this run). The cost breakdown comes from [`nemo_switchyard/core/cost_estimator.py`](../nemo_switchyard/core/cost_estimator.py), which knows the current pricing for GPT-5.2, Nemotron-3-super-v3, Claude Opus / Sonnet / Haiku (including cache-read / cache-write multipliers on Anthropic).

In addition to printing, the script drops a per-run bundle under a **tracked** directory:

```
reports/tb_runs/<timestamp>/
├── stats.json          <- router stats + cost_estimate + _meta (git branch/commit/dirty, strong_probability, dataset/agent/model, harbor exit, hostname, user)
└── harbor_result.json  <- copy of jobs/<harbor_ts>/result.json (per-task pass/fail + overall score)
```

The bulky per-task trial logs stay under `jobs/<harbor_ts>/` (gitignored). Only the two JSONs above are committed. To share the run with the team:

```bash
git add reports/tb_runs/<timestamp>
git commit -m "tb_runs: <timestamp> — <short description>"
git push
```

The script prints this one-liner at the end of every run. See [`reports/tb_runs/README.md`](../reports/tb_runs/README.md) for review-across-runs one-liners.

### Step 4: Check routing stats (optional)

If you need to check stats mid-run, query the stats endpoint at any time:

```bash
curl -s http://127.0.0.1:4000/v1/routing/stats | python -m json.tool
```

Example output (V2 hybrid shape):

```json
{
    "total_requests": 142,
    "total_tokens": {
        "prompt": 385200,
        "completion": 94800,
        "total": 480000,
        "reasoning": 31200,
        "cached": 54000,
        "cache_creation": 0
    },
    "models": {
        "openai/openai/openai/gpt-5.2": {
            "tier": "strong",
            "calls": 98,
            "prompt_tokens": 290000,
            "completion_tokens": 72000,
            "total_tokens": 362000,
            "reasoning_tokens": 31200,
            "cached_tokens": 42000,
            "cache_creation_tokens": 0,
            "token_pct": 75.42
        },
        "openai/nvidia/nvidia/nemotron-3-super-v3": {
            "tier": "weak",
            "calls": 44,
            "prompt_tokens": 95200,
            "completion_tokens": 22800,
            "total_tokens": 118000,
            "reasoning_tokens": 0,
            "cached_tokens": 12000,
            "cache_creation_tokens": 0,
            "token_pct": 24.58
        }
    },
    "tiers": {
        "strong": {
            "model": "openai/openai/openai/gpt-5.2",
            "calls": 98, "request_pct": 69.01,
            "total_tokens": 362000, "token_pct": 75.42
        },
        "weak": {
            "model": "openai/nvidia/nvidia/nemotron-3-super-v3",
            "calls": 44, "request_pct": 30.99,
            "total_tokens": 118000, "token_pct": 24.58
        }
    }
}
```

Key fields:

- `tiers.strong.request_pct` / `tiers.weak.request_pct` — percentage of requests routed to each tier
- `tiers.strong.token_pct` / `tiers.weak.token_pct` — percentage of total tokens consumed by each tier
- `models.<name>.prompt_tokens` — all input tokens (user/system messages, tool definitions, cached tokens, cache-creation tokens)
- `models.<name>.completion_tokens` — all output tokens (text content, tool-call arguments, reasoning/thinking tokens)
- `models.<name>.reasoning_tokens` — subset of `completion_tokens` used for thinking/reasoning (0 if provider doesn't report it)
- `models.<name>.cached_tokens` — subset of `prompt_tokens` served from prompt cache (cache **read**)
- `models.<name>.cache_creation_tokens` — subset of `prompt_tokens` written to prompt cache (cache **write**); always 0 for OpenAI, non-zero on Anthropic when a cache write happens

To reset counters mid-run (e.g., between probability sweeps):

```bash
curl -s -X POST http://127.0.0.1:4000/v1/routing/stats/reset
```

### Step 5: Stop the server

Press `Ctrl+C` in Terminal 1, or:

```bash
lsof -ti:4000 | xargs kill -9
```

## Server Options

`nemo-switchyard-v2 random-routing` accepts the following flags (see `nemo-switchyard-v2 random-routing --help` for the full list):

| Flag | Default | Description |
|------|---------|-------------|
| `--strong-model` | _(required)_ | Strong-tier model name |
| `--weak-model` | _(required)_ | Weak-tier model name |
| `--strong-backend-format` | `openai` | Wire format: `openai` or `anthropic` |
| `--weak-backend-format` | `openai` | Wire format for the weak tier |
| `--strong-probability` | `0.5` | Probability of routing to strong, in `[0.0, 1.0]` |
| `--strong-reasoning-effort` | `none` | `none` (passthrough), `disabled`, `low`, `medium`, `high`, `xhigh`, `max` |
| `--weak-reasoning-effort` | `disabled` | Same choices as strong |
| `--strong-max-output-tokens` | `128000` | `max_tokens` fallback for the strong tier |
| `--weak-max-output-tokens` | `128000` | `max_tokens` fallback for the weak tier |
| `--strong-api-key` | _(inherit)_ | Per-tier API-key override (defaults to `--api-key`) |
| `--strong-api-base` | _(inherit)_ | Per-tier base-URL override (defaults to `--base-url`) |
| `--weak-api-key` | _(inherit)_ | Per-tier API-key override for the weak tier |
| `--weak-api-base` | _(inherit)_ | Per-tier base-URL override for the weak tier |
| `--api-key` | _(auto)_ | Shared API key (falls back to `NVIDIA_API_KEY` / `OPENAI_API_KEY` / `secrets.json`) |
| `--base-url` | _(auto)_ | Shared base URL (falls back to `NVIDIA_BASE_URL` / `OPENAI_BASE_URL` / `secrets.json`) |
| `--port` | `4000` | Server port |
| `--host` | `0.0.0.0` | Server bind address |
| `--disable-stats` | off | Suppress `/v1/routing/stats` + skip per-tier token recording |

## Script Options

`benchmark/run_terminal_bench_harbor.sh` accepts the following flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--smoke` | | Run smoke test (hello-world@1.0 dataset) |
| `--task-id ID` | | Run a specific Harbor task |
| `--port PORT` | `4000` | Router server port (must match the server) |
| `--agent AGENT` | `terminus-2` | Agent name |
| `--dataset DATASET` | `terminal-bench@2.0` | Dataset identifier |
| `--model MODEL` | `openai/gpt-5.2` | Model name for Harbor bookkeeping (the server rewrites this per tier) |
| `--strong-probability FLOAT` | | Display-only; echoed into banner + saved stats `_meta` |
| `--reasoning-effort` | `medium` | `reasoning_effort` value forwarded to Harbor |
| `-n`, `--n-concurrent N` | `4` | Number of concurrent trials |
| `--n-tasks N` | | Run at most N tasks |
| `--session-id ID` | | Optional Harbor session id |

The script performs pre-flight checks (Harbor CLI, Docker, server health), resets routing stats, runs `harbor`, and prints a routing stats + cost summary when done.

## Strong-Probability Tuning

`--strong-probability` controls how aggressively the server sends traffic to the strong (expensive) tier. Polarity is intuitive: higher = more strong traffic.

| `strong_probability` | Behaviour | Use case |
|----------------------|-----------|----------|
| `1.0` | All requests go to strong | Baseline score (highest quality, highest cost) |
| `0.7` | Mostly strong | Quality-first when cost is secondary |
| `0.5` | Balanced 50/50 | Good starting point for agentic / coding workloads |
| `0.3` | Mostly weak | Cost-saving exploration |
| `0.0` | All requests go to weak | Lower-bound score |

To sweep across probabilities:

```bash
for p in 0.0 0.3 0.5 0.7 1.0; do
    echo "=== strong_probability: $p ==="
    lsof -ti:4000 | xargs kill -9 2>/dev/null || true
    nemo-switchyard-v2 random-routing \
        --strong-model openai/openai/openai/gpt-5.2 \
        --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
        --strong-probability $p \
        --port 4000 &
    SERVER_PID=$!
    # Wait for server startup.
    for i in $(seq 1 240); do
        curl -sf http://127.0.0.1:4000/health >/dev/null 2>&1 && break
        sleep 0.5
    done

    ./benchmark/run_terminal_bench_harbor.sh --smoke --strong-probability $p

    kill $SERVER_PID
    wait $SERVER_PID 2>/dev/null
done
```

Each run resets stats before starting, so the printed numbers and the saved `reports/tb_runs/<timestamp>/stats.json` reflect only that single probability.

## Heterogeneous tiers

The strong and weak tiers don't have to share a wire format. For example, Claude Opus on Anthropic-native `/v1/messages` as strong, Nemotron on OpenAI Chat Completions as weak:

```bash
nemo-switchyard-v2 random-routing \
    --strong-model claude-opus-4-7 \
    --strong-backend-format anthropic \
    --strong-api-base https://api.anthropic.com \
    --strong-api-key "$ANTHROPIC_API_KEY" \
    --strong-reasoning-effort xhigh \
    --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
    --weak-backend-format openai \
    --weak-api-base https://inference-api.nvidia.com/v1 \
    --weak-api-key "$NVIDIA_API_KEY" \
    --strong-probability 0.5 \
    --port 4000
```

The inbound client can speak any of the three formats (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages) — each tier's backend runs its own format normalisation via `ChatRequestTranslationEngine`. The router itself is format-agnostic.

## Troubleshooting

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
nemo-switchyard-v2 random-routing ... --port 4001
```

Update the script to match: `./benchmark/run_terminal_bench_harbor.sh --port 4001`.

### No API key found

Check that one of these exists:

- `secrets/secrets.json` with an `api_key` field (or under a provider section like `nvidia`)
- `NVIDIA_API_KEY` or `OPENAI_API_KEY` environment variable
- `--api-key` flag, or per-tier `--strong-api-key` / `--weak-api-key` flags

### Stats endpoint returns 404

You likely started the server with `--disable-stats`. Remove that flag to re-enable `/v1/routing/stats`.

### Docker restarts break a running bench

If Docker restarts mid-run, `harbor` will fail on the current task. Stop `harbor` with `Ctrl+C`, restart Docker, and re-run. The server does not need to be restarted — it stays healthy independently of Docker.

## See also

- [`docs/random_routing_v2_design.md`](random_routing_v2_design.md) — V2 random-routing design doc (stats wire shape, Anthropic cache accounting, tuning layer)
- [`benchmark/run_router_benchmark.md`](../benchmark/run_router_benchmark.md) — quick-reference card for the same two-terminal flow
- [`tests/offline_production_tests/v2/test_random_routing_llm_backend.py`](../tests/offline_production_tests/v2/test_random_routing_llm_backend.py) — integration tests that hit live NVIDIA Inference Hub through the V2 random router
- [`secrets/README.md`](../secrets/README.md) — secrets setup and format
