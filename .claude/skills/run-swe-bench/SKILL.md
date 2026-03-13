---
name: run-swe-bench
description: Run SWE-bench Verified benchmarks via Harbor against a nemo-switchyard proxy or RouteLLM router. Use when asked to run SWE-bench, benchmark SWE tasks, compare routing strategies on SWE-bench, or analyze SWE-bench results.
---

# Run SWE-bench Verified

Run SWE-bench Verified (500 tasks) via Harbor against a nemo-switchyard server. Supports subset runs, multiple agents, and routing strategy comparison.

## Prerequisites

1. Docker running (`docker info`)
2. Harbor installed (`harbor --version` or `uv tool install harbor`)
3. Server running on target port (switchyard proxy or RouteLLM router)
4. `OPENAI_API_KEY` set

## Quick Reference

### Start a server (pick one)

```bash
# Plain proxy (all requests to one model)
nemo-switchyard-openai --port 4000

# RouteLLM router (strong/weak split)
python -m nemo_switchyard.server.run_router_server \
  --strong-model openai/openai/openai/gpt-5.2 \
  --weak-model hosted_vllm/Qwen/Qwen3-Coder-Next-FP8 \
  --router-type random --threshold 0.5 \
  --port 4000 \
  --api-base https://inference-api.nvidia.com/v1 \
  --api-key "$OPENAI_API_KEY" \
  --enable-trace-logging \
  --trace-log-dir ./logs/routing_traces_<descriptive_name>
```

For dual-endpoint routing (cloud strong + local weak):
```bash
export HOSTED_VLLM_API_BASE="http://localhost:8081/v1"
export HOSTED_VLLM_API_KEY="dummy"
```

### Run SWE-bench

```bash
# Smoke test (3 tasks, ~10 min)
./run_swe_bench_harbor.sh --smoke --port 4000

# Subset (N tasks)
./run_swe_bench_harbor.sh --n-tasks 50 --port 4000

# Single task
./run_swe_bench_harbor.sh --task-name "django__django-15098" --port 4000

# Full run (500 tasks)
./run_swe_bench_harbor.sh --port 4000

# Use a built-in Harbor agent (swe-agent, openhands)
./run_swe_bench_harbor.sh --agent swe-agent --n-tasks 50 --port 4000
```

### All-in-one (server + benchmark, single process)

```bash
uv run python run_proxy_benchmark.py --benchmark swebench \
  --recipe openai --port 4004 --n-tasks 10
```

## Workflow

### Step 1: Verify server health

```bash
curl -s http://127.0.0.1:<port>/v1/health | python3 -m json.tool
```

### Step 2: Run the benchmark

Use `./run_swe_bench_harbor.sh` with appropriate flags. Results go to `jobs/<timestamp>/result.json`.

### Step 3: Read results

```bash
# Latest result
LATEST=$(ls -td jobs/2026-*/ | head -1)
python3 -c "
import json
d = json.load(open('${LATEST}result.json'))
for name, ev in d['stats']['evals'].items():
    print(f'{name}:')
    print(f'  trials: {ev[\"n_trials\"]}, errors: {ev[\"n_errors\"]}')
    print(f'  accuracy: {ev[\"metrics\"][0][\"mean\"]:.1%}')
"
```

### Step 4: Compare runs

To compare two runs (e.g. all-strong vs 50/50 routing):

```bash
python3 -c "
import json, sys

runs = {
    'all-strong': 'jobs/<timestamp_1>/result.json',
    '50-50-split': 'jobs/<timestamp_2>/result.json',
}

for label, path in runs.items():
    d = json.load(open(path))
    for name, ev in d['stats']['evals'].items():
        acc = ev['metrics'][0]['mean']
        n = ev['n_trials']
        errs = ev['n_errors']
        print(f'{label:15s} | {name:50s} | n={n:3d} err={errs:3d} acc={acc:.1%}')
"
```

### Step 5: Check routing traces

If `--enable-trace-logging` was set on the router:

```bash
# Count traces and routing split
TRACE_DIR="./logs/routing_traces_<name>"
python3 -c "
import json, glob, collections
traces = glob.glob('${TRACE_DIR}/*.json')
models = collections.Counter()
for t in traces:
    d = json.load(open(t))
    models[d.get('model', 'unknown')] += 1
total = sum(models.values())
print(f'Total requests: {total}')
for m, c in models.most_common():
    print(f'  {m}: {c} ({c/total:.0%})')
"
```

## Key Files

| File | Purpose |
|------|---------|
| `run_swe_bench_harbor.sh` | Standalone SWE-bench runner (server must be running) |
| `run_proxy_benchmark.py` | All-in-one: starts server + runs benchmark |
| `benchmark/custom_agent.py` | `CustomMiniSweAgent` — forwards `OPENAI_BASE_URL` into Docker |
| `benchmark/uv_docker_environment.py` | `UvDockerEnvironment` — installs uv in SWE-bench Docker containers for grading |
| `benchmark/runners/swebench_runner.py` | Harbor invocation logic |
| `benchmark/registry.json` | Harbor dataset/agent registry |
| `jobs/*/result.json` | Benchmark results |
| `logs/routing_traces_*/` | Per-request routing traces (when enabled) |
| `docs/swe_bench_testing.md` | Full documentation |

## Agents

| Agent | Flag | Notes |
|-------|------|-------|
| MiniSweAgent (default) | _(omit `--agent`)_ | Single-shot, fast, low accuracy |
| swe-agent | `--agent swe-agent` | Multi-step reasoning, higher accuracy |
| openhands | `--agent openhands` | Alternative multi-step agent |

## Common Routing Configurations

```bash
# All strong (baseline)
--router-type random --threshold 0.0

# 50/50 random split
--router-type random --threshold 0.5

# BERT classifier routing
--router-type bert --threshold 0.7

# 70% weak (cost optimization test)
--router-type random --threshold 0.3
```

## Troubleshooting

- **Harbor not found**: `uv tool install harbor`
- **Docker connection errors**: Ensure Docker is running and check `network_mode: host` in Harbor's docker-compose if containers can't reach the host
- **No requests hitting switchyard**: The Harbor agent container may not reach `127.0.0.1` on the host; check `.venv/lib/*/site-packages/harbor/environments/docker/docker-compose-base.yaml` has `network_mode: host`
- **Auth errors for weak model**: Check `HOSTED_VLLM_API_BASE`/`HOSTED_VLLM_API_KEY` env vars are set before starting the router
- **max_tokens exceeds context**: The router has `_clamp_max_tokens_to_context` to handle this automatically
