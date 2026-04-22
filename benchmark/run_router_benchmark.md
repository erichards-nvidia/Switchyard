# Run Router Benchmark

Step-by-step guide to benchmark the nemo-switchyard router on TerminalBench 2.0.

The router dynamically routes each LLM request to either a strong (expensive) or weak (cheap) model. This benchmark measures whether routing preserves task completion quality compared to always using the strong model.

> **Note (2026-04).** The primary path is now the V2 `RandomRoutingLLMBackend` (a weighted-coin router with no RouteLLM / HuggingFace / LiteLLM dependency). See [`docs/terminal_bench_testing.md`](../docs/terminal_bench_testing.md) for the canonical workflow and configuration reference. This document covers the same flow at a glance plus a pointer to the legacy automated harness.

## Architecture

```
harbor run (Terminus-2 agent)
  |
  | OPENAI_BASE_URL=http://localhost:4000/v1
  v
nemo-switchyard-v2 random-routing (:4000)
  |
  | RandomRoutingLLMBackend flips a weighted coin:
  |   rng.random() < strong_probability  ->  strong tier
  |   else                                ->  weak tier
  |
  +---> Strong model (e.g. openai/openai/openai/gpt-5.2)
  +---> Weak   model (e.g. openai/nvidia/nvidia/nemotron-3-super-v3)
```

TerminalBench runs tasks in Docker containers. Harbor drives the Terminus-2 agent and sends requests to `OPENAI_BASE_URL`. The SwitchyardV2 random-routing server picks a tier per request.

## Prerequisites

### 1. Install nemo-switchyard

```bash
cd nemo-switchyard
uv pip install -e ".[dev,benchmark]"
```

This installs the core library plus Harbor (from the `benchmark` extra) and the `nemo-switchyard-v2` CLI entry point.

### 2. Docker

Must be installed and running (TerminalBench tasks run in containers):

```bash
docker info
```

### 3. API Keys

The server resolves credentials in this order (see `foundation/server/server_util.py::resolve_config_with_secrets`):

1. CLI flags (`--api-key`, `--base-url`, or per-tier `--strong-api-key` / `--weak-api-key`)
2. Environment variables (`NVIDIA_API_KEY` → `OPENAI_API_KEY`, `NVIDIA_BASE_URL` → `OPENAI_BASE_URL`)
3. `secrets/secrets.json` (auto-loaded if present; `nvidia` section checked first)

**Recommended:** `secrets/secrets.json`:

```json
{
  "nvidia": {
    "api_key": "sk-...",
    "base_url": "https://inference-api.nvidia.com/v1"
  }
}
```

## Two-terminal workflow

### Terminal 1: Start the V2 random-routing server

```bash
nemo-switchyard-v2 random-routing \
    --strong-model openai/openai/openai/gpt-5.2 \
    --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
    --strong-probability 0.5 \
    --port 4000
```

Wait for the uvicorn `Application startup complete.` log line. Verify:

```bash
curl http://localhost:4000/health
# {"status": "ok"}
```

### Terminal 2: Run TerminalBench

Use the helper script — it does pre-flight checks (Harbor, Docker, server health), resets `/v1/routing/stats`, runs Harbor, and prints a routing + cost summary when done:

```bash
./benchmark/run_terminal_bench_harbor.sh --smoke              # ~2 min smoke
./benchmark/run_terminal_bench_harbor.sh                      # full run (~2-6 h)
./benchmark/run_terminal_bench_harbor.sh --task-id my-task    # single task
./benchmark/run_terminal_bench_harbor.sh --port 4001          # non-default port
```

Or drive Harbor directly:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:4000/v1"
export OPENAI_API_KEY=dummy

harbor run \
    --dataset terminal-bench@2.0 \
    --agent terminus-2 \
    --model openai/gpt-5.2 \
    --ak reasoning_effort=medium
```

### Read routing stats

Stats are exposed at `GET /v1/routing/stats` using the V2 hybrid wire shape (`tiers.{strong,weak}` + per-`models.<name>` dict). The helper script prints a summary automatically and saves the raw JSON + a pre-computed cost estimate to `tmp/router_runs/stats_${TIMESTAMP}.json`.

To fetch manually:

```bash
curl -s http://127.0.0.1:4000/v1/routing/stats | python -m json.tool
```

Reset between sweeps:

```bash
curl -s -X POST http://127.0.0.1:4000/v1/routing/stats/reset
```

### Stop the server

Press `Ctrl+C` in Terminal 1, or:

```bash
lsof -ti:4000 | xargs kill -9
```

## Strong-probability tuning

`--strong-probability` controls the share of requests routed to the strong tier. Polarity is intuitive: higher = more strong traffic.

- `1.0` — all requests go to strong (baseline, highest quality, highest cost)
- `0.7` — mostly strong (~70% strong)
- `0.5` — balanced 50/50 (good starting point for agentic / coding workloads)
- `0.3` — mostly weak (~30% strong)
- `0.0` — all requests go to weak (lower-bound score)

> Migrating from V1? V1's `--threshold` used the inverted polarity. Port V1 configs with `strong_probability = 1.0 - v1_threshold`.

## Automated benchmark harness (legacy)

[`benchmark/run_proxy.py`](run_proxy.py) automates the two-terminal flow in a single command (subprocess-managed proxy + benchmark in one process). It still drives the V1 `nemo-switchyard routellm` CLI internally (including `--router-type` / `--threshold`), so it remains useful for running the V1 path end-to-end during the V2 migration. A V2 port is a dedicated follow-up.

Run it like:

```bash
uv run python benchmark/run_proxy.py \
    --benchmark terminalbench2 \
    --recipe routellm \
    --strong-model gpt-4o \
    --weak-model gpt-4o-mini \
    --threshold 0.3 \
    --smoke-test
```

For the full invocation surface, see the module's `--help` output. New benchmark work should prefer the V2 two-terminal flow above.

## See also

- [`docs/terminal_bench_testing.md`](../docs/terminal_bench_testing.md) — full V2 TB testing guide (server options, script options, heterogeneous tiers, troubleshooting)
- [`docs/random_routing_v2_design.md`](../docs/random_routing_v2_design.md) — V2 random-routing design doc (stats wire shape, Anthropic cache accounting, tuning layer)
- [`.claude/skills/run-tb-experiment/SKILL.md`](../.claude/skills/run-tb-experiment/SKILL.md) — agent skill that encodes the workflow
- [`nemo_switchyard/core/cost_estimator.py`](../nemo_switchyard/core/cost_estimator.py) — shared cost estimator (pricing table + `format_cost_report`)
