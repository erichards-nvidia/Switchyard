---
name: run-orchestrator-tb
description: Run TerminalBench 2.0 via Harbor against an OpenAI Agents orchestrator server with specialist LLMs as tools. Use when asked to run terminal bench with orchestrator, orchestrator TB experiment, or benchmark orchestrator delegation.
---

# Run Orchestrator TerminalBench Experiment

Run a TerminalBench 2.0 benchmark end-to-end using the orchestrator server: start the server with specialist LLMs as agent-tools, execute Harbor, display results, and clean up.

The orchestrator replaces RouteLLM's classifier-based routing with an LLM-driven decision: a central orchestrator agent answers directly when it can, and delegates to specialist models (exposed as agent-tools) when the task benefits from it.

## Recipe Presets

The orchestrator uses `OrchestratorRecipeFactory` (in `nemo_switchyard/config/orchestrator_recipes.py`) to provide pre-built configurations. Each preset auto-configures specialists, system prompts, and delegation guidance for a specific workload.

| Preset | Default Specialists | Tool Names | Use Case |
|--------|-------------------|------------|----------|
| `tb2` | 1x Nemotron-v3 | `quick_tasks` | TerminalBench 2.0 / systems workload |
| `swe_bench` | 1x Nemotron-v3 | `quick_edits` | SWE-bench / code repair workload |
| `evaluator_optimizer` | 1x GPT-5.2 + 1x GPT-5.2 + 1x GPT-5.2 | `planner`, `generator`, `evaluator` | Plan-generate-evaluate loop |
| `general` | 1x GPT-5.2 + 1x Nemotron-v3 | `planner`, `simple_tasks` | General-purpose workload |

All presets accept: `api_key`, `api_base`, `orchestrator_model`, `specialists` (custom override), `max_delegation_depth`. The canonical list lives in `OrchestratorRecipeFactory.RECIPES`.

## Parameters

Extract these from the user's request. Use defaults if not specified:

### Primary parameters (preset mode — recommended)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `preset` | `tb2` | Recipe preset: `tb2`, `swe_bench`, `general`. Auto-configures specialists, prompts, descriptions. |
| `orchestrator_model` | `openai/openai/gpt-5.2` | Central orchestrator agent model |
| `max_delegation_depth` | `3` | Max SDK agent delegation turns |
| `reasoning_effort` | `medium` | Client-side reasoning effort sent to Harbor |
| `port` | `4000` | Server port |
| `n_concurrent` | `4` | Concurrent Harbor trials |
| `smoke` | `false` | If true, run smoke test (hello-world dataset, ~2 min) |
| `task_name` | _(none)_ | Run a single task by name (e.g., `nginx-request-logging`). Overrides `smoke`. Available tasks are cached at `~/.cache/terminal-bench/terminal-bench-core/0.1.1/`. |
| `trace_dir` | _(none)_ | Directory to dump per-call request/response JSON traces (e.g., `tmp/traces/my_run`). Set env var `SWITCHYARD_TRACE_DIR` on the server. |
| `harbor_model` | `openai/gpt-5.2` | Model name for Harbor bookkeeping |

### Manual override parameters (only needed when NOT using a preset)

These are ignored when a preset is specified — the factory handles them automatically:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `strong_model` | `openai/openai/gpt-5.2` | Strong specialist model (agent-tool) |
| `weak_model` | `nvidia/nvidia/nemotron-3-super-v3` | Weak specialist model (agent-tool) |
| `strong_description` | _(set by factory)_ | Tool description for the strong specialist |
| `weak_description` | _(set by factory)_ | Tool description for the weak specialist |
| `strong_reasoning_policy` | `passthrough` | Policy: `passthrough`, `strip`, `force_high`, `force_medium`, `force_low` |
| `weak_reasoning_policy` | `strip` | Policy: `passthrough`, `strip`, `force_high`, `force_medium`, `force_low` |
| `strong_max_output_tokens` | _(none)_ | Max output tokens for the strong model |
| `weak_max_output_tokens` | _(none)_ | Max output tokens for the weak model |

## Key Differences from RouteLLM TB Experiment

| Aspect | RouteLLM | Orchestrator |
|--------|----------|-------------|
| Routing | BERT classifier + threshold | LLM orchestrator decides via system prompt |
| Server command | `nemo-switchyard routellm` | `nemo-switchyard orchestrator` |
| Configuration | Manual model/threshold flags | `--preset` with `OrchestratorRecipeFactory` |
| Benchmark script | `run_terminal_bench_harbor.sh` | `run_terminal_bench_harbor_orchestration.sh` |
| Routing stats | `/v1/routing/stats` available | Not available — no strong/weak counters |
| Tuning knob | `threshold` (0.0–1.0) | `max_delegation_depth`, tool descriptions, preset choice |

## Workflow

### Step 1: Confirm configuration

Print a summary table before starting.

**Preset mode (default):**

```
Orchestrator TB Experiment Configuration:
  Preset:                   tb2
  Orchestrator model:       openai/openai/gpt-5.2
  Specialists:              quick_tasks (nvidia/nvidia/nemotron-3-super-v3)
  Max delegation depth:     3
  Client reasoning effort:  medium
  Harbor model:             openai/gpt-5.2
  Concurrency:              4
  Port:                     4000
  Mode:                     Smoke test / Full run
```

**Manual mode (no preset):**

```
Orchestrator TB Experiment Configuration:
  Orchestrator model:       openai/openai/gpt-5.2
  Strong specialist:        openai/openai/gpt-5.2
  Weak specialist:          nvidia/nvidia/nemotron-3-super-v3
  Strong reasoning policy:  passthrough
  Weak reasoning policy:    strip
  Max delegation depth:     3
  Client reasoning effort:  medium
  Harbor model:             openai/gpt-5.2
  Concurrency:              4
  Port:                     4000
  Mode:                     Full run
```

### Step 2: Start the orchestrator server

Kill any existing process on the port, then start in the background.

**Preset mode (recommended):**

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true

# Add SWITCHYARD_TRACE_DIR=${trace_dir} before the command if trace_dir is set
nemo-switchyard orchestrator \
    --preset ${preset} \
    --orchestrator-model "${orchestrator_model}" \
    --max-delegation-depth ${max_delegation_depth} \
    --port ${port}
```

**Manual mode (when custom specialists/descriptions are needed):**

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true

python run_orchestrator_server.py \
    --orchestrator-model "${orchestrator_model}" \
    --strong-model "${strong_model}" \
    --weak-model "${weak_model}" \
    --strong-description "${strong_description}" \
    --weak-description "${weak_description}" \
    --strong-reasoning-policy ${strong_reasoning_policy} \
    --weak-reasoning-policy ${weak_reasoning_policy} \
    --max-delegation-depth ${max_delegation_depth} \
    --port ${port} \
    --harbor-model "${harbor_model}"
```

Add `--strong-max-output-tokens` / `--weak-max-output-tokens` if specified.
Add `--api-base` / `--api-key` if explicit credentials are needed.

Use `run_in_background: true` — the server needs to stay running.

### Step 3: Wait for server health

Poll until the server is ready (up to 120 seconds):

```bash
for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:${port}/health >/dev/null 2>&1; then
        echo "Server healthy after $((i/2))s"
        break
    fi
    sleep 0.5
done
```

If unhealthy after 120s, check `tmp/logs/orchestrator_server_${port}_*.log` for errors.

### Step 4: Run the benchmark

Execute the orchestrator Harbor benchmark script:

```bash
./run_terminal_bench_harbor_orchestration.sh \
    --port ${port} \
    --reasoning-effort ${reasoning_effort} \
    -n ${n_concurrent}
```

Add `--smoke` for smoke test mode. Add `--model ${harbor_model}` if non-default.
Add `--task-id ${task_name}` to run a single specific task.

This runs 2-6 hours for a full suite, ~2 min for smoke, 1-6 min for a single task. Use `run_in_background` for full runs.

### Step 5: Query stats and estimate cost

After the benchmark completes, query the orchestrator's stats API **before** stopping the server:

```bash
STATS_JSON=$(curl -s http://127.0.0.1:${port}/v1/routing/stats)
echo "$STATS_JSON" | python -m json.tool
```

This returns per-model token usage:

```json
{
  "total_requests": 142,
  "total_tokens": {"prompt": 385200, "completion": 94800, "total": 480000},
  "models": {
    "openai/openai/gpt-5.2": {
      "calls": 142, "prompt_tokens": 290000, "completion_tokens": 72000,
      "total_tokens": 362000, "token_pct": 75.42,
      "reasoning_tokens": 31200, "cached_tokens": 42000
    },
    "nvidia/nvidia/nemotron-3-super-v3": {
      "calls": 44, "prompt_tokens": 95200, "completion_tokens": 22800,
      "total_tokens": 118000, "token_pct": 24.58,
      "reasoning_tokens": 0, "cached_tokens": 12000
    }
  }
}
```

Then estimate cost using the shared cost estimator utility:

```bash
python -c "
import json, requests
from nemo_switchyard.core.cost_estimator import format_cost_report
stats = requests.get('http://127.0.0.1:${port}/v1/routing/stats').json()
print(format_cost_report(stats))
"
```

This uses `nemo_switchyard.core.cost_estimator` which has built-in pricing for:

| Model | Input (per 1M) | Output (per 1M) | Cached input (per 1M) |
|-------|----------------|------------------|-----------------------|
| GPT-5.2 | $1.75 | $14.00 | $0.175 |
| Nemotron-3-Super-v3 | $0.10 | $0.50 | $0.01 |

The utility also supports programmatic use:

```python
from nemo_switchyard.core.cost_estimator import estimate_cost
cost = estimate_cost(stats["models"])
# cost = {"models": {"openai/...": {"input_cost": ..., "output_cost": ..., "total_cost": ...}}, "total_cost": 1.23}
```

Optionally save the stats JSON for historical record:

```bash
RUNS_DIR="tmp/orchestrator_runs"
mkdir -p "$RUNS_DIR"
TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)
echo "$STATS_JSON" > "${RUNS_DIR}/stats_${TIMESTAMP}.json"
```

### Step 6: Display results

Show the Harbor exit code and per-task pass/fail summary from the benchmark output.

### Step 7: Clean up

Stop the background server:

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true
```

## Important Notes

- **Prefer `--preset tb2` over manual flags** — the `OrchestratorRecipeFactory` provides tuned specialist descriptions, system prompts, and delegation guidance for each workload
- The unified CLI `nemo-switchyard orchestrator --preset tb2` is the recommended entry point; it calls `OrchestratorRecipeFactory.tb2()` internally
- The root wrapper `python run_orchestrator_server.py` provides subprocess lifecycle management but currently does not forward `--preset` to the subprocess — use the unified CLI directly when using presets
- Server logs go to `tmp/logs/orchestrator_server_${port}_{username}.log`
- Unlike RouteLLM, there is no threshold to tune — the orchestrator LLM decides when to delegate based on its judgment and the factory-configured tool descriptions
- The `tb2` preset configures one specialist (`quick_tasks` on Nemotron-v3) for routine shell commands/file ops, while the orchestrator handles complex tasks directly
- The shell script sets `OPENAI_API_KEY=dummy` because the proxy handles authentication
- Docker must be running (TerminalBench tasks execute in containers)
- Harbor CLI must be installed (`uv tool install harbor` or available in `.venv/bin/harbor`)
