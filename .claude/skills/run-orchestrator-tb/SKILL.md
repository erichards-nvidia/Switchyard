---
name: run-orchestrator-tb
description: Run TerminalBench 2.0 via Harbor against an OpenAI Agents orchestrator server with specialist LLMs as tools. Use when asked to run terminal bench with orchestrator, orchestrator TB experiment, or benchmark orchestrator delegation.
---

# Run Orchestrator TerminalBench Experiment

Run a TerminalBench 2.0 benchmark end-to-end using the orchestrator server: start the server with specialist LLMs as agent-tools, execute Harbor, display results, and clean up.

The orchestrator replaces RouteLLM's classifier-based routing with an LLM-driven decision: a central orchestrator agent answers directly when it can, and delegates to strong/weak specialist models (exposed as agent-tools) when the task benefits from it.

## Parameters

Extract these from the user's request. Use defaults if not specified:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `orchestrator_model` | `openai/openai/gpt-5.2` | Central orchestrator agent model |
| `strong_model` | `openai/openai/gpt-5.2` | Strong specialist model (agent-tool) |
| `weak_model` | `nvidia/nvidia/nemotron-3-super-v3` | Weak specialist model (agent-tool) |
| `strong_description` | `"High-capability model for complex reasoning, multi-step coding, and hard tasks."` | Tool description for the strong specialist |
| `weak_description` | `"Faster, cheaper model for simpler subtasks and straightforward queries."` | Tool description for the weak specialist |
| `strong_reasoning_policy` | `passthrough` | Policy: `passthrough`, `strip`, `force_high`, `force_medium`, `force_low` |
| `weak_reasoning_policy` | `strip` | Policy: `passthrough`, `strip`, `force_high`, `force_medium`, `force_low` |
| `strong_max_output_tokens` | _(none)_ | Max output tokens for the strong model |
| `weak_max_output_tokens` | _(none)_ | Max output tokens for the weak model |
| `max_delegation_depth` | `3` | Max SDK agent delegation turns |
| `reasoning_effort` | `medium` | Client-side reasoning effort sent to Harbor |
| `port` | `4000` | Server port |
| `n_concurrent` | `4` | Concurrent Harbor trials |
| `smoke` | `false` | If true, run smoke test (hello-world dataset, ~2 min) |
| `harbor_model` | `openai/gpt-5.2` | Model name for Harbor bookkeeping |

## Key Differences from RouteLLM TB Experiment

| Aspect | RouteLLM | Orchestrator |
|--------|----------|-------------|
| Routing | BERT classifier + threshold | LLM orchestrator decides via system prompt |
| Server script | `run_routellm_server.py` | `run_orchestrator_server.py` |
| Benchmark script | `run_terminal_bench_harbor.sh` | `run_terminal_bench_harbor_orchestration.sh` |
| Routing stats | `/v1/routing/stats` available | Not available — no strong/weak counters |
| Tuning knob | `threshold` (0.0–1.0) | `max_delegation_depth`, tool descriptions |

## Workflow

### Step 1: Confirm configuration

Print a summary table before starting:

```
Orchestrator TB Experiment Configuration:
  Orchestrator model:       openai/openai/gpt-5.2
  Strong specialist:        openai/openai/gpt-5.2
  Weak specialist:          nvidia/nvidia/nemotron-3-super-v3
  Strong description:       High-capability model for complex reasoning...
  Weak description:         Faster, cheaper model for simpler subtasks...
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

Kill any existing process on the port, then start in the background:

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

This runs 2-6 hours for a full suite, ~2 min for smoke. Use `run_in_background` for full runs.

### Step 5: Display results

After the benchmark completes:
1. Show the Harbor exit code and pass/fail summary
2. Note that **no routing stats are available** in orchestrator mode (no `/v1/routing/stats`)
3. Check for server logs in `tmp/logs/` — these show delegation decisions if debug logging is enabled
4. Show any Harbor output with per-task results

### Step 6: Clean up

Stop the background server:

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true
```

## Important Notes

- The orchestrator server is started via `run_orchestrator_server.py` (repo root), which spawns `nemo_switchyard.server.run_orchestrator_server` as a subprocess
- The server delegates to the unified CLI: `nemo-switchyard orchestrator ...`
- Server logs go to `tmp/logs/orchestrator_server_${port}_{username}.log`
- Unlike RouteLLM, there is no threshold to tune — the orchestrator LLM decides when to delegate based on its judgment and the tool descriptions
- When `orchestrator_model == strong_model` (the default), delegation to the strong specialist adds an extra round-trip for the same model — this is by design (tests the orchestrator's delegation judgment) but increases latency
- The shell script sets `OPENAI_API_KEY=dummy` because the proxy handles authentication
- Docker must be running (TerminalBench tasks execute in containers)
- Harbor CLI must be installed (`uv tool install harbor` or available in `.venv/bin/harbor`)
