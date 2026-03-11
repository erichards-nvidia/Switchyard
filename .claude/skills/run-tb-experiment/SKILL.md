---
name: run-tb-experiment
description: Run a TerminalBench 2.0 experiment with a RouteLLM router server. Use this skill when asked to run terminal bench, TB experiments, or benchmark with routing.
---

# Run TerminalBench Experiment

Run a TerminalBench 2.0 benchmark end-to-end: start a RouteLLM router server, execute the Harbor benchmark, display results, and clean up.

## Parameters

Extract these from the user's request. Use defaults if not specified:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `router_type` | `random` | Router algorithm: `bert`, `causal_llm`, `mf`, `sw_ranking`, `random` |
| `threshold` | `0.6` | Routing threshold 0.0-1.0 (higher = more weak model traffic) |
| `strong_model` | `openai/openai/openai/gpt-5.2` | Strong/expensive model |
| `weak_model` | `openai/nvidia/nvidia/nemotron-3-super-preview` | Weak/cheap model |
| `strong_reasoning_policy` | `passthrough` | Policy: `passthrough`, `strip`, `force_high`, `force_medium`, `force_low` |
| `weak_reasoning_policy` | `strip` | Policy: `passthrough`, `strip`, `force_high`, `force_medium`, `force_low` |
| `reasoning_effort` | `medium` | Client-side reasoning effort sent to Harbor: `high`, `medium`, `low` |
| `port` | `4000` | Server port |
| `strong_max_output_tokens` | `128000` | Max output tokens for the strong model |
| `weak_max_output_tokens` | `128000` | Max output tokens for the weak model |
| `smoke` | `false` | If true, run smoke test only (single task) |
| `router_config` | _(none)_ | Optional preset: `terminal_bench_optimum`, `terminal_bench_experiment`, etc. |

## Workflow

### Step 1: Confirm configuration

Print a summary table of the experiment configuration before starting. Example:

```
Experiment Configuration:
  Router type:              random
  Threshold:                0.7
  Strong model:             openai/openai/openai/gpt-5.2
  Weak model:               openai/nvidia/openai/gpt-oss-120b
  Strong reasoning policy:  passthrough
  Weak reasoning policy:    force_high
  Strong max output tokens: 128000
  Weak max output tokens:   128000
  Client reasoning effort:  high
  Port:                     4000
  Mode:                     Full run
```

### Step 2: Start the router server

Kill any existing process on the port, then start the router server in the background:

```bash
# Kill existing process on the port
lsof -ti:${port} | xargs kill -9 2>/dev/null || true

# Start the server (run_in_background=true)
python run_routellm_server.py \
    --router-type ${router_type} \
    --threshold ${threshold} \
    --strong-model "${strong_model}" \
    --weak-model "${weak_model}" \
    --strong-reasoning-policy ${strong_reasoning_policy} \
    --weak-reasoning-policy ${weak_reasoning_policy} \
    --strong-max-output-tokens ${strong_max_output_tokens} \
    --weak-max-output-tokens ${weak_max_output_tokens} \
    --port ${port}
```

If `router_config` is set, add `--router-config ${router_config}` and let CLI overrides take precedence.

Use `run_in_background: true` for this command. The server needs to stay running.

### Step 3: Wait for server health

Poll the health endpoint until the server is ready (up to 120 seconds):

```bash
for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:${port}/health >/dev/null 2>&1; then
        echo "Server healthy after $((i/2))s"
        break
    fi
    sleep 0.5
done
```

If the server doesn't become healthy within 120s, check the background task output for errors and report to the user.

### Step 4: Run the benchmark

Execute the Harbor benchmark script:

```bash
./run_terminal_bench_harbor.sh \
    --port ${port} \
    --threshold ${threshold} \
    --reasoning-effort ${reasoning_effort}
```

Add `--smoke` if smoke test mode is requested.

This command may run for a long time (2-6 hours for full runs, ~2 min for smoke). Use a generous timeout or `run_in_background` for full runs.

### Step 5: Display results

After the benchmark completes:
1. Show the Harbor exit code
2. Show routing statistics from the script output (strong/weak split, token usage, cost)
3. Check for saved stats in `tmp/router_runs/` and display the latest

### Step 6: Clean up

Stop the background router server:

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true
```

## Important Notes

- The router server must be started BEFORE running the benchmark script
- The benchmark script checks server health at startup and will fail if the server isn't ready
- For `random` router type, no checkpoint is needed (skip `--router-checkpoint`)
- The `reasoning_effort` parameter in the shell script is what the *client* sends; the `*_reasoning_policy` on the server controls what actually reaches the model
- Full TerminalBench runs can take 2-6 hours; smoke tests take ~2 minutes
- Stats are auto-saved to `tmp/router_runs/stats_YYYY-MM-DD_HH-MM-SS.json`
