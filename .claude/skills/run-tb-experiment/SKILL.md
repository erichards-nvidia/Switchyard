---
name: run-tb-experiment
description: Run a TerminalBench 2.0 experiment against a SwitchyardV2 random-routing server. Use this skill when asked to run terminal bench, TB experiments, or benchmark with routing.
---

# Run TerminalBench Experiment

Run a TerminalBench 2.0 benchmark end-to-end: start a `nemo-switchyard-v2 random-routing` server, execute the Harbor benchmark, display results, and clean up.

This skill targets the V2 `RandomRoutingLLMBackend` — a weighted-coin router across two tiers (strong + weak), with no RouteLLM / HuggingFace / LiteLLM dependency. The tuning knob is `--strong-probability` (polarity: higher = more strong traffic).

## Parameters

Extract these from the user's request. Use defaults if not specified:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `strong_model` | `aws/anthropic/bedrock-claude-opus-4-7` | Strong/expensive model as exposed on NVIDIA Inference Hub. Do **not** prepend a LiteLLM provider prefix like `openai/` — the V2 random-routing backend forwards the model string verbatim to the OpenAI SDK, and the hub will 401 on unknown prefixes. |
| `weak_model` | `nvidia/nvidia/nemotron-3-super-v3` | Weak/cheap model as exposed on NVIDIA Inference Hub. Same no-prefix rule as `strong_model`. |
| `strong_backend_format` | `openai` | Wire format: `openai` (Chat Completions) or `anthropic` (`/v1/messages`) |
| `weak_backend_format` | `openai` | Wire format for weak tier |
| `strong_probability` | `0.5` | Probability of routing to strong, in [0.0, 1.0]. `1.0` = all strong, `0.0` = all weak, `0.5` = balanced. |
| `strong_reasoning_effort` | `high` | `none` (passthrough), `disabled`, `low`, `medium`, `high`, `xhigh` (Anthropic Opus 4.7 only), `max` (Anthropic 4.6+).  Default `high` because the benchmark is a coding workload — extra thinking is usually worth the cost. |
| `weak_reasoning_effort` | `high` | Same choices as strong.  Default `high` too; servers that don't support `reasoning_effort` drop it silently, so oversizing is safe. |
| `reasoning_effort` | `high` | Client-side reasoning effort forwarded to Harbor (`--ak reasoning_effort=...`).  Default `high` to match the server-side strong/weak defaults. |
| `strong_max_output_tokens` | `128000` | `max_tokens` fallback for the strong tier (injected only when client omits both `max_tokens` and `max_completion_tokens`) |
| `weak_max_output_tokens` | `128000` | Same for the weak tier |
| `port` | `4000` | Server port |
| `smoke` | `false` | If true, run smoke test only (hello-world, single task) |
| `n_concurrent` | `4` | Harbor concurrent trials (`-n`) |
| `n_tasks` | _(none)_ | Harbor `--n-tasks` cap; empty = run the whole dataset |
| `task_id` | _(none)_ | Harbor `--task-id` — run a single task by name (e.g. `nginx-request-logging`) |
| `agent` | `terminus-2` | Harbor `--agent` |
| `dataset` | `terminal-bench@2.0` | Harbor `--dataset` (rarely overridden; `--smoke` switches to `hello-world@1.0` automatically) |
| `harbor_model` | `openai/gpt-5.2` | Harbor `--model` for bookkeeping only — the server rewrites it per tier |
| `session_id` | _(none)_ | Harbor `--ak session_id=…` passthrough |

## Workflow

### Step 1: Confirm configuration

Print a summary table of the experiment configuration before starting. Example:

```
Experiment Configuration:
  Strong model:             aws/anthropic/bedrock-claude-opus-4-7
  Weak model:               nvidia/nvidia/nemotron-3-super-v3
  Strong backend format:    openai
  Weak backend format:      openai
  Strong probability:       0.5
  Strong reasoning effort:  high
  Weak reasoning effort:    high
  Strong max output tokens: 128000
  Weak max output tokens:   128000
  Client reasoning effort:  high
  Port:                     4000
  Agent:                    terminus-2
  Dataset:                  terminal-bench@2.0
  Concurrency:              4
  Mode:                     Full run
```

### Step 2: Start the router server

Kill any existing process on the port, then start the V2 random-routing server in the background:

```bash
# Kill existing process on the port
lsof -ti:${port} | xargs kill -9 2>/dev/null || true

# Start the server (run_in_background=true).  Credentials resolve from
# NVIDIA_API_KEY / OPENAI_API_KEY / secrets.json automatically.
nemo-switchyard-v2 random-routing \
    --strong-model "${strong_model}" \
    --weak-model "${weak_model}" \
    --strong-backend-format ${strong_backend_format} \
    --weak-backend-format ${weak_backend_format} \
    --strong-probability ${strong_probability} \
    --strong-reasoning-effort ${strong_reasoning_effort} \
    --weak-reasoning-effort ${weak_reasoning_effort} \
    --strong-max-output-tokens ${strong_max_output_tokens} \
    --weak-max-output-tokens ${weak_max_output_tokens} \
    --port ${port}
```

Use `run_in_background: true` for this command. The server needs to stay running.

Add `--strong-api-key` / `--strong-api-base` (or the `--weak-*` variants) only when the strong and weak tiers use different providers / credentials; otherwise rely on the shared `--api-key` / `--base-url` resolved from env vars and `secrets.json`.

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

Execute the Harbor benchmark script, threading through the Harbor-level knobs:

```bash
./benchmark/run_terminal_bench_harbor.sh \
    --port ${port} \
    --strong-probability ${strong_probability} \
    --reasoning-effort ${reasoning_effort} \
    --agent ${agent} \
    --dataset ${dataset} \
    --model ${harbor_model} \
    -n ${n_concurrent}
```

Optional flags to add based on the user's request:

- `--smoke` if smoke test mode is requested
- `--task-id ${task_id}` to run a single task
- `--n-tasks ${n_tasks}` to cap the run at N tasks
- `--session-id ${session_id}` to tag a Harbor session

Skip a flag entirely when its parameter is unset/default rather than passing an empty string.

This command may run for a long time (2-6 hours for full runs, ~2 min for smoke). Use a generous timeout or `run_in_background` for full runs.

### Step 5: Display results

After the benchmark completes:
1. Show the Harbor exit code.
2. Show routing statistics from the script output. The V2 stats shape is:
   - `total_requests`, `total_tokens` (with `prompt` / `completion` / `reasoning` / `cached` / `cache_creation` sub-fields)
   - `tiers.strong` and `tiers.weak`: `{model, calls, request_pct, total_tokens, token_pct}`
   - `models.<name>`: `{tier, calls, prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens, cache_creation_tokens, token_pct}`
3. The script also prints the cost breakdown from `nemo_switchyard.core.cost_estimator.format_cost_report` (one entry per model, with base / cache-write / cache-read splits).
4. Per-run artifacts are written to `reports/tb_runs/${TIMESTAMP}/` — a **tracked** directory:
   - `stats.json` — the stats payload above plus `_meta` (git branch/commit/dirty, strong_probability, dataset/agent/model, harbor exit code, hostname, user) and `cost_estimate`
   - `harbor_result.json` — copied from `jobs/<harbor_ts>/result.json`; per-task pass/fail and overall score
   Show `reports/tb_runs/${TIMESTAMP}/` to the user and note that it is ready to commit.

### Step 6: Clean up

Stop the background router server:

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true
```

### Step 7: Share the run (optional but encouraged)

The harness already prints a copy-paste git hint. Only run these commands if the user asks you to push — otherwise just remind them:

```bash
git add reports/tb_runs/${TIMESTAMP}
git commit -m "tb_runs: ${TIMESTAMP}"
git push
```

Ask before pushing, so the user can edit the commit message to describe the experiment (e.g., `tb_runs: 2026-04-22_12-00-00 — gpt-5.2 vs nemotron-3-super-v3 @ p=0.7, reasoning high`). See [`reports/tb_runs/README.md`](../../reports/tb_runs/README.md) for the review-across-runs one-liners.

## Important Notes

- The router server must be started BEFORE running the benchmark script.
- The benchmark script checks server health at startup and will fail if the server isn't ready.
- `--strong-probability` is the tuning knob: higher = more strong traffic.
- The `reasoning_effort` parameter passed to the harbor script is what the *client* (Harbor) sends to the proxy. The `strong_reasoning_effort` / `weak_reasoning_effort` flags on the server control whether the proxy rewrites that field before forwarding to the upstream model.
- Stats and Harbor `result.json` are auto-saved to `reports/tb_runs/YYYY-MM-DD_HH-MM-SS/` (tracked directory) with cost estimates already computed in `stats.json.cost_estimate`. The harness prints a `git add/commit/push` hint at the end of every run — share runs by committing that directory.
- If you disabled stats at server start (`--disable-stats`), the script will warn that it couldn't fetch stats and skip the summary — but the Harbor run itself still succeeds.
- Heterogeneous tiers work out of the box: set `--strong-backend-format anthropic` to drive the strong tier over `/v1/messages` while the weak tier uses OpenAI Chat Completions on the same server.
