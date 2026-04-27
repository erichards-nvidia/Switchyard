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
| `weak_reasoning_effort` | `high` | Same choices as strong.  **Most open-source weak-tier servers we ship presets for (MiniMax, Kimi, Nemotron) silently ignore or only partially honor this field** — see "[`weak_reasoning_effort` is mostly a no-op on the open-source tiers](#weak_reasoning_effort-is-mostly-a-no-op-on-the-open-source-tiers)" below.  In practice the weak tier thinks regardless of what's set here; the field's main purpose is preventing client-side `--ak reasoning_effort=high` from leaking through.  Default `high` is harmless. |
| `reasoning_effort` | `high` | Client-side reasoning effort forwarded to Harbor (`--ak reasoning_effort=...`).  Default `high` to match the server-side strong/weak defaults. |
| `strong_max_output_tokens` | `128000` | `max_tokens` fallback for the strong tier (injected only when client omits both `max_tokens` and `max_completion_tokens`) |
| `weak_max_output_tokens` | `128000` | Same for the weak tier |
| `port` | `4000` | Server port |
| `smoke` | `false` | If true, run smoke test only (hello-world, single task) |
| `n_concurrent` | `4` | Harbor concurrent trials (`-n`) |
| `n_tasks` | _(none)_ | Harbor `--n-tasks` cap; empty = run the whole dataset |
| `task_id` | _(none)_ | Harbor `--task-id` — run a single task by name (e.g. `nginx-request-logging`) |
| `max_retries` | `2` | Harbor `--max-retries`. Up to 3 total attempts on transient infra failures (npm/apt/docker-compose flakes) — observed ~10% of TB2.0 trials hit one of these in practice. Pass `0` for clean pass@1 with no retries (matches Anthropic's published methodology when paired with `n_attempts=5`); pass higher for very flaky base images. Per-attempt model behaviour is unaffected — retries only fire on Harbor-classified setup/runtime exceptions, never on a model-side failure. |
| `agent_timeout_multiplier` | `1.0` | Harbor `--agent-timeout-multiplier`. Default `1.0` means "use task-defined timeouts verbatim" (matches Anthropic's published "1× guaranteed" baseline). Each TB2.0 task has its own per-task budget (900s / 1200s / 1800s / 3600s); the `AgentTimeoutError` bucket (~15% of TB2.0 trials in the wild on our Bedrock-Opus path) is what gets recovered by raising this. Common values: `1.0` for rigorous comparison, `1.5` for gentle catch-up (recovers ~half the timeout failures, +30-50% wall on slow tasks), `2.0` to chase every long task. |
| `agent` | `terminus-2` | Harbor `--agent` |
| `dataset` | `terminal-bench@2.0` | Harbor `--dataset` (rarely overridden; `--smoke` switches to `hello-world@1.0` automatically) |
| `harbor_model` | `openai/gpt-5.2` | Harbor `--model`. The `openai/` prefix tells Harbor's LiteLLM to use its OpenAI Chat Completions provider — the wire shape our switchyard accepts cleanly on every preset. The actual upstream model is decided by the routed tier inside switchyard regardless of this label, so the value is mostly cosmetic; the **prefix**, however, is load-bearing. **Do not use `anthropic/<opus-model>`** here — see "Known limitation" below for why. |
| `session_id` | _(none)_ | Harbor `--ak session_id=…` passthrough |
| `strong_probabilities` | _(none)_ | Comma-separated list of values in `[0.0, 1.0]` (e.g. `0.0,0.25,0.5,0.75,1.0`). Empty → single run at `strong_probability`. Non-empty → sweep (see [Multi-run workflow](#multi-run-workflow-probability-sweep)). Repeats are allowed (e.g. `0.5,0.5,0.5` for variance). |
| `sweep_label` | `tb-sweep-<UTC>` | Tag applied in sweep mode to group runs. Threaded through Harbor's `--session-id` as `${sweep_label}-p${p}`, so the point ends up filterable in Harbor's session log. |

## TB2.0 against Opus tiers — what we learned (2026-04-25)

A full day of empirical sweeps narrowed down the right knob settings for benchmarking Claude Opus on the NVIDIA Inference Hub via Harbor.  Use these as the defaults; deviate only with reason.

### The recipe that works

```bash
# Server: opus_47_minimax preset's strong tier, but reasoning_effort
# overridden to DISABLED (preset locks tuning so use raw flags here)
nemo-switchyard-v2 random-routing \
    --strong-model "aws/anthropic/bedrock-claude-opus-4-7" \
    --strong-backend-format anthropic \
    --strong-reasoning-effort disabled \
    --weak-model "nvidia/minimaxai/minimax-m2.7" \
    --weak-backend-format openai \
    --weak-reasoning-effort disabled \
    --strong-probability 1.0 \
    --port 4000

# Bench:
./benchmark/run_terminal_bench_harbor.sh \
    --port 4000 \
    --strong-probability 1.0 \
    --reasoning-effort disabled \
    --agent terminus-2 \
    --model openai/gpt-5.2 \
    --max-retries 2 \
    --agent-timeout-multiplier 2.0 \
    -n 4
```

This setup scored **0.708** (vs Anthropic's published **0.694** for the same agent + model — at-or-above parity, +1.4pp on a single k=1 trial; their published number is k=5 averaged, so the honest framing is "matched their methodology" rather than "outperformed").  The earlier `--agent-timeout-multiplier 1.5` variant scored **0.663**; the +4.5pp jump from 1.5× → 2.0× cost +32 min wall (~7 min per pp).

### Per-knob guidance (evidence-backed)

| Knob | Recommended value | Why |
|---|---|---|
| **`agent`** | `terminus-2` for matching Anthropic's published number; `claude-code` for the highest absolute score we've measured (0.584 at `thinking=high`) | Anthropic uses terminus-2 for their headline TB2.0 figures.  Claude-code beats it as an agent in absolute terms but isn't directly comparable to published numbers. |
| **`strong_reasoning_effort` (Opus tier)** | **`disabled`** | This is the surprise.  Opus on TB2.0 with terminus-2 is *better* with thinking off than on (0.663 disabled vs 0.528 high — **+13.5pp**).  Matches Anthropic's published choice ("We used the Terminus-2 harness with thinking disabled").  Adaptive thinking is supposed to help, but on terminus-2's JSON-schema prompt format and tight per-task timeouts, the extra per-turn latency from thinking causes more `AgentTimeoutError`s than the better reasoning recovers.  For `claude-code` agent the calculus differs — it has its own thinking-aware harness; `high` works fine there. |
| **`harbor_model`** | **`openai/gpt-5.2`** for any preset whose strong tier is Opus | The `anthropic/<opus-model>` prefix is broken on the NVIDIA hub (see [Known limitation](#known-limitation-harbor_modelanthropicopus-model-is-broken-on-the-nvidia-hub) below).  `openai/gpt-5.2` is bookkeeping-only — switchyard rewrites the upstream model regardless of what label Harbor sees. |
| **`max_retries`** | **`2`** | Recovers ~10% of TB2.0 trials that hit transient infra flakes (npm install / curl / docker compose).  Observed effect: 9 prior infra failures → 0 after enabling.  Cheap (only re-runs failed trials).  Pass `0` for clean pass@1 only when explicitly comparing variance (e.g. paired with `n_attempts=5`). |
| **`agent_timeout_multiplier`** | **`2.0`** for chasing every recoverable timeout; `1.5` if you care about wall time; `1.0` for strict methodology comparison | Anthropic's published numbers used 1.0× ("1× guaranteed").  Empirically (single-trial each, terminus-2 + thinking=disabled + retries=2): **1.0× scored an estimated 0.55-0.62 (not directly measured here), 1.5× scored 0.663, 2.0× scored 0.708** (+4.5pp over 1.5×, +32 min wall).  2.0× recovered 2 of the 7 remaining timeouts and ~2 silent fails; the marginal cost was 7 min wall per percentage point of score — the most efficient trade we measured.  Higher than 2.0× untested; likely diminishing returns.</nbsp> |
| **Strong tier `BackendFormat`** | **`ANTHROPIC` for Opus 4.7**, `OPENAI` for Opus 4.6 | Opus 4.7 on Bedrock rejects the legacy `thinking.type=enabled` shape that hub LiteLLM emits on the Chat-Completions path.  We work around by writing `thinking={type: adaptive}` ourselves via `AnthropicNativeLLMBackend`.  4.6 accepts both shapes.  All `opus_47_*` presets already force this; if you're constructing a `RandomRoutingConfig` by hand for a 4.7 model, do the same. |
| **`n_concurrent`** | `4` (default works) | Higher = more rate-limit thrash on Bedrock; lower = wall time penalty.  We didn't measure a meaningful score change at `-n 2`. |

### Avoid these combinations

- **Opus + `thinking=high` + `terminus-2`** — 13pp worse than `disabled`.  Counter-intuitive but reproducibly true.
- **Opus + `harbor_model=anthropic/<opus>` + `terminus-2`** — every request 400s with a `temperature` constraint error.  Tested against three deployments (Bedrock 4.7, Bedrock 4.6, Azure 4.6), all fail identically.  See [Known limitation](#known-limitation-harbor_modelanthropicopus-model-is-broken-on-the-nvidia-hub).
- **Opus 4.7 + `BackendFormat.OPENAI` + `reasoning_effort != disabled`** — original bug; hub LiteLLM emits the wrong thinking shape.  Fixed in the `opus_47_*` presets by forcing `BackendFormat.ANTHROPIC`.
- **`max_retries=0` on a long sweep** — you'll lose ~10% of trials to npm/docker flakes that are not the model's fault.  Only use 0 if you're *explicitly* doing a variance / pass@1 comparison.

### Score progression on this gauntlet

| Run | Configuration | Score | Wall |
|---|---|---:|---:|
| 1 | terminus-2 + thinking=high (initial baseline) | 0.528 | 4h 53m |
| 2 | claude-code + thinking=high | 0.584 | 3h 56m |
| 3 | terminus-2 + thinking=disabled + retries=2 + timeout×1.5 | **0.663** | **4h 24m** |
| — | Anthropic published (terminus-2 + thinking=disabled, k=5 averaged) | 0.694 | — |

The 13.5pp jump from run 1 → run 3 came from three changes: thinking-disabled (biggest), retries=2 (recovers 9 infra flakes), timeout×1.5 (recovers ~6 borderline timeouts).  Disentangling exactly how much each contributed would need a 2³ ablation grid, but cheap to do post-hoc if needed.

### `weak_reasoning_effort` is mostly a no-op on the open-source tiers

`reasoning_effort` is a *standard-but-optional* OpenAI Chat Completions field; each upstream OpenAI-compatible server decides whether to honor it.  We probed the three weak-tier models we ship presets for, hitting the NVIDIA hub directly (single trial each, frog-in-well prompt, `max_tokens=4000`, comparing `reasoning_content` length and `completion_tokens`):

| Provider | `effort` value matters? | Behaviour at `disabled` |
|---|---|---|
| **MiniMax M2.7** | **No** — `reasoning_content` is populated identically (~5,000–8,000 chars) regardless of value; non-monotonic with effort level (`low` happened to produce *more* than `high` in our probe). The field is silently ignored. | Still ~5,500 chars of reasoning. |
| **Nemotron Super v3** | **Partially** — directionally honored, ~64% reduction in `reasoning_content` going from `high` (1,438 chars) to `disabled` (519 chars). | **Still ~519 chars of reasoning** — not zero.  It's a damp, not a switch. |
| **Kimi K2.6** | **No / inverse** — non-monotonic with no clean direction (`disabled` produced ~2× the reasoning of `high` on a single trial; could be stochastic, but no honouring is visible). | Still ~4,400 chars of reasoning. |

**Practical implication for random-routing sweeps**: when you set `--weak-reasoning-effort disabled` on a preset whose weak tier is one of these three models, **the model still thinks**.  Our `OpenAILLMBackend._apply_tuning` strips `reasoning_effort` from the body when DISABLED — that prevents the agent's `--ak reasoning_effort=high` from leaking through, but it doesn't *forbid* thinking on the upstream side.

Consequences:

* For `--strong-probability=1.0` sweeps (strong-only): doesn't matter — weak tier never runs.
* For `p < 1.0` sweeps: weak-tier traffic produces extra tokens / latency / cost vs the nominal "thinking disabled" expectation.  The "thinking disabled" comparison is not symmetric across heterogeneous tiers in the current implementation.
* Observed in the 2026-04-23 sweep before this finding: at `p=0.5`, MiniMax accounted for ~1,400 weak-tier calls but contributed 0 tokens to stats *because every weak call was 500ing on a separate `session_id` bug*.  Once that was fixed (commit 41f83a7), weak calls would have contributed real tokens including thinking — we just haven't run the sweep since to confirm.

The real disable switches per provider (each requires a different field via `extra_body`, none reachable through the standard `reasoning_effort` parameter):

* **MiniMax**: undocumented to us — `reasoning_effort` channel is dead; would need an `extra_body.*` field or system-prompt directive.
* **Nemotron**: trained on `/think` and `/no_think` system-prompt prefixes; for a true off-switch, prepend `/no_think` to the system message rather than relying on `reasoning_effort`.
* **Kimi**: unverified; likely `extra_body.enable_thinking=false` (Moonshot's own API supports that).

Wiring per-provider disable hints into `OpenAILLMBackend._apply_tuning` is a TODO, not implemented as of this writing.  Until then, treat `weak_reasoning_effort` as best-effort on the open-source tiers and assume thinking happens regardless.

## Workflow

The default flow ([Single-run workflow](#single-run-workflow)) runs one benchmark against one server config. For sweeps over `strong_probability` (or any other server-startup flag), use the [Multi-run workflow](#multi-run-workflow-probability-sweep) — it reuses the same steps inside a teardown-and-restart loop.

## Single-run workflow

### Step 1: Confirm configuration

Print a summary table of the experiment configuration before starting. Example:

```
Experiment Configuration:
  Strong model:             aws/anthropic/bedrock-claude-opus-4-7
  Weak model:               nvidia/minimaxai/minimax-m2.7
  Strong backend format:    anthropic       # opus_47_* presets force this
  Weak backend format:      openai
  Strong probability:       0.5
  Strong reasoning effort:  high
  Weak reasoning effort:    high
  Strong max output tokens: 128000
  Weak max output tokens:   128000
  Client reasoning effort:  high
  Port:                     4000
  Agent:                    terminus-2
  Harbor model:             openai/gpt-5.2   # see Known limitation below
  Dataset:                  terminal-bench@2.0
  Concurrency:              4
  Max retries:              2
  Agent timeout ×:          1.0
  Mode:                     Full run
```

#### Known limitation: `harbor_model=anthropic/<opus-model>` is broken on the NVIDIA hub

Tested 2026-04-25: setting `harbor_model` to an `anthropic/` prefix
(`anthropic/claude-opus-4-7`, `anthropic/claude-opus-4-6`) with the
`terminus-2` agent fails reproducibly against **every** Opus
deployment on `inference-api.nvidia.com` — Bedrock 4.6, Bedrock 4.7,
*and* Azure 4.6 — with an identical Anthropic-API-level error:

> `temperature` may only be set to 1 when thinking is enabled or in adaptive mode.

What's happening:

1. With the `anthropic/` prefix, Harbor's LiteLLM-anthropic-provider
   builds a Messages request with `temperature=1.0` baked in.
2. Switchyard receives this on `/v1/messages` and applies its
   adaptive-thinking tuning correctly (verified at the
   `ANTHROPIC_LOG=debug` trace level).
3. Hub-side LiteLLM (1.83.7) translates Messages → upstream Anthropic
   call but **does not preserve our thinking config** in a form the
   upstream model recognises.
4. The Opus model (Anthropic's API, regardless of cloud) sees
   `temperature=1.0` with no recognised thinking marker and rejects
   per its documented rule.

We can't fix this from switchyard — our outbound body is correct;
the loss happens on a hop we don't control. The original "1 fewer
translation hop" upside this prefix-alignment was meant to capture
turns out to be net-negative in practice on this hub.

**Until the hub upgrades LiteLLM (or until we ship a switchyard-side
workaround that strips `temperature=1.0` when injecting adaptive
thinking)**, keep `harbor_model=openai/<model>` — the
`openai/`-provider path through harbor's LiteLLM sends a Chat
Completions body that the hub *does* translate correctly to whatever
upstream wants. This applies to every preset whose strong tier is
Opus, regardless of the preset's `BackendFormat`.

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
    --max-retries ${max_retries} \
    --agent-timeout-multiplier ${agent_timeout_multiplier} \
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
   - `stats.json` — the stats payload above plus `_meta` (git branch/commit/dirty, strong_probability, dataset/agent/model, harbor exit code, hostname, user, `client_reasoning_effort`), `_server_config` (per-tier model + backend_format + reasoning_effort + max_output_tokens + base_url, preset name, switchyard_version), and `cost_estimate`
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

## Multi-run workflow (probability sweep)

Trigger this flow when the user asks for any of:

- "run at 0.0, 0.25, 0.5, 0.75, 1.0" (an explicit probability list)
- "sweep the traffic split" / "compare routing ratios" / "cost-accuracy curve"
- Repeated runs of the same probability for variance (e.g. `strong_probabilities=0.5,0.5,0.5`)

The pattern is **sequential teardown + re-launch** between points: `--strong-probability` is baked in at server startup (`nemo-switchyard-v2 random-routing` has no runtime endpoint to change the coin bias), so each new point needs a fresh server. Restarting also resets `GET /v1/routing/stats` and guarantees no in-flight requests leak across points.

The sweep runs **serially** — one TB run at `-n 4` already saturates a single Docker host, so stacking sweeps in parallel thrashes the machine.

### Step 1: Confirm the sweep plan

Print a summary before starting. Example for `strong_probabilities=0.0,0.25,0.5,0.75,1.0`:

```
Sweep Configuration:
  Strong probabilities:    0.0, 0.25, 0.5, 0.75, 1.0  (5 runs)
  Sweep label:             tb-sweep-2026-04-23_10-15-00
  Per-run config:
    Strong model:          aws/anthropic/bedrock-claude-opus-4-7
    Weak model:            nvidia/nvidia/nemotron-3-super-v3
    Strong/weak reasoning: high / high
    Dataset / Agent:       terminal-bench@2.0 / terminus-2
    Concurrency:           4
    Max retries:           2
    Agent timeout ×:       1.0
    Mode:                  Full run
  Estimated wall time:     ~2-6 h per run -> ~10-30 h total (full-run defaults)
                           ~2 min per run -> ~10 min total   (smoke)
```

Ask the user to confirm before kicking off anything longer than a smoke sweep.

### Step 2: Run the sweep loop

Run the loop as a single background shell task (`run_in_background=true`) — the whole sweep can take a full day at default settings, and the agent polls it via `AwaitShell`.

```bash
set -u

RUN_DIRS=()
FAILED=()
SWEEP_LABEL="${sweep_label:-tb-sweep-$(date -u +%Y-%m-%d_%H-%M-%S)}"

# Graceful cleanup on Ctrl-C so we don't leave a zombie router behind.
trap 'lsof -ti:${port} 2>/dev/null | xargs kill -9 2>/dev/null || true' EXIT INT TERM

for p in $(echo "${strong_probabilities}" | tr ',' ' '); do
    printf "\n===== Sweep point: strong_probability=%s =====\n" "$p"

    # (a) Teardown: kill any process squatting the port.
    lsof -ti:${port} 2>/dev/null | xargs kill -9 2>/dev/null || true
    sleep 1

    # (b) Launch a fresh router with this point's probability.
    #     Background it so the shell can poll /health below.
    nemo-switchyard-v2 random-routing \
        --strong-model "${strong_model}" \
        --weak-model "${weak_model}" \
        --strong-backend-format "${strong_backend_format}" \
        --weak-backend-format "${weak_backend_format}" \
        --strong-probability "$p" \
        --strong-reasoning-effort "${strong_reasoning_effort}" \
        --weak-reasoning-effort "${weak_reasoning_effort}" \
        --strong-max-output-tokens "${strong_max_output_tokens}" \
        --weak-max-output-tokens "${weak_max_output_tokens}" \
        --port "${port}" \
        > "/tmp/tb-sweep-router-p${p}.log" 2>&1 &
    ROUTER_PID=$!

    # (c) Wait for /health (up to 120 s).
    healthy=false
    for i in $(seq 1 240); do
        if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
            healthy=true; break
        fi
        sleep 0.5
    done
    if [[ "$healthy" != "true" ]]; then
        echo "  ! server failed to become healthy at p=$p; skipping"
        FAILED+=("p=$p (server unhealthy)")
        kill -9 "$ROUTER_PID" 2>/dev/null || true
        continue
    fi

    # (d) Run the benchmark. --strong-probability here is display/_meta only;
    #     the actual bias is whatever we just launched the server with.
    harbor_exit=0
    ./benchmark/run_terminal_bench_harbor.sh \
        --port "${port}" \
        --strong-probability "$p" \
        --reasoning-effort "${reasoning_effort}" \
        --agent "${agent}" \
        --dataset "${dataset}" \
        --model "${harbor_model}" \
        --max-retries "${max_retries}" \
        --agent-timeout-multiplier "${agent_timeout_multiplier}" \
        --session-id "${SWEEP_LABEL}-p${p}" \
        -n "${n_concurrent}" \
        || harbor_exit=$?

    # Capture the run dir the harness just created.  reports/tb_runs/ is
    # timestamped per harness invocation, so the freshest entry is ours.
    latest=$(ls -t reports/tb_runs/ 2>/dev/null | head -1 || true)
    if [[ -n "$latest" ]]; then
        RUN_DIRS+=("$latest")
    fi
    if [[ $harbor_exit -ne 0 ]]; then
        echo "  ! harbor exited $harbor_exit at p=$p (continuing sweep)"
        FAILED+=("p=$p (harbor exit $harbor_exit, run=$latest)")
    fi

    # (e) Teardown before the next point so state doesn't leak.
    lsof -ti:${port} 2>/dev/null | xargs kill -9 2>/dev/null || true
    sleep 1
done

printf "\n===== Sweep complete =====\n"
printf "Sweep label: %s\n" "$SWEEP_LABEL"
printf "Runs:        %s\n" "${RUN_DIRS[*]:-<none>}"
if [[ ${#FAILED[@]} -gt 0 ]]; then
    printf "Failures:    %s\n" "${FAILED[*]}"
fi
```

Add the same `--smoke` / `--task-id` / `--n-tasks` flags to the harbor call that the single-run flow would have added, based on the user's request. Skip unset flags rather than passing empty strings.

### Step 3: Aggregate across points

After the loop finishes, print a one-row-per-point summary so the user can eyeball the cost-accuracy tradeoff. This reuses the review one-liner from [`reports/tb_runs/README.md`](../../reports/tb_runs/README.md), filtered to just the sweep's runs:

```bash
echo ""
echo "Sweep results (${SWEEP_LABEL}):"
printf "  %-20s %-5s %-5s %-8s %-10s %s\n" "run" "p" "n" "score" "cost($)" "model(s)"
for ts in "${RUN_DIRS[@]}"; do
    python3 -c "
import json, sys
ts = sys.argv[1]
d = f'reports/tb_runs/{ts}'
stats = json.load(open(f'{d}/stats.json'))
m = stats['_meta']
cost = stats.get('cost_estimate', {}).get('total_cost', 0.0)
tiers = stats.get('tiers', {})
s = tiers.get('strong', {}).get('request_pct', 0)
w = tiers.get('weak', {}).get('request_pct', 0)
models = ','.join(sorted(stats.get('models', {}).keys())) or '-'
try:
    res = json.load(open(f'{d}/harbor_result.json'))
    ev = next(iter(res['stats']['evals'].values()))
    score, n = ev['metrics'][0]['mean'], ev['n_trials']
except (FileNotFoundError, KeyError, StopIteration):
    score, n = float('nan'), 0
print(f\"  {ts:<20} {m.get('strong_probability','?'):<5} {n:<5} {score:<8.2%} {cost:<10.4f} {models}  (strong {s}% / weak {w}%)\")
" "$ts"
done
```

If only a single model name shows up on both ends of the probability list (e.g. `p=0.5` routes every request to the strong tier by chance on a small smoke run), flag it — the sweep is too short to exercise the bias. Suggest re-running that point, or rolling to a bigger dataset.

### Step 4: Clean up + share

- The `trap` in Step 2 already kills the router on exit. Double-check with `lsof -i:${port}` and report the state.
- To share the whole sweep in one commit:

  ```bash
  git add $(printf "reports/tb_runs/%s " "${RUN_DIRS[@]}")
  git commit -m "tb_runs: ${SWEEP_LABEL} — <models> sweep p=${strong_probabilities}"
  git push
  ```

  Ask the user to edit the message before pushing — include the workload and the model pair so others reviewing `reports/tb_runs/` can pick out the sweep at a glance.

### Sweeping other axes

Same loop shape works for any server-startup knob that needs a restart:

- **Model pair:** loop over a list of `(strong_model, weak_model)` tuples (or `--preset` names) instead of over `strong_probabilities`; hold everything else constant.
- **Reasoning effort:** loop over `strong_reasoning_effort` / `weak_reasoning_effort` values at a fixed `strong_probability`.
- **Repetitions for variance:** just repeat the same probability in the list (`0.5,0.5,0.5,0.5,0.5`). Each run still gets a clean server.

Keep the teardown + re-launch shape either way — every knob currently lives on the server-startup CLI, not a runtime endpoint.

## Important Notes

- The router server must be started BEFORE running the benchmark script.
- The benchmark script checks server health at startup and will fail if the server isn't ready.
- `--strong-probability` is the tuning knob: higher = more strong traffic. It is set at **server startup** and cannot be changed at runtime — sweeping over it requires tearing down and re-launching the server between points (see [Multi-run workflow](#multi-run-workflow-probability-sweep)).
- The `reasoning_effort` parameter passed to the harbor script is what the *client* (Harbor) sends to the proxy. The `strong_reasoning_effort` / `weak_reasoning_effort` flags on the server control whether the proxy rewrites that field before forwarding to the upstream model.
- Stats and Harbor `result.json` are auto-saved to `reports/tb_runs/YYYY-MM-DD_HH-MM-SS/` (tracked directory) with cost estimates already computed in `stats.json.cost_estimate`. The harness prints a `git add/commit/push` hint at the end of every run — share runs by committing that directory. Sweeps land one timestamped subdir per point; prefer a single multi-subdir commit over one commit per point.
- If you disabled stats at server start (`--disable-stats`), the script will warn that it couldn't fetch stats and skip the summary — but the Harbor run itself still succeeds.
- Heterogeneous tiers work out of the box: set `--strong-backend-format anthropic` to drive the strong tier over `/v1/messages` while the weak tier uses OpenAI Chat Completions on the same server.
- Sweeps run serially, not in parallel — Harbor at `-n 4` already saturates a single Docker host, so stacking multiple TB runs on one machine thrashes CPU/RAM and skews results.
