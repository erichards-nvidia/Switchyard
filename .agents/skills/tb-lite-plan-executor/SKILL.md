---
name: tb-lite-plan-executor
description: Run a Terminal-Bench "Lite" benchmark via Harbor against a Switchyard server wired with the plan-executor chain. A single executor backend with an optional planner LLM that decides per request whether to inject a precomputed plan. Use when asked to benchmark the planner pattern, A/B planner-on vs planner-off, sweep cheap-planner vs expensive-planner controls, or measure whether planning distillation lifts a cheap executor toward strong-model solve rate. Defaults to the 100-task `openthoughts-tblite@2.0` dataset; the 89-task `terminal-bench@2.0` and 200-task `terminal-bench-pro@1.0` are opt-in alternatives.
---

# tb-lite-plan-executor — planner / executor benchmark on Terminal-Bench Lite

End-to-end Terminal-Bench "Lite" run against the
:mod:`switchyard.router.plan_executor` primitive.  Starts a
`benchmark/run_plan_executor_server.py` server, drives Harbor's
`openthoughts-tblite@2.0` (100 tasks, NousResearch reformat — the
default "Lite" dataset), saves cost / per-task results, tears down.

The chain is::

    PlanningRequestProcessor      (real planner LLM call;
                                    emits PlannerDecision)
        -> {single Rust-native executor backend}
        -> DefaultResponseTranslator

Sibling pattern to [`tb-lite-llm-classifier`](../tb-lite-llm-classifier/SKILL.md)
(LLM classifier + multi-tier routing) and
[`run-tb-experiment`](../run-tb-experiment/SKILL.md) (random-routing
weighted coin).  Use this one for benchmarking the **planner pattern**;
use the classifier one for tier routing; use the random one for
traffic-split sweeps.  The plan-executor and llm-classifier are
**independent** primitives (see `switchyard/router/plan_executor` vs
`switchyard/router/llm_classifier`); this skill exercises the
plan-executor alone.

> **"Lite" disambiguation.** When the user says "TB lite" / "tb 2.0
> lite" / "terminal bench lite" with no other qualifier, default to
> **`openthoughts-tblite@2.0`** (100 tasks, NousResearch reformat) —
> the dataset literally named "tblite".  The 89-task
> `terminal-bench@2.0` (the original Stanford set Anthropic publishes
> against) is opt-in only.  `terminal-bench-pro@1.0` (200 tasks) is
> "Pro", not Lite.

Two modes supported, selected via `--mode`:

- **`planner`** (default) — full chain: planner LLM runs per request,
  emits a :class:`PlannerDecision` JSON.  If ``plan_needed=True`` the
  rendered plan is injected as the first system message before
  dispatch to the executor; if ``plan_needed=False`` the request flows
  through unmodified.  The actual deliverable to benchmark.
- **`no-planner`** — bypass the planner entirely
  (`PlanningTriggerMode.DISABLED`).  Requests go straight to the
  executor backend.  Sub-millisecond overhead; the cost-floor
  baseline for the planner-vs-no-planner comparison.

## The sweep — core (2 runs) and full (4 runs)

The headline experiment is a **planner / executor cross-model sweep**.
There are two cross-model planner configurations, and you can run
them with or without the no-planner baselines depending on what
question you're answering.

### Core sweep (recommended starting point — 2 runs)

Run just the two planner-on configurations head-to-head.  Answers:
*"which planner-executor pairing solves more on TB-Lite?"*  Skips the
no-planner baselines, so it does not tell you whether planning lifts
the executor *at all* — but the head-to-head is the question you most
likely want answered first.  Mirrors the original "two configs is
enough" framing.

| Config name | Planner | Executor | Status | Hypothesis |
|---|---|---|---|---|
| **Distillation** | Opus 4.7 (Bedrock) | DeepSeek V4 Pro | ✅ supported | A frontier planner provides a structural scaffold that lifts a cheap executor toward strong-model solve rate.  Cost shape: Opus planner tax + cheap V4 Pro execution. |
| **Cheap-planner control** | DeepSeek V4 Pro | Opus 4.7 (Bedrock) | ❌ **unsupported** under this primitive | A cheap planner adds value to a frontier model.  Bedrock-hosted Anthropic executors reject assistant prefill (HTTP 400 `"This model does not support assistant message prefill"`), and the plan-injection mechanic this primitive uses (prefill + response-prepend) requires prefill.  Use a non-Bedrock executor for this configuration, or address via a separate primitive. |

One supported run, ~3–5 h wall, ~$50–80 (the Distillation config).
The Cheap-planner-control config needs a non-Bedrock executor to be
runnable here.

### Full sweep (adds isolation baselines — 4 runs)

For headline "does planning help?" numbers, pair each planner-on run
with its **same-executor no-planner baseline** so the planner lift
is properly isolated.  Use this once the core sweep numbers look
promising and you want to claim a specific lift number.

| Run | Planner | Executor | Why |
|---|---|---|---|
| Distillation baseline | — (no-planner) | V4 Pro | Cost floor: cheap executor alone |
| Distillation w/ planner | Opus 4.7 | V4 Pro | Does Opus planning lift V4 Pro? |
| Cheap-planner baseline | — (no-planner) | Opus 4.7 | Solve-rate ceiling: strong executor alone |
| Cheap-planner w/ planner | V4 Pro | Opus 4.7 | **Unsupported** — Bedrock-Opus executor rejects assistant prefill.  See Core sweep for details. |

Pairs (1,2) and (3,4) isolate the planner contribution for one
executor.  ~11–19h wall, ~$130–500.

> **Bedrock-Opus executor is out of scope for this primitive.**  Plan
> injection uses prefill + response-prepend; NIH's LiteLLM-Bedrock
> shim returns `HTTP 400 "This model does not support assistant
> message prefill. The conversation must end with a user message."`
> on any prefill, so Bedrock-Opus cannot serve as the executor here.
> Native-Anthropic and OSS-on-NIH vLLM executors are fine.

### Iteration sweep (curated subset — fast)

For inner-loop routing-logic iteration, run either sweep against the
**20-task subset** (`subset=true`, points at
`benchmark/tb_lite_subset_20.txt`).  Cuts wall and cost ~5×:
- Core (2 runs subset): ~1.5–2h wall, ~$10–40
- Full (4 runs subset): ~3–4h wall, ~$25–100

20-task numbers have ±2–5 pp noise floor; **don't quote them as
headline numbers**, only use them to validate a change moved the
needle before committing to a full pass.

## Parameters

Extract from the user's request; use defaults otherwise.

| Parameter | Default | Description |
| --- | --- | --- |
| `mode` | `planner` | `planner` (real planner LLM runs per request and decides plan_needed itself) or `no-planner` (`PlanningTriggerMode.DISABLED`, no planner call). The `no-planner` mode incurs no planner token spend or wall-time tax. |
| `executor_model` | `nvidia/deepseek-ai/evals-deepseek-v4-pro` | Executor model id (the model that answers the request after the planner has run). Default is the **benchmarking-gateway variant** of DeepSeek V4 Pro on NVIDIA Inference Hub (1.6T/49B-MoE, 1M context, ~99% cache-hit discount, paired with `X-Inference-Priority: batch` + `chat_template_kwargs.enable_thinking=False` set automatically by the server). The `evals-` prefix routes through the benchmarking gateway, bypassing the regular gateway's 6-min timeout that otherwise manifests as cascading 504s on V4-class models under benchmark concurrency. For non-benchmark traffic use `nvidia/deepseek-ai/deepseek-v4-pro` instead. **Bedrock-hosted Anthropic models (`aws/anthropic/bedrock-...`) cannot serve as the executor under this primitive** — they reject assistant prefill, which the plan-injection mechanic requires.  See "Executor contract — prefill required" below. |
| `planner_model` | `aws/anthropic/bedrock-claude-opus-4-7` | Planner LLM model id. Default is **Opus 4.7 on Bedrock** for the distillation experiment — a frontier planner whose decomposition capacity is what we're trying to distill into the cheap executor's prompt. For the cheap-planner control flip to `nvidia/deepseek-ai/evals-deepseek-v4-pro`. Strict structured outputs are sent by default (`response_format={"type": "json_schema", …}` built from the `PlannerDecision` Pydantic schema, mirroring the LLM-classifier pattern); Bedrock-Anthropic planners get `response_format` omitted automatically because LiteLLM rewrites it into a tool-use scaffold that breaks `content` parsing. |
| `executor_backend_format` | `openai` | Wire format for the executor: `openai` (Chat Completions) or `anthropic` (/v1/messages). Use `anthropic` for Opus 4.7 on Bedrock — adaptive thinking only works on `/v1/messages`. The one-button launcher pins this to `openai` (matches the default V4 Pro executor); the cheap-planner control configuration that puts Opus as executor requires the full-control entrypoint, see "Cheap-planner control invocation" below. |
| `planner_inject_plan` | `true` | Whether to inject the rendered plan text into the outbound request body when the planner returns `plan_needed=True`. `false` makes the planner a pure classifier (stamps `PlannerDecision` on ctx, does not modify the request) — useful for measuring planner classification accuracy independent of the prompt-injection confound. |
| `planner_fail_open` | `true` | When `true` (default), a planner error or timeout leaves the request unmodified and lets it flow to the executor. When `false`, planner errors surface as 5xx to the client. Set `false` only for strict-test environments. |
| `planner_max_request_chars` | `16_000` | Cap on the request summary string the planner sees, in characters. Truncates the JSON dump of the inbound request body so a huge agent-loop turn doesn't blow the planner's context. |
| `planner_disable_reasoning` | `auto` | Whether the planner call passes `chat_template_kwargs.enable_thinking=False` as `extra_body`. **Required for OSS-on-NIH planners** (DeepSeek V4, Nemotron, Kimi, Qwen — any vLLM/SGLang-served reasoning model) — without it, V4 misroutes structured-JSON output into `reasoning_content` and `content` comes back empty. **Rejected by vendor-proxy planners** (Opus 4.7 on Bedrock 400s with `"chat_template_kwargs: Extra inputs are not permitted"`, causing the planner to fail-open on every request). The benchmark server and one-button launcher both auto-detect via `_planner_needs_disable_reasoning()` (returns True iff the planner model id matches the `_NIH_OSS_PROVIDERS` allowlist). Override via `--planner-disable-reasoning {always,never}` on the full-control entrypoint when you need to force the value (e.g. testing a non-NVIDIA upstream). |
| `port` | `4000` | Server bind port. |
| `host` | `127.0.0.1` | Server bind host. |
| `base_url` | `https://inference-api.nvidia.com/v1` | OpenAI-compatible upstream for executor + planner when no per-component override is set. |
| `api_key_env` | `NVIDIA_API_KEY` | Env var holding the upstream key. Use `OPENAI_API_KEY` etc. for non-NIH endpoints. |
| `backend_timeout_s` | `600` | Per-request executor HTTP timeout (seconds). TB agent calls can be minutes; the upstream proxy gateway typically caps at ~6 minutes regardless. |
| `planner_timeout_s` | `120` | Per-call planner LLM timeout (seconds). Larger than the classifier's 30s because planner outputs are longer (a full decomposition, not a tier label) and Opus 4.7 with adaptive thinking can be slow. Planner failures fail-open by default. |
| `log_level` | `info` | Uvicorn log level. The one-button launcher pins this to `info`; use the full-control entrypoint with `--log-level debug` if you need PlanningRequestProcessor debug lines on `server.log`. |
| `dataset` | `openthoughts-tblite@2.0` | Harbor dataset. Default is the 100-task NousResearch "tblite" reformat. Set explicitly to `terminal-bench@2.0` for the 89-task Stanford original (what Anthropic publishes against), or `terminal-bench-pro@1.0` for the 200-task "Pro" set. |
| `agent` | `terminus-2` | Harbor agent. `terminus-2` matches what Anthropic uses for published TB 2.0 numbers — comparable. |
| `harbor_model` | `openai/gpt-5.2` | Harbor's model label. Bookkeeping-only; the chain doesn't tier-rewrite (single executor) but Harbor needs a placeholder. The **prefix** matters — `openai/` is load-bearing (tells Harbor's LiteLLM to use the OpenAI provider, which switchyard accepts cleanly). **Don't** use `anthropic/<opus-model>` — broken on the NVIDIA hub. |
| `reasoning_effort` | `disabled` | Client-side `reasoning_effort` forwarded via `--ak`. Opus + `terminus-2` is *better* with thinking off (+13.5 pp vs `high`, per the `run-tb-experiment` finding). For non-Opus executors, `high` may be the right default. |
| `n_concurrent` | `8` | Harbor `-n`. Same host-resource calculus as `tb-lite-llm-classifier` — the 16-core / 60 GiB host fits `-n 8`; higher risks RAM oversubscription. |
| `n_tasks` | _(none)_ | Optional cap. Empty = full dataset (100 for `openthoughts-tblite@2.0`). Combines with `subset` to cap the curated 20 further. |
| `task_id` | _(none)_ | Optional single task (e.g. `nginx-request-logging`); for one-task smoke tests. |
| `subset` | `false` | If `true`, run only the curated 20-task iteration subset documented in `tb-lite-llm-classifier` (canonical list at `benchmark/tb_lite_subset_20.txt`). Cuts wall time ~5×; **not** a substitute for the full 100-task pass when reporting headline numbers. |
| `max_retries` | `2` | Recovers ~10% of TB 2.0 trials that hit infra flakes. `0` for strict pass@1 only. |
| `agent_timeout_multiplier` | `1.0` | `1.0` matches Anthropic's published methodology. `2.0` recovers ~5 pp at +30% wall. |
| `smoke` | `false` | If true, switches dataset to `hello-world@1.0` for a single-task validation. |

## Executor contract — prefill required

This primitive injects plans via **assistant-prefill + response-prepend**
(see "Plan injection mechanic" below).  The executor's upstream MUST
accept conversations ending on an `assistant` role.

| Upstream | Prefill supported? |
|---|---|
| OpenAI Chat Completions (direct) | ✅ |
| OpenAI Chat over NIH (`openai/openai/…`) | ✅ |
| OSS-on-NIH vLLM / SGLang (`nvidia/deepseek-ai/…`, Nemotron, Kimi, Qwen) | ✅ |
| Anthropic Messages API (direct) | ✅ |
| NIH LiteLLM-Bedrock-Anthropic shim (`aws/anthropic/bedrock-…`) | ❌ rejects with HTTP 400 |

**Bedrock-Opus is therefore not usable as the executor under this
primitive.**  Run Bedrock-Opus as a planner if you want (works fine —
no prefill on planner calls), but not as the executor.  If you need
Bedrock-Opus execution with planning, that's a separate primitive
(future work).

## Plan injection mechanic

The chain is **prefill-only** — the plan guides one turn of executor
generation and is never echoed back to the harness:

1. **`PlanningRequestProcessor`** (request side):
   - Throttles the planner LLM call via `cadence_n` (default 2 —
     fires on assistant-count 0, 2, 4, ...; intermediate turns
     short-circuit with a `"skipped": true` audit line and no plan
     injection).
   - On the fire turns, calls the planner LLM, parses
     `PlannerDecision`.
   - On `plan_needed=true`, wraps the plan in `<plan>...</plan>`
     markers and appends as an assistant prefill at the tail of
     `messages`. The upstream model continues from where the prefill
     ends.

2. **No response-side processor.** The earlier
   `PlanPrependResponseProcessor` was removed (commit history) — it
   echoed the plan back into the harness's conversation, which broke
   strict-JSON parsers downstream (terminus-2 reported `Extra text
   detected before JSON object`) and provided no measurable lift over
   a no-planner baseline on Nemotron-Nano.

Effect on terminus-2's history:

* Turn 1 (planner fires, emits plan_v1): the prefilled
  `<plan>plan_v1</plan>` shapes Nano's generation for that turn, but
  the response terminus-2 stores is just Nano's continuation — no
  plan echoed back.
* Turn 2 (cadence skip at N=2): no planner call; Nano runs without
  plan guidance.
* Turn 3 (planner fires again): fresh plan_v2 prefilled.

Because plans never appear in history, the revision-mode prompt is
latent infrastructure that only triggers if an upstream pre-stamps a
`<plan>` block.  The benchmark entrypoints don't do this; every
planner call effectively uses the initial-prompt path.

## Cost observability gap (partially mitigated)

Unlike `tb-lite-llm-classifier` (which records classifier-model spend
into a dedicated `classifier` bucket on `StatsAccumulator`), the
plan-executor server **does not yet route planner-model spend into the
`/v1/routing/stats` endpoint**.  Rust `StatsAccumulator` doesn't
expose a `record_planner_usage` method and `PlanningRequestProcessor`
isn't wired to record into the classifier bucket.

What this means for the `/v1/routing/stats` JSON:

* `cost_estimate.backend_cost` is **executor-only** spend.  Accurate
  for `no-planner` mode, **under-reports** by the planner tax in
  `planner` mode.
* `cost_estimate.classifier_cost` is always `$0.00` in plan-executor
  runs.

**Mitigation**: `PlanningRequestProcessor` emits one
`planner_decision=…` JSON line to stderr per planner call (mirrors
the classifier's `classifier_signals=…` audit line).  Each line
carries `plan_needed`, `reason`, `plan_step_count` (when
`plan_needed=True`), `plan_confidence`, and per-call token usage
(`prompt_tokens`, `completion_tokens`, `cached_tokens`).  Sum across
the captured `server.log` to reconstruct planner cost post-hoc:

```bash
# Sum planner prompt + completion tokens across the run.
grep -F 'planner_decision=' "${RESULTS_DIR}/server.log" \
    | sed 's/^.*planner_decision=//' \
    | python3 -c "
import json, sys
prompt = completion = cached = 0
plan_yes = plan_no = 0
for line in sys.stdin:
    if not line.strip():
        continue
    rec = json.loads(line.strip())
    prompt += rec.get('prompt_tokens', 0)
    completion += rec.get('completion_tokens', 0)
    cached += rec.get('cached_tokens', 0)
    if rec.get('plan_needed'):
        plan_yes += 1
    else:
        plan_no += 1
print(f'planner calls: {plan_yes + plan_no} (plan_needed=True: {plan_yes}, False: {plan_no})')
print(f'prompt_tokens: {prompt} (cached: {cached})')
print(f'completion_tokens: {completion}')
"
```

Multiply token totals by the planner model's per-token pricing for a
real planner-cost number.  Rough thumbnail (uncached): Opus 4.7
planner call ~$0.02 per request; V4 Pro planner call ~$0.001 per
request.

The audit line lands on stderr regardless of uvicorn log level, but
the one-button launcher doesn't tee stderr.  For sweep / cost
analysis use the **full-control path** (Step 3 below) which captures
both stdout and stderr through `tee`.

A future change will add `record_planner_usage` to the Rust
accumulator and a `planner` bucket on the stats endpoint; once that
lands, the audit-line bookkeeping becomes a convenience rather than
the only path.

## Workflow

### Step 1: Confirm configuration

Print a summary table before starting:

```
Experiment Configuration:
  Mode:                     planner                                 (default; or no-planner)
  Planner:                  aws/anthropic/bedrock-claude-opus-4-7   (distillation default)
  Executor:                 nvidia/deepseek-ai/evals-deepseek-v4-pro
  Executor backend format:  openai                                  (use 'anthropic' if executor is Opus)
  Planner inject_plan:      true
  Planner fail_open:        true
  Planner disable_reasoning:auto                                    (on iff 'deepseek' in planner id)
  Endpoint:                 https://inference-api.nvidia.com/v1
  API key env var:          NVIDIA_API_KEY
  Port:                     4000
  Log level:                info                                    (use debug via run_plan_executor_server.py for debug logs)
  Dataset:                  openthoughts-tblite@2.0                 (default; "lite")
  Agent:                    terminus-2
  Harbor model label:       openai/gpt-5.2
  Reasoning effort:         disabled
  Concurrency:              8
  Max retries:              2
  Agent timeout ×:          1.0
  Mode:                     Full run                                (or Smoke run)
```

Confirm with the user before kicking off anything longer than a smoke
(a "Lite" full run is **2–6 hours**, real API spend, Docker-heavy).

### Step 2: Sanity-check the upstream key

```bash
if [[ -z "${!api_key_env}" ]]; then
    echo "ERROR: ${api_key_env} is not set; export it before continuing."
    exit 1
fi
```

### Step 2.5: Docker network hygiene — hard-prune before the sweep

Harbor spins up one Docker network per task (terminus-2's per-task
compose project).  The host's Docker daemon has a finite pool of
`/24` subnets — the default config tops out around **30 networks**.
After successive sweeps, leftover networks from prior runs accumulate
even when `-n` is moderate, and new tasks fail with:

```
Error response from daemon: all predefined address pools have been fully subnetted
failed to create network <task>__<hash>_default: ...
```

Failure-mode signature in Harbor output:

- Most/all trials show `RuntimeError` exceptions
- Per-task `result.json` has `exception_info.exception_message` containing
  `"all predefined address pools have been fully subnetted"`
- Harbor's reported score collapses to near-zero (every errored task
  contributes `reward=0` to the mean)
- **The model side is healthy** — the upstream LLM never got the request

Hard-prune before kicking off a sweep:

```bash
# Stop everything and prune all unused state.
docker stop $(docker ps -q) 2>/dev/null
docker container prune -f
docker network prune -f
docker system prune -f

# Verify we're back to a clean state.
echo "networks remaining: $(docker network ls -q | wc -l)"
# Expected: 3 (bridge, host, none).  If >10, prior state didn't fully
# release — restart the daemon (sudo systemctl restart docker).
```

For long iteration loops (multiple sequential sweeps), put the prune
inside the per-iteration setup so each new sweep starts from the
same clean baseline.  Permanent fix on a shared host is
`default-address-pools` in `/etc/docker/daemon.json` (needs sudo +
daemon restart) — bumps the pool to ~200+ `/24` networks.

### Step 3: Start the switchyard server

Kill any process squatting the port, then start the server in the
background:

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true

cd "$(git rev-parse --show-toplevel)"   # repo root
```

**Default path — `benchmark/launch_plan_executor.py`** (recommended
for the distillation sweep configuration; bakes the tested config —
executor backend format = `openai`, base URL, `NVIDIA_API_KEY`,
timeouts, planner `fail_open=true` + `inject_plan=true` +
`disable_reasoning=true`):

```bash
uv run python benchmark/launch_plan_executor.py \
    --mode "${mode}" \
    --planner-model "${planner_model}" \
    --executor-model "${executor_model}" \
    --port "${port}"
```

A bash wrapper (`benchmark/launch_plan_executor.sh`) does the
`NVIDIA_API_KEY` check + `cd`-to-repo-root + exec and accepts the
same flags — useful when handing the server to a colleague who just
wants `./benchmark/launch_plan_executor.sh --port 4001` to work.

Caveat: the one-button launcher bakes `log_level=info` and pins
`executor_backend_format=openai`.  Use the full-control path below
for the cheap-planner control configuration (Opus executor needs
anthropic format) or when you need debug logs.

**Full-control path — `benchmark/run_plan_executor_server.py`** (use
for the cheap-planner control configuration or when a baked default
needs to change — different backend format, non-NVIDIA base URL,
custom timeout, debug-level logs teed to `server.log`):

```bash
# Define RESULTS_DIR up front so the tee below populates the file
# Step 6's planner-decision grep reads.
TIMESTAMP="$(date -u +%Y-%m-%d_%H-%M-%S)"
JOB_NAME="tb-plan-executor-${mode}-${TIMESTAMP}"
RESULTS_DIR="benchmark/tb_runs/${JOB_NAME}"
mkdir -p "${RESULTS_DIR}"

uv run python benchmark/run_plan_executor_server.py \
    --mode "${mode}" \
    --planner-model "${planner_model}" \
    --executor-model "${executor_model}" \
    --executor-backend-format "${executor_backend_format}" \
    --base-url "${base_url}" \
    --api-key-env "${api_key_env}" \
    --backend-timeout-s "${backend_timeout_s}" \
    --planner-timeout-s "${planner_timeout_s}" \
    --host "${host}" \
    --port "${port}" \
    --log-level debug \
    2>&1 | tee "${RESULTS_DIR}/server.log"
```

Use `run_in_background: true` — the server must stay up for Harbor to
hit it.

### Step 4: Wait for server health

```bash
for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:${port}/health >/dev/null 2>&1; then
        echo "Server healthy after $((i/2))s"; break
    fi
    sleep 0.5
done
```

If the server never becomes healthy within 120 s: tail the background
task output, surface the error, abort.

### Step 5: Run Harbor

Same shape as `tb-lite-llm-classifier`'s Step 5; use
`run_in_background: true` for full runs.

```bash
HARBOR_FLAGS=(
    --agent "${agent}"
    --model "${harbor_model}"
    --dataset "${dataset}"
    --jobs-dir "${RESULTS_DIR}/jobs"
    --job-name "${JOB_NAME}"
    -n "${n_concurrent}"
    --max-retries "${max_retries}"
    --agent-timeout-multiplier "${agent_timeout_multiplier}"
    --ak "reasoning_effort=${reasoning_effort}"
)

# Optional caps
if [[ -n "${n_tasks:-}" ]]; then
    HARBOR_FLAGS+=( --n-tasks "${n_tasks}" )
fi
if [[ -n "${task_id:-}" ]]; then
    HARBOR_FLAGS+=( --include-task-name "${task_id}" )
fi
if [[ "${subset}" == "true" ]]; then
    # Curated 20-task iteration subset — canonical list at
    # ``benchmark/tb_lite_subset_20.txt``. Strip comments + blank lines.
    while IFS= read -r task; do
        task="${task%%#*}"
        task="${task//[[:space:]]/}"
        [[ -n "${task}" ]] && HARBOR_FLAGS+=( --include-task-name "${task}" )
    done < benchmark/tb_lite_subset_20.txt
fi
if [[ "${smoke}" == "true" ]]; then
    HARBOR_FLAGS+=( --dataset "hello-world@1.0" )
fi

OPENAI_API_KEY="switchyard-local" \
OPENAI_BASE_URL="http://127.0.0.1:${port}/v1" \
harbor run "${HARBOR_FLAGS[@]}" 2>&1 | tee "${RESULTS_DIR}/harbor.log"
HARBOR_EXIT=${PIPESTATUS[0]}
echo "${HARBOR_EXIT}" > "${RESULTS_DIR}/harbor_exit"
```

### Step 6: Capture results

After Harbor exits:

1. **Planner decision distribution** (planner mode only).  Each
   planner-mode request emits one `planner_decision=…` JSON audit line
   to stderr (see "Cost observability gap (partially mitigated)"
   above).  Successful calls carry `plan_needed`, `reason`, optional
   `plan_step_count` / `plan_confidence`, and per-call token usage.
   Failed calls (planner upstream rejected the body, timed out, etc.)
   carry `failed: true` plus a truncated `error` string — so the
   audit log also surfaces silent fail-open invocations that would
   otherwise look like the planner was never invoked.

   Tally the three outcomes (planned, declined, failed):

   ```bash
   grep -F 'planner_decision=' "${RESULTS_DIR}/server.log" 2>/dev/null \
       | sed 's/^.*planner_decision=//' \
       | python3 -c "
   import json, sys
   from collections import Counter
   counts = Counter()
   for line in sys.stdin:
       if not line.strip():
           continue
       rec = json.loads(line.strip())
       if rec.get('failed'):
           counts['failed'] += 1
       elif rec.get('plan_needed'):
           counts['plan_injected'] += 1
       else:
           counts['plan_declined'] += 1
   for label, v in sorted(counts.items(), key=lambda kv: -kv[1]):
       print(f'  {v:4d}  {label}')
   " \
       | tee "${RESULTS_DIR}/planner_decision_counts.txt"
   ```

   **If you see any `failed` rows, the planner is fail-opening silently
   on those requests** — the executor is answering raw without
   planning, even in `planner` mode.  Check the matching
   `PlanningRequestProcessor: planner failed; …` warning line in
   `server.log` for the upstream error; common causes are documented
   in "Known limitations" below.

   (If the whole file is empty, the run used the one-button launcher
   which doesn't tee stderr.  Re-run with the full-control path —
   Step 3's "Full-control path" block below sets up `RESULTS_DIR` and
   tees the server's combined stdout+stderr into `server.log`.)

2. **Harbor result**: copy and summarize.

   ```bash
   HARBOR_RESULT="$(ls -t ${RESULTS_DIR}/jobs/*/result.json 2>/dev/null | head -1)"
   if [[ -n "${HARBOR_RESULT}" ]]; then
       cp "${HARBOR_RESULT}" "${RESULTS_DIR}/harbor_result.json"
       python3 -c "
   import json, sys
   d = json.load(open(sys.argv[1]))
   for name, ev in d['stats']['evals'].items():
       score = ev['metrics'][0]['mean']
       n = ev['n_trials']
       print(f'{name}: score={score:.2%} n={n}')
   " "${RESULTS_DIR}/harbor_result.json"
   fi
   ```

3. **Cost / routing stats** (executor only — planner spend not
   currently tracked; see "Cost observability gap" above).

   ```bash
   curl -s "http://127.0.0.1:${port}/v1/routing/stats" \
       | tee "${RESULTS_DIR}/routing_stats_final.json" \
       | python3 -c "
   import json, sys
   stats = json.load(sys.stdin)
   ce = stats['cost_estimate']
   print(f\"executor (backend): \${ce.get('backend_cost', 0):.4f}\")
   print(f\"NOTE: planner spend not yet tracked — see skill 'Cost observability gap'\")
   print(f\"total (executor only): \${ce.get('total_cost', 0):.4f}\")
   "
   ```

Save a `summary.md` under `${RESULTS_DIR}` documenting:

- The config (echo Step 1)
- Harbor exit code
- Solve rate (overall + per-task pass/fail if `result.json` had it)
- Wall time
- Approximate planner decision counts from `planner_decision_counts.txt`
  (when full-control path was used)
- Open issues (no planner-cost tracking yet, no audit log yet)

### Step 7: Clean up

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true
```

### Step 8: Compare runs

There's no `run_sequential.py` analog for the plan-executor yet (the
classifier has one — `benchmark/run_sequential.py`).  Until that
lands, invoke the launcher / full-control entrypoint manually per
run, keeping all non-varying flags identical so only the planner /
executor identity changes between runs.  Kill the server between
runs.

**Core sweep (2 runs — recommended starting point):**

| Config              | Planner   | Executor | Solve rate | Wall  | $ executor | Notes                       |
|---------------------|-----------|----------|-----------:|------:|-----------:|-----------------------------|
| Distillation        | smart*    | V4 Pro   |     0.X    | XhXX  |     $X.XX  | * use openai/openai/gpt-5.2 until Bedrock-Opus-as-planner is supported |
| Cheap-planner ctrl  | V4 Pro    | Opus 4.7 |     0.Y    | YhYY  |     $Y.YY  | + V4 Pro planner tax (~$0.001/req, trivial) |

The headline is the head-to-head: which planner-executor pairing
solves more?  Read alongside the per-run planner-decision counts
from Step 6 #1 (how often did the planner inject vs decline?) and
the audit-log token totals (planner cost in $).

**Full sweep (4 runs — when you want isolation):**

Pair each planner-on run with its **same-executor no-planner
baseline**.  Two additional runs:

| Config                | Planner | Executor | Why                                 |
|-----------------------|---------|----------|-------------------------------------|
| V4 Pro baseline       | —       | V4 Pro   | Isolates distillation lift          |
| Opus 4.7 baseline     | —       | Opus 4.7 | Isolates cheap-planner contribution |

Comparison tables for the full sweep:

```
| Config              | Solve rate | $ executor | Notes |
|---------------------|-----------:|-----------:|-------|
| V4 Pro baseline     |     0.A    |     $A.AA  | cost floor |
| Distillation        |     0.X    |     $X.XX  | did smart planner lift V4 Pro? (X vs A) |
| Opus 4.7 baseline   |     0.B    |     $B.BB  | solve-rate ceiling |
| Cheap-planner ctrl  |     0.Y    |     $Y.YY  | did cheap planner help/hurt Opus? (Y vs B) |
```

## Important Notes

- **The planner itself costs money.** Every request burns one
  `planner_model` call (in `planner` mode; `no-planner` mode skips
  it).  Opus 4.7 planner calls are ~$0.02/request; V4 Pro planner
  calls are ~$0.001/request.  Until planner stats are wired into the
  routing endpoint (see "Cost observability gap"), this cost has to
  be estimated by hand.
- **Planner can decide "no plan needed".**  The planner LLM emits a
  :class:`PlannerDecision` with a `plan_needed: bool` field.  When
  `false`, the request body is **not** modified; only the decision
  is stamped on `ctx.metadata[CTX_PLANNER_DECISION]`.  This is the
  designed behavior — the planner skips planning on trivial requests
  (greetings, single factual questions, one-line completions).  Don't
  treat a "plan declined" decision as a failure.
- **`fail_open=true` by default.**  A planner error or timeout leaves
  the request untouched and lets it flow to the executor — matches
  the chain's "fail safer" posture.  Set `--planner-fail-closed`
  only for strict-test environments.
- **Don't run two TB jobs against the same host in parallel.**  Same
  host-resource calculus as `tb-lite-llm-classifier` — a single
  `-n 8` run uses up to ~32 GiB + ~16 CPU on the 16-core / 60 GiB
  host.
- **Docker network pool — pre-flight prune.**  Harbor creates one
  Docker network per task; the host default pool tops out at ~30 `/24`
  subnets.  After successive sweeps or `-n 16+` attempts, networks
  accumulate and new tasks fail with `"all predefined address pools
  have been fully subnetted"` — model side is healthy; it's a
  host-Docker issue.  Always run the hard-prune block in "Step 2.5:
  Docker network hygiene" before kicking off a sweep, and inside any
  iteration loop that does multiple sequential sweeps.
- **For variance / pass@k comparisons**, pass `-k 5` to Harbor.
  Matches Anthropic's published TB 2.0 methodology; multiplies wall
  by ~5×.
- **Smoke first.** Always run `smoke=true` once before a full run to
  validate the chain is up, the planner returns valid JSON, and the
  executor accepts the model string.  The smoke is ~45–90 s and
  catches almost every config error.

## Bedrock-Opus-as-planner: two quirks the auto-detect handles

Bedrock's adapter to the OpenAI Chat Completions path imposes two
non-obvious constraints that the older planner client tripped over.
Both are handled automatically by the server + launcher when the
planner model id is a Bedrock-hosted Anthropic model
(``bedrock`` substring or ``aws/anthropic`` prefix), so the default
distillation config (Opus 4.7 planner + V4 Pro executor) works out
of the box.  Documented here so future-you knows what the helpers
do and can override them with the full-control CLI flags if needed.

| Quirk | Symptom | Auto-detect helper | Override |
|---|---|---|---|
| Strict body validation rejects unknown keys | `BedrockException - "chat_template_kwargs: Extra inputs are not permitted"` when the DeepSeek-style enable_thinking hint is passed | `_planner_needs_disable_reasoning()` returns True only for `_NIH_OSS_PROVIDERS` matches; vendor-proxy paths (Bedrock) get the hint skipped. | `--planner-disable-reasoning always` forces it on. |
| `temperature` field is rejected | `BedrockException - "temperature is deprecated for this model."` when any temperature value is sent | `_planner_default_temperature()` returns None for Bedrock-Anthropic; the field is omitted entirely. | `--planner-temperature 0` (or any float) forces a value; `--planner-temperature omit` forces omission. |
| Any `response_format` value gets rewritten into tool-use, JSON lands in `tool_calls` instead of `content` | `content` comes back as the literal `{}`, planner-decision parser fails with `"planner JSON did not match PlannerDecision"` | `_planner_default_response_format()` returns None for Bedrock-Anthropic; the field is omitted, and the system prompt is relied on to coax JSON-only output (Opus complies reliably). Non-Bedrock paths get strict `json_schema` built from `PlannerDecision`. | Pass `response_format={"type": "json_object"}` to `OpenAIChatPlannerClient` directly if you need to test the LiteLLM tool-use path. |
| `X-Inference-Priority: batch` triggers an IAM-bound route on Bedrock | HTTP 500 `Not authorized to perform sts:AssumeRoleWithWebIdentity` on Bedrock-Anthropic planner calls | `_target_extra_headers_for()` returns the header only for `_NIH_OSS_PROVIDERS` matches; Bedrock paths get `None` (no header). | If you specifically want to send the header on a Bedrock path, pass `extra_headers={…}` directly on `PlanningConfig`. |

Validation: an end-to-end smoke against
`aws/anthropic/bedrock-claude-opus-4-7` as the planner on
`hello-world@1.0` (2026-05) succeeded with zero failures and two
`plan_needed=False` decisions ("Creating a file with a single line
of content is a trivial one-step task" / "File already created and
verified; just confirming completion."), and per-call token usage
captured cleanly in the audit log (4230 in / 75 out across both
calls).

A future change can route the planner LLM through a thin
Anthropic-native client (parallel to `AnthropicNativeBackend`) so
the LiteLLM shim drops out of the path entirely; for now the
auto-detect on the existing OpenAI-compat path is enough.

## DeepSeek V4 specifics (carried over from `tb-lite-llm-classifier`)

When the planner or executor is a DeepSeek V4 model on NVIDIA
Inference Hub, two non-obvious knobs need to be flipped — both applied
**automatically by the server** in
`benchmark/run_plan_executor_server.py` so the caller never has to
think about them:

| Knob | Value | Applied to | Why |
| --- | --- | --- | --- |
| `extra_body.chat_template_kwargs.enable_thinking` | `False` | any planner or classifier upstream matching the `_NIH_OSS_PROVIDERS` allowlist (`deepseek`, `nemotron`, `moonshotai`, `kimi`, `qwen`) — server + launcher auto-detect via `_planner_needs_disable_reasoning()` in `run_plan_executor_server.py` (mirror lives in `run_llm_classifier_server.py` as `_classifier_needs_disable_reasoning()`); for the **executor** target, applied to any model with `deepseek-v4` in the id via `_executor_extra_body_for()` (kept narrower because the `enable_thinking` body hint is most critical for V4-family reasoning misroute) | DeepSeek V4 (and other vLLM-served reasoning OSS models) ships with chain-of-thought enabled by default. With `response_format` set (which the planner sends as either strict `json_schema` or legacy `json_object`), vLLM upstream misroutes the JSON payload into `reasoning_content` and `content` comes back empty — the planner sees nothing and the processor fails-open on every request. Independently, even when CoT works the V4 reasoning pass adds latency that compounds under `-n 8` concurrency. `enable_thinking=False` is the **only** flag that actually disables reasoning on this hub deployment. **Critical**: do NOT apply this hint to vendor-proxy planners — Bedrock-hosted models (Anthropic Opus 4.7 on AWS Bedrock) 400 with `"chat_template_kwargs: Extra inputs are not permitted"`, which causes silent fail-open on every request.  The auto-detection prevents this. |
| `extra_headers["X-Inference-Priority"]` | `"batch"` | any **executor target *or* planner client** whose model id matches the `_NIH_OSS_PROVIDERS` allowlist (`deepseek`, `nemotron`, `moonshotai`, `kimi`, `qwen`) — single helper `_target_extra_headers_for()` in `run_plan_executor_server.py` is called from two sites: once on `LlmTarget(extra_headers=…)` for the executor and once on `PlanningConfig(extra_headers=…)` for the planner | Routes traffic through NIH's benchmarking gateway, which doesn't enforce the regular gateway's ~6-minute request timeout. Without it, V4-class calls under `-n 8` periodically tip into 504s at the proxy layer well before `backend_timeout_s` (600 s) would fire. Pair with the `evals-` model-id prefix on the executor (`nvidia/deepseek-ai/evals-deepseek-v4-pro`) to actually land on the evals gateway tenant. **Not** applied to vendor-proxy routes (Bedrock-Anthropic): empirically, NIH's Bedrock proxy interprets the header and switches to a route bound to an IAM role this tenant cannot assume, returning HTTP 500 `Not authorized to perform sts:AssumeRoleWithWebIdentity`. |
| `response_format` | strict `{"type": "json_schema", "json_schema": {"name": "PlannerDecision", "strict": true, "schema": …}}` | every planner upstream **except** Bedrock-Anthropic — `_planner_default_response_format()` in `run_plan_executor_server.py` builds it via `switchyard.router._structured_output.build_response_format(PlannerDecision, "json_schema")` for non-Bedrock paths and returns `None` (omit field) for Bedrock | The classifier already uses strict Structured Outputs by default; the planner now matches. Strict mode constrains the decoder to schema-valid JSON, eliminating an entire class of parse-failure → fail-open paths. Bedrock-Anthropic via LiteLLM rewrites *any* `response_format` value into a tool-use scaffold and routes the actual JSON into `tool_calls`, leaving `content` as the literal `{}`; for that path the field is omitted and the system prompt is relied on to coax JSON-only output (Opus complies reliably). |

`extra_body` and `extra_headers` are per-`LlmTarget` (Rust core,
plumbed through PyO3 — see `crates/switchyard-core/src/backend.rs` and
the `extra_body` / `extra_headers` fields on
`switchyard.lib.backends.llm_target.LlmTarget`).  The Rust backend
merges `target.extra_body` into the outbound JSON with shallow
caller-wins semantics, and appends every `extra_headers` entry on the
reqwest builder.  These hooks apply to the **executor** target.

For the **planner**, the equivalent hints flow through
`PlanningConfig` directly to the planner's `OpenAILLMClient` (not the
Rust backend path):

- `chat_template_kwargs.enable_thinking=False` is plumbed via
  `PlanningConfig.disable_reasoning=True`.  Server + launcher
  auto-detect from the planner model id so OSS-on-NIH planners
  (`_NIH_OSS_PROVIDERS` allowlist) get the hint and Bedrock-hosted
  planners don't (avoiding the Bedrock validator's silent rejection).
- `X-Inference-Priority: batch` is plumbed via
  `PlanningConfig.extra_headers={"X-Inference-Priority": "batch"}`,
  computed by the shared `_target_extra_headers_for()` in
  `run_plan_executor_server.py`.  Same OSS-allowlist gate as the
  executor target; vendor-proxy planners get `None` (no header) since
  Bedrock interprets it and breaks IAM.
- `response_format` is plumbed via `PlanningConfig.response_format`,
  computed by `_planner_default_response_format()`.  Returns the
  strict `json_schema` built from `PlannerDecision` for non-Bedrock
  paths; `None` (omit) for Bedrock.
