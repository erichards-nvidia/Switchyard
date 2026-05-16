---
name: tb-lite-llm-classifier
description: Run a Terminal-Bench "Lite" benchmark via Harbor against a Switchyard server wired with the experimental LLM-classifier deterministic routing chain. Two tiers (strong / weak) with the classifier collapsing SIMPLE→weak and MEDIUM/COMPLEX/REASONING→strong. Use when asked to benchmark the LLM-classifier router, run "TB lite" / "tb 2.0 lite" / "terminal bench lite", or compare classifier vs all-strong / vs rules-routing. Defaults to the 100-task `openthoughts-tblite@2.0` dataset; the 89-task `terminal-bench@2.0` and 200-task `terminal-bench-pro@1.0` are opt-in alternatives.
---

# tb-lite-llm-classifier — LLM-classifier routing benchmark on Terminal-Bench Lite

End-to-end Terminal-Bench "Lite" run against the graduated
LLM-classifier chain (`switchyard.router.*`).
Starts a `benchmark/run_llm_classifier_server.py` server, drives Harbor's
`openthoughts-tblite@2.0` (100 tasks, NousResearch reformat — the
default "Lite" dataset), saves cost / per-task results, tears down.

The chain is::

    LLMClassifierRequestProcessor    (real LLM call -> RouteSignals JSON)
        -> SignalTierSelectorRequestProcessor   (collapse to strong/weak)
        -> DeterministicRoutingLLMBackend       (per-tier OpenAILLMBackend)
        -> DefaultResponseTranslator

Sibling pattern to [`run-tb-rules-routing`](../run-tb-rules-routing/SKILL.md)
(rules-based 3-tier classifier — now removed) and
[`run-tb-experiment`](../run-tb-experiment/SKILL.md) (random-routing
weighted coin). Use this one for the *LLM* classifier; use the random
one for traffic-split sweeps; use the rules one only on branches that
still ship `switchyard.experimental.rules_routing` (it was removed on
`main` in May 2026).

> **"Lite" disambiguation.** When the user says "TB lite" / "tb 2.0
> lite" / "terminal bench lite" with no other qualifier, default to
> **`openthoughts-tblite@2.0`** (100 tasks, NousResearch reformat) —
> the dataset literally named "tblite". The 89-task
> `terminal-bench@2.0` (the original Stanford set Anthropic publishes
> against) is opt-in only — wait for the user to name it explicitly
> ("the 89-task set", "the original TB 2.0", "what Anthropic
> publishes against"). `terminal-bench-pro@1.0` (200 tasks) is "Pro",
> not Lite.

Three modes supported, selected via `--mode`:

- **`classifier`** (default) — full chain: classifier → tier selector
  → deterministic backend. The LLM classifier picks the tier per
  request. The actual deliverable to benchmark.
- **`force-strong`** — bypass the classifier and tier selector
  entirely; every request routes to the strong tier via
  :class:`FixedTierRequestProcessor`. No classifier LLM call, no
  classifier token spend, sub-millisecond routing overhead. The
  apples-to-apples all-strong baseline for the cost-savings story.
- **`force-weak`** — same shape as `force-strong` but pinned to the
  weak tier. Useful for the floor: "what does Kimi alone solve on
  this dataset?"

For a full three-mode comparison run see `benchmark/run_sequential.py`
(loops the three modes, restarts the server between iterations,
aggregates `result.json` + `/v1/routing/stats` into a side-by-side
table).

## Parameters

Extract from the user's request; use defaults otherwise.

| Parameter | Default | Description |
| --- | --- | --- |
| `profile` | `coding_agent` | Classifier profile bundle (`coding_agent`, `general`, or `openclaw`). Each profile pairs a system prompt with a matching JSON schema (`CodingAgentRouteDecision` / `RouteSignals` / `OpenClawRouteDecision`) and a tier mapping: `coding_agent` and `openclaw` collapse `SIMPLE+MEDIUM→weak`; `general` keeps `SIMPLE→weak, others→strong` (conservative). `coding_agent` and `openclaw` additionally enable two one-way escalation gates: (1) `escalate_on_tool_planning` lifts weak-bound turns with multi-step tool sequences (`tool_call_count_estimate >= 2` or `turn_type=PLANNING/TOOL_ORCHESTRATION`) back to strong, since weak models fumble multi-step orchestration; (2) `align_with_llm_recommendation` promotes a weak-bound turn to strong whenever the classifier's `recommended_tier` is COMPLEX/REASONING with `confidence >= alignment_min_confidence` (profile default `0.85`) — trusting the LLM's gestalt read of multi-turn debugging / cross-file refactoring context that discrete schema fields underweight. For TB 2.0 / Terminus-2 runs, Claude Code / Codex / Cursor traffic, pick `coding_agent` (now the CLI default; was `general` until 2026-05). For OpenClaw personal-assistant messaging-channel traffic, pick `openclaw`. **Note:** `benchmark/run_sequential.py` and `benchmark/run_llm_classifier_server.py` agree on `coding_agent` as the default; if you ever see `general` get picked, you're on a pre-2026-05 branch. |
| `mode` | `classifier` | `classifier` (real tier-picking), `force-strong` (all → strong, classifier bypassed), or `force-weak` (all → weak, classifier bypassed). The two `force-*` modes incur no classifier cost. |
| `strong_model` | `aws/anthropic/bedrock-claude-opus-4-7` | Strong-tier model id. Default is **Opus 4.7 on Bedrock** — the cost-savings baseline. For the Anthropic-native wire format on this hub deployment, also pass `--strong-backend-format anthropic` (adaptive thinking only works on `/v1/messages`). **No** LiteLLM prefix (`openai/…`) — the backend forwards the model string verbatim to the OpenAI SDK; the hub 401s on unknown prefixes. |
| `weak_model` | `nvidia/deepseek-ai/evals-deepseek-v4-pro` | Weak-tier model id. Default is **DeepSeek V4 Pro** (1.6T/49B-MoE, 1M context, ~99% cache-hit discount), specifically the *eval-gateway* variant. The DeepSeek V4 Pro model is exposed on NVIDIA Inference Hub at two URLs with identical weights and pricing: `nvidia/deepseek-ai/evals-deepseek-v4-pro` (benchmarking gateway — what you want for `-n 8` TB runs; no 6-min request timeout; gets `X-Inference-Priority: batch` automatically) and `nvidia/deepseek-ai/deepseek-v4-pro` (regular gateway — for production traffic that needs the normal tenant routing). Same per-token pricing on both ($1.74 / $3.48 per 1M; V4 Pro under a 75% promo through 2026-05-31 UTC → actual spend ~$0.435 / $0.87). Both get `chat_template_kwargs.enable_thinking=False` auto-injected (see "DeepSeek V4 specifics"). Ignored when `mode=force-strong`. |
| `classifier_model` | `nvidia/deepseek-ai/deepseek-v4-flash` | Classifier LLM. Default is **DeepSeek V4 Flash** (284B/13B-MoE, 1M context, $0.14 input / $0.0028 cached). Must support `response_format={"type": "json_object"}` *and* must emit JSON directly (not via reasoning_content) — see "DeepSeek V4 specifics" for why DeepSeek V4 needs `enable_thinking=False`, applied automatically by the server. Should be **cheap + fast** — every inbound request burns one classifier call. Long context means agent-loop prompts don't get truncated; aggressive cache discount keeps the classifier tax tiny on multi-turn sessions where the same framing repeats. Don't use Opus here. |
| `strong_backend_format` | `openai` | Wire format for the strong tier: `openai` or `anthropic`. Use `anthropic` for Opus 4.7 on Bedrock — adaptive thinking only works on `/v1/messages` (see `run-tb-experiment`'s known limitations). `run_sequential.py` defaults this to `anthropic`; the server CLI defaults to `openai`. Pass `--strong-backend-format anthropic` to the server when invoking it directly with the Opus default. |
| `weak_backend_format` | `openai` | Wire format for the weak tier. |
| `classifier_min_confidence` | `0.0` | Below this signal confidence, the tier selector falls back to the **strong** tier. `0.0` honors every non-abstain classification. `0.55` matches the rules-routing default for a meaningful confidence floor. |
| `classifier_recent_turn_window` | `4` | Number of trailing assistant/tool/user messages the classifier sees in addition to the system + first-user anchors. `0` is the historical "last user message only" slice — small prompt, classifier blind to recent agent activity. `4` (current default) catches the last assistant turn + tool result + current user msg on agent-loop traffic; cache-friendly because each turn appends to a stable prefix the upstream prompt-caches (extra tokens cost ~2% of list price on DeepSeek V4 Flash). Raise if you see the classifier underrate complex multi-tool sequences. |
| `classifier_fail_closed` | `false` | Opt out of fail-open behavior. With the default (`false`), a classifier error stamps abstain signals and routes to the profile's default tier (strong). Pass `--classifier-fail-closed` to surface classifier errors as 5xx to the client — only useful in strict-test environments. |
| `port` | `4000` | Server bind port. |
| `host` | `127.0.0.1` | Server bind host. |
| `base_url` | `https://inference-api.nvidia.com/v1` | OpenAI-compatible upstream for all three (strong / weak / classifier) when no per-tier override is set. |
| `strong_base_url` / `weak_base_url` / `classifier_base_url` | _(none, inherits `base_url`)_ | Per-tier base-URL overrides. Use when one tier (e.g. classifier) lives on a different endpoint — e.g. classifier on a cached internal route, strong/weak on the hub. Pass `nvidia/deepseek-ai/evals-deepseek-v4-pro` as `weak_model` with `weak_base_url` pointing at the benchmarking-gateway endpoint, or split the classifier onto a dedicated low-latency endpoint. |
| `api_key_env` | `NVIDIA_API_KEY` | Env var holding the upstream key. Use `OPENAI_API_KEY` etc. for non-NIH endpoints. |
| `strong_api_key_env` / `weak_api_key_env` / `classifier_api_key_env` | _(none, inherits `api_key_env`)_ | Per-tier env-var overrides for the upstream API key. Use when a tier lives on a different tenant. |
| `log_level` | `info` | Uvicorn log level. **Must be `debug` for tier-distribution counting** — the `SignalTierSelectorRequestProcessor: tier=…` log line (the one Step 6's grep parses) is emitted at debug level. Step 3 below passes `--log-level debug` by default for this reason. |
| `backend_timeout_s` | `600` | Per-request HTTP timeout (seconds) for both tier backends. TB agent calls can be minutes. |
| `classifier_timeout_s` | `30` | Per-call timeout for the classifier LLM. Short by design — fail fast and fail open. |
| `dataset` | `openthoughts-tblite@2.0` | Harbor dataset. Default is the 100-task NousResearch "tblite" reformat — what the user means by "lite" without further qualification. Set explicitly to `terminal-bench@2.0` for the 89-task Stanford original (what Anthropic publishes against), or `terminal-bench-pro@1.0` for the 200-task "Pro" set. |
| `agent` | `terminus-2` | Harbor agent. `terminus-2` matches what Anthropic uses for published TB 2.0 numbers — comparable. |
| `harbor_model` | `openai/gpt-5.2` | Harbor's model label. Bookkeeping-only; the chain rewrites `body["model"]` to the routing decision. The **prefix** matters — `openai/` is load-bearing (tells Harbor's LiteLLM to use the OpenAI Chat Completions provider, which switchyard accepts cleanly). **Don't** use `anthropic/<opus-model>` — broken on the NVIDIA hub (see `run-tb-experiment`'s known limitation). |
| `reasoning_effort` | `disabled` | Client-side `reasoning_effort` forwarded via `--ak`. Opus + `terminus-2` is *better* with thinking off (+13.5 pp vs `high`, per the `run-tb-experiment` finding). For non-Opus strong tiers, `high` may be the right default. |
| `n_concurrent` | `8` | Harbor `-n`. The 16-core / 60 GiB host fits `-n 8` comfortably (worst-case 32 GiB + 16 CPU allocated when many heavy 4 GiB / 2 CPU tasks land at once; most tasks are 2 GiB / 1 CPU). Higher = more rate-limit thrash on Bedrock and risk of cache eviction across concurrent prefixes; lower = slower wall. `-n 12` is plausible on this host; `-n 16+` starts oversubscribing RAM. |
| `n_tasks` | _(none)_ | Optional cap. Empty = full dataset (100 for `openthoughts-tblite@2.0`). Applied **after** other filters, so combines with `subset` to cap the curated 20 further. |
| `task_id` | _(none)_ | Optional single task (e.g. `nginx-request-logging`); use for one-task smoke tests. |
| `subset` | `false` | If `true`, run only the curated 20-task iteration subset (stratified 5 easy / 8 medium / 6 hard / 1 expert across ~13 categories — see "Iteration subset" section below). Cuts wall time ~5× for routing-logic iteration; not a substitute for the full 100-task pass when reporting numbers. |
| `max_retries` | `2` | Recovers ~10 % of TB 2.0 trials that hit infra flakes (npm / docker compose / curl). `0` for strict pass@1 only. |
| `agent_timeout_multiplier` | `1.0` | `1.0` matches Anthropic's published methodology. `2.0` recovers ~5 pp at +30 % wall (per `run-tb-experiment`). |
| `smoke` | `false` | If true, switches dataset to `hello-world@1.0` for a single-task validation. |

## Iteration subset (the curated 20)

When iterating on routing logic (`subset=true`), run a fixed set of 20
tasks instead of the full 100. Wall time drops ~5× (a 3-mode sequential
on the subset is roughly 45–60 min at `-n 8` instead of ~4h), making
the inner loop "edit code → re-run → read numbers" tolerable. The
20 are deliberately the **same set every run** so deltas across
classifier-logic tweaks are apples-to-apples — never re-pick the
sample between runs you intend to compare.

The canonical list lives at **`benchmark/tb_lite_subset_20.txt`** (one
task per line, `#` for comments, with difficulty buckets and category
tags inline). Edit that file when you need to revise the set; this
skill mirrors the high-level stratification below but defers to the
file for the exact names.

Stratification (5 easy + 8 medium + 6 hard + 1 expert across 13
categories — software-engineering, data-science, system-administration,
debugging, security, machine-learning, general, forensics, backend,
parsing, sql, data-engineering, data-processing):

- **easy (5)** — weak-tier floor; verifies the cheap tier still catches simple work.
- **medium (8)** — discriminator zone; where the classifier matters most.
- **hard (6)** — strong-tier-only / near-miss zone; tests the ceiling.
- **expert (1)** — ceiling probe.

For the actual task names see `benchmark/tb_lite_subset_20.txt`; that
file is what `run_sequential.py --task-list-file` reads.

### What the subset is — and isn't — good for

- **Good for:** A/B tests of routing logic (escalation thresholds,
  signal schemas, prompt tweaks, profile bundles). Cheap, deterministic,
  enough signal to see if a change moved the needle.
- **Not good for:** headline solve-rate numbers — 20 tasks have a noise
  floor of ±2–5 pp from variance alone. Don't quote subset numbers as
  if they were full-run numbers. Don't compare subset to non-subset.
- **Not a benchmark replacement.** When you ship something, re-run the
  full 100-task pass to get a publishable number.

### Using the subset with `run_sequential.py`

`benchmark/run_sequential.py` accepts `--task-list-file` directly. Pass
the canonical list to run the curated 20 across all three modes:

```bash
uv run python benchmark/run_sequential.py \
    --task-list-file benchmark/tb_lite_subset_20.txt \
    --modes force-weak force-strong classifier
```

The flag expands each non-comment line into a `--include-task-name`
arg to Harbor. Combine with the other `run_sequential.py` flags
(`--profile`, `--strong-backend-format`, etc.) exactly as for a full
run; only the task filter differs.

## Why a custom skill (not random-routing or rules-routing)

- `run-tb-experiment` targets the V2 `switchyard random-routing` CLI
  subcommand — a weighted coin, not an LLM classifier.
- `run-tb-rules-routing` targets the **deprecated** rules-based chain
  under `switchyard.experimental.rules_routing`, which was removed on
  `main` in May 2026.
- The LLM-classifier chain is now promoted to
  `SwitchyardRecipes.deterministic_routing_recipe` (factory under
  `switchyard/lib/factories/deterministic_routing/`) and reachable via
  `switchyard launch {claude,codex} --deterministic` for one-command
  agent launches. The benchmark entrypoint
  (`benchmark/run_llm_classifier_server.py`) stays as-is so the
  `force-strong` / `force-weak` baseline modes — which the launcher CLI
  doesn't expose — keep working for sequential comparison sweeps.

## Workflow

### Step 1: Confirm configuration

Print a summary table before starting:

```
Experiment Configuration:
  Profile:                  coding_agent                            (default; or general / openclaw)
  Mode:                     classifier                              (or force-strong / force-weak)
  Strong model:             aws/anthropic/bedrock-claude-opus-4-7   (Opus 4.7 on Bedrock)
  Weak model:               nvidia/deepseek-ai/evals-deepseek-v4-pro  (DeepSeek V4 Pro, eval-gateway variant; skipped if force-strong)
  Classifier model:         nvidia/deepseek-ai/deepseek-v4-flash    (DeepSeek V4 Flash)
  Strong backend format:    openai                                  (use 'anthropic' for adaptive thinking on Opus)
  Weak backend format:      openai
  Min confidence floor:     0.00
  Classifier turn window:   4                                       (trailing turns shown to the classifier)
  Endpoint:                 https://inference-api.nvidia.com/v1
  API key env var:          NVIDIA_API_KEY
  Port:                     4000
  Log level:                debug                                   (required for Step 6 tier counting)
  Dataset:                  openthoughts-tblite@2.0                  (default; "lite")
  Agent:                    terminus-2
  Harbor model label:       openai/gpt-5.2
  Reasoning effort:         disabled
  Concurrency:              8
  Max retries:              2
  Agent timeout ×:          1.0
  Mode:                     Full run                                 (or Smoke run)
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

For sequential sweep loops (e.g. ``run_sequential.py``), the prune
should happen *between* iterations so each new sweep starts clean.
Permanent fix on a shared host is `default-address-pools` in
`/etc/docker/daemon.json` (needs sudo + daemon restart) — bumps the
pool to ~200+ `/24` networks.

### Step 3: Start the switchyard server

Kill any process squatting the port, then start the server in the
background.

**Default path — `benchmark/launch_llm_classifier.py`** (recommended
for benchmark runs and one-off colleague launches; bakes the tested
config — backend formats, base URL, `NVIDIA_API_KEY`, timeouts,
`classifier_min_confidence=0.0`):

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true

cd "$(git rev-parse --show-toplevel)"   # repo root

uv run python benchmark/launch_llm_classifier.py \
    --mode "${mode}" \
    --profile "${profile}" \
    --strong-model "${strong_model}" \
    --weak-model "${weak_model}" \
    --classifier-model "${classifier_model}" \
    --port "${port}"
```

A bash wrapper (`benchmark/launch_llm_classifier.sh`) does the
`NVIDIA_API_KEY` check + `cd`-to-repo-root + exec and accepts the
same flags — useful when handing the server to a colleague who just
wants `./benchmark/launch_llm_classifier.sh --port 4001` to work.

Caveat: the one-button launcher bakes ``log_level=info`` and does not
tee stdout to a file, so the tier-distribution grep in Step 6 will
find nothing.  When you need that observability (sweep runs, A/B
debugging), use the full-control path below instead.

**Full-control path — `benchmark/run_llm_classifier_server.py`** (use
when a baked default needs to change — different backend format,
non-NVIDIA base URL, custom timeout — or when you need debug-level
logs teed to `server.log` for tier-distribution analysis):

```bash
# Define RESULTS_DIR up front so the tee below populates the file
# Step 6's tier-distribution grep reads.
TIMESTAMP="$(date -u +%Y-%m-%d_%H-%M-%S)"
JOB_NAME="tb-llm-classifier-${mode}-${TIMESTAMP}"
RESULTS_DIR="benchmark/tb_runs/${JOB_NAME}"
mkdir -p "${RESULTS_DIR}"

uv run python benchmark/run_llm_classifier_server.py \
    --mode "${mode}" \
    --profile "${profile}" \
    --strong-model "${strong_model}" \
    --weak-model "${weak_model}" \
    --classifier-model "${classifier_model}" \
    --strong-backend-format "${strong_backend_format}" \
    --weak-backend-format "${weak_backend_format}" \
    --classifier-min-confidence "${classifier_min_confidence}" \
    --classifier-recent-turn-window "${classifier_recent_turn_window:-4}" \
    --base-url "${base_url}" \
    --api-key-env "${api_key_env}" \
    --backend-timeout-s "${backend_timeout_s}" \
    --classifier-timeout-s "${classifier_timeout_s}" \
    --host "${host}" \
    --port "${port}" \
    --log-level debug \
    2>&1 | tee "${RESULTS_DIR}/server.log"
```

Use `run_in_background: true` — the server must stay up for Harbor to
hit it.

### Step 4: Wait for server health

Poll the health endpoint (the FastAPI app from `build_switchyard_app`
exposes `/health`):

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

Time the run (a "Lite" full run at default settings is 2–6 hours). Use
`run_in_background: true` for full runs; the agent should poll status,
not block on Harbor. `RESULTS_DIR` and `JOB_NAME` are already exported
from Step 3.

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

# Harbor's terminus-2 agent uses LiteLLM internally, which requires
# OPENAI_API_KEY in the env (the --ak api_key= flag is not honored).
# Switchyard ignores client-supplied keys and authenticates upstream
# via ${api_key_env}, so a placeholder is fine here.
OPENAI_API_KEY="switchyard-local" \
OPENAI_BASE_URL="http://127.0.0.1:${port}/v1" \
harbor run "${HARBOR_FLAGS[@]}" 2>&1 | tee "${RESULTS_DIR}/harbor.log"
HARBOR_EXIT=${PIPESTATUS[0]}
echo "${HARBOR_EXIT}" > "${RESULTS_DIR}/harbor_exit"
```

`OPENAI_BASE_URL` is what redirects Harbor's terminus-2 agent at our
local switchyard server — `--ak base_url=` is silently dropped by the
agent. `OPENAI_API_KEY=switchyard-local` is a placeholder; switchyard
authenticates upstream via `${api_key_env}` and ignores whatever the
client passes.

### Step 6: Capture results

After Harbor exits:

1. **Tier distribution from server log**. The classifier chain
   doesn't persist routing decisions yet (sibling TODO to the
   rules-routing one — eventually rolls into the same audit log).
   Step 3 already runs the server with `--log-level debug` and tees
   stdout into `${RESULTS_DIR}/server.log`, so the tier selector emits
   one `SignalTierSelectorRequestProcessor: tier=…` line per request.
   Count them with:

   ```bash
   grep "SignalTierSelectorRequestProcessor:" "${RESULTS_DIR}/server.log" 2>/dev/null \
       | awk -F'tier=' '{print $2}' | awk '{print $1}' | sort | uniq -c \
       | tee "${RESULTS_DIR}/tier_counts.txt"
   ```

   (If `tier_counts.txt` is empty, you're either pre-Step 3 or the
   server was started with `--log-level info` — re-launch it through
   the Step 3 block.)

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

3. **Cost / savings**: the server's `/v1/routing/stats` endpoint
   tracks both backend and classifier spend in real time. The
   classifier's LLM calls are recorded into a dedicated `classifier`
   block (separate from the routed-backend `models` block — they
   would otherwise collide when classifier_model == weak_model,
   which is the default config). The headline
   `cost_estimate.total_cost` is backend + classifier; the split is
   surfaced as `cost_estimate.backend_cost` / `cost_estimate.classifier_cost`
   for diagnostic visibility.

   ```bash
   curl -s "http://127.0.0.1:${port}/v1/routing/stats" \
       | tee "${RESULTS_DIR}/routing_stats_final.json" \
       | python3 -c "
   import json, sys
   stats = json.load(sys.stdin)
   ce = stats['cost_estimate']
   print(f\"backend:    \${ce['backend_cost']:.4f}\")
   print(f\"classifier: \${ce['classifier_cost']:.4f}\")
   print(f\"total:      \${ce['total_cost']:.4f}\")
   "
   ```

   The `force-strong` / `force-weak` modes bypass the classifier
   entirely, so their `classifier_cost` is always $0 — making the
   classifier-vs-force-strong total-cost comparison apples-to-apples
   even though only one of the two runs incurs a classifier tax.

Save a `summary.md` under `${RESULTS_DIR}` documenting:

- The config (echo Step 1)
- Harbor exit code
- Solve rate (overall + per-task pass/fail if `result.json` had it)
- Wall time
- Approximate tier distribution from `tier_counts.txt`
- Open issues (no audit log yet, no cost tally yet)

### Step 7: Clean up

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true
```

### Step 8: Compare runs (sequential three-mode comparison)

For a single-shot apples-to-apples comparison, prefer
`benchmark/run_sequential.py`, which loops `force-weak` →
`force-strong` → `classifier` against the same dataset, restarts the
server with the right `--mode` between iterations, and prints a
combined table.

When the three modes have landed (whether via the sequential script
or three independent runs), present:

```
| Mode          | Solve rate | Wall  | $ per solved | Δ vs force-strong |
|---------------|-----------:|------:|-------------:|------------------:|
| force-weak    |      0.X   | XhXX  |     $X.XX/✓  |              ±X pp|
| force-strong  |      0.Y   | YhYY  |     $Y.YY/✓  |               —   |
| classifier    |      0.Z   | ZhZZ  |     $Z.ZZ/✓  |  ±A pp / ±B% cost |
```

The headline is the classifier row's "Δ vs force-strong" — how much
solve rate the classifier gave up vs all-strong, and how much cost it
saved. `force-weak` is the floor; if `classifier` is between
`force-weak` and `force-strong`, the router is working.

## Important Notes

- **The classifier itself costs money.** Every request burns a
  `classifier_model` call before the tier dispatch. Pick a cheap model
  (`nvidia/deepseek-ai/deepseek-v4-flash`, default — 1M context,
  ~98% cache-hit discount) and a tight `classifier_timeout_s`. The classifier is `fail_open=True` by
  default, so a 30 s timeout that gets hit just stamps abstain and
  routes to the default tier (strong). The classifier's token spend
  is recorded into the `classifier` block on
  `/v1/routing/stats` and rolled into the headline
  `cost_estimate.total_cost`; `run_sequential.py` surfaces it as a
  separate `Classifier $` column in the comparison table.
- **Default tier on abstain / missing-signals is strong.** This is
  intentional and matches the chain's "fail safer, not cheaper"
  posture. If you want fallback to `weak` instead, edit the script —
  there's no flag for it. Almost no one wants this.
- **Confidence floor.** `classifier_min_confidence=0.0` (default)
  honors every non-abstain classification. Raise it (e.g. `0.55` to
  match the old rules-routing floor) when you see weak-tier picks at
  low confidence that should have been strong. The fallback at
  low-confidence is still strong.
- **Routing decisions aren't persisted to disk yet** — same gap as
  rules-routing. SWITCH-381 will add a per-request audit log; until
  then the skill grep-extracts tier counts from server stdout. Run
  the server with `--log-level debug` if you need this.
- **"Lite" maps to `openthoughts-tblite@2.0`** (100 tasks, NousResearch
  reformat) by default — the dataset literally named "tblite".
  `terminal-bench@2.0` (89 tasks, original Stanford set; what Anthropic
  publishes against) is opt-in only; flip via `--dataset
  terminal-bench@2.0` when the user explicitly asks. `terminal-bench-pro@1.0`
  (200 tasks) is "Pro", not Lite.
- **Don't run two TB jobs against the same host in parallel.** A
  single `-n 8` run already uses up to ~32 GiB + ~16 CPU on the
  16-core / 60 GiB host; doubling that risks RAM oversubscription
  and Docker daemon thrash. (Updated from the older `-n 4` saturation
  warning; with the current host profile `-n 8` is the new
  comfortable single-process ceiling, with room to push to `-n 12`
  for one-off runs.)
- **Docker network pool — pre-flight prune.** Harbor creates one
  Docker network per task; the host default pool tops out at ~30 `/24`
  subnets. After successive sweeps or `-n 16+` attempts, networks
  accumulate and new tasks fail with `"all predefined address pools
  have been fully subnetted"` — model side is healthy; it's a
  host-Docker issue. Always run the hard-prune block in "Step 2.5:
  Docker network hygiene" before kicking off a sweep, and between
  iterations of `run_sequential.py` (or any other multi-sweep loop).
- **For variance / pass@k comparisons**, pass `-k 5` to Harbor —
  that's `--n-attempts 5`. Matches Anthropic's published TB 2.0
  methodology. Each attempt is independent so this multiplies the
  wall by ~5x.
- **Heterogeneous backend formats** work out of the box: set
  `--strong-backend-format anthropic` to drive the strong tier over
  `/v1/messages` while the weak tier uses OpenAI Chat Completions on
  the same server. Required for Opus 4.7 on Bedrock (see
  `run-tb-experiment` known limitation).
- **Smoke first.** Always run `smoke=true` once before a full run to
  validate the chain is up, the classifier returns valid JSON, and
  the tier backends accept the model strings. The smoke is ~45–90 s
  and catches almost every config error.

## DeepSeek V4 specifics

DeepSeek V4 (Flash 284B/13B-MoE classifier and Pro 1.6T/49B-MoE weak
tier) on NVIDIA Inference Hub needs two non-obvious knobs flipped, both
applied **automatically by the server** in
`benchmark/run_llm_classifier_server.py` so the caller never has to
think about them. They are documented here so the next person debugging
a 504 cascade or an empty-JSON classifier abstain doesn't have to
re-derive the story.

| Knob | Value | Applied to | Why |
| --- | --- | --- | --- |
| `extra_body.chat_template_kwargs.enable_thinking` | `False` | tier targets: any model with `deepseek-v4` in the id (weak + strong). classifier client: auto-detected — `True` when the classifier model matches the `_NIH_OSS_PROVIDERS` allowlist (`deepseek`, `nemotron`, `moonshotai`, `kimi`, `qwen`), `False` for vendor-proxy classifier ids (Bedrock-Anthropic, OpenAI-direct) since Bedrock 400s with `"chat_template_kwargs: Extra inputs are not permitted"`. | DeepSeek V4 ships with chain-of-thought enabled by default. With `response_format={"type": "json_object"}` (which the classifier needs for strict-schema JSON) vLLM upstream bug #41132 misroutes the JSON payload into `reasoning_content` and the `content` field comes back empty — the classifier sees nothing and abstains every request. Independently, even when CoT works the V4 reasoning pass takes 13–16 s per call vs ~5 s without; under `-n 8` Harbor concurrency that bunches into the proxy timeout window and cascades 504s. `enable_thinking=False` is the **only** flag that actually disables reasoning on this hub deployment — `reasoning_effort=disabled`, `thinking=False`, and `thinking_budget=0` all probe to no-ops. Tier-target injection lives in `_target_extra_body_for()` in `benchmark/run_llm_classifier_server.py`; for the classifier's separate code path the same flag is threaded via `LLMClassifierConfig.disable_reasoning` (library default `True`, overridden per-call by `_classifier_needs_disable_reasoning(classifier_model)` in the benchmark script — mirror of the planner benchmark's `_planner_needs_disable_reasoning()`). |
| `extra_headers["X-Inference-Priority"]` | `"batch"` | any model with `deepseek` / `nemotron` / `moonshotai` / `kimi` / `qwen` in the id — i.e. open-source models served by NIH's own vLLM / SGLang fleet (strong + weak + classifier tiers all use the same gate). | Routes traffic through NIH's benchmarking gateway, which doesn't enforce the regular gateway's ~6-minute request timeout. Without it, V4-class calls under `-n 8` periodically tip into 504s at the proxy layer well before `backend_timeout_s` (600 s) would fire. Pair with the `evals-` model-id prefix on the weak tier (`nvidia/deepseek-ai/evals-deepseek-v4-pro`) to actually land on the evals gateway tenant; the header alone is silently ignored on tenants without evals access. **Not** applied to vendor-proxy routes (`aws/anthropic/…`, `openai/openai/…`): empirically, NIH's Bedrock-anthropic proxy interprets the header and switches to a route bound to an IAM role this tenant cannot assume, returning HTTP 500 `Not authorized to perform sts:AssumeRoleWithWebIdentity`. Confirmed by smoke 2026-05: substring-gated 5/5 succeed, unconditional 3/3 fail. Tier-level injection lives in `_target_extra_headers_for()` in `benchmark/run_llm_classifier_server.py` (allowlist constant `_NIH_OSS_PROVIDERS` alongside); the classifier path threads it through `LLMClassifierConfig.extra_headers` (default `None`; the benchmark script wires it to `_target_extra_headers_for(classifier_model)` in `_build_switchyard`). |

For the **strong and weak tiers**, both knobs ride on the per-tier
`LlmTarget` (Rust core, plumbed through PyO3 — see
`crates/switchyard-core/src/backend.rs` and the `extra_body` /
`extra_headers` fields on
`switchyard.lib.backends.llm_target.LlmTarget`). The Rust backend
merges `target.extra_body` into the outbound JSON with shallow
caller-wins semantics (`merge_target_extra_body`) and appends every
`extra_headers` entry on the reqwest builder.

The **classifier's own LLM call** does not go through `LlmTarget` —
it uses a Python client (`OpenAIChatLLMClassifierClient`) directly.
Both knobs are threaded into that client via fields on
`LLMClassifierConfig`: `disable_reasoning=True` (default) emits the
same `chat_template_kwargs.enable_thinking=False` body, and
`extra_headers` (set to `{"X-Inference-Priority": "batch"}` by
`_build_switchyard` in the benchmark script) forwards on the
`acompletion(...)` call.

If you swap the weak or classifier tier to a different DeepSeek
deployment, edit the model-id dispatch for `_target_extra_body_for`
in `run_llm_classifier_server.py` (substring-keyed on `"deepseek-v4"`).
The `X-Inference-Priority: batch` header is gated on the
`_NIH_OSS_PROVIDERS` allowlist (`deepseek`, `nemotron`, `moonshotai`,
`kimi`, `qwen`) — add to that tuple if you introduce another
OSS-on-NIH provider. Do **not** add vendor proxies (`anthropic`,
`openai/openai`) — empirically the header breaks Bedrock-Anthropic
with an IAM error.

Validation that confirmed both knobs are load-bearing: the 100-task
3-mode sweep on 2026-05 with `evals-deepseek-v4-pro` (weak) +
`deepseek-v4-flash` (classifier) ran 4 h 53 m wall and hit 88.0%
classifier / 84.9% force-strong / 78.2% force-weak — i.e. classifier
beat all-strong by +3.1 pp at ~−25% cost. Earlier attempts without
`enable_thinking=False` saw the classifier abstain on most requests
(empty content); attempts without `X-Inference-Priority: batch` saw
cascading 504s on V4 Pro at `-n 8` (latency spike + 6-min proxy
ceiling). Don't drop either silently.
