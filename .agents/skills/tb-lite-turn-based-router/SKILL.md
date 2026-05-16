---
name: tb-lite-turn-based-router
description: Run a Terminal-Bench "Lite" benchmark via Harbor against a Switchyard server wired with the **deterministic turn-based router** — turn 1 always strong, then a Bresenham schedule whose long-run rate matches `strong_probability`. Use when asked to benchmark the turn-based router, sweep `strong_probability` values, A/B turn-based vs random routing at the same probability, or compare turn-based vs classifier vs force-strong. Deterministic alternative to random routing; same long-run traffic split, predictable cadence, reproducible across replays. Defaults to the 100-task `openthoughts-tblite@2.0` dataset; the 89-task `terminal-bench@2.0` and 200-task `terminal-bench-pro@1.0` are opt-in alternatives.
---

# tb-lite-turn-based-router — turn-based routing benchmark on Terminal-Bench Lite

End-to-end Terminal-Bench "Lite" run against the
`switchyard.router.TurnBasedRouterRequestProcessor` primitive.  Starts a
`benchmark/run_turn_based_router_server.py` server, drives Harbor's
`openthoughts-tblite@2.0` (100 tasks, NousResearch reformat — the
default "Lite" dataset), saves cost / per-task results, tears down.

The chain is::

    TurnBasedRouterRequestProcessor   (no LLM call;
                                        counts assistant turns,
                                        Bresenham ceil schedule)
        -> DeterministicRoutingLLMBackend       (per-tier OpenAILLMBackend)

Sibling pattern to [`tb-lite-llm-classifier`](../tb-lite-llm-classifier/SKILL.md)
(LLM classifier + multi-tier routing) and
[`run-tb-experiment`](../run-tb-experiment/SKILL.md) (random-routing
weighted coin).  Use this one for benchmarking the **turn-based**
router; use the classifier one for semantic-signal routing; use the
random one for randomized traffic splits.  The three are
interchangeable at the request-processor layer — same tier-backend
infrastructure, different routing decision.

## Why turn-based, not random?

The hypothesis: strong models earn their cost at *anchor* turns —
turn 1 for initial framing, periodic later turns for course
correction — while routine execution turns can use a cheaper executor
without hurting solve rate.  Random routing tests this with a coin
flip; turn-based tests it deterministically.

What turn-based gets you over random:

* **Reproducibility across replays.**  The cadence is deterministic;
  the same task gets the same routing every time.  A 100-task sweep
  re-run on the same benchmark + same `strong_probability` produces
  the same per-task tier mapping.  Random routing's coin flip
  changes per run, so per-task pass/fail varies between identical
  configs.
* **Customer-explainable.**  "Turn 1, 3, 5, ... go to Opus; turn
  2, 4, 6, ... go to V4 Pro" is something a customer accepts; "a
  coin flip per request decides" is not.
* **Targeted strong placements.**  Turn 1 is always strong (the
  anchor turn), then the rest follows the schedule.  Matches the
  intuition that early framing matters more than mid-loop iteration.

What random routing gets you over turn-based:

* **Workload-independence.**  Random samples uniformly regardless of
  request shape.  Turn-based's cadence depends on history shape; a
  single-shot conversation looks identical to a 20-turn loop's turn
  1, and turn 1 is always strong — so single-shot traffic is biased
  toward strong relative to multi-turn traffic.
* **Sweep at non-rational strong-fractions.**  Random handles
  `strong_probability=0.42857...` cleanly; turn-based does too via
  Bresenham, but the strong-turn pattern within a single
  conversation will be slightly irregular.

> **"Lite" disambiguation.** When the user says "TB lite" / "tb 2.0
> lite" / "terminal bench lite" with no other qualifier, default to
> **`openthoughts-tblite@2.0`** (100 tasks, NousResearch reformat) —
> the dataset literally named "tblite".  The 89-task
> `terminal-bench@2.0` (the original Stanford set Anthropic publishes
> against) is opt-in only.  `terminal-bench-pro@1.0` (200 tasks) is
> "Pro", not Lite.

## Three modes supported, selected via `--mode`

- **`turn-based`** (default) — full deterministic-cadence chain.
  The router counts assistant turns in the inbound conversation,
  applies the Bresenham ceil schedule, stamps the chosen tier.  No
  LLM call, no extra token spend, microsecond routing overhead.
- **`force-strong`** — bypass the router entirely; every request
  routes to the strong tier via `FixedTierRequestProcessor`.  The
  apples-to-apples all-strong baseline.
- **`force-weak`** — same shape pinned to the weak tier.  Cost-floor
  baseline.

## Parameters

Extract from the user's request; use defaults otherwise.

| Parameter | Default | Description |
| --- | --- | --- |
| `mode` | `turn-based` | `turn-based` (real cadence), `force-strong`, or `force-weak`. The two `force-*` modes incur no router overhead. |
| `strong_probability` | `0.5` | Target long-run fraction of turns to the strong tier.  `1.0` ≡ `force-strong`; `0.0` ≡ `force-weak`; intermediate values produce a Bresenham cadence whose long-run rate matches exactly.  Mirrors `RandomRoutingConfig.strong_probability`. |
| `strong_model` | `aws/anthropic/bedrock-claude-opus-4-7` | Strong-tier model id.  Default Opus 4.7 on Bedrock — anchor model for the cost-savings story. |
| `weak_model` | `nvidia/deepseek-ai/evals-deepseek-v4-pro` | Weak-tier model id.  Default DeepSeek V4 Pro on NIH's benchmarking-gateway variant (paired with `X-Inference-Priority: batch` + `chat_template_kwargs.enable_thinking=False` set automatically by the server for DeepSeek targets). |
| `strong_backend_format` | `openai` | Wire format for the strong tier: `openai` or `anthropic`.  Use `anthropic` for Opus 4.7 on Bedrock — adaptive thinking only works on `/v1/messages`. The one-button launcher pins `anthropic` for the Opus default; the full-control entrypoint defaults to `openai`. |
| `weak_backend_format` | `openai` | Wire format for the weak tier. |
| `port` | `4000` | Server bind port. |
| `host` | `127.0.0.1` | Server bind host. |
| `base_url` | `https://inference-api.nvidia.com/v1` | OpenAI-compatible upstream for both tiers. |
| `api_key_env` | `NVIDIA_API_KEY` | Env var holding the upstream key. |
| `backend_timeout_s` | `600` | Per-request HTTP timeout for both tier backends. |
| `log_level` | `info` | Uvicorn log level. Use `debug` to surface the `turn_based_decision=…` audit lines on the captured server log. |
| `dataset` | `openthoughts-tblite@2.0` | Harbor dataset.  Default is the 100-task NousResearch "tblite" reformat. |
| `agent` | `terminus-2` | Harbor agent. |
| `harbor_model` | `openai/gpt-5.2` | Harbor's model label.  The chain rewrites `body["model"]` to the tier-selected model. |
| `reasoning_effort` | `disabled` | Client-side `reasoning_effort` forwarded via `--ak`. |
| `n_concurrent` | `8` | Harbor `-n`. |
| `max_retries` | `2` | Recovers ~10% of TB 2.0 trials that hit infra flakes. |
| `subset` | `false` | If `true`, run only the curated 20-task iteration subset at `benchmark/tb_lite_subset_20.txt`. |
| `smoke` | `false` | If `true`, switches dataset to `hello-world@1.0` for a single-task validation. |

## The sweep — strong_probability values to try

For a meaningful sweep, vary `strong_probability` across the cost-quality curve.
A reasonable 4-point grid for the headline comparison:

| Run | `strong_probability` | Expected strong-fraction | Hypothesis |
| --- | ---: | ---: | --- |
| Cost floor | `force-weak` | 0% | All weak.  Worst solve rate, lowest cost. |
| Low-touch | `0.2` | 20% | Anchor turn 1 + every ~5th turn strong.  Tests "minimum strong intervention to lift weak baseline". |
| Balanced | `0.5` | 50% | Every other turn strong.  Tests "split it down the middle" intuition. |
| Strong-heavy | `0.8` | 80% | Strong on most turns, weak occasionally.  Tests "near-ceiling solve at modest savings". |
| Ceiling | `force-strong` | 100% | All strong.  Best solve rate, highest cost. |

The headline number for the turn-based pattern: at what
`strong_probability` does the solve rate get within ε of `force-strong`
at maximum savings?  That's the deployable config.

## Workflow

### Step 1: Confirm configuration

```
Experiment Configuration:
  Mode:                     turn-based                                (default; or force-strong / force-weak)
  Strong probability:       0.50                                      (every other turn = strong)
  Strong model:             aws/anthropic/bedrock-claude-opus-4-7
  Weak model:               nvidia/deepseek-ai/evals-deepseek-v4-pro
  Strong backend format:    anthropic                                 (one-button launcher default)
  Weak backend format:      openai
  Endpoint:                 https://inference-api.nvidia.com/v1
  API key env var:          NVIDIA_API_KEY
  Port:                     4000
  Log level:                info                                      (use debug to capture turn_based_decision audit lines)
  Dataset:                  openthoughts-tblite@2.0                   (default; "lite")
  Agent:                    terminus-2
  Harbor model label:       openai/gpt-5.2
  Reasoning effort:         disabled
  Concurrency:              8
  Max retries:              2
```

Confirm with the user before kicking off anything longer than a smoke
(a "Lite" full run at default settings is **2–6 hours**, real API spend).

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

For sweep loops (multiple sequential `strong_probability` values),
the prune should happen *between* iterations so each value starts
from the same clean Docker state.  Permanent fix on a shared host is
`default-address-pools` in `/etc/docker/daemon.json` (needs sudo +
daemon restart) — bumps the pool to ~200+ `/24` networks.

### Step 3: Start the switchyard server

Kill any process squatting the port, then start the server in the
background:

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true

cd "$(git rev-parse --show-toplevel)"   # repo root
```

**Default path — `benchmark/launch_turn_based_router.py`** (recommended;
bakes the tested config — Opus-4.7 strong on Anthropic backend, V4-Pro
weak on OpenAI backend, NVIDIA base URL, 600s timeout):

```bash
uv run python benchmark/launch_turn_based_router.py \
    --mode "${mode}" \
    --strong-probability "${strong_probability}" \
    --strong-model "${strong_model}" \
    --weak-model "${weak_model}" \
    --port "${port}"
```

A bash wrapper (`benchmark/launch_turn_based_router.sh`) does the
`NVIDIA_API_KEY` check + `cd`-to-repo-root + exec and accepts the
same flags.

Caveat: the one-button launcher bakes `log_level=info` and
`strong_backend_format=anthropic`.  Use the full-control path below
when you need debug logs (to capture `turn_based_decision=…` audit
lines) or a different backend-format wiring.

**Full-control path — `benchmark/run_turn_based_router_server.py`**:

```bash
TIMESTAMP="$(date -u +%Y-%m-%d_%H-%M-%S)"
JOB_NAME="tb-turn-based-${mode}-${TIMESTAMP}"
RESULTS_DIR="benchmark/tb_runs/${JOB_NAME}"
mkdir -p "${RESULTS_DIR}"

uv run python benchmark/run_turn_based_router_server.py \
    --mode "${mode}" \
    --strong-probability "${strong_probability}" \
    --strong-model "${strong_model}" \
    --weak-model "${weak_model}" \
    --strong-backend-format "${strong_backend_format}" \
    --weak-backend-format "${weak_backend_format}" \
    --base-url "${base_url}" \
    --api-key-env "${api_key_env}" \
    --backend-timeout-s "${backend_timeout_s}" \
    --host "${host}" \
    --port "${port}" \
    --log-level debug \
    2>&1 | tee "${RESULTS_DIR}/server.log"
```

### Step 4: Wait for server health

```bash
for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:${port}/health >/dev/null 2>&1; then
        echo "Server healthy after $((i/2))s"; break
    fi
    sleep 0.5
done
```

### Step 5: Run Harbor

Same shape as the classifier skill's Step 5 — use `run_in_background:
true` for full runs.

```bash
HARBOR_FLAGS=(
    --agent "${agent}"
    --model "${harbor_model}"
    --dataset "${dataset}"
    --jobs-dir "${RESULTS_DIR}/jobs"
    --job-name "${JOB_NAME}"
    -n "${n_concurrent}"
    --max-retries "${max_retries}"
    --ak "reasoning_effort=${reasoning_effort}"
)

if [[ "${subset}" == "true" ]]; then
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

1. **Cadence distribution from audit log.**  The router emits one
   `turn_based_decision={"turn": N, "strong_probability": P, "tier": ...}`
   line on stderr per inbound request.  Tally tier counts:

   ```bash
   grep -F 'turn_based_decision=' "${RESULTS_DIR}/server.log" 2>/dev/null \
       | sed 's/^.*turn_based_decision=//' \
       | python3 -c "
   import json, sys
   from collections import Counter
   counts = Counter()
   turns = []
   for line in sys.stdin:
       if not line.strip(): continue
       rec = json.loads(line.strip())
       counts[rec.get('tier', 'unknown')] += 1
       turns.append(rec.get('turn', 0))
   total = sum(counts.values())
   for tier, n in counts.most_common():
       pct = 100.0 * n / total if total else 0
       print(f'  {n:5d}  {tier:8s}  {pct:5.1f}%')
   print(f'  --')
   print(f'  turns observed: min={min(turns) if turns else 0} max={max(turns) if turns else 0}')
   " | tee "${RESULTS_DIR}/cadence_counts.txt"
   ```

   The strong-tier fraction should match `strong_probability` within
   sampling noise.  If it drifts, the turn counter is misreading the
   inbound history shape (file an issue against the format you used).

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

3. **Cost / routing stats**: the server's `/v1/routing/stats` endpoint
   reports per-tier executor spend (planner/classifier buckets are
   empty in this chain — the turn-based router has no LLM call, so
   no overhead spend).

   ```bash
   curl -s "http://127.0.0.1:${port}/v1/routing/stats" \
       | tee "${RESULTS_DIR}/routing_stats_final.json" \
       | python3 -c "
   import json, sys
   stats = json.load(sys.stdin)
   ce = stats['cost_estimate']
   print(f\"backend:    \${ce['backend_cost']:.4f}\")
   print(f\"classifier: \${ce.get('classifier_cost', 0):.4f}  (always 0 in turn-based mode)\")
   print(f\"planner:    \${ce.get('planner_cost', 0):.4f}  (always 0 in turn-based mode)\")
   print(f\"total:      \${ce['total_cost']:.4f}\")
   print()
   print('per-tier executor cost:')
   for m, b in ce.get('models', {}).items():
       print(f\"  {m}: \${b.get('total_cost', 0):.4f}\")
   "
   ```

   The `force-strong` / `force-weak` modes use the same chain shape
   so cost reporting is apples-to-apples across modes.

### Step 7: Clean up

```bash
lsof -ti:${port} | xargs kill -9 2>/dev/null || true
```

### Step 8: Compare runs (the strong_probability sweep)

There's no dedicated `run_sequential.py` analog for the turn-based
router yet (the classifier has one).  For a sweep, invoke the
launcher N times — once per `strong_probability` value — keeping
all other flags identical so only the routing parameter changes.
Kill the server between runs.

When the sweep completes, present:

```
| strong_probability | Solve rate | Wall  | $ executor | $ vs force-strong |
|--------------------|-----------:|------:|-----------:|------------------:|
| force-weak (p=0.0) |     0.X    | XhXX  |     $X.XX  |             -A%   |
| 0.2                |     0.Y    | YhYY  |     $Y.YY  |             -B%   |
| 0.5                |     0.Z    | ZhZZ  |     $Z.ZZ  |             -C%   |
| 0.8                |     0.W    | WhWW  |     $W.WW  |             -D%   |
| force-strong (p=1.0)|    0.V    | VhVV  |     $V.VV  |               -   |
```

The headline is the inflection point on the (`strong_probability`,
solve rate) curve — the lowest probability at which solve rate
flattens out near `force-strong`.  Below that point you're losing
real solve; above that point you're paying for unnecessary strong
routing.

## Important Notes

- **Docker network pool — pre-flight prune.**  Harbor creates one
  Docker network per task; the host default pool tops out at ~30 `/24`
  subnets.  After successive sweeps or `-n 16+` attempts, networks
  accumulate and new tasks fail with `"all predefined address pools
  have been fully subnetted"` — model side is healthy; it's a
  host-Docker issue.  Always run the hard-prune block in "Step 2.5:
  Docker network hygiene" before kicking off a sweep, and between
  iterations of a `strong_probability` sweep.
- **No LLM call in the routing path.**  Unlike the classifier and
  planner, the turn-based router is pure compute — no token spend,
  no upstream call, microsecond overhead.  All cost on
  `/v1/routing/stats` is executor spend.
- **Turn 1 always strong when `p > 0`**.  Documented invariant — the
  first call of any task anchors framing on the strong model.  If
  you need different first-turn behavior, fork the processor.
- **Tools used between turns don't inflate the count.**  The router
  counts `messages[*].role == "assistant"`; tool result messages
  (OpenAI's `role: "tool"` or Anthropic's `role: "user"` with
  `tool_result` content blocks) don't count.  Verified by unit tests
  at `tests/test_turn_based_router_request_processor.py`.
- **Single-shot conversations look like turn 1 forever.**  A chat-style
  client that doesn't pass conversation history sends each request
  with no prior assistants → every request looks like turn 1 →
  every request routes strong.  This is consistent with the
  "turn-based" semantics (turn 1 anchors); if you need stateful
  cadence across stateless requests, use random routing instead.
- **Random routing's `RandomRoutingConfig` is a drop-in alternative.**
  Same `strong_probability` knob, same long-run distribution.  Swap
  in `random_routing` factory for randomized variant; swap to
  turn-based for the deterministic variant.  Sweep both at the same
  probability for a randomness-vs-cadence A/B.
- **Smoke first.**  Always run `smoke=true` once before a full run
  to validate the chain is up.  ~45–90 s, ~$0.001 cost.

## DeepSeek V4 specifics (carried over from `tb-lite-llm-classifier`)

Same gotchas apply when the weak tier is a DeepSeek V4 model: the
server auto-pins `chat_template_kwargs.enable_thinking=False` (via
`_target_extra_body_for`) and `X-Inference-Priority: batch` (via
`_target_extra_headers_for` on the OSS-on-NIH provider allowlist).
The header is **not** applied to Bedrock-Anthropic strong tiers —
empirically it triggers an alternate IAM-bound route that returns
HTTP 500 on tenants without evals access.  See the classifier
skill's "DeepSeek V4 specifics" section for the full story.
