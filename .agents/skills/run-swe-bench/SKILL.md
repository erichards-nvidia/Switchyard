---
name: run-swe-bench
description: Run SWE-bench Verified benchmarks via Harbor against a nemo-switchyard proxy or RouteLLM router. Use when asked to run SWE-bench, benchmark SWE tasks, compare routing strategies on SWE-bench, or analyze SWE-bench results.
---

# Run SWE-bench Verified

Run SWE-bench Verified (500 tasks) via Harbor against a nemo-switchyard server. Supports V1 (`nemo-switchyard-v1 routellm`) and V2 (`nemo-switchyard passthrough`) paths, multiple agents, and routing strategy comparison.

## Prerequisites

1. Docker running (`docker info`)
2. Harbor installed (via the `.venv-swebench` venv with `[benchmark]` extras)
3. Server running on target port — V1 `nemo-switchyard-v1 routellm` or V2 `nemo-switchyard passthrough`
4. `OPENAI_API_KEY` set on host (any non-empty string — see "Harbor preflight" below)

## Mandatory setup (do once per fresh venv)

These are not optional — any one missing → 0% on the whole run.

### 1. Patch Harbor's Docker networking

Harbor 0.1.44's `docker-compose-base.yaml` doesn't include `network_mode: host`, so the agent container can't reach the switchyard on `127.0.0.1:<port>`. Patch the venv copy:

```bash
VENV_SITE=".venv-swebench/lib/$(python3 -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')/site-packages/harbor"
# Add `network_mode: host` under services.main in:
#   $VENV_SITE/environments/docker/docker-compose-base.yaml
```

Redo this patch any time `uv sync` reinstalls harbor.

### 2. Use Harbor's `--config` YAML to wire `UvDockerEnvironment`

SWE-bench verifier test scripts call `uv run parser.py` for grading. Harbor's base Docker image doesn't ship uv → every trial returns reward=0 with `test.sh: line <N>: uv: command not found` in `verifier/test-stdout.txt`, regardless of agent quality.

Harbor 0.1.44 removed `--environment-import-path` from `harbor run`, but the field is still honored via `--config <yaml>`. The repo ships both:

- `benchmark/uv_docker_environment.py` — `UvDockerEnvironment` subclass that `pip install uv` on container start
- `benchmark/harbor_swebench_config.yaml` — JobConfig override pointing at the above

Always pass `--config benchmark/harbor_swebench_config.yaml` to `harbor run` for SWE-bench.

### 3. Use `--agent swe-agent` only with the CONDA workaround

`--agent swe-agent`'s `install.sh` writes `/etc/profile.d/testbed-conda.sh` that references `$CONDA_DEFAULT_ENV` under `set -u`. Every trial dies at setup with **no trajectory file produced**, yet `result.json` silently reports `n_errors=0` and `mean=0.0` (looks like a legit 0% run). Fix:

```bash
harbor run ... --agent swe-agent --ae CONDA_DEFAULT_ENV=
```

The committed `benchmark/run_swe_bench_harbor.sh` adds this automatically whenever `--agent` is set.

## Running the benchmark

### V2 passthrough path (recommended for single-backend runs)

```bash
# Start V2 passthrough (one-shot; replace with your production-priority key)
export NVIDIA_API_KEY="sk-..."
nemo-switchyard passthrough \
  --host 0.0.0.0 --port 4000 \
  --base-url https://inference-api.nvidia.com/v1 \
  --api-key "$NVIDIA_API_KEY" --timeout 300

# Run Harbor (use the committed script — it handles /health probe + OPENAI_API_KEY defaulting)
./benchmark/run_swe_bench_harbor.sh \
  --port 4000 \
  --model openai/aws/anthropic/bedrock-claude-opus-4-7 \
  --n-tasks 10
```

Or invoke `harbor run` directly:

```bash
source .venv-swebench/bin/activate
export OPENAI_API_KEY=dummy
cd benchmark && harbor run \
    --config harbor_swebench_config.yaml \
    --dataset swebench-verified@1.0 \
    --model openai/aws/anthropic/bedrock-claude-opus-4-7 \
    --n-concurrent 4 \
    --registry-path "$(pwd)/registry.json" \
    --jobs-dir "$(pwd)/jobs" \
    --agent-import-path benchmark.custom_agent:CustomMiniSweAgent \
    --ae OPENAI_API_BASE=http://127.0.0.1:4000/v1 \
    --ae OPENAI_BASE_URL=http://127.0.0.1:4000/v1
```

### V1 routellm path (for strong/weak routing experiments)

```bash
nemo-switchyard-v1 routellm --port 4000 \
  --router-type random --threshold 0.5 \
  --strong-model openai/aws/anthropic/bedrock-claude-opus-4-7 \
  --strong-model-name aws/anthropic/bedrock-claude-opus-4-7 \
  --strong-api-base https://inference-api.nvidia.com/v1 \
  --strong-api-key "$OPENAI_API_KEY" \
  --strong-api-format openai \
  --weak-model openai/nvidia/moonshotai/kimi-k2.6 \
  --weak-model-name nvidia/moonshotai/kimi-k2.6 \
  --weak-api-base https://inference-api.nvidia.com/v1 \
  --weak-api-key "$OPENAI_API_KEY" \
  --weak-api-format openai
```

For random routing: `--router-type random --threshold 0.0` = all-strong (baseline); `0.5` = 50/50 split; `1.0` = all-weak.

Use V1 when you need **per-request routing stats** at `/v1/routing/stats` (with `tiers.strong/weak`, routing overhead, cost). Saved launcher: `run_swebench_random_opus47_gptoss20b.sh`.

## NVIDIA Inference Hub gotchas

When the backend is `https://inference-api.nvidia.com/v1`:

- **Model names**: use the LiteLLM-style `openai/<...>` prefix on the **routing-level** arg (so LiteLLM picks the OpenAI-compat client), but strip it for the **on-wire** name (gateway rejects `openai/<X>` with 401 key_model_access_denied). For V1 use `--strong-model-name`/`--weak-model-name`; for V2 passthrough the client must send the unprefixed name directly.
- **Opus 4.x / GPT-5 temperature**: Bedrock returns `"temperature" is deprecated for this model` (400); GPT-5 behaves similarly. Fix is server-side — the repo's V2 `DropUnsupportedParamsProcessor` is wired into `passthrough_recipe` and strips `temperature` for `claude-opus-4-*` + `gpt-5*` patterns. V1's `sanitize_params` in `request_preparation_mixin.py` does the same.
- **Priority-based TPM**: dev-priority keys have tight per-minute token budgets; a 500-task run can push the window negative (`Remaining: -6385205`). Use a production-priority key or wait for the rolling window to drain.
- **reasoning_effort / thinking**: Opus 4.7 uses a new API (`thinking.type.adaptive` + `output_config.effort`) that LiteLLM doesn't yet translate from OpenAI's `reasoning_effort=high`. `force_high` effectively a no-op through this gateway — treat reasoning as "passthrough" for now.
- **Opus 4.7 is Bedrock-only** on this gateway. Available as `aws/anthropic/bedrock-claude-opus-4-7`; no Azure variant exists yet (Opus 4.6 has both). If a run hits Bedrock TPM, there's no Azure fallback for 4.7.
- **Harmony tokens in `gpt-oss-*` as weak**: `openai/nvidia/openai/gpt-oss-20b` emits OpenAI Harmony control tokens (`<|constrain|>`, `<|channel|>`, `<|end|>`) in assistant turns. mini-swe-agent replays full history every turn; the gateway rejects with `400 unexpected tokens remaining in message header`. Either strip Harmony tokens before round-tripping, or pick a non-Harmony weak model (`nvidia/moonshotai/kimi-k2.6` works fine).

## Harbor preflight quirks

- **`OPENAI_API_KEY` on host is required** (not just in the container). Source: `harbor/agents/installed/mini_swe_agent.py:413` checks the host env by provider prefix *before* `create_run_agent_commands` runs. The committed `run_swe_bench_harbor.sh` now sets `OPENAI_API_KEY=dummy` automatically if unset. V2 passthrough ignores the client key (it carries the real NVIDIA key upstream), so a placeholder works.
- **V2 has no `/health` endpoint** — returns 404. The committed `run_swe_bench_harbor.sh` accepts both `/health` 200 (V1) and 404 (V2) as reachable; anything else (connection refused, 5xx) is fatal.
- **Registry path**: `run_swe_bench_harbor.sh` previously had `REGISTRY_PATH="${SCRIPT_DIR}/benchmark/registry.json"` which resolved to `benchmark/benchmark/registry.json`. Fixed to `${SCRIPT_DIR}/registry.json`.
- **Docker network pool — pre-flight prune.** Harbor creates one Docker network per task; the host default pool tops out at ~30 `/24` subnets. After successive sweeps or `-n 16+` attempts, networks accumulate and new tasks fail with `"Error response from daemon: all predefined address pools have been fully subnetted"` in the per-task `result.json`. **The model side is healthy** — Docker is the bottleneck. Hard-prune before kicking off a sweep:

  ```bash
  docker stop $(docker ps -q) 2>/dev/null
  docker container prune -f
  docker network prune -f
  docker system prune -f
  echo "networks remaining: $(docker network ls -q | wc -l)"  # expect 3
  ```

  If `docker network ls` still shows >10 networks after prune, the daemon needs a restart (`sudo systemctl restart docker`). Permanent fix on a shared host is `default-address-pools` in `/etc/docker/daemon.json` — bumps pool to ~200+ networks.

## Reading results

```bash
# Job-level
LATEST=$(ls -td benchmark/jobs/????-*/ | head -1)
python3 -c "
import json
d = json.load(open('${LATEST}result.json'))
for name, ev in d['stats']['evals'].items():
    print(f'{name}: n={ev[\"n_trials\"]} err={ev[\"n_errors\"]} mean={ev[\"metrics\"][0][\"mean\"]:.1%}')
    if ev.get('exception_stats'): print(' exceptions:', ev['exception_stats'])
"

# Pass count
for T in ${LATEST}*__*/; do [ "$(cat $T/verifier/reward.txt 2>/dev/null)" = "1" ] && echo "PASS: $T"; done | wc -l

# Dashboard-ready CSV of per-trial aggregates
python3 benchmark/flatten_harbor_run.py ${LATEST} > run.csv
```

The `SWEBench results starts here / FAILED / SWEBench results ends here` markers in `<trial>/verifier/test-stdout.txt` confirm grading actually ran (absence → verifier env broken, typically uv missing).

## Key files

| File | Purpose |
|------|---------|
| `benchmark/run_swe_bench_harbor.sh` | Standalone runner (V1+V2 aware; handles /health probe, OPENAI_API_KEY default, CONDA workaround) |
| `benchmark/harbor_swebench_config.yaml` | Harbor JobConfig override that loads `UvDockerEnvironment` |
| `benchmark/uv_docker_environment.py` | Custom Docker env that installs uv for verifier |
| `benchmark/custom_agent.py` | `CustomMiniSweAgent` — forwards `OPENAI_BASE_URL` / `OPENAI_API_KEY` into container |
| `benchmark/flatten_harbor_run.py` | Flatten a job dir to CSV (one row per trial, dashboard-ready) |
| `benchmark/dashboard/server.py` | Optional live dashboard (V2 `/v1/stats` + Harbor jobs browser) |
| `benchmark/registry.json` | Harbor dataset/agent registry |
| `benchmark/jobs/<timestamp>/` | Benchmark results (per-trial + rollup) |
| `run_swebench_random_opus47_gptoss20b.sh` | Saved V1 invocation (Opus 4.7 + gpt-oss-20b) |

## Agents

| Agent | Flag | Notes |
|-------|------|-------|
| CustomMiniSweAgent (default) | _(omit `--agent`)_ | Bash-only mini-swe-agent with env var forwarding fixes. Fast, low accuracy. |
| swe-agent | `--agent swe-agent` | Multi-step reasoning. Requires `--ae CONDA_DEFAULT_ENV=` (the script adds it automatically). |
| openhands | `--agent openhands` | Alternative multi-step. Untested end-to-end. |

## Benchmarked results (2026-04-22 / 2026-04-23, for reference)

- **Opus 4.7 + mini-swe-agent + V2 passthrough, 499/500 trials**: mean = 0.814 (81.4%), 1 VerifierTimeoutError on `scikit-learn-14710`. Wall time 11h 12min at `--n-concurrent 4`.
- Anthropic self-reported 87.6% (internal bash+str_replace_editor harness + higher reasoning effort + memorization screens). ~6-point gap from ours is mostly the harness, not model capability.

## Common troubleshooting

- **Every trial reward=0, verifier tail shows `uv: command not found`** → missing `--config harbor_swebench_config.yaml`.
- **Every trial silently "fails" with `Mini-swe-agent trajectory file ... does not exist`** → missing `--ae CONDA_DEFAULT_ENV=` for `--agent swe-agent`.
- **`Unable to determine API key for model openai/<...>`** → host `OPENAI_API_KEY` not set. Set any value on host; V2 passthrough ignores it anyway.
- **`400 temperature is deprecated`** → running without the V2 `DropUnsupportedParamsProcessor` or the V1 `sanitize_params` drop rules. Check the routes.
- **`401 key_model_access_denied`** → `openai/<...>` prefix reached the gateway. Use V1's `--strong-model-name`/`--weak-model-name`, or have the client send the unprefixed name to V2 passthrough.
- **`429 Priority-based rate limit exceeded Remaining: -<N>`** → burned the TPM window. Need a prod-priority key or a concurrency reduction.
- **Dashboard shows no jobs** → confirm `--jobs-dir` exists and contains `<timestamp>/result.json` files.

## Dashboard

```bash
# Launch alongside the switchyard server
python benchmark/dashboard/server.py --port 5001 --switchyard-url http://127.0.0.1:4000

# Port-forward from Mac
# ssh -L 5001:127.0.0.1:5001 <user>@<host>
# Open http://127.0.0.1:5001/ in browser
```

Panels: live `/v1/stats` (counters + per-model table + p50/p99 latency + time-series), and the Harbor jobs browser (pass rate, reward distribution, wall-time histogram, token totals).

Stats-only mode: `--jobs-dir ""` hides the Harbor panel.
