#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_terminal_bench_harbor.sh - Run TerminalBench 2.0 via Harbor against a
#                                SwitchyardV2 random-routing server
#
# Prerequisites:
#   1. The random-routing server must be running, e.g.:
#
#        nemo-switchyard-v2 random-routing \
#            --strong-model openai/openai/openai/gpt-5.2 \
#            --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \
#            --strong-probability 0.5 \
#            --port 4000
#
#   2. Harbor installed (uv tool install harbor)
#   3. Docker running
#
# Usage:
#   # Smoke test (hello-world dataset, ~2 min)
#   ./run_terminal_bench_harbor.sh --smoke
#
#   # Full run (~2-6 hours)
#   ./run_terminal_bench_harbor.sh
#
#   # Specific task
#   ./run_terminal_bench_harbor.sh --task-id nginx-request-logging
#
#   # Non-default port
#   ./run_terminal_bench_harbor.sh --port 4001
# ---------------------------------------------------------------------------
set -euo pipefail

# ---- Resolve venv --------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_BIN="${REPO_ROOT}/.venv/bin"
if [[ -d "$VENV_BIN" ]]; then
    export PATH="${VENV_BIN}:${PATH}"
fi

# ---- Defaults ------------------------------------------------------------

PORT=4000
AGENT="terminus-2"
DATASET="terminal-bench@2.0"
MODEL="openai/gpt-5.2"
TASK_ID=""
SMOKE=false
N_CONCURRENT=4
N_TASKS=""
REASONING_EFFORT="high"
SESSION_ID=""
# 2 retries (= up to 3 total attempts) on Harbor-classified transient
# failures.  Targeted at infra flakes — npm install / curl install /
# docker compose / setup-stage timeouts that account for ~10% of TB2.0
# trials in the wild — without trying to recover model-side failures.
# 0 disables retries entirely.  See ``harbor run --help`` for the
# default retry-include / retry-exclude exception lists.
MAX_RETRIES=2
# Multiplier on Harbor's per-task agent execution timeout.  Default
# 1.0 = no change (matches Anthropic's published "1× guaranteed"
# methodology).  Tasks have intrinsic budgets (900s / 1200s / 1800s
# / 3600s) set by terminal-bench; >=1.5 helps recover borderline
# tasks that hit the cap with claude-code or terminus-2 + Bedrock
# latency, at the cost of longer wall time on slow tasks.  Common
# values: 1.0 (rigorous comparison), 1.5 (catch-up), 2.0 (chase
# every long task).
AGENT_TIMEOUT_MULTIPLIER=1.0
# Display-only — the server decides the actual split via its own
# --strong-probability flag.  We echo the value into the saved _meta
# block so historical runs remember the configuration.
STRONG_PROBABILITY=""

# ---- Colors ---------------------------------------------------------------

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
DIM='\033[2m'
NC='\033[0m'

step()    { printf "\n${CYAN}>>> %s${NC}\n" "$1"; }
info()    { printf "  ${DIM}%s${NC}\n" "$1"; }
success() { printf "  ${GREEN}+ %s${NC}\n" "$1"; }
error()   { printf "  ${RED}x %s${NC}\n" "$1"; }
warn()    { printf "  ${YELLOW}! %s${NC}\n" "$1"; }

# ---- Parse arguments ------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke)
            SMOKE=true; shift ;;
        --port)
            PORT="$2"; shift 2 ;;
        --agent)
            AGENT="$2"; shift 2 ;;
        --dataset)
            DATASET="$2"; shift 2 ;;
        --model)
            MODEL="$2"; shift 2 ;;
        --task-id)
            TASK_ID="$2"; shift 2 ;;
        -n|--n-concurrent)
            N_CONCURRENT="$2"; shift 2 ;;
        --strong-probability)
            STRONG_PROBABILITY="$2"; shift 2 ;;
        --reasoning-effort)
            REASONING_EFFORT="$2"; shift 2 ;;
        --n-tasks)
            N_TASKS="$2"; shift 2 ;;
        --max-retries)
            MAX_RETRIES="$2"; shift 2 ;;
        --agent-timeout-multiplier)
            AGENT_TIMEOUT_MULTIPLIER="$2"; shift 2 ;;
        --session-id)
            SESSION_ID="$2"; shift 2 ;;
        -h|--help)
            cat <<'HELP'
Usage: ./run_terminal_bench_harbor.sh [OPTIONS]

Run TerminalBench 2.0 via Harbor against a running SwitchyardV2
random-routing server (nemo-switchyard-v2 random-routing ...).

Options:
  --smoke            Run smoke test only (hello-world dataset, ~2 min)
  --task-id ID       Run a specific task instead of the full suite
  --port PORT        Router server port (default: 4000)
  --agent AGENT      Agent name: terminus, terminus-2 (default: terminus-2)
  --dataset DATASET  Dataset identifier (default: terminal-bench@2.0)
  --model MODEL      Model name for Harbor bookkeeping (default: openai/gpt-5.2)
  -n, --n-concurrent Concurrent trials (default: 4)
  --strong-probability FLOAT
                     Display-only: configured strong-tier probability (0.0-1.0)
                     used by the running server.  Echoed into banner + saved
                     stats _meta; does not reconfigure the server.
  --reasoning-effort Reasoning effort forwarded to Harbor (default: high)
  --n-tasks N        Run at most N tasks (Harbor --n-tasks)
  --max-retries N    Retry on Harbor-classified transient failures
                     (default: 2 = up to 3 total attempts).  Targets
                     infra flakes (npm/curl/docker-compose), not model
                     failures.  Pass 0 to disable retries entirely.
  --agent-timeout-multiplier FLOAT
                     Multiplier on Harbor's per-task agent execution
                     timeout (default: 1.0 = no change).  Each task has
                     an intrinsic budget set by terminal-bench (900s /
                     1200s / 1800s / 3600s); higher multipliers recover
                     borderline tasks that hit the cap, at the cost of
                     wall time on slow tasks.  Common values: 1.0
                     (matches Anthropic's published methodology), 1.5
                     (gentle catch-up), 2.0 (chase every long task).
  --session-id ID    Optional Harbor session id (passed as --ak session_id=...)
  -h, --help         Show this help message

Examples:
  ./run_terminal_bench_harbor.sh --smoke              # Quick smoke test
  ./run_terminal_bench_harbor.sh                      # Full run
  ./run_terminal_bench_harbor.sh --task-id my-task    # Single task
  ./run_terminal_bench_harbor.sh --port 4001          # Non-default port
HELP
            exit 0 ;;
        *)
            error "Unknown option: $1"
            echo "Run with --help for usage."
            exit 1 ;;
    esac
done

BASE_URL="http://127.0.0.1:${PORT}"
API_URL="${BASE_URL}/v1"
STATS_URL="${BASE_URL}/v1/routing/stats"

# ---- Pre-flight checks ---------------------------------------------------

step "Pre-flight checks"

# Harbor CLI
if ! command -v harbor &>/dev/null; then
    error "Harbor CLI not found."
    info  "Install with: uv tool install harbor"
    exit 1
fi
success "Harbor CLI found: $(command -v harbor)"

# Docker
if ! command -v docker &>/dev/null; then
    error "Docker not found."
    exit 1
fi
if ! docker info &>/dev/null 2>&1; then
    error "Docker daemon not running. Start Docker and try again."
    exit 1
fi
success "Docker is running"

# Router server
if ! curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
    error "Router server not reachable at ${BASE_URL}/health"
    info  "Start the V2 random-routing server first, e.g.:"
    info  "  nemo-switchyard-v2 random-routing \\"
    info  "      --strong-model openai/openai/openai/gpt-5.2 \\"
    info  "      --weak-model openai/nvidia/nvidia/nemotron-3-super-v3 \\"
    info  "      --strong-probability 0.5 \\"
    info  "      --port ${PORT}"
    exit 1
fi
success "Router server healthy at ${BASE_URL}"

# ---- Build Harbor command -------------------------------------------------

# Apply smoke test shortcut: hello-world is its own dataset in Harbor
if [[ "$SMOKE" == "true" && -z "$TASK_ID" ]]; then
    DATASET="hello-world@1.0"
fi

HARBOR_CMD=(
    harbor run
    --dataset "$DATASET"
    --agent "$AGENT"
    --model "$MODEL"
    --n-concurrent "$N_CONCURRENT"
    --ak "reasoning_effort=$REASONING_EFFORT"
)

if [[ -n "$SESSION_ID" ]]; then
    HARBOR_CMD+=(--ak "session_id=$SESSION_ID")
fi

if [[ -n "$TASK_ID" ]]; then
    HARBOR_CMD+=(--task-name "$TASK_ID")
fi

if [[ -n "$N_TASKS" ]]; then
    HARBOR_CMD+=(--n-tasks "$N_TASKS")
fi

# ``harbor run --max-retries 0`` is the documented "no retries" form;
# we always pass it explicitly so the saved trial logs unambiguously
# record the policy used (default 2, but callers can pass 0 for clean
# pass@1 runs or higher for very flaky base images).
HARBOR_CMD+=(--max-retries "$MAX_RETRIES")

# Always pass the timeout multiplier explicitly so saved logs record
# the resource policy.  Default 1.0 means "use task-defined timeouts
# verbatim" (the Anthropic-published methodology baseline).
HARBOR_CMD+=(--agent-timeout-multiplier "$AGENT_TIMEOUT_MULTIPLIER")

# ---- Banner ---------------------------------------------------------------

WIDTH=60
printf "\n${BOLD}%s${NC}\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"
printf "${BOLD}  TerminalBench Run (Harbor, V2 Random Routing)${NC}\n"
printf "${BOLD}%s${NC}\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"
printf "  %-20s %s\n" "Server" "${BASE_URL}"
printf "  %-20s %s\n" "Agent" "${AGENT}"
printf "  %-20s %s\n" "Dataset" "${DATASET}"
printf "  %-20s %s\n" "Model" "${MODEL}"
if [[ -n "$STRONG_PROBABILITY" ]]; then
    printf "  %-20s %s\n" "Strong probability" "${STRONG_PROBABILITY}"
fi
printf "  %-20s %s\n" "Reasoning" "${REASONING_EFFORT}"
printf "  %-20s %s\n" "Concurrency" "${N_CONCURRENT}"
printf "  %-20s %s\n" "Max retries" "${MAX_RETRIES}"
printf "  %-20s %s\n" "Agent timeout ×" "${AGENT_TIMEOUT_MULTIPLIER}"
if [[ -n "$N_TASKS" ]]; then
    printf "  %-20s %s\n" "Tasks" "${N_TASKS}"
fi
if [[ -n "$TASK_ID" ]]; then
    printf "  %-20s %s\n" "Task" "${TASK_ID}"
fi
if [[ -n "$SESSION_ID" ]]; then
    printf "  %-20s %s\n" "Session ID" "${SESSION_ID}"
fi
if [[ "$SMOKE" == "true" ]]; then
    printf "  %-20s %s\n" "Mode" "Smoke test"
else
    printf "  %-20s %s\n" "Mode" "Full run"
fi
printf "${BOLD}%s${NC}\n\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"

# ---- Reset routing stats --------------------------------------------------

step "Resetting routing stats"
if curl -sf -X POST "${STATS_URL}/reset" >/dev/null 2>&1; then
    success "Stats counters reset"
else
    warn "Could not reset stats (endpoint may be disabled via --disable-stats)"
fi

# ---- Run Harbor -----------------------------------------------------------

step "Running: ${HARBOR_CMD[*]}"

# Harbor's LiteLLM picks a provider implementation from the ``--model``
# prefix.  We export base-URL env vars for both providers so that an
# ``openai/...`` or ``anthropic/...`` model string lands on our
# switchyard either way (otherwise an ``anthropic/...`` request would
# silently route to api.anthropic.com and bypass the proxy entirely).
#
# ``OPENAI_BASE_URL`` includes ``/v1`` (the OpenAI SDK appends
# ``/chat/completions`` to it).  ``ANTHROPIC_BASE_URL`` is the bare
# host:port (the Anthropic SDK appends ``/v1/messages`` itself).
#
# Host selection differs by agent runtime: ``claude-code`` launches
# the Claude CLI inside a Harbor Docker trial container that needs
# ``host.docker.internal`` to reach the proxy on the host.
# Everything else (``terminus-2``, ``codex``, etc.) runs LiteLLM in
# Harbor's host process and reaches the proxy via loopback.
export OPENAI_BASE_URL="${API_URL}"
export OPENAI_API_KEY="dummy"
if [[ "$AGENT" == "claude-code" ]]; then
    export ANTHROPIC_BASE_URL="http://host.docker.internal:${PORT}"
else
    export ANTHROPIC_BASE_URL="http://127.0.0.1:${PORT}"
fi
export ANTHROPIC_API_KEY="dummy"

HARBOR_EXIT=0
"${HARBOR_CMD[@]}" || HARBOR_EXIT=$?

# ---- Prepare per-run output dir -------------------------------------------

# Every run lands under reports/tb_runs/<timestamp>/ (a tracked directory) so
# the team can commit + push the results and review them across machines.
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
RUN_DIR="${REPO_ROOT}/reports/tb_runs/${TIMESTAMP}"
REL_RUN_DIR="reports/tb_runs/${TIMESTAMP}"
mkdir -p "$RUN_DIR"

# ---- Print routing stats --------------------------------------------------

step "Routing statistics"
STATS_JSON=$(curl -sf "${STATS_URL}" 2>/dev/null || true)

if [[ -n "$STATS_JSON" ]]; then
    # Delegate all cost math to the shared cost estimator so pricing +
    # Anthropic cache-creation accounting stays in one place.
    python3 -c "
import json, sys
from nemo_switchyard.core.cost_estimator import format_cost_report

stats = json.loads(sys.argv[1])
total = stats.get('total_requests', 0)
if total == 0:
    print('  No turns recorded.')
    sys.exit(0)

tiers = stats.get('tiers', {})
strong = tiers.get('strong', {})
weak = tiers.get('weak', {})
# At the router layer, one LLM call == one agent turn, so we label the
# counter as 'turns' in the console output to match benchmark
# vocabulary.  The JSON field names (``total_requests``, ``calls``,
# ``request_pct``) stay as they are in ``random_routing_stats.py``.
print(f'  Total turns:    {total}')
tt = stats.get('total_tokens', {})
print(
    f'  Total tokens:   {tt.get(\"total\", 0):,}  '
    f'(prompt: {tt.get(\"prompt\", 0):,}, '
    f'completion: {tt.get(\"completion\", 0):,})'
)
if tt.get('cached', 0):
    print(f'    Cached:       {tt[\"cached\"]:,}  (subset of prompt, cache reads)')
if tt.get('cache_creation', 0):
    print(f'    Cache writes: {tt[\"cache_creation\"]:,}  (subset of prompt, cache creations)')
print()
print(f'  Strong tier: {strong.get(\"model\", \"n/a\")}')
print(f'    Turns:        {strong.get(\"calls\", 0)}  ({strong.get(\"request_pct\", 0)}%)')
print(f'    Total tokens: {strong.get(\"total_tokens\", 0):,}  ({strong.get(\"token_pct\", 0)}%)')
print()
print(f'  Weak tier:   {weak.get(\"model\", \"n/a\")}')
print(f'    Turns:        {weak.get(\"calls\", 0)}  ({weak.get(\"request_pct\", 0)}%)')
print(f'    Total tokens: {weak.get(\"total_tokens\", 0):,}  ({weak.get(\"token_pct\", 0)}%)')
print()
print('  Cost breakdown')
print('  --------------')
print(format_cost_report(stats))
" "$STATS_JSON"

    STATS_FILE="${RUN_DIR}/stats.json"
    SMOKE_BOOL="$( [[ "${SMOKE}" == "true" ]] && echo 'true' || echo 'false' )"
    python3 -c "
import json, os, platform, subprocess, sys

from nemo_switchyard.core.cost_estimator import estimate_cost

stats = json.loads(sys.argv[1])
smoke_val = sys.argv[2] == 'true'
task_id = sys.argv[3] or None
n_tasks = sys.argv[4] or None
strong_probability_str = sys.argv[5]
strong_probability = float(strong_probability_str) if strong_probability_str else None

git_branch = ''
git_commit = ''
git_dirty = False
try:
    git_branch = subprocess.check_output(
        ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], stderr=subprocess.DEVNULL,
    ).decode().strip()
    git_commit = subprocess.check_output(
        ['git', 'rev-parse', '--short', 'HEAD'], stderr=subprocess.DEVNULL,
    ).decode().strip()
    git_dirty = subprocess.call(
        ['git', 'diff', '--quiet'], stderr=subprocess.DEVNULL,
    ) != 0
except Exception:
    pass

stats['_meta'] = {
    'timestamp': '${TIMESTAMP}',
    'server_flavor': 'switchyard_v2_random_routing',
    'strong_probability': strong_probability,
    'dataset': '${DATASET}',
    'agent': '${AGENT}',
    'model': '${MODEL}',
    'n_concurrent': ${N_CONCURRENT},
    # Retries on Harbor-classified transient failures (npm /
    # apt-get / docker compose flakes).  Pinned in _meta so a
    # reviewer comparing two stats.json files knows whether one
    # got a retry budget the other didn't.
    'max_retries': ${MAX_RETRIES},
    # Multiplier on Harbor's per-task agent timeout.  Pinned in
    # ``_meta`` so a reviewer comparing two stats.json files can
    # tell whether one had a longer per-task budget than the other.
    'agent_timeout_multiplier': ${AGENT_TIMEOUT_MULTIPLIER},
    # Harbor-side (client) reasoning_effort sent via --ak. The
    # matching server-side tuning lives in stats.json's
    # _server_config.{strong,weak}.reasoning_effort; keep the names
    # distinct so readers can tell client knob vs server knob apart.
    'client_reasoning_effort': '${REASONING_EFFORT}',
    'port': ${PORT},
    'server_url': '${BASE_URL}',
    'smoke': smoke_val,
    'task_id': task_id,
    'n_tasks': n_tasks,
    'harbor_exit_code': ${HARBOR_EXIT},
    'git_branch': git_branch,
    'git_commit': git_commit,
    'git_dirty': git_dirty,
    'hostname': platform.node(),
    'python_version': platform.python_version(),
    'user': os.environ.get('USER', ''),
}

# Pre-compute the cost breakdown so downstream analysis tools don't
# each need to carry the pricing table.
models = stats.get('models', {})
if isinstance(models, dict):
    stats['cost_estimate'] = estimate_cost(models)

print(json.dumps(stats, indent=2))
" "$STATS_JSON" "$SMOKE_BOOL" "${TASK_ID}" "${N_TASKS}" "${STRONG_PROBABILITY}" > "$STATS_FILE"
    success "Stats saved to ${STATS_FILE}"
else
    warn "Could not fetch routing stats (server running with --disable-stats?) — skipping stats.json"
fi

# ---- Copy the Harbor result.json --------------------------------------------

step "Copying Harbor result.json"
LATEST_JOB_DIR=$(ls -dt "${REPO_ROOT}/jobs/"*/ 2>/dev/null | head -1 || true)
if [[ -n "$LATEST_JOB_DIR" && -f "${LATEST_JOB_DIR}result.json" ]]; then
    cp "${LATEST_JOB_DIR}result.json" "${RUN_DIR}/harbor_result.json"
    success "Harbor result.json copied to ${RUN_DIR}/harbor_result.json"
else
    warn "No Harbor result.json found under ${REPO_ROOT}/jobs/ — skipping copy"
fi

# ---- Done -----------------------------------------------------------------

echo ""
if [[ $HARBOR_EXIT -eq 0 ]]; then
    printf "${GREEN}${BOLD}  TerminalBench (Harbor) completed successfully.${NC}\n"
else
    printf "${RED}${BOLD}  TerminalBench (Harbor) exited with code ${HARBOR_EXIT}.${NC}\n"
fi
echo ""

# Print a copy-paste commit/push hint so the user can share the run.
if [[ -d "$RUN_DIR" ]]; then
    printf "${CYAN}${BOLD}  To share this run:${NC}\n"
    printf "    ${DIM}git add %s && \\\\${NC}\n" "$REL_RUN_DIR"
    printf "    ${DIM}git commit -m \"tb_runs: %s\" && \\\\${NC}\n" "$TIMESTAMP"
    printf "    ${DIM}git push${NC}\n"
    echo ""
fi

exit $HARBOR_EXIT
