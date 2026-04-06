#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_terminal_bench_harbor.sh - Run TerminalBench via Harbor against a
#                                RouteLLM router server
#
# Prerequisites:
#   1. The router server must be running (python run_routellm_server.py)
#   2. Harbor installed (pip install -e ".[dev]" or uv tool install harbor)
#   3. Docker running
#
# Usage:
#   # Smoke test (single task, ~2 min)
#   ./run_terminal_bench_harbor.sh --smoke
#
#   # Full run
#   ./run_terminal_bench_harbor.sh
#
#   # Specific task
#   ./run_terminal_bench_harbor.sh --task-id my-task
#
#   # Custom port
#   ./run_terminal_bench_harbor.sh --port 4001
# ---------------------------------------------------------------------------
set -euo pipefail

# ---- Resolve venv --------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_BIN="${SCRIPT_DIR}/.venv/bin"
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
THRESHOLD=0.55
REASONING_EFFORT="medium"
SESSION_ID=""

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
        --threshold)
            THRESHOLD="$2"; shift 2 ;;
        --reasoning-effort)
            REASONING_EFFORT="$2"; shift 2 ;;
        --n-tasks)
            N_TASKS="$2"; shift 2 ;;
        --session-id)
            SESSION_ID="$2"; shift 2 ;;
        -h|--help)
            cat <<'HELP'
Usage: ./run_terminal_bench_harbor.sh [OPTIONS]

Run TerminalBench via Harbor against a running RouteLLM router server.

Options:
  --smoke            Run smoke test only (hello-world task, ~2 min)
  --task-id ID       Run a specific task instead of the full suite
  --port PORT        Router server port (default: 4000)
  --agent AGENT      Agent name: terminus, terminus-2 (default: terminus-2)
  --dataset DATASET  Dataset identifier (default: terminal-bench@2.0)
  --model MODEL      Model name for Harbor/LiteLLM (default: openai/gpt-5.2)
  -n, --n-concurrent Concurrent trials (default: 4)
  --threshold FLOAT  Routing threshold for the server (default: 0.6)
  --reasoning-effort  Reasoning effort for the model (default: medium)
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
    info  "Start the server first: python run_routellm_server.py --port ${PORT}"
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

# ---- Banner ---------------------------------------------------------------

WIDTH=60
printf "\n${BOLD}%s${NC}\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"
printf "${BOLD}  TerminalBench Run (Harbor)${NC}\n"
printf "${BOLD}%s${NC}\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"
printf "  %-16s %s\n" "Server" "${BASE_URL}"
printf "  %-16s %s\n" "Agent" "${AGENT}"
printf "  %-16s %s\n" "Dataset" "${DATASET}"
printf "  %-16s %s\n" "Model" "${MODEL}"
printf "  %-16s %s\n" "Threshold" "${THRESHOLD}"
printf "  %-16s %s\n" "Reasoning" "${REASONING_EFFORT}"
printf "  %-16s %s\n" "Concurrency" "${N_CONCURRENT}"
if [[ -n "$N_TASKS" ]]; then
    printf "  %-16s %s\n" "Tasks" "${N_TASKS}"
fi
if [[ -n "$TASK_ID" ]]; then
    printf "  %-16s %s\n" "Task" "${TASK_ID}"
fi
if [[ -n "$SESSION_ID" ]]; then
    printf "  %-16s %s\n" "Session ID" "${SESSION_ID}"
fi
if [[ "$SMOKE" == "true" ]]; then
    printf "  %-16s %s\n" "Mode" "Smoke test"
else
    printf "  %-16s %s\n" "Mode" "Full run"
fi
printf "${BOLD}%s${NC}\n\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"

# ---- Reset routing stats --------------------------------------------------

step "Resetting routing stats"
if curl -sf -X POST "${STATS_URL}/reset" >/dev/null 2>&1; then
    success "Stats counters reset"
else
    warn "Could not reset stats (endpoint may not be available)"
fi

# ---- Run Harbor -----------------------------------------------------------

step "Running: ${HARBOR_CMD[*]}"

export OPENAI_BASE_URL="${API_URL}"
export OPENAI_API_KEY="dummy"

HARBOR_EXIT=0
"${HARBOR_CMD[@]}" || HARBOR_EXIT=$?

# ---- Print routing stats --------------------------------------------------

step "Routing statistics"
STATS_JSON=$(curl -sf "${STATS_URL}" 2>/dev/null || true)

if [[ -n "$STATS_JSON" ]]; then
    # Parse with python for nice formatting (always available in our env)
    python3 -c "
import json, sys
d = json.loads(sys.argv[1])
total = d['total_requests']
if total == 0:
    print('  No requests recorded.')
    sys.exit(0)
tt = d['total_tokens']
s, w = d['strong'], d['weak']
print(f'  Total requests:  {total}')
print(f'  Total tokens:    {tt[\"total\"]:,}  (prompt: {tt[\"prompt\"]:,}, completion: {tt[\"completion\"]:,})')
if tt.get('reasoning', 0):
    print(f'    Reasoning:     {tt[\"reasoning\"]:,}  (subset of completion)')
if tt.get('cached', 0):
    print(f'    Cached:        {tt[\"cached\"]:,}  (subset of prompt)')
print()
print(f'  Strong model:    {s.get(\"model\", \"n/a\")}')
print(f'    Requests:      {s[\"request_count\"]}  ({s[\"request_pct\"]}%)')
print(f'    Input tokens:  {s[\"prompt_tokens\"]:,}')
print(f'    Output tokens: {s[\"completion_tokens\"]:,}')
print(f'    Total tokens:  {s[\"total_tokens\"]:,}  ({s[\"token_pct\"]}%)')
print()
print(f'  Weak model:      {w.get(\"model\", \"n/a\")}')
print(f'    Requests:      {w[\"request_count\"]}  ({w[\"request_pct\"]}%)')
print(f'    Input tokens:  {w[\"prompt_tokens\"]:,}')
print(f'    Output tokens: {w[\"completion_tokens\"]:,}')
print(f'    Total tokens:  {w[\"total_tokens\"]:,}  ({w[\"token_pct\"]}%)')
ro = d.get('routing_overhead')
if ro and ro.get('count', 0):
    print()
    print(f'  Routing overhead:')
    print(f'    Avg:           {ro[\"avg_ms\"]:.2f} ms  ({ro[\"count\"]} samples)')
    print(f'    Min / Max:     {ro[\"min_ms\"]:.2f} / {ro[\"max_ms\"]:.2f} ms')
    print(f'    Max at request #{ro[\"max_ms_request_number\"]} of {ro[\"count\"]}')
    print(f'    Total:         {ro[\"total_ms\"]:,.2f} ms')
# Cost estimation (GPT-5.2: \$1.75/1M input, \$14.00/1M output; weak: free preview)
STRONG_INPUT_PRICE = 1.75   # per 1M tokens
STRONG_OUTPUT_PRICE = 14.00  # per 1M tokens
STRONG_CACHED_PRICE = 0.175  # per 1M tokens (90% discount)
WEAK_INPUT_PRICE = 0.0
WEAK_OUTPUT_PRICE = 0.0
s_cached = s.get('cached_tokens', 0)
s_uncached_input = s['prompt_tokens'] - s_cached
s_input_cost = (s_uncached_input / 1e6) * STRONG_INPUT_PRICE + (s_cached / 1e6) * STRONG_CACHED_PRICE
s_output_cost = (s['completion_tokens'] / 1e6) * STRONG_OUTPUT_PRICE
s_total_cost = s_input_cost + s_output_cost
w_input_cost = (w['prompt_tokens'] / 1e6) * WEAK_INPUT_PRICE
w_output_cost = (w['completion_tokens'] / 1e6) * WEAK_OUTPUT_PRICE
w_total_cost = w_input_cost + w_output_cost
total_cost = s_total_cost + w_total_cost
print()
print(f'  Estimated cost (GPT-5.2: \$1.75/\$14.00 per 1M in/out, weak: free):')
print(f'    Strong input:  \${s_input_cost:,.2f}  ({s_uncached_input:,} uncached + {s_cached:,} cached)')
print(f'    Strong output: \${s_output_cost:,.2f}  ({s[\"completion_tokens\"]:,} tokens)')
print(f'    Strong total:  \${s_total_cost:,.2f}')
print(f'    Weak total:    \${w_total_cost:,.2f}  (free preview)')
print(f'    TOTAL COST:    \${total_cost:,.2f}')
" "$STATS_JSON"

    # Save raw stats JSON to tmp/router_runs/ for historical record
    RUNS_DIR="${SCRIPT_DIR}/tmp/router_runs"
    mkdir -p "$RUNS_DIR"
    TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
    STATS_FILE="${RUNS_DIR}/stats_${TIMESTAMP}.json"
    SMOKE_BOOL="$( [[ "${SMOKE}" == "true" ]] && echo 'true' || echo 'false' )"
    python3 -c "
import json, sys, os, platform, subprocess

d = json.loads(sys.argv[1])
smoke_val = sys.argv[2] == 'true'
task_id = sys.argv[3] or None
n_tasks = sys.argv[4] or None

# Git info
git_branch = ''
git_commit = ''
git_dirty = False
try:
    git_branch = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], stderr=subprocess.DEVNULL).decode().strip()
    git_commit = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], stderr=subprocess.DEVNULL).decode().strip()
    git_dirty = subprocess.call(['git', 'diff', '--quiet'], stderr=subprocess.DEVNULL) != 0
except Exception:
    pass

d['_meta'] = {
    'timestamp': '${TIMESTAMP}',
    'threshold': ${THRESHOLD},
    'dataset': '${DATASET}',
    'agent': '${AGENT}',
    'model': '${MODEL}',
    'n_concurrent': ${N_CONCURRENT},
    'reasoning_effort': '${REASONING_EFFORT}',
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

# Cost estimation
s = d.get('strong', {})
w = d.get('weak', {})
STRONG_INPUT_PRICE = 1.75    # per 1M tokens
STRONG_OUTPUT_PRICE = 14.00  # per 1M tokens
STRONG_CACHED_PRICE = 0.175  # per 1M tokens (90% discount)
WEAK_INPUT_PRICE = 0.0
WEAK_OUTPUT_PRICE = 0.0
s_cached = s.get('cached_tokens', 0)
s_uncached_input = s.get('prompt_tokens', 0) - s_cached
s_input_cost = (s_uncached_input / 1e6) * STRONG_INPUT_PRICE + (s_cached / 1e6) * STRONG_CACHED_PRICE
s_output_cost = (s.get('completion_tokens', 0) / 1e6) * STRONG_OUTPUT_PRICE
w_input_cost = (w.get('prompt_tokens', 0) / 1e6) * WEAK_INPUT_PRICE
w_output_cost = (w.get('completion_tokens', 0) / 1e6) * WEAK_OUTPUT_PRICE
d['cost_estimate'] = {
    'pricing': {
        'strong_input_per_1m': STRONG_INPUT_PRICE,
        'strong_output_per_1m': STRONG_OUTPUT_PRICE,
        'strong_cached_per_1m': STRONG_CACHED_PRICE,
        'weak_input_per_1m': WEAK_INPUT_PRICE,
        'weak_output_per_1m': WEAK_OUTPUT_PRICE,
        'note': 'GPT-5.2 pricing as of 2026-02; weak model free (preview)',
    },
    'strong_input_cost': round(s_input_cost, 4),
    'strong_output_cost': round(s_output_cost, 4),
    'strong_total_cost': round(s_input_cost + s_output_cost, 4),
    'weak_input_cost': round(w_input_cost, 4),
    'weak_output_cost': round(w_output_cost, 4),
    'weak_total_cost': round(w_input_cost + w_output_cost, 4),
    'total_cost': round(s_input_cost + s_output_cost + w_input_cost + w_output_cost, 4),
}
print(json.dumps(d, indent=2))
" "$STATS_JSON" "$SMOKE_BOOL" "${TASK_ID}" "${N_TASKS}" > "$STATS_FILE"
    success "Stats saved to ${STATS_FILE}"
else
    warn "Could not fetch routing stats"
fi

# ---- Done -----------------------------------------------------------------

echo ""
if [[ $HARBOR_EXIT -eq 0 ]]; then
    printf "${GREEN}${BOLD}  TerminalBench (Harbor) completed successfully.${NC}\n"
else
    printf "${RED}${BOLD}  TerminalBench (Harbor) exited with code ${HARBOR_EXIT}.${NC}\n"
fi
echo ""

exit $HARBOR_EXIT
