#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_swe_bench_harbor.sh - Run SWE-bench Verified via Harbor against a
#                           nemo-switchyard proxy (or RouteLLM router) server
#
# Same pattern as run_terminal_bench_harbor.sh: start the server in one
# terminal, then run this script to execute a subset or full SWE-bench run
# with OPENAI_BASE_URL pointing at the server.
#
# Prerequisites:
#   1. The proxy/router server must be running (e.g. nemo-switchyard-openai
#      or python run_routellm_server.py)
#   2. Harbor installed (pip install -e ".[dev]" or uv tool install harbor)
#   3. Docker running
#
# Usage:
#   # Smoke test (3 tasks, ~10–30 min depending on instances)
#   ./run_swe_bench_harbor.sh --smoke
#
#   # Subset of tasks (e.g. 10 tasks)
#   ./run_swe_bench_harbor.sh --n-tasks 10
#
#   # Specific task (glob pattern supported by Harbor)
#   ./run_swe_bench_harbor.sh --task-name "django__django-15098"
#
#   # Full run (500 tasks, long-running)
#   ./run_swe_bench_harbor.sh
#
#   # Custom port
#   ./run_swe_bench_harbor.sh --port 4004
# ---------------------------------------------------------------------------
set -euo pipefail

# ---- Resolve repo root and venv ------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
if [[ -d "${SCRIPT_DIR}/.venv/bin" ]]; then
    VENV_BIN="${SCRIPT_DIR}/.venv/bin"
else
    VENV_BIN=""
fi
if [[ -n "$VENV_BIN" ]]; then
    export PATH="${VENV_BIN}:${PATH}"
fi
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

# ---- Defaults ------------------------------------------------------------

PORT=4000
DATASET="swebench-verified@1.0"
AGENT=""
AGENT_IMPORT_PATH="benchmark.custom_agent:CustomMiniSweAgent"
MODEL="openai/gpt-4o"
TASK_NAME=""
SMOKE=false
N_CONCURRENT=4
N_TASKS=""
EXPORT_TRACES=false
AGENT_TIMEOUT_MULTIPLIER=""
REGISTRY_PATH="${SCRIPT_DIR}/registry.json"
JOBS_DIR="${SCRIPT_DIR}/jobs"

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
        --dataset)
            DATASET="$2"; shift 2 ;;
        --agent|-a)
            AGENT="$2"; shift 2 ;;
        --model)
            MODEL="$2"; shift 2 ;;
        --task-name)
            TASK_NAME="$2"; shift 2 ;;
        -n|--n-concurrent)
            N_CONCURRENT="$2"; shift 2 ;;
        --n-tasks)
            N_TASKS="$2"; shift 2 ;;
        --registry-path)
            REGISTRY_PATH="$2"; shift 2 ;;
        --jobs-dir)
            JOBS_DIR="$2"; shift 2 ;;
        --export-traces)
            EXPORT_TRACES=true; shift ;;
        --agent-timeout-multiplier)
            AGENT_TIMEOUT_MULTIPLIER="$2"; shift 2 ;;
        -h|--help)
            cat <<'HELP'
Usage: ./run_swe_bench_harbor.sh [OPTIONS]

Run SWE-bench Verified via Harbor against a running nemo-switchyard proxy
or RouteLLM router server.

Options:
  --smoke            Run smoke test only (3 tasks)
  --agent, -a AGENT  Built-in Harbor agent (e.g. swe-agent, openhands, mini-swe-agent)
                     If omitted, uses the custom MiniSweAgent with env var forwarding
  --n-tasks N        Run at most N tasks (subset)
  --task-name NAME   Run a specific task (glob pattern supported)
  --port PORT        Server port (default: 4000)
  --dataset DATASET  Harbor dataset (default: swebench-verified@1.0)
  --model MODEL      Model name for Harbor (default: openai/gpt-4o)
  -n, --n-concurrent Concurrent trials (default: 4)
  --registry-path P  Path to Harbor registry (default: benchmark/registry.json)
  --jobs-dir D       Harbor job output directory (default: ./jobs)
  --export-traces    Export ATIF traces after job completes
  --agent-timeout-multiplier M  Multiply agent timeout (default: Harbor's default)
  -h, --help         Show this help message

Examples:
  ./run_swe_bench_harbor.sh --smoke              # Quick smoke test (3 tasks)
  ./run_swe_bench_harbor.sh --n-tasks 10          # Run 10 tasks
  ./run_swe_bench_harbor.sh --task-name django__django-15098
  ./run_swe_bench_harbor.sh --port 4004           # Non-default port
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

# ---- Pre-flight checks ----------------------------------------------------

step "Pre-flight checks"

if ! command -v harbor &>/dev/null; then
    error "Harbor CLI not found."
    info  "Install with: uv tool install harbor"
    exit 1
fi
success "Harbor CLI found: $(command -v harbor)"

if ! command -v docker &>/dev/null; then
    error "Docker not found."
    exit 1
fi
if ! docker info &>/dev/null 2>&1; then
    error "Docker daemon not running. Start Docker and try again."
    exit 1
fi
success "Docker is running"

# /health is V1-only. V2 (nemo-switchyard-v2 passthrough) doesn't expose it and
# returns 404. Treat 200 and 404 as "server reachable"; anything else (or curl
# failure — connection refused) is fatal.
HEALTH_CODE=$(curl -s -o /dev/null -w "%{http_code}" "${BASE_URL}/health" 2>/dev/null || echo "000")
case "$HEALTH_CODE" in
    200)
        success "Server healthy at ${BASE_URL} (V1 /health responded)" ;;
    404)
        success "Server reachable at ${BASE_URL} (V2 passthrough — /health unsupported)" ;;
    *)
        error "Server not reachable at ${BASE_URL} (status=${HEALTH_CODE})"
        info  "V1: nemo-switchyard passthrough --port ${PORT} ..."
        info  "V2: nemo-switchyard-v2 passthrough --port ${PORT} --base-url ... --api-key ..."
        exit 1 ;;
esac

# Harbor's mini-swe-agent inspects the HOST's OPENAI_API_KEY before launching
# (harbor/agents/installed/mini_swe_agent.py:413). When the proxy on PORT is
# doing the real upstream auth itself, a placeholder on the host is enough.
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    warn "OPENAI_API_KEY not set — defaulting to 'dummy' for Harbor preflight"
    export OPENAI_API_KEY=dummy
fi

# ---- Apply smoke default --------------------------------------------------

if [[ "$SMOKE" == "true" && -z "$N_TASKS" ]]; then
    N_TASKS=3
fi

# ---- Build Harbor command -------------------------------------------------

HARBOR_CMD=(
    harbor run
    --dataset "$DATASET"
    --model "$MODEL"
    --n-concurrent "$N_CONCURRENT"
    --registry-path "$REGISTRY_PATH"
    --jobs-dir "$JOBS_DIR"
)

if [[ -n "$AGENT" ]]; then
    HARBOR_CMD+=(--agent "$AGENT")
    # Prevent "CONDA_DEFAULT_ENV: unbound variable" crash in swe-agent
    # containers that source testbed-conda.sh under set -u.
    HARBOR_CMD+=(--ae "CONDA_DEFAULT_ENV=")
else
    HARBOR_CMD+=(--agent-import-path "$AGENT_IMPORT_PATH")
fi

# Ensure agent containers route through nemo-switchyard.
# mini-swe-agent reads OPENAI_API_BASE (not OPENAI_BASE_URL),
# so forward both variants.
HARBOR_CMD+=(--ae "OPENAI_API_BASE=${API_URL}")
HARBOR_CMD+=(--ae "OPENAI_BASE_URL=${API_URL}")

if [[ -n "$TASK_NAME" ]]; then
    HARBOR_CMD+=(--task-name "$TASK_NAME")
fi

if [[ -n "$N_TASKS" ]]; then
    HARBOR_CMD+=(--n-tasks "$N_TASKS")
fi

if [[ "$EXPORT_TRACES" == "true" ]]; then
    HARBOR_CMD+=(--export-traces)
fi

if [[ -n "$AGENT_TIMEOUT_MULTIPLIER" ]]; then
    HARBOR_CMD+=(--agent-timeout-multiplier "$AGENT_TIMEOUT_MULTIPLIER")
fi

# ---- Banner ---------------------------------------------------------------

WIDTH=60
printf "\n${BOLD}%s${NC}\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"
printf "${BOLD}  SWE-bench Verified Run (Harbor)${NC}\n"
printf "${BOLD}%s${NC}\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"
printf "  %-16s %s\n" "Server" "${BASE_URL}"
if [[ -n "$AGENT" ]]; then
    printf "  %-16s %s\n" "Agent" "${AGENT}"
else
    printf "  %-16s %s\n" "Agent" "${AGENT_IMPORT_PATH}"
fi
printf "  %-16s %s\n" "Dataset" "${DATASET}"
printf "  %-16s %s\n" "Model" "${MODEL}"
printf "  %-16s %s\n" "Concurrency" "${N_CONCURRENT}"
if [[ -n "$N_TASKS" ]]; then
    printf "  %-16s %s\n" "N tasks" "${N_TASKS}"
fi
if [[ -n "$TASK_NAME" ]]; then
    printf "  %-16s %s\n" "Task name" "${TASK_NAME}"
fi
if [[ "$SMOKE" == "true" ]]; then
    printf "  %-16s %s\n" "Mode" "Smoke test"
else
    printf "  %-16s %s\n" "Mode" "Full run"
fi
printf "${BOLD}%s${NC}\n\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"

# ---- Reset routing stats (optional) ---------------------------------------

step "Resetting routing stats (if available)"
if curl -sf -X POST "${STATS_URL}/reset" >/dev/null 2>&1; then
    success "Stats counters reset"
else
    warn "Could not reset stats (endpoint may not be available; not a router)"
fi

# ---- Run Harbor -----------------------------------------------------------

step "Running: ${HARBOR_CMD[*]}"

export OPENAI_BASE_URL="${API_URL}"
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    export OPENAI_API_KEY="dummy"
fi

HARBOR_EXIT=0
"${HARBOR_CMD[@]}" || HARBOR_EXIT=$?

# ---- Print routing stats (optional) ----------------------------------------

step "Routing statistics (if available)"
STATS_JSON=$(curl -sf "${STATS_URL}" 2>/dev/null || true)

if [[ -n "$STATS_JSON" ]]; then
    python3 -c "
import json, sys
d = json.loads(sys.argv[1])
total = d.get('total_requests', 0)
if total == 0:
    print('  No requests recorded.')
    sys.exit(0)
tt = d.get('total_tokens', {})
s, w = d.get('strong', {}), d.get('weak', {})
print(f'  Total requests:  {total}')
print(f'  Total tokens:    {tt.get(\"total\", 0):,}')
if s:
    print(f'  Strong model:    {s.get(\"request_count\", 0)} requests')
if w:
    print(f'  Weak model:      {w.get(\"request_count\", 0)} requests')
" "$STATS_JSON"
else
    warn "Could not fetch routing stats (not a router or endpoint missing)"
fi

# ---- Done -----------------------------------------------------------------

echo ""
if [[ $HARBOR_EXIT -eq 0 ]]; then
    printf "${GREEN}${BOLD}  SWE-bench (Harbor) completed successfully.${NC}\n"
else
    printf "${RED}${BOLD}  SWE-bench (Harbor) exited with code ${HARBOR_EXIT}.${NC}\n"
fi
echo ""

exit $HARBOR_EXIT
