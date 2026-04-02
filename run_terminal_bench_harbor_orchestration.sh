#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_terminal_bench_harbor_orchestration.sh - TerminalBench 2.0 via Harbor
#   against the OpenAI Agents *orchestrator* proxy (not RouteLLM).
#
# Prerequisites:
#   1. Orchestrator server running: python run_orchestrator_server.py
#   2. Harbor installed (uv tool install harbor)
#   3. Docker running
#
# Usage:
#   ./run_terminal_bench_harbor_orchestration.sh --smoke
#   ./run_terminal_bench_harbor_orchestration.sh
#   ./run_terminal_bench_harbor_orchestration.sh --port 4001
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
        --reasoning-effort)
            REASONING_EFFORT="$2"; shift 2 ;;
        --n-tasks)
            N_TASKS="$2"; shift 2 ;;
        --session-id)
            SESSION_ID="$2"; shift 2 ;;
        -h|--help)
            cat <<'HELP'
Usage: ./run_terminal_bench_harbor_orchestration.sh [OPTIONS]

Run TerminalBench 2.0 via Harbor against a running *orchestrator* server
(python run_orchestrator_server.py). This script does not use RouteLLM and
does not collect /v1/routing/stats (orchestrator mode has no strong/weak
router counters).

Options:
  --smoke            Run smoke test only (hello-world dataset, ~2 min)
  --task-id ID       Run a specific task instead of the full suite
  --port PORT        Orchestrator server port (default: 4000)
  --agent AGENT      Agent name: terminus, terminus-2 (default: terminus-2)
  --dataset DATASET  Dataset identifier (default: terminal-bench@2.0)
  --model MODEL      Model name for Harbor (default: openai/gpt-5.2)
  -n, --n-concurrent Concurrent trials (default: 4)
  --reasoning-effort Reasoning effort for the agent (default: medium)
  --n-tasks N        Run at most N tasks
  --session-id ID    Optional session id (passed to Harbor as ak)
  -h, --help         Show this help message

Examples:
  ./run_terminal_bench_harbor_orchestration.sh --smoke
  ./run_terminal_bench_harbor_orchestration.sh --port 4001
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

# ---- Pre-flight checks ---------------------------------------------------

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

if ! curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
    error "Orchestrator server not reachable at ${BASE_URL}/health"
    info  "Start the server first: python run_orchestrator_server.py --port ${PORT}"
    exit 1
fi
success "Orchestrator server healthy at ${BASE_URL}"

# ---- Build Harbor command -------------------------------------------------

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
printf "${BOLD}  TerminalBench Run (Harbor, Orchestrator)${NC}\n"
printf "${BOLD}%s${NC}\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"
printf "  %-16s %s\n" "Server" "${BASE_URL}"
printf "  %-16s %s\n" "Agent" "${AGENT}"
printf "  %-16s %s\n" "Dataset" "${DATASET}"
printf "  %-16s %s\n" "Model" "${MODEL}"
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

# ---- Run Harbor -----------------------------------------------------------

step "Running: ${HARBOR_CMD[*]}"

export OPENAI_BASE_URL="${API_URL}"
export OPENAI_API_KEY="dummy"

HARBOR_EXIT=0
"${HARBOR_CMD[@]}" || HARBOR_EXIT=$?

# ---- Post-run --------------------------------------------------------------

step "Orchestrator mode"
info "No RouteLLM routing statistics (orchestrator does not expose /v1/routing/stats)."
info "See tmp/logs/ if you run the server with logging, and Harbor output above."

echo ""
if [[ $HARBOR_EXIT -eq 0 ]]; then
    printf "${GREEN}${BOLD}  TerminalBench (Harbor, orchestrator) completed successfully.${NC}\n"
else
    printf "${RED}${BOLD}  TerminalBench (Harbor, orchestrator) exited with code ${HARBOR_EXIT}.${NC}\n"
fi
echo ""

exit $HARBOR_EXIT
