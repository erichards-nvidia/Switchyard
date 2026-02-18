#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_terminal_bench.sh — Run TerminalBench against a RouteLLM router server
#
# Prerequisites:
#   1. The router server must be running (python run_routellm_server.py)
#   2. terminal-bench CLI installed (uv tool install terminal-bench)
#   3. Docker running (tb tasks execute in containers)
#
# Usage:
#   # Smoke test (single task, ~2 min)
#   ./run_terminal_bench.sh --smoke
#
#   # Full run (~2-6 hours)
#   ./run_terminal_bench.sh
#
#   # Specific task
#   ./run_terminal_bench.sh --task-id my-task
#
#   # Custom port (if server is not on 4000)
#   ./run_terminal_bench.sh --port 4001
#
# See docs/terminal_bench_testing.md for the full workflow.
# ---------------------------------------------------------------------------
set -euo pipefail

# ---- Defaults ------------------------------------------------------------

PORT=4000
AGENT="terminus-2"
DATASET="terminal-bench-core==0.1.1"
MODEL="openai/gpt-4o"
TASK_ID=""
SMOKE=false
THRESHOLD=0.5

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
        --threshold)
            THRESHOLD="$2"; shift 2 ;;
        -h|--help)
            cat <<'HELP'
Usage: ./run_terminal_bench.sh [OPTIONS]

Run TerminalBench against a running RouteLLM router server.

Options:
  --smoke            Run smoke test only (hello-world task, ~2 min)
  --task-id ID       Run a specific task instead of the full suite
  --port PORT        Router server port (default: 4000)
  --agent AGENT      Agent name: terminus, terminus-2 (default: terminus-2)
  --dataset DATASET  Dataset identifier (default: terminal-bench-core==0.1.1)
  --model MODEL      Model name for tb (cosmetic, router overrides it)
  --threshold FLOAT  Routing threshold for the server (default: 0.5)
  -h, --help         Show this help message

Examples:
  ./run_terminal_bench.sh --smoke              # Quick smoke test
  ./run_terminal_bench.sh                      # Full run
  ./run_terminal_bench.sh --task-id my-task    # Single task
  ./run_terminal_bench.sh --port 4001          # Non-default port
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

# tb CLI
if ! command -v tb &>/dev/null; then
    error "terminal-bench CLI (tb) not found."
    info  "Install with: uv tool install terminal-bench"
    exit 1
fi
success "tb CLI found: $(command -v tb)"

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

# ---- Build tb command -----------------------------------------------------

# Apply smoke test shortcut
if [[ "$SMOKE" == "true" && -z "$TASK_ID" ]]; then
    TASK_ID="hello-world"
fi

TB_CMD=(
    tb run
    --dataset "$DATASET"
    --agent "$AGENT"
    --model "$MODEL"
)

if [[ -n "$TASK_ID" ]]; then
    TB_CMD+=(--task-id "$TASK_ID")
fi

# ---- Banner ---------------------------------------------------------------

WIDTH=60
printf "\n${BOLD}%s${NC}\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"
printf "${BOLD}  TerminalBench Run${NC}\n"
printf "${BOLD}%s${NC}\n" "$(printf '=%.0s' $(seq 1 $WIDTH))"
printf "  %-16s %s\n" "Server" "${BASE_URL}"
printf "  %-16s %s\n" "Agent" "${AGENT}"
printf "  %-16s %s\n" "Dataset" "${DATASET}"
printf "  %-16s %s\n" "Model" "${MODEL}"
printf "  %-16s %s\n" "Threshold" "${THRESHOLD}"
if [[ -n "$TASK_ID" ]]; then
    printf "  %-16s %s\n" "Task ID" "${TASK_ID}"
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

# ---- Run tb ---------------------------------------------------------------

step "Running: ${TB_CMD[*]}"

export OPENAI_BASE_URL="${API_URL}"
export OPENAI_API_KEY="dummy"

TB_EXIT=0
"${TB_CMD[@]}" || TB_EXIT=$?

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
print(f'    Tokens:        {s[\"total_tokens\"]:,}  ({s[\"token_pct\"]}%)')
print()
print(f'  Weak model:      {w.get(\"model\", \"n/a\")}')
print(f'    Requests:      {w[\"request_count\"]}  ({w[\"request_pct\"]}%)')
print(f'    Tokens:        {w[\"total_tokens\"]:,}  ({w[\"token_pct\"]}%)')
" "$STATS_JSON"
else
    warn "Could not fetch routing stats"
fi

# ---- Done -----------------------------------------------------------------

echo ""
if [[ $TB_EXIT -eq 0 ]]; then
    printf "${GREEN}${BOLD}  TerminalBench completed successfully.${NC}\n"
else
    printf "${RED}${BOLD}  TerminalBench exited with code ${TB_EXIT}.${NC}\n"
fi
echo ""

exit $TB_EXIT
