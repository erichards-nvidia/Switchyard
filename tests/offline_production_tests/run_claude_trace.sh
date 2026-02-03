#!/bin/bash
set -e

# ==============================================================================
# run_claude_trace.sh - Automated Claude Code trace collection (Integration Test)
#
# Location: tests/offline_production_tests/run_claude_trace.sh
#
# This script automates the 3-step process for running Claude Code CLI with
# the Nemo Switchyard proxy for trace collection on clusters (non-interactive).
#
# Steps automated:
# 1. Start the Anthropic proxy with NVIDIA backend configuration
# 2. Set environment variables for Claude CLI
# 3. Run Claude CLI in non-interactive mode and collect traces
#
# Usage (from repo root):
#   ./tests/offline_production_tests/run_claude_trace.sh --api-key "sk-xxx" --prompt "Your prompt"
#   ./tests/offline_production_tests/run_claude_trace.sh --api-key "sk-xxx" --prompt-file prompts.txt
#   echo "prompt" | ./tests/offline_production_tests/run_claude_trace.sh --api-key "sk-xxx" --stdin
#
# Traces are saved to: tmp/claude_traces/
#
# ==============================================================================

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Change to the script's directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Repository root is two levels up from tests/offline_production_tests/
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Default values
PORT=8080
HOST="127.0.0.1"
RL_LOG_DIR="${REPO_ROOT}/tmp/claude_traces"
API_KEY=""
BASE_URL="https://inference-api.nvidia.com/v1"
MODEL="nvidia/openai/gpt-oss-120b"
TIMEOUT=120
MAX_TURNS=10
PROMPT=""
PROMPT_FILE=""
USE_STDIN=""
WORKING_DIR=""

# Track proxy process for cleanup
PROXY_PID=""

# ==============================================================================
# Cleanup function - called on exit/interrupt
# ==============================================================================
cleanup() {
    if [ -n "$PROXY_PID" ]; then
        echo -e "\n${YELLOW}[Cleanup] Stopping proxy server (PID: $PROXY_PID)...${NC}"
        kill "$PROXY_PID" 2>/dev/null || true
        wait "$PROXY_PID" 2>/dev/null || true
        echo -e "${GREEN}[Cleanup] Proxy stopped.${NC}"
    fi
}

# Set up trap for cleanup on exit, interrupt, or termination
trap cleanup EXIT INT TERM

# ==============================================================================
# Health check - wait for proxy to be ready
# ==============================================================================
wait_for_proxy() {
    local port=$1
    local timeout=$2
    local start_time=$(date +%s)
    
    echo -e "${BLUE}[Health] Waiting for proxy to be ready on port $port...${NC}"
    
    while true; do
        local current_time=$(date +%s)
        local elapsed=$((current_time - start_time))
        
        if [ $elapsed -ge $timeout ]; then
            echo -e "${RED}[Health] Timeout waiting for proxy to start (${timeout}s)${NC}"
            return 1
        fi
        
        # Try to connect to the port
        if nc -z 127.0.0.1 "$port" 2>/dev/null; then
            echo -e "${GREEN}[Health] Proxy is ready!${NC}"
            return 0
        fi
        
        sleep 0.5
    done
}

# ==============================================================================
# Print usage
# ==============================================================================
print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Automated Claude Code trace collection with Nemo Switchyard proxy."
    echo ""
    echo "Required:"
    echo "  --api-key KEY         API key for the backend LLM provider"
    echo ""
    echo "Prompt (one required):"
    echo "  --prompt TEXT         Prompt text to send to Claude"
    echo "  --prompt-file FILE    Read prompt from file"
    echo "  --stdin               Read prompt from stdin"
    echo ""
    echo "Optional:"
    echo "  --base-url URL        Backend API URL (default: https://inference-api.nvidia.com/v1)"
    echo "  --model MODEL         Target model (default: nvidia/openai/gpt-oss-120b)"
    echo "  --port PORT           Proxy port (default: 8080)"
    echo "  --host HOST           Proxy host (default: 127.0.0.1)"
    echo "  --rl-log-dir DIR      Directory for RL traces (default: ./rl_data)"
    echo "  --timeout SECONDS     Request timeout (default: 120)"
    echo "  --max-turns N         Max agentic turns (default: 10)"
    echo "  --working-dir DIR     Working directory for Claude (default: current directory)"
    echo "  --help                Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --api-key 'sk-xxx' --prompt 'Explain binary search'"
    echo "  $0 --api-key 'sk-xxx' --prompt-file ./task.txt --max-turns 5"
    echo "  echo 'Hello' | $0 --api-key 'sk-xxx' --stdin"
    echo ""
    echo "Traces are saved to: \${REPO_ROOT}/tmp/claude_traces/"
}

# ==============================================================================
# Parse command line arguments
# ==============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --port)
            PORT="$2"
            shift 2
            ;;
        --port=*)
            PORT="${1#*=}"
            shift
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --host=*)
            HOST="${1#*=}"
            shift
            ;;
        --rl-log-dir)
            RL_LOG_DIR="$2"
            shift 2
            ;;
        --rl-log-dir=*)
            RL_LOG_DIR="${1#*=}"
            shift
            ;;
        --api-key)
            API_KEY="$2"
            shift 2
            ;;
        --api-key=*)
            API_KEY="${1#*=}"
            shift
            ;;
        --base-url)
            BASE_URL="$2"
            shift 2
            ;;
        --base-url=*)
            BASE_URL="${1#*=}"
            shift
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --model=*)
            MODEL="${1#*=}"
            shift
            ;;
        --timeout)
            TIMEOUT="$2"
            shift 2
            ;;
        --timeout=*)
            TIMEOUT="${1#*=}"
            shift
            ;;
        --max-turns)
            MAX_TURNS="$2"
            shift 2
            ;;
        --max-turns=*)
            MAX_TURNS="${1#*=}"
            shift
            ;;
        --prompt)
            PROMPT="$2"
            shift 2
            ;;
        --prompt=*)
            PROMPT="${1#*=}"
            shift
            ;;
        --prompt-file)
            PROMPT_FILE="$2"
            shift 2
            ;;
        --prompt-file=*)
            PROMPT_FILE="${1#*=}"
            shift
            ;;
        --stdin)
            USE_STDIN="true"
            shift
            ;;
        --working-dir)
            WORKING_DIR="$2"
            shift 2
            ;;
        --working-dir=*)
            WORKING_DIR="${1#*=}"
            shift
            ;;
        --help)
            print_usage
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            print_usage
            exit 1
            ;;
    esac
done

# ==============================================================================
# Validate arguments
# ==============================================================================
if [ -z "$API_KEY" ]; then
    echo -e "${RED}Error: --api-key is required${NC}"
    print_usage
    exit 1
fi

# Determine prompt source
if [ -n "$USE_STDIN" ]; then
    echo -e "${BLUE}[Input] Reading prompt from stdin...${NC}"
    PROMPT=$(cat)
elif [ -n "$PROMPT_FILE" ]; then
    if [ ! -f "$PROMPT_FILE" ]; then
        echo -e "${RED}Error: Prompt file not found: $PROMPT_FILE${NC}"
        exit 1
    fi
    echo -e "${BLUE}[Input] Reading prompt from file: $PROMPT_FILE${NC}"
    PROMPT=$(cat "$PROMPT_FILE")
elif [ -z "$PROMPT" ]; then
    echo -e "${RED}Error: No prompt provided. Use --prompt, --prompt-file, or --stdin${NC}"
    print_usage
    exit 1
fi

if [ -z "$PROMPT" ]; then
    echo -e "${RED}Error: Prompt is empty${NC}"
    exit 1
fi

# ==============================================================================
# Activate virtual environment
# ==============================================================================
if [ -f "${REPO_ROOT}/.venv/bin/activate" ]; then
    echo -e "${BLUE}[Setup] Activating virtual environment...${NC}"
    source "${REPO_ROOT}/.venv/bin/activate"
else
    echo -e "${YELLOW}[Setup] Warning: Virtual environment not found at ${REPO_ROOT}/.venv/bin/activate${NC}"
    echo -e "${YELLOW}[Setup] Continuing without virtual environment activation...${NC}"
fi

# ==============================================================================
# Step 1: Start the Anthropic proxy
# ==============================================================================
echo ""
echo -e "${GREEN}=== Step 1: Starting Anthropic Proxy ===${NC}"
echo -e "${BLUE}[Proxy] Host: ${HOST}:${PORT}${NC}"
echo -e "${BLUE}[Proxy] Backend URL: ${BASE_URL}${NC}"
echo -e "${BLUE}[Proxy] Model: ${MODEL}${NC}"
echo -e "${BLUE}[Proxy] RL Log Dir: ${RL_LOG_DIR}${NC}"

# Create RL log directory if it doesn't exist
mkdir -p "$RL_LOG_DIR"

# Start proxy in background
"${REPO_ROOT}/run_switchyard_anthropic.sh" \
    --host "$HOST" \
    --port "$PORT" \
    --api-key "$API_KEY" \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --enable-rl-logging \
    --rl-log-dir "$RL_LOG_DIR" \
    > /dev/null 2>&1 &

PROXY_PID=$!
echo -e "${BLUE}[Proxy] Started with PID: $PROXY_PID${NC}"

# Wait for proxy to be healthy
if ! wait_for_proxy "$PORT" 30; then
    echo -e "${RED}[Error] Failed to start proxy server${NC}"
    exit 1
fi

# ==============================================================================
# Step 2: Set environment variables for Claude CLI
# ==============================================================================
echo ""
echo -e "${GREEN}=== Step 2: Configuring Claude CLI ===${NC}"

export ANTHROPIC_BASE_URL="http://${HOST}:${PORT}"
export ANTHROPIC_API_KEY="$API_KEY"
export ANTHROPIC_MODEL="$MODEL"

echo -e "${BLUE}[Config] ANTHROPIC_BASE_URL=${ANTHROPIC_BASE_URL}${NC}"
echo -e "${BLUE}[Config] ANTHROPIC_API_KEY=[configured]${NC}"
echo -e "${BLUE}[Config] ANTHROPIC_MODEL=${ANTHROPIC_MODEL}${NC}"

# ==============================================================================
# Step 3: Run Claude CLI in non-interactive mode
# ==============================================================================
echo ""
echo -e "${GREEN}=== Step 3: Running Claude CLI ===${NC}"

# Build Claude command
CLAUDE_CMD="claude -p"

# Add working directory if specified
if [ -n "$WORKING_DIR" ]; then
    echo -e "${BLUE}[Claude] Working directory: ${WORKING_DIR}${NC}"
    cd "$WORKING_DIR"
fi

# Show prompt preview
PROMPT_PREVIEW="${PROMPT:0:100}"
if [ ${#PROMPT} -gt 100 ]; then
    PROMPT_PREVIEW="${PROMPT_PREVIEW}..."
fi
echo -e "${BLUE}[Claude] Prompt: ${PROMPT_PREVIEW}${NC}"
echo -e "${BLUE}[Claude] Max turns: ${MAX_TURNS}${NC}"
echo -e "${BLUE}[Claude] Timeout: ${TIMEOUT}s${NC}"
echo ""

# Run Claude with non-interactive flags
# --dangerously-skip-permissions: Skip all permission prompts (required for automation)
# --output-format json: Structured output for parsing
# --max-turns: Limit agentic turns to prevent runaway
set +e  # Don't exit on error, we want to capture the result

timeout "$TIMEOUT" claude -p "$PROMPT" \
    --dangerously-skip-permissions \
    --output-format json \
    --max-turns "$MAX_TURNS"

CLAUDE_EXIT_CODE=$?
set -e

echo ""
if [ $CLAUDE_EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}[Result] Claude completed successfully${NC}"
elif [ $CLAUDE_EXIT_CODE -eq 124 ]; then
    echo -e "${YELLOW}[Result] Claude timed out after ${TIMEOUT}s${NC}"
else
    echo -e "${YELLOW}[Result] Claude exited with code: ${CLAUDE_EXIT_CODE}${NC}"
fi

# ==============================================================================
# Report trace files
# ==============================================================================
echo ""
echo -e "${GREEN}=== Trace Collection Summary ===${NC}"
TRACE_COUNT=$(find "$RL_LOG_DIR" -name "*.json" -o -name "*.jsonl" 2>/dev/null | wc -l | tr -d ' ')
echo -e "${BLUE}[Traces] Directory: ${RL_LOG_DIR}${NC}"
echo -e "${BLUE}[Traces] Files found: ${TRACE_COUNT}${NC}"

if [ "$TRACE_COUNT" -gt 0 ]; then
    echo -e "${BLUE}[Traces] Recent files:${NC}"
    find "$RL_LOG_DIR" -name "*.json" -o -name "*.jsonl" 2>/dev/null | head -5 | while read f; do
        echo -e "         - $f"
    done
fi

echo ""
echo -e "${GREEN}=== Done ===${NC}"

# Cleanup happens automatically via trap
exit $CLAUDE_EXIT_CODE

