#!/bin/bash
set -e

# Change to the script's directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Default values
PORT=4000
HOST="127.0.0.1"
RL_LOG_DIR="./rl_data"
DEBUG=""
DEBUG_TRUNCATE=""
API_KEY=""
BASE_URL=""
MODEL=""

# Parse command line arguments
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
        --debug)
            DEBUG="--debug"
            shift
            ;;
        --debug-truncate)
            DEBUG_TRUNCATE="$2"
            shift 2
            ;;
        --debug-truncate=*)
            DEBUG_TRUNCATE="${1#*=}"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--host HOST] [--port PORT] [--rl-log-dir DIR] [--api-key KEY] [--base-url URL] [--model MODEL] [--debug] [--debug-truncate CHARS]"
            exit 1
            ;;
    esac
done

# Activate virtual environment if it exists
if [ -f ".venv/bin/activate" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
else
    echo "Warning: Virtual environment not found at .venv/bin/activate"
    echo "Continuing without virtual environment activation..."
fi

echo "Starting AdaptiveLLMProxy server (OpenCode) on ${HOST}:${PORT}..."
echo "RL logging enabled, traces will be saved to: ${RL_LOG_DIR}"
if [ -n "$DEBUG" ]; then
    echo "Debug mode enabled - request/response will be printed to terminal"
fi
if [ -n "$BASE_URL" ]; then
    echo "Backend URL: ${BASE_URL}"
fi
if [ -n "$MODEL" ]; then
    echo "Model: ${MODEL}"
fi

# Build command with optional arguments
CMD="adaptive-llm-proxy-opencode --host $HOST --port $PORT --rl-log-dir $RL_LOG_DIR"
if [ -n "$API_KEY" ]; then
    CMD="$CMD --api-key $API_KEY"
fi
if [ -n "$BASE_URL" ]; then
    CMD="$CMD --base-url $BASE_URL"
fi
if [ -n "$MODEL" ]; then
    CMD="$CMD --model $MODEL"
fi
if [ -n "$DEBUG" ]; then
    CMD="$CMD --debug"
fi
if [ -n "$DEBUG_TRUNCATE" ]; then
    CMD="$CMD --debug-truncate $DEBUG_TRUNCATE"
fi

$CMD
