#!/bin/bash
set -e

# Change to the script's directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Default values
PORT=4000
HOST="127.0.0.1"
RL_LOG_DIR="./rl_data"
ENABLE_RL_LOGGING=""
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
        --enable-rl-logging)
            ENABLE_RL_LOGGING="--enable-rl-logging"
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
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--host HOST] [--port PORT] [--api-key KEY] [--base-url URL] [--model MODEL] [--enable-rl-logging] [--rl-log-dir DIR]"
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

echo "Starting Nemo Switchyard server (Anthropic format) on ${HOST}:${PORT}..."

# Set environment variables for LiteLLM backend configuration
# These are used by NemoSwitchyardLiteLLMStrategy
if [ -n "$API_KEY" ]; then
    export OPENAI_API_KEY="$API_KEY"
    echo "Backend API key: [configured]"
fi
if [ -n "$BASE_URL" ]; then
    export OPENAI_API_BASE="$BASE_URL"
    echo "Backend URL: ${BASE_URL}"
fi
if [ -n "$MODEL" ]; then
    export TARGET_MODEL="$MODEL"
    echo "Target model: ${MODEL}"
fi

if [ -n "$ENABLE_RL_LOGGING" ]; then
    echo "RL logging enabled, traces will be saved to: ${RL_LOG_DIR}"
fi

# Build command with optional arguments
CMD="nemo-switchyard-anthropic --host $HOST --port $PORT"
if [ -n "$ENABLE_RL_LOGGING" ]; then
    CMD="$CMD --enable-rl-logging --rl-log-dir $RL_LOG_DIR"
fi

$CMD
