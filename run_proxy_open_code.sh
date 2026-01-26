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
        --debug)
            DEBUG="--debug"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--host HOST] [--port PORT] [--rl-log-dir DIR] [--debug]"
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
adaptive-llm-proxy-opencode --host "$HOST" --port "$PORT" --rl-log-dir "$RL_LOG_DIR" $DEBUG
