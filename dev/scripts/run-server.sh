#!/bin/bash
# Run Nemo Switchyard V2 development server

set -e

USAGE="Usage: $0 [recipe] [options]

Run the Nemo Switchyard V2 development server.

Recipes:
  passthrough       Single backend passthrough (default)
  random_routing    Random routing between two models
  routellm          RouteLLM intelligent routing

Options:
  --port PORT       Server port (default: 4000)
  --host HOST       Server host (default: 127.0.0.1)
  --reload          Enable auto-reload on code changes
  --debug           Enable debug logging

Examples:
  $0                              # Passthrough on localhost:4000
  $0 random_routing               # Random routing
  $0 passthrough --port 5000      # Custom port
  $0 routellm --reload            # With auto-reload
"

if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    echo "$USAGE"
    exit 0
fi

RECIPE="${1:-passthrough}"
PORT="${PORT:-4000}"
HOST="${HOST:-127.0.0.1}"
RELOAD=""
DEBUG=""

shift || true

while [[ $# -gt 0 ]]; do
    case $1 in
        --port)
            PORT="$2"
            shift 2
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --reload)
            RELOAD="--reload"
            shift
            ;;
        --debug)
            DEBUG="--log-level debug"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "$USAGE"
            exit 1
            ;;
    esac
done

echo "🚀 Starting Nemo Switchyard V2 ($RECIPE recipe)"
echo "📍 Server: http://$HOST:$PORT"
echo ""

# Check for required API key
if [ -z "$OPENAI_API_KEY" ] && [ -z "$ANTHROPIC_API_KEY" ] && [ -z "$NVIDIA_API_KEY" ]; then
    echo "⚠️  Warning: No API key found."
    echo "   Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or NVIDIA_API_KEY before running."
    echo ""
fi

# Run the server
uv run nemo-switchyard "$RECIPE" \
    --host "$HOST" \
    --port "$PORT" \
    $RELOAD \
    $DEBUG
