#!/bin/bash
# Run test suite with options

set -e

USAGE="Usage: $0 [unit|integration|all] [options]

Run Nemo Switchyard tests.

Commands:
  unit              Run unit tests only
  integration       Run integration tests (requires API keys)
  all               Run all tests

Options:
  -v, --verbose     Verbose output
  -x, --stop-fast   Stop on first failure
  -k PATTERN        Run tests matching pattern
  --no-cov          Skip coverage reporting
"

if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    echo "$USAGE"
    exit 0
fi

TEST_TYPE="${1:-all}"
shift || true

case "$TEST_TYPE" in
    unit)
        echo "Running unit tests..."
        uv run pytest tests/ -v "$@"
        ;;
    integration)
        echo "Running integration tests (requires API keys)..."
        uv run pytest dev/offline_production_tests/ -v "$@"
        ;;
    all)
        echo "Running all tests..."
        uv run pytest tests/ dev/offline_production_tests/ -v "$@"
        ;;
    *)
        echo "Unknown test type: $TEST_TYPE"
        echo "$USAGE"
        exit 1
        ;;
esac
