#!/bin/bash
# Lint and type-check the codebase

set -e

USAGE="Usage: $0 [check|fix|all]

Lint and type-check Nemo Switchyard code.

Commands:
  check     Check for lint errors (fails if found)
  fix       Auto-fix lint errors where possible
  all       Run ruff check + mypy (strict mode)
"

if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    echo "$USAGE"
    exit 0
fi

ACTION="${1:-all}"

case "$ACTION" in
    check)
        echo "🔍 Checking for lint errors..."
        uv run ruff check nemo_switchyard tests
        echo "✓ Ruff check passed"
        ;;
    fix)
        echo "🔧 Auto-fixing lint errors..."
        uv run ruff check --fix nemo_switchyard tests
        echo "✓ Auto-fix complete"
        ;;
    all)
        echo "🔍 Checking for lint errors..."
        uv run ruff check nemo_switchyard tests
        echo "✓ Ruff check passed"

        echo ""
        echo "🔍 Running type check (strict mode)..."
        uv run mypy nemo_switchyard
        echo "✓ Type check passed"
        ;;
    *)
        echo "Unknown action: $ACTION"
        echo "$USAGE"
        exit 1
        ;;
esac

echo ""
echo "✓ All checks passed!"
