#!/usr/bin/env bash
set -euo pipefail

PREDS="benchmark/results/swebench_runs/preds.json"
REPORT_DIR="benchmark/results/swebench_eval"
RUN_ID="routellm-mf-0.0"

echo "=== Waiting for SWE-agent run to finish ==="
echo "Watching for: $PREDS"

# Wait for preds.json to exist AND the swebench tmux session to finish
while true; do
    # Check if the swebench tmux session is still running
    if ! tmux has-session -t swebench 2>/dev/null; then
        echo "swebench tmux session ended."
        break
    fi
    # Also check if preds.json exists and exit statuses are written (run complete)
    if [[ -f "$PREDS" ]] && [[ -f "benchmark/results/swebench_runs/run_batch_exit_statuses.yaml" ]]; then
        # Wait a bit more to make sure the benchmark script finishes writing
        sleep 10
        # Double-check the file isn't still being written
        SIZE1=$(stat -c%s "$PREDS" 2>/dev/null || echo 0)
        sleep 5
        SIZE2=$(stat -c%s "$PREDS" 2>/dev/null || echo 0)
        if [[ "$SIZE1" == "$SIZE2" ]] && [[ "$SIZE1" -gt 0 ]]; then
            echo "preds.json is stable (size=$SIZE1 bytes)."
            break
        fi
    fi
    echo "$(date '+%H:%M:%S') - Still waiting..."
    sleep 30
done

if [[ ! -f "$PREDS" ]]; then
    echo "ERROR: $PREDS not found after run completed!"
    exit 1
fi

echo ""
echo "=== preds.json found, starting evaluation ==="
echo "Predictions: $PREDS"
echo "Report dir:  $REPORT_DIR"
echo "Run ID:      $RUN_ID"
echo ""

mkdir -p "$REPORT_DIR"

uv run python -m swebench.harness.run_evaluation \
    --dataset_name SWE-bench/SWE-bench_Lite \
    --split dev \
    --predictions_path "$PREDS" \
    --max_workers 4 \
    --run_id "$RUN_ID" \
    --timeout 1800 \
    --report_dir "$REPORT_DIR"

echo ""
echo "=== Evaluation complete ==="
echo "Reports saved to: $REPORT_DIR"
echo ""

# Print the results summary if available
if ls "$REPORT_DIR"/*.json 1>/dev/null 2>&1; then
    echo "=== Results ==="
    for f in "$REPORT_DIR"/*.json; do
        echo "--- $f ---"
        python3 -c "
import json, sys
with open('$f') as fh:
    data = json.load(fh)
if 'resolved' in data:
    resolved = data['resolved']
    total = data.get('total', len(data.get('resolved_ids', [])) + len(data.get('unresolved_ids', [])))
    print(f'Resolved: {len(resolved) if isinstance(resolved, list) else resolved}')
    print(f'Total: {total}')
elif 'resolved_ids' in data:
    resolved = len(data['resolved_ids'])
    unresolved = len(data.get('unresolved_ids', []))
    total = resolved + unresolved
    print(f'Resolved: {resolved}/{total} = {resolved/total*100:.1f}%')
    print(f'Resolved instances: {data[\"resolved_ids\"]}')
else:
    print(json.dumps(data, indent=2)[:2000])
" 2>&1 || cat "$f" | head -50
    done
fi
