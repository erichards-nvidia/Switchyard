#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CONFIG="${1:-$SCRIPT_DIR/smoke.toml}"
HOST="${SWITCHYARD_SMOKE_HOST:-127.0.0.1}"
PORT="${SWITCHYARD_SMOKE_PORT:-4000}"
BASE_URL="http://$HOST:$PORT"
STRONG_MODEL="azure/openai/gpt-5.5"
WEAK_MODEL="gcp/google/gemini-3.1-flash-lite-preview"
WORK_DIR="$(mktemp -d /tmp/switchyard-server-smoke.XXXXXX)"
SERVER_LOG="$WORK_DIR/server.log"
SERVER_PID=""

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" >/dev/null 2>&1 || true
        wait "$SERVER_PID" >/dev/null 2>&1 || true
    fi
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

require_command() {
    local command_name="$1"
    if ! command -v "$command_name" >/dev/null 2>&1; then
        echo "missing required command: $command_name" >&2
        exit 2
    fi
}

assert_json() {
    local path="$1"
    local description="$2"
    local expression="$3"
    python3 - "$path" "$description" "$expression" <<'PY'
import json
import sys

path, description, expression = sys.argv[1:4]
with open(path, encoding="utf-8") as handle:
    body = json.load(handle)

if not eval(expression, {"body": body}):
    raise SystemExit(f"FAIL: {description}: {body!r}")
print(f"OK: {description}")
PY
}

curl_json() {
    local method="$1"
    local path="$2"
    local payload="${3:-}"
    local output="$4"

    if [[ -n "$payload" ]]; then
        curl -fsS -X "$method" "$BASE_URL$path" \
            -H "content-type: application/json" \
            --data "$payload" \
            > "$output"
    else
        curl -fsS -X "$method" "$BASE_URL$path" > "$output"
    fi

    python3 -m json.tool "$output"
}

load_nvidia_api_key() {
    if [[ -n "${NVIDIA_API_KEY:-}" ]]; then
        return
    fi

    local secrets_path="$REPO_ROOT/secrets/secrets.json"
    if [[ ! -f "$secrets_path" ]]; then
        return
    fi

    # Keep the live smoke easy to run locally while avoiding checked-in secrets.
    local api_key
    api_key="$(python3 - "$secrets_path" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))
value = data.get("nvidia", {}).get("api_key")
if isinstance(value, str) and value.strip():
    print(value)
PY
)"
    if [[ -n "$api_key" ]]; then
        export NVIDIA_API_KEY="$api_key"
    fi
}

require_command cargo
require_command curl
require_command python3
load_nvidia_api_key

if [[ -z "${NVIDIA_API_KEY:-}" ]]; then
    echo "NVIDIA_API_KEY must be set or available at secrets/secrets.json:nvidia.api_key." >&2
    exit 2
fi

cd "$REPO_ROOT"

echo "Validating config: $CONFIG"
cargo run -p switchyard-server -- --config "$CONFIG" --dry-run

echo "Starting switchyard-server on $BASE_URL"
cargo run -p switchyard-server -- --config "$CONFIG" --host "$HOST" --port "$PORT" \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID="$!"

ready=false
for _ in $(seq 1 60); do
    if curl -fsS "$BASE_URL/health" > "$WORK_DIR/health.json" 2>/dev/null; then
        ready=true
        break
    fi
    sleep 0.5
done

if [[ "$ready" != true ]]; then
    echo "server did not become healthy; log follows:" >&2
    cat "$SERVER_LOG" >&2
    exit 1
fi

assert_json "$WORK_DIR/health.json" "health endpoint is ready" "body.get('status') == 'ok'"

echo "Checking model discovery"
curl_json GET /v1/models "" "$WORK_DIR/models.json"
assert_json "$WORK_DIR/models.json" "configured routes are listed" \
    "set(item.get('id') for item in body.get('data', [])) == {'direct-strong', 'random-profile', 'strong', 'weak', '$STRONG_MODEL', '$WEAK_MODEL'}"

echo "Checking OpenAI Chat endpoint through random-profile"
curl_json POST /v1/chat/completions \
    '{"model":"random-profile","messages":[{"role":"user","content":"Say ok"}],"max_tokens":8,"stream":false}' \
    "$WORK_DIR/chat.json"
assert_json "$WORK_DIR/chat.json" "chat completion has choices" \
    "bool(body.get('choices'))"

echo "Checking OpenAI Chat endpoint through direct target ID"
curl_json POST /v1/chat/completions \
    '{"model":"weak","messages":[{"role":"user","content":"Say ok"}],"max_tokens":8,"stream":false}' \
    "$WORK_DIR/direct_target_id.json"
assert_json "$WORK_DIR/direct_target_id.json" "direct target ID chat completion has choices" \
    "bool(body.get('choices'))"

echo "Checking OpenAI Chat endpoint through direct target model"
curl_json POST /v1/chat/completions \
    "{\"model\":\"$WEAK_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say ok\"}],\"max_tokens\":8,\"stream\":false}" \
    "$WORK_DIR/direct_target_model.json"
assert_json "$WORK_DIR/direct_target_model.json" "direct target model chat completion has choices" \
    "bool(body.get('choices'))"

echo "Checking Anthropic Messages endpoint through direct-strong"
curl_json POST /v1/messages \
    '{"model":"direct-strong","max_tokens":8,"messages":[{"role":"user","content":"Say ok"}]}' \
    "$WORK_DIR/messages.json"
assert_json "$WORK_DIR/messages.json" "anthropic response has content" \
    "bool(body.get('content'))"

echo "Checking OpenAI Responses endpoint through direct-strong"
curl_json POST /v1/responses \
    '{"model":"direct-strong","input":"Say ok","max_output_tokens":8}' \
    "$WORK_DIR/responses.json"
assert_json "$WORK_DIR/responses.json" "responses API response has output" \
    "bool(body.get('output'))"

echo "Checking stats"
curl_json GET /v1/routing/stats "" "$WORK_DIR/stats.json"
assert_json "$WORK_DIR/stats.json" "stats recorded requests" \
    "body.get('total_requests', 0) >= 3"

echo "Resetting stats"
curl_json POST /v1/routing/stats/reset "" "$WORK_DIR/reset.json"
assert_json "$WORK_DIR/reset.json" "stats reset acknowledged" \
    "body.get('status') == 'reset'"

echo "Rust server smoke passed."
