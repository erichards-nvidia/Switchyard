#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Single-GPU Switchyard Test (SGLang backend)
#
# Mirrors the K8s switchyard-qwen3-test.yaml but runs locally.
# Reproduces tool call parser issues seen with sglang + Qwen3.
#
# Runs one sglang worker and points BOTH strong/weak pools at it.
# Tests: multi-turn conversations, tool call parsing, routing logic.
#
# Architecture:
#   Frontend -> Switchyard (RouteLLM routes, both pools -> same worker) -> Worker (sglang)
#
# Requirements:
#   - NATS + etcd running (dynamo runtime)
#   - One free GPU
#   - dynamo.sglang available (use the switchyard container or install sglang)
#
# Usage:
#   GPU=0 ./run_single_gpu_sglang_test.sh
#   GPU=0 MODEL_PATH=/data/models/Qwen3-32B TOOL_CALL_PARSER=hermes ./run_single_gpu_sglang_test.sh
#   GPU=0 TOOL_CALL_PARSER=qwen3_coder ./run_single_gpu_sglang_test.sh  # to reproduce failure
# =============================================================================

set -euo pipefail

# --- Configuration ---
MODEL_NAME="${MODEL_NAME:-my-model}"
MODEL_PATH="${MODEL_PATH:-/data/models/Qwen3-32B}"
GPU="${GPU:-0}"
HTTP_PORT="${HTTP_PORT:-8090}"

ROUTELLM_ALGORITHM="${ROUTELLM_ALGORITHM:-bert}"
ROUTELLM_THRESHOLD="${ROUTELLM_THRESHOLD:-0.5}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"

NAMESPACE="dynamo"
COMPONENT="shared_sglang"

PIDS=()

cleanup() {
    echo ""
    echo "Cleaning up background processes..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${PIDS[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
    echo "Cleanup complete."
}
trap cleanup EXIT INT TERM

# --- 1. Single sglang worker (serves both pools) ---
echo "=== Starting sglang worker on GPU ${GPU} (model: ${MODEL_PATH}) ==="
echo "    Tool call parser: ${TOOL_CALL_PARSER}"
CUDA_VISIBLE_DEVICES="${GPU}" \
DYN_SYSTEM_PORT=8091 \
python3 -m dynamo.sglang \
    --model-path "$MODEL_PATH" \
    --served-model-name "shared-internal" \
    --endpoint "dyn://${NAMESPACE}.${COMPONENT}.generate" \
    --trust-remote-code \
    --mem-fraction-static 0.85 \
    --context-length 8192 \
    --host 0.0.0.0 \
    --dyn-tool-call-parser "$TOOL_CALL_PARSER" &
PIDS+=($!)

echo "Waiting for sglang worker to load model..."
sleep 60

# --- 2. Switchyard (both pools point to the same worker) ---
echo "=== Starting Switchyard ==="
TOOL_PARSER_ARG=""
if [ -n "$TOOL_CALL_PARSER" ]; then
    TOOL_PARSER_ARG="--dyn-tool-call-parser $TOOL_CALL_PARSER"
fi

OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}" \
python3 -m dynamo.nemo_switchyard \
    --model-name "$MODEL_NAME" \
    --model-path "$MODEL_PATH" \
    --pool "strong=${NAMESPACE}.${COMPONENT}.generate" \
    --pool "weak=${NAMESPACE}.${COMPONENT}.generate" \
    --model-router routellm \
    --routellm-algorithm "$ROUTELLM_ALGORITHM" \
    --routellm-threshold "$ROUTELLM_THRESHOLD" \
    --routellm-strong-pool strong \
    --routellm-weak-pool weak \
    --router-block-size 128 \
    --no-router-kv-events \
    $TOOL_PARSER_ARG &
PIDS+=($!)

echo "Waiting for switchyard to initialize..."
sleep 15

# --- 3. Frontend ---
echo "=== Starting Frontend on port ${HTTP_PORT} ==="
python3 -m dynamo.frontend \
    --router-mode kv \
    --http-port "$HTTP_PORT"

# Frontend runs in foreground; cleanup trap handles the rest
