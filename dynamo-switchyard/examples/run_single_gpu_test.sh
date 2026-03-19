#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Single-GPU Switchyard Test
#
# Runs one vLLM worker and points BOTH strong/weak pools at it.
# Tests: multi-turn conversations, tool call parsing, routing logic.
# Does NOT test: routing quality differences between pools.
#
# Architecture:
#   Frontend -> Switchyard (RouteLLM routes, both pools → same worker) -> Worker
#
# Requirements:
#   - NATS + etcd running (dynamo runtime)
#   - One free GPU
#
# Usage:
#   GPU=3 ./run_single_gpu_test.sh
#   GPU=3 TOOL_CALL_PARSER=llama3_json ./run_single_gpu_test.sh
# =============================================================================

set -euo pipefail

# --- Configuration ---
MODEL_NAME="${MODEL_NAME:-my-model}"
MODEL_PATH="${MODEL_PATH:-/data/models/Llama-3.1-8B-Instruct}"
GPU="${GPU:-3}"
HTTP_PORT="${HTTP_PORT:-8090}"

ROUTELLM_ALGORITHM="${ROUTELLM_ALGORITHM:-bert}"
ROUTELLM_THRESHOLD="${ROUTELLM_THRESHOLD:-0.5}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-llama3_json}"

NAMESPACE="dynamo"
COMPONENT="shared_vllm"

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

# --- 1. Single vLLM worker (serves both pools) ---
echo "=== Starting vLLM worker on GPU ${GPU} (model: ${MODEL_PATH}) ==="
CUDA_VISIBLE_DEVICES="${GPU}" \
DYN_VLLM_KV_EVENT_PORT=20081 \
OTEL_SERVICE_NAME=dynamo-shared-worker DYN_SYSTEM_PORT=8091 \
python3 -m dynamo.vllm \
    --model "$MODEL_PATH" \
    --served-model-name "shared-internal" \
    --endpoint "dyn://${NAMESPACE}.${COMPONENT}.generate" \
    --connector none \
    --enforce-eager \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 \
    --dyn-tool-call-parser "$TOOL_CALL_PARSER" &
PIDS+=($!)

echo "Waiting for worker to load model..."
sleep 45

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
