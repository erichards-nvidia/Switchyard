#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Combined Switchyard + KV Router Example
#
# Architecture (2 hops instead of 3):
#   Frontend -> Combined Router (RouteLLM + KV routing) -> Worker
#
# This script launches:
#   1. Strong pool vLLM workers (no standalone KV router needed)
#   2. Weak pool vLLM workers
#   3. Combined Router (Switchyard + KV routing in one component)
#   4. Frontend (discovers combined router via register_model)
#
# Requirements:
#   - routellm package installed (pip install routellm)
#   - Model weights accessible at MODEL_PATH
#   - NATS running (dynamo runtime dependency)
# =============================================================================

set -euo pipefail

# --- Configuration ---
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-0.6B}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B}"
ROUTELLM_ALGORITHM="${ROUTELLM_ALGORITHM:-mf}"
ROUTELLM_THRESHOLD="${ROUTELLM_THRESHOLD:-0.5}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"  # Optional: path to RouteLLM checkpoint

STRONG_NAMESPACE="dynamo"
STRONG_COMPONENT="strong_vllm"
WEAK_NAMESPACE="dynamo"
WEAK_COMPONENT="weak_vllm"

PIDS=()

cleanup() {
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

# --- 1. Strong pool workers ---
echo "Starting strong pool worker..."
OTEL_SERVICE_NAME=dynamo-strong-worker DYN_SYSTEM_PORT=8081 \
python3 -m dynamo.vllm \
    --model-path "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --namespace "$STRONG_NAMESPACE" \
    --component-name "$STRONG_COMPONENT" \
    --enable-metrics &
PIDS+=($!)

# --- 2. Weak pool workers ---
echo "Starting weak pool worker..."
OTEL_SERVICE_NAME=dynamo-weak-worker DYN_SYSTEM_PORT=8082 \
python3 -m dynamo.vllm \
    --model-path "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --namespace "$WEAK_NAMESPACE" \
    --component-name "$WEAK_COMPONENT" \
    --enable-metrics &
PIDS+=($!)

# Wait for workers to register
sleep 5

# --- 3. Combined Router (Switchyard + KV routing) ---
echo "Starting combined Switchyard + KV Router..."
CHECKPOINT_ARG=""
if [ -n "$CHECKPOINT_PATH" ]; then
    CHECKPOINT_ARG="--checkpoint-path $CHECKPOINT_PATH"
fi

python3 -m dynamo.nemo_switchyard \
    --model-name "$MODEL_NAME" \
    --model-path "$MODEL_PATH" \
    --pool "strong=${STRONG_NAMESPACE}.${STRONG_COMPONENT}.generate" \
    --pool "weak=${WEAK_NAMESPACE}.${WEAK_COMPONENT}.generate" \
    --model-router routellm \
    --routellm-algorithm "$ROUTELLM_ALGORITHM" \
    --routellm-threshold "$ROUTELLM_THRESHOLD" \
    --routellm-strong-pool strong \
    --routellm-weak-pool weak \
    --router-block-size 128 \
    --no-router-kv-events \
    $CHECKPOINT_ARG &
# Per-pool tokenizer model paths (optional). If pools serve different models,
# add these flags so the router re-tokenizes before forwarding to each pool:
#    --pool-model-path "strong=meta-llama/Llama-3-70B" \
#    --pool-model-path "weak=Qwen/Qwen3-0.6B" \
PIDS+=($!)

# Wait for router to initialize
sleep 3

# --- 4. Frontend ---
echo "Starting frontend..."
python3 -m dynamo.frontend \
    --router-mode kv

# Frontend runs in foreground; cleanup trap handles the rest
