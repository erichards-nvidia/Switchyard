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
#   1. Strong pool vLLM worker (pinned to STRONG_GPU)
#   2. Weak pool vLLM worker (pinned to WEAK_GPU)
#   3. Combined Router (Switchyard + KV routing in one component)
#   4. Frontend (discovers combined router via register_model)
#
# Supports different models per pool with automatic re-tokenization.
#
# Requirements:
#   - routellm package installed (pip install routellm)
#   - Model weights accessible at STRONG_MODEL_PATH / WEAK_MODEL_PATH
#   - NATS + etcd running (dynamo runtime dependency)
#
# Usage:
#   # Same model for both pools (default):
#   ./run_combined.sh
#
#   # Different models per pool with GPU pinning:
#   STRONG_MODEL_PATH=/data/models/gpt-oss-20b \
#   WEAK_MODEL_PATH=/data/models/Llama-3.1-8B-Instruct \
#   STRONG_GPU=0 WEAK_GPU=1 \
#   ROUTELLM_ALGORITHM=bert \
#   ./run_combined.sh
# =============================================================================

set -euo pipefail

# --- Configuration ---
MODEL_NAME="${MODEL_NAME:-my-model}"

# Per-pool model paths (can be the same model or different models)
STRONG_MODEL_PATH="${STRONG_MODEL_PATH:-/data/models/gpt-oss-20b}"
WEAK_MODEL_PATH="${WEAK_MODEL_PATH:-/data/models/Llama-3.1-8B-Instruct}"

# Frontend tokenizer — defaults to the weak model path
FRONTEND_MODEL_PATH="${FRONTEND_MODEL_PATH:-$WEAK_MODEL_PATH}"

# GPU assignment (set to "" to let CUDA pick automatically)
STRONG_GPU="${STRONG_GPU:-0}"
WEAK_GPU="${WEAK_GPU:-1}"

ROUTELLM_ALGORITHM="${ROUTELLM_ALGORITHM:-bert}"
ROUTELLM_THRESHOLD="${ROUTELLM_THRESHOLD:-0.5}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"  # Optional: path to RouteLLM checkpoint
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-}"  # Optional: e.g. llama3_json, minimax_m2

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

# --- 1. Strong pool worker ---
echo "Starting strong pool worker (model: $STRONG_MODEL_PATH)..."
CUDA_VISIBLE_DEVICES="${STRONG_GPU}" \
DYN_VLLM_KV_EVENT_PORT=20081 \
OTEL_SERVICE_NAME=dynamo-strong-worker DYN_SYSTEM_PORT=8091 \
python3 -m dynamo.vllm \
    --model "$STRONG_MODEL_PATH" \
    --served-model-name "strong-internal" \
    --endpoint "dyn://${STRONG_NAMESPACE}.${STRONG_COMPONENT}.generate" \
    --connector none \
    --enforce-eager \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 &
PIDS+=($!)

# --- 2. Weak pool worker ---
echo "Starting weak pool worker (model: $WEAK_MODEL_PATH)..."
CUDA_VISIBLE_DEVICES="${WEAK_GPU}" \
DYN_VLLM_KV_EVENT_PORT=20082 \
OTEL_SERVICE_NAME=dynamo-weak-worker DYN_SYSTEM_PORT=8092 \
python3 -m dynamo.vllm \
    --model "$WEAK_MODEL_PATH" \
    --served-model-name "weak-internal" \
    --endpoint "dyn://${WEAK_NAMESPACE}.${WEAK_COMPONENT}.generate" \
    --connector none \
    --enforce-eager \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 &
PIDS+=($!)

# Wait for workers to load models and register
echo "Waiting for workers to initialize..."
sleep 30

# --- 3. Combined Router (Switchyard + KV routing) ---
echo "Starting combined Switchyard + KV Router..."
CHECKPOINT_ARG=""
if [ -n "$CHECKPOINT_PATH" ]; then
    CHECKPOINT_ARG="--checkpoint-path $CHECKPOINT_PATH"
fi

TOOL_PARSER_ARG=""
if [ -n "$TOOL_CALL_PARSER" ]; then
    TOOL_PARSER_ARG="--dyn-tool-call-parser $TOOL_CALL_PARSER"
fi

# Build pool-model-path args (for re-tokenization when pools serve different models)
POOL_MODEL_PATH_ARGS=""
if [ "$STRONG_MODEL_PATH" != "$FRONTEND_MODEL_PATH" ]; then
    POOL_MODEL_PATH_ARGS="$POOL_MODEL_PATH_ARGS --pool-model-path strong=${STRONG_MODEL_PATH}"
fi
if [ "$WEAK_MODEL_PATH" != "$FRONTEND_MODEL_PATH" ]; then
    POOL_MODEL_PATH_ARGS="$POOL_MODEL_PATH_ARGS --pool-model-path weak=${WEAK_MODEL_PATH}"
fi

OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}" \
python3 -m dynamo.nemo_switchyard \
    --model-name "$MODEL_NAME" \
    --model-path "$FRONTEND_MODEL_PATH" \
    --pool "strong=${STRONG_NAMESPACE}.${STRONG_COMPONENT}.generate" \
    --pool "weak=${WEAK_NAMESPACE}.${WEAK_COMPONENT}.generate" \
    $POOL_MODEL_PATH_ARGS \
    --model-router routellm \
    --routellm-algorithm "$ROUTELLM_ALGORITHM" \
    --routellm-threshold "$ROUTELLM_THRESHOLD" \
    --routellm-strong-pool strong \
    --routellm-weak-pool weak \
    --router-block-size 128 \
    --no-router-kv-events \
    $CHECKPOINT_ARG \
    $TOOL_PARSER_ARG &
PIDS+=($!)

# Wait for router to initialize
sleep 10

# --- 4. Frontend ---
echo "Starting frontend..."
python3 -m dynamo.frontend \
    --router-mode kv \
    --http-port 8090

# Frontend runs in foreground; cleanup trap handles the rest
