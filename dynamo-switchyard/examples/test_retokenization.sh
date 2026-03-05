#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Test: Per-Pool Re-tokenization with different models
#
# GPU 0: Weak pool  — Llama-3.1-8B-Instruct
# GPU 1: Strong pool — gpt-oss-20b
#
# The frontend tokenizes with Llama-3.1-8B-Instruct (--model-path).
# The switchyard re-tokenizes for the strong pool (gpt-oss-20b) since it uses
# a different tokenizer (vocab_size=201088 vs Llama's 128256).
#
# Prerequisites:
#   docker compose -f deploy/docker-compose.yml up -d   (NATS + etcd)
# =============================================================================

set -euo pipefail

WEAK_MODEL_PATH="/data/models/Llama-3.1-8B-Instruct"
STRONG_MODEL_PATH="/data/models/gpt-oss-20b"

# Frontend tokenizer = weak model (Llama), since that's what the frontend uses
FRONTEND_MODEL_PATH="$WEAK_MODEL_PATH"
MODEL_NAME="test-retokenization"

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

# --- 1. Weak pool worker (Llama-3.1-8B on GPU 0) ---
echo "Starting weak pool worker (Llama-3.1-8B-Instruct on GPU 0)..."
CUDA_VISIBLE_DEVICES=0 DYN_SYSTEM_PORT=8091 DYN_VLLM_KV_EVENT_PORT=20081 \
python3 -m dynamo.vllm \
    --model "$WEAK_MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --endpoint "dyn://${WEAK_NAMESPACE}.${WEAK_COMPONENT}.generate" \
    --connector none &
PIDS+=($!)

# --- 2. Strong pool worker (gpt-oss-20b on GPU 1) ---
echo "Starting strong pool worker (gpt-oss-20b on GPU 1)..."
CUDA_VISIBLE_DEVICES=1 DYN_SYSTEM_PORT=8092 DYN_VLLM_KV_EVENT_PORT=20082 \
python3 -m dynamo.vllm \
    --model "$STRONG_MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --endpoint "dyn://${STRONG_NAMESPACE}.${STRONG_COMPONENT}.generate" \
    --trust-remote-code \
    --connector none &
PIDS+=($!)

# Wait for workers to register (model loading + torch.compile + CUDA graphs)
echo "Waiting for workers to initialize..."
sleep 90

# --- 3. Combined Router (Switchyard + KV routing + re-tokenization) ---
echo "Starting combined Switchyard + KV Router with BERT model router..."
OPENAI_API_KEY=dummy DYN_SYSTEM_PORT=8093 \
python3 -m dynamo.nemo_switchyard \
    --model-name "$MODEL_NAME" \
    --model-path "$FRONTEND_MODEL_PATH" \
    --pool "strong=${STRONG_NAMESPACE}.${STRONG_COMPONENT}.generate" \
    --pool "weak=${WEAK_NAMESPACE}.${WEAK_COMPONENT}.generate" \
    --pool-model-path "strong=${STRONG_MODEL_PATH}" \
    --pool-model-path "weak=${WEAK_MODEL_PATH}" \
    --model-router routellm \
    --routellm-algorithm bert \
    --routellm-threshold 0.5 \
    --routellm-strong-pool strong \
    --routellm-weak-pool weak \
    --router-block-size 128 \
    --no-router-kv-events &
PIDS+=($!)

# Wait for router to initialize (tokenizer loading + RouteLLM BERT model)
echo "Waiting for router to initialize..."
sleep 20

# --- 4. Frontend ---
echo "Starting frontend..."
DYN_SYSTEM_PORT=8094 \
python3 -m dynamo.frontend \
    --router-mode kv

# Frontend runs in foreground; cleanup trap handles the rest
