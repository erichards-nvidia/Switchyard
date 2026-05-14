#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# One-button launcher for the LLM-classifier router Switchyard
# (TB-Lite tested defaults baked into launch_llm_classifier.py).
#
# Checks for NVIDIA_API_KEY, cd's to the repo root, and execs
# launch_llm_classifier.py. Any extra args (e.g. --strong-model X,
# --port 4001) are passed through verbatim.
#
# Usage:
#   export NVIDIA_API_KEY=nvapi-...
#   ./benchmark/launch_llm_classifier.sh
#   ./benchmark/launch_llm_classifier.sh --port 4001
#   ./benchmark/launch_llm_classifier.sh --strong-model openai/openai/gpt-5.2

set -euo pipefail

if [[ -z "${NVIDIA_API_KEY:-}" ]]; then
    echo "ERROR: NVIDIA_API_KEY is not set; export it before running." >&2
    echo "       export NVIDIA_API_KEY=nvapi-..." >&2
    exit 1
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

exec uv run python benchmark/launch_llm_classifier.py "$@"
