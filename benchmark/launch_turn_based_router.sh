#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# One-button launcher for the turn-based router Switchyard
# (TB-Lite tested defaults baked into launch_turn_based_router.py).
#
# Checks for NVIDIA_API_KEY, cd's to the repo root, and execs
# launch_turn_based_router.py. Any extra args (e.g.
# --strong-probability 0.7, --port 4001) are passed through verbatim.
#
# Usage:
#   export NVIDIA_API_KEY=nvapi-...
#   ./benchmark/launch_turn_based_router.sh
#   ./benchmark/launch_turn_based_router.sh --strong-probability 0.3
#   ./benchmark/launch_turn_based_router.sh --port 4001
#   ./benchmark/launch_turn_based_router.sh --mode force-strong

set -euo pipefail

if [[ -z "${NVIDIA_API_KEY:-}" ]]; then
    echo "ERROR: NVIDIA_API_KEY is not set; export it before running." >&2
    echo "       export NVIDIA_API_KEY=nvapi-..." >&2
    exit 1
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

exec uv run python benchmark/launch_turn_based_router.py "$@"
