# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Performance testing suite for nemo-switchyard V2.

Offline benchmark harness that assembles a ``SwitchyardV2`` chain
in-process with instrumented role wrappers around a mock LLM backend
and measures per-component overhead.  Lives entirely under
``benchmark/perf/`` — nothing under ``nemo_switchyard/foundation/``
is touched.
"""

from dev.benchmarks.perf.perf_config import (
    VALID_BACKEND_FORMATS,
    VALID_PROFILE_STAGES,
    VALID_REQUEST_FORMATS,
    PerfConfig,
    PerfResult,
    PerfScenario,
    RequestMetrics,
)
from dev.benchmarks.perf.perf_results import ResultsStore
from dev.benchmarks.perf.perf_runner import PerfRunner

__all__ = [
    "PerfConfig",
    "PerfResult",
    "PerfRunner",
    "PerfScenario",
    "RequestMetrics",
    "ResultsStore",
    "VALID_BACKEND_FORMATS",
    "VALID_PROFILE_STAGES",
    "VALID_REQUEST_FORMATS",
]
