# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark suite for OpenAI-compatible endpoints via Harbor.

Runs LLM benchmarks by delegating to Harbor for task execution,
containerisation, and structured output.

Supported benchmarks:
- BFCL (Berkeley Function Calling Leaderboard): Function calling correctness
- HLE (Humanity's Last Exam): Raw model capability (direct API)
- GAIA: Multi-step agent reasoning
- TerminalBench: Terminal/CLI capabilities
- SWE-bench Verified: Software engineering tasks
"""

from dev.benchmarks.config import BenchmarkConfig, BenchmarkType

__all__ = ["BenchmarkConfig", "BenchmarkType"]
