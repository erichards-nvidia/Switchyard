"""Benchmark suite for OpenAI-compatible endpoints.

This module provides tools to run various LLM benchmarks against any
OpenAI-compatible API endpoint and compare results against a baseline.

Supported benchmarks:
- BFCL (Berkeley Function Calling Leaderboard): Tests function calling correctness
- HLE (Humanity's Last Exam): Tests raw model capability
- GAIA: Tests multi-step agent reasoning
- TerminalBench: Tests terminal/CLI capabilities
- SWE-bench: Tests software engineering capabilities
"""

from benchmark.config import BenchmarkConfig, BenchmarkType

__all__ = ["BenchmarkConfig", "BenchmarkType"]
