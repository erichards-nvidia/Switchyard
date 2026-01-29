"""Benchmark suite for adaptive-inference-proxy.

This module provides tools to run various LLM benchmarks through the proxy
and compare results against direct API baselines.

Supported benchmarks:
- BFCL (Berkeley Function Calling Leaderboard): Tests function calling correctness
- HLE (Humanity's Last Exam): Tests raw model capability
- GAIA: Tests multi-step agent reasoning
- TerminalBench: Tests terminal/CLI capabilities
- SWE-bench: Tests software engineering capabilities
"""

from benchmark.config import BenchmarkConfig, BenchmarkType

__all__ = ["BenchmarkConfig", "BenchmarkType"]
