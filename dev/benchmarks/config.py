# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for benchmark runners."""

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class BenchmarkType(Enum):
    """Supported benchmark types."""
    BFCL = "bfcl"
    GAIA = "gaia"
    SWEBENCH = "swebench"
    TERMINALBENCH = "terminalbench"
    TERMINALBENCH2 = "terminalbench2"
    HLE = "hle"


DEFAULT_AGENT_IMPORT_PATH = "dev.benchmarks.custom_agent:CustomMiniSweAgent"
DEFAULT_REGISTRY_PATH = "dev/benchmarks/registry.json"


@dataclass
class BenchmarkConfig:
    """Configuration for running benchmarks via Harbor.

    Attributes:
        endpoint_url: URL of the endpoint to benchmark (OpenAI-compatible).
                      Passed to containers as OPENAI_BASE_URL.
        model: Model identifier (passed to ``harbor run -m``).
        api_key: API key for authentication (defaults to OPENAI_API_KEY env).
        agent_import_path: Python import path for the custom Harbor agent.
        registry_path: Path to the Harbor dataset registry JSON file.
        n_concurrent: Default number of concurrent Harbor trials.
        jobs_dir: Directory where Harbor writes job output.
        results_dir: Directory to store benchmark result summaries.
        timeout: Subprocess timeout in seconds for the entire harbor run.
    """
    endpoint_url: str = "http://localhost:4000/v1"
    model: str = "gpt-4o"
    api_key: str | None = None

    agent_import_path: str = DEFAULT_AGENT_IMPORT_PATH
    registry_path: str = DEFAULT_REGISTRY_PATH
    n_concurrent: int = 4
    jobs_dir: str = "./jobs"

    results_dir: str = "./benchmark/results"
    timeout: int = 86400  # 24 h – Harbor manages per-task timeouts internally

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.getenv("OPENAI_API_KEY")
        Path(self.results_dir).mkdir(parents=True, exist_ok=True)

    def get_results_path(self, benchmark: BenchmarkType, suffix: str = "") -> Path:
        from datetime import datetime
        date_str = datetime.now().strftime("%Y-%m-%d")
        filename = f"{date_str}_{benchmark.value}"
        if suffix:
            filename += f"_{suffix}"
        filename += ".json"
        return Path(self.results_dir) / filename


@dataclass
class BenchmarkResult:
    """Result from a benchmark run.

    Attributes:
        benchmark: Type of benchmark that was run.
        model: Model used for the benchmark.
        score: Primary score/accuracy metric (0-1 scale).
        metrics: Additional benchmark-specific metrics.
        is_baseline: Legacy field kept for reporting compatibility.
        duration_seconds: Wall-clock time for the run.
        error: Error message if the benchmark failed.
    """
    benchmark: BenchmarkType
    model: str
    score: float | None = None
    metrics: dict = field(default_factory=dict)
    is_baseline: bool = False
    duration_seconds: float | None = None
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None and self.score is not None

    def to_dict(self) -> dict:
        return {
            "benchmark": self.benchmark.value,
            "model": self.model,
            "score": self.score,
            "metrics": self.metrics,
            "is_baseline": self.is_baseline,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
            "success": self.success,
        }
