"""Configuration for benchmark runners."""

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class BenchmarkType(Enum):
    """Supported benchmark types."""
    BFCL = "bfcl"
    GAIA = "gaia"
    SWEBENCH = "swebench"
    TERMINALBENCH = "terminalbench"
    HLE = "hle"


def _normalize_base_url(url: str) -> str:
    """Normalize a base URL, removing a trailing /v1 if present."""
    trimmed = url.strip().rstrip("/")
    if trimmed.endswith("/v1"):
        trimmed = trimmed[: -len("/v1")]
    return trimmed


@dataclass
class BenchmarkConfig:
    """Configuration for running benchmarks.
    
    Attributes:
        proxy_url: URL of the proxy server (OpenAI-compatible endpoint)
        direct_url: URL for direct API calls (baseline comparison)
        model: Model identifier to use for benchmarks
        results_dir: Directory to store benchmark results
        run_baseline: Whether to run baseline comparison against direct API
        api_key: API key for authentication (uses OPENAI_API_KEY env var if not set)
        timeout: Request timeout in seconds
        max_retries: Maximum number of retries for failed requests
    """
    proxy_url: str = "http://localhost:4000/v1"
    direct_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o"
    results_dir: str = "./benchmark/results"
    run_baseline: bool = True
    api_key: Optional[str] = None
    timeout: int = 300
    max_retries: int = 3
    
    def __post_init__(self):
        """Initialize API key from environment if not provided."""
        if self.api_key is None:
            self.api_key = os.getenv("OPENAI_API_KEY")
        
        # Ensure results directory exists
        Path(self.results_dir).mkdir(parents=True, exist_ok=True)
    
    @property
    def proxy_base_url(self) -> str:
        """Get the base URL for proxy (without /v1 suffix if present)."""
        return _normalize_base_url(self.proxy_url)
    
    @property
    def direct_base_url(self) -> str:
        """Get the base URL for direct API (without /v1 suffix if present)."""
        return _normalize_base_url(self.direct_url)

    def direct_api_key_error(self) -> Optional[str]:
        """Return an error message if direct calls are missing an API key."""
        if self.api_key:
            return None
        return (
            "OPENAI_API_KEY is not set. Provide api_key in BenchmarkConfig or "
            "export OPENAI_API_KEY to run direct API calls."
        )
    
    def get_env_for_proxy(self) -> dict[str, str]:
        """Get environment variables configured to use the proxy."""
        env = os.environ.copy()
        env["OPENAI_BASE_URL"] = self.proxy_url
        if self.api_key:
            env["OPENAI_API_KEY"] = self.api_key
        return env
    
    def get_env_for_direct(self) -> dict[str, str]:
        """Get environment variables configured for direct API access."""
        env = os.environ.copy()
        env["OPENAI_BASE_URL"] = self.direct_url
        if self.api_key:
            env["OPENAI_API_KEY"] = self.api_key
        return env
    
    def get_results_path(self, benchmark: BenchmarkType, suffix: str = "") -> Path:
        """Get the path for storing results of a specific benchmark.
        
        Args:
            benchmark: The benchmark type
            suffix: Optional suffix (e.g., 'proxy' or 'baseline')
            
        Returns:
            Path to the results file
        """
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
        benchmark: Type of benchmark that was run
        model: Model used for the benchmark
        score: Primary score/accuracy metric
        metrics: Additional benchmark-specific metrics
        via_proxy: Whether this was run through the proxy
        duration_seconds: Total time taken for the benchmark
        error: Error message if the benchmark failed
    """
    benchmark: BenchmarkType
    model: str
    score: Optional[float] = None
    metrics: dict = field(default_factory=dict)
    via_proxy: bool = True
    duration_seconds: Optional[float] = None
    error: Optional[str] = None
    
    @property
    def success(self) -> bool:
        """Whether the benchmark completed successfully."""
        return self.error is None and self.score is not None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "benchmark": self.benchmark.value,
            "model": self.model,
            "score": self.score,
            "metrics": self.metrics,
            "via_proxy": self.via_proxy,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
            "success": self.success,
        }
