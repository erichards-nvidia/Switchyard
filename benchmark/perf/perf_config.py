"""Configuration models for performance testing."""

import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class PerfScenario:
    """Configuration for a performance test scenario.

    Attributes:
        name: Scenario identifier
        message_count: Number of messages in conversation history
        message_size: Size category ("small", "medium", "large")
        tools_count: Number of tool definitions
        tool_calls_count: Number of tool calls in messages
        streaming: Whether to test streaming responses
        iterations: Number of measurement iterations
        warmup_iterations: Number of warmup iterations before measurement
    """
    name: str
    message_count: int
    message_size: str  # "small", "medium", "large"
    tools_count: int
    tool_calls_count: int
    streaming: bool
    iterations: int = 100
    warmup_iterations: int = 10


@dataclass
class PerfConfig:
    """Configuration for performance test runner.

    Attributes:
        mock_backend: Use mock LLM to eliminate API latency
        scenarios: List of scenario names to run
        output_dir: Directory for results storage
        threshold_ms: Per-component latency thresholds
    """
    mock_backend: bool = True
    scenarios: list[str] = field(default_factory=list)
    output_dir: Path = field(default_factory=lambda: Path("benchmark/perf/results"))
    threshold_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        """Ensure output directory exists."""
        self.output_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class RequestMetrics:
    """Metrics collected for a single request.

    Attributes:
        scenario: Name of the scenario
        total_latency_ms: Total request latency
        strategy_breakdown: Per-strategy timing (strategy_name -> ms)
        parsing_ms: Time spent parsing request
        translation_ms: Time spent in translation layer
        deepcopy_ms: Time spent in deepcopy operations
        logging_ms: Time spent in logging
        first_chunk_ms: Time to first chunk (streaming only)
        avg_chunk_latency_ms: Average per-chunk latency (streaming only)
        request_size_bytes: Size of request payload
        response_size_bytes: Size of response payload
    """
    scenario: str
    total_latency_ms: float
    strategy_breakdown: dict[str, float] = field(default_factory=dict)
    parsing_ms: float = 0.0
    translation_ms: float = 0.0
    deepcopy_ms: float = 0.0
    logging_ms: float = 0.0
    first_chunk_ms: Optional[float] = None
    avg_chunk_latency_ms: Optional[float] = None
    request_size_bytes: int = 0
    response_size_bytes: int = 0


@dataclass
class PerfResult:
    """Aggregated performance results for a scenario.

    Attributes:
        scenario: Scenario name
        iterations: Number of iterations measured
        mean_ms: Mean latency
        median_ms: Median latency
        p95_ms: 95th percentile latency
        p99_ms: 99th percentile latency
        stddev_ms: Standard deviation
        min_ms: Minimum latency
        max_ms: Maximum latency
        component_breakdown: Average time per component (strategy_name -> avg_ms)
        request_size_bytes: Average request size
        response_size_bytes: Average response size
        streaming: Whether this was a streaming test
    """
    scenario: str
    iterations: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    stddev_ms: float
    min_ms: float
    max_ms: float
    component_breakdown: dict[str, float] = field(default_factory=dict)
    request_size_bytes: int = 0
    response_size_bytes: int = 0
    streaming: bool = False

    @property
    def throughput_rps(self) -> float:
        """Calculate throughput in requests per second."""
        if self.mean_ms > 0:
            return 1000.0 / self.mean_ms
        return 0.0

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "scenario": self.scenario,
            "iterations": self.iterations,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "stddev_ms": self.stddev_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "component_breakdown": self.component_breakdown,
            "request_size_bytes": self.request_size_bytes,
            "response_size_bytes": self.response_size_bytes,
            "streaming": self.streaming,
            "throughput_rps": self.throughput_rps,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PerfResult":
        """Deserialize from dictionary."""
        return cls(
            scenario=data["scenario"],
            iterations=data["iterations"],
            mean_ms=data["mean_ms"],
            median_ms=data["median_ms"],
            p95_ms=data["p95_ms"],
            p99_ms=data["p99_ms"],
            stddev_ms=data["stddev_ms"],
            min_ms=data["min_ms"],
            max_ms=data["max_ms"],
            component_breakdown=data.get("component_breakdown", {}),
            request_size_bytes=data.get("request_size_bytes", 0),
            response_size_bytes=data.get("response_size_bytes", 0),
            streaming=data.get("streaming", False),
        )

    @classmethod
    def from_metrics(cls, scenario: str, metrics_list: list[RequestMetrics]) -> "PerfResult":
        """Aggregate metrics into a result.

        Args:
            scenario: Scenario name
            metrics_list: List of individual request metrics

        Returns:
            Aggregated performance result
        """
        latencies = [m.total_latency_ms for m in metrics_list]

        # Calculate statistics
        mean_ms = statistics.mean(latencies)
        median_ms = statistics.median(latencies)
        stddev_ms = statistics.stdev(latencies) if len(latencies) > 1 else 0.0
        min_ms = min(latencies)
        max_ms = max(latencies)

        # Calculate percentiles
        sorted_latencies = sorted(latencies)
        p95_idx = int(len(sorted_latencies) * 0.95)
        p99_idx = int(len(sorted_latencies) * 0.99)
        p95_ms = sorted_latencies[p95_idx] if p95_idx < len(sorted_latencies) else max_ms
        p99_ms = sorted_latencies[p99_idx] if p99_idx < len(sorted_latencies) else max_ms

        # Aggregate component breakdown
        component_breakdown = {}
        if metrics_list:
            # Collect all component names
            all_components = set()
            for m in metrics_list:
                all_components.update(m.strategy_breakdown.keys())

            # Average each component
            for component in all_components:
                values = [m.strategy_breakdown.get(component, 0.0) for m in metrics_list]
                component_breakdown[component] = statistics.mean(values)

        # Average sizes
        avg_req_size = int(statistics.mean([m.request_size_bytes for m in metrics_list])) if metrics_list else 0
        avg_resp_size = int(statistics.mean([m.response_size_bytes for m in metrics_list])) if metrics_list else 0

        streaming = metrics_list[0].first_chunk_ms is not None if metrics_list else False

        return cls(
            scenario=scenario,
            iterations=len(metrics_list),
            mean_ms=mean_ms,
            median_ms=median_ms,
            p95_ms=p95_ms,
            p99_ms=p99_ms,
            stddev_ms=stddev_ms,
            min_ms=min_ms,
            max_ms=max_ms,
            component_breakdown=component_breakdown,
            request_size_bytes=avg_req_size,
            response_size_bytes=avg_resp_size,
            streaming=streaming,
        )
