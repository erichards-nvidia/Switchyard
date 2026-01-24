"""Configuration for the Stats tracking strategy."""

from dataclasses import dataclass


@dataclass
class AdaptiveLLMProxyStatsStrategyConfig:
    """
    Configuration for AdaptiveLLMProxyStatsStrategy.

    This config controls how the stats strategy logs and tracks token usage.

    Attributes:
        log_per_request: If True, log stats for each request to console.
        include_model_info: If True, track stats per model.
        include_timestamps: If True, include timestamps in stats.
    """

    log_per_request: bool = False
    include_model_info: bool = True
    include_timestamps: bool = False
