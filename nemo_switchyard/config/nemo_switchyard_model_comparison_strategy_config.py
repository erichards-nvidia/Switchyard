"""Configuration for the Model Comparison strategy."""

from dataclasses import dataclass
from typing import Optional

from nemo_switchyard.config.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)


@dataclass
class NemoSwitchyardModelComparisonStrategyConfig:
    """
    Configuration for NemoSwitchyardModelComparisonStrategy.

    This config controls A/B testing between two models, randomly sampling
    traffic and logging comparison results for offline analysis.

    Attributes:
        base_model_config: Configuration for the primary/base model that always
            receives the request and whose response is returned to the user.
        comparison_model_config: Configuration for the comparison model that
            receives requests when sampled.
        sampling_rate: Percentage of traffic to send to both models (0.0-1.0).
            For example, 0.1 means 10% of requests go to both models.
        log_dir: Directory to store JSONL comparison log files.
        buffer_size: Number of entries to buffer before flushing to disk.
        flush_interval: Seconds between periodic flushes.
        include_streaming_content: Whether to log content from streaming responses.
        comparison_timeout: Optional timeout for the comparison model call in seconds.
            If the comparison model takes longer, its call may be abandoned but the
            base model response is still returned. None means no timeout.
        daily_rotation: Whether to rotate log files daily.
        max_content_length: Max content length before truncation (None = unlimited).
    """

    base_model_config: NemoSwitchyardOpenAIClientStrategyConfig
    comparison_model_config: NemoSwitchyardOpenAIClientStrategyConfig
    sampling_rate: float = 0.1  # 10% by default
    log_dir: str = "./logs/model_comparison"
    buffer_size: int = 50
    flush_interval: float = 10.0
    include_streaming_content: bool = True
    comparison_timeout: Optional[float] = None
    daily_rotation: bool = True
    max_content_length: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if not 0.0 <= self.sampling_rate <= 1.0:
            raise ValueError(
                f"sampling_rate must be between 0.0 and 1.0, got {self.sampling_rate}"
            )
        if self.buffer_size < 1:
            raise ValueError(f"buffer_size must be at least 1, got {self.buffer_size}")
        if self.flush_interval <= 0:
            raise ValueError(
                f"flush_interval must be positive, got {self.flush_interval}"
            )
