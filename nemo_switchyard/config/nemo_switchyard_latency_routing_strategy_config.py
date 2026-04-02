"""Configuration for the Latency Routing strategy."""

from __future__ import annotations

from dataclasses import dataclass, field

from nemo_switchyard.config.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)


@dataclass
class NemoSwitchyardLatencyRoutingStrategyConfig:
    """Configuration for :class:`NemoSwitchyardLatencyRoutingStrategy`.

    Attributes:
        endpoints: One-to-N backend endpoint configs, each an OpenAI client config.
            All must serve the same model.
        model: Model override applied to all endpoints whose own model is None.
        degradation_threshold_s: Absolute latency (seconds) above which an endpoint
            is marked degraded.
        relative_factor: An endpoint is degraded when its latency exceeds
            ``relative_factor * best_latency`` across all endpoints.
        probe_interval_s: Seconds before a degraded endpoint is probed with
            a real user request.
        staleness_threshold_s: Seconds after which a healthy endpoint's status
            reverts to unknown (stale measurement).
        max_retries: On error, retry on a different endpoint up to this many times.
        warmup_requests: Minimum requests before an endpoint can be marked degraded.
    """

    endpoints: list[NemoSwitchyardOpenAIClientStrategyConfig] = field(default_factory=list)
    model: str | None = None
    degradation_threshold_s: float = 10.0
    relative_factor: float = 3.0
    probe_interval_s: float = 60.0
    staleness_threshold_s: float = 120.0
    max_retries: int = 2
    warmup_requests: int = 2
