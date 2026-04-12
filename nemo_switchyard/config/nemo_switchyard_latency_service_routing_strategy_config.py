"""Configuration for the Latency Service Routing strategy."""

from __future__ import annotations

from dataclasses import dataclass, field

from nemo_switchyard.config.openai_client import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)


@dataclass
class NemoSwitchyardLatencyServiceRoutingStrategyConfig:
    """Configuration for :class:`NemoSwitchyardLatencyServiceRoutingStrategy`.

    Each entry in ``endpoints`` describes one LLM backend.  The ``model``
    field on each endpoint config is the unique key — it identifies the
    endpoint both in the Switchyard health cache and in the Latency
    Service health API.

    This mirrors the RouteLLM pattern where model IDs are the primary
    routing key.

    Attributes:
        latency_service_url: Base URL of the Latency Service
            (e.g., ``"http://latency-service.inference-hub.svc:8080"``).
        endpoints: LLM backend configs.  Each must have a unique, non-None
            ``model`` field — this is the key used by the Latency Service.
        poll_interval_s: How often to refresh health from the Latency Service.
            Health is cached between polls.
        poll_timeout_s: Timeout for the health API call.
        max_retries: On error, retry on a different endpoint up to this many times.
    """

    latency_service_url: str = ""
    endpoints: list[NemoSwitchyardOpenAIClientStrategyConfig] = field(
        default_factory=list,
    )
    poll_interval_s: float = 10.0
    poll_timeout_s: float = 5.0
    max_retries: int = 2
