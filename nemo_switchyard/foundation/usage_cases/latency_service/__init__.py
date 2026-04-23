"""Latency Service routing — V2 usage case.

Production-grade routing for Inference Hub deployments where a central
Latency Service owns heartbeat probing and statistical profiling.
Rather than a monolithic ``NemoSwitchyardStrategy``, this usage case is
implemented as a custom :class:`LLMBackend` that owns:

- a pool of ``OpenAILLMClient`` instances keyed by model ID,
- a thread-safe in-memory health cache,
- a background daemon (:class:`HealthPoller`) that refreshes the cache
  from the external Latency Service,
- endpoint-selection + retry logic on the request hot path.

The backend fits into the standard V2 chain::

    [RequestProcessor*] → LatencyServiceLLMBackend → [ResponseProcessor*] → ResponseTranslator

Request-format translation (Anthropic / Responses API → OpenAI Chat) is
delegated to :class:`ChatRequestTranslationEngine`, so the backend
transparently accepts any inbound format supported by V2.

See ``docs/latency_service_routing_design.md`` for the full design
rationale and ``docs/V2_REFACTOR.md`` for why this lives in
``usage_cases/`` as one backend rather than a separate router processor
+ plain :class:`OpenAILLMBackend`.
"""

from nemo_switchyard.foundation.usage_cases.latency_service.health_poller import (
    EndpointHealthStatus,
    HealthPoller,
)
from nemo_switchyard.foundation.usage_cases.latency_service.latency_service_backend_config import (
    LatencyServiceBackendConfig,
    LatencyServiceEndpoint,
)
from nemo_switchyard.foundation.usage_cases.latency_service.latency_service_llm_backend import (
    LatencyServiceLLMBackend,
)

__all__ = [
    "EndpointHealthStatus",
    "HealthPoller",
    "LatencyServiceBackendConfig",
    "LatencyServiceEndpoint",
    "LatencyServiceLLMBackend",
]
