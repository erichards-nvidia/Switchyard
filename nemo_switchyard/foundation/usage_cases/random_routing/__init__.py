"""Random routing — V2 usage case.

Drop-in replacement for V1's ``NemoSwitchyardRouteLLMStrategy`` with
``router_type="random"``, built on the V2 four-role chain.  Rolls a
weighted coin per request and delegates to one of two inner
:class:`LLMBackend` tiers — no RouteLLM, no HuggingFace, no LiteLLM.

Token usage is recorded by :class:`StatsResponseProcessor` downstream
in the chain.  Wire stats into every chain that uses this backend::

    from nemo_switchyard.foundation.infra.live_stats_collector import LiveStatsCollector
    from nemo_switchyard.foundation.infra.stats_response_processor import StatsResponseProcessor

    collector = LiveStatsCollector()
    switchyard = SwitchyardV2(
        backend=RandomRoutingLLMBackend(config),
        response_processors=[StatsResponseProcessor(collector)],
        ...
    )

See ``docs/random_routing_v2_design.md`` for the full design rationale.
"""

from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_config import (
    BackendFormat,
    RandomRoutingConfig,
    RandomRoutingTier,
)
from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_llm_backend import (
    RandomRoutingLLMBackend,
)
from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_presets import (
    RandomRoutingPresets,
)
from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_stats import (
    ModelTokenStats,
    RoutingStats,
)

__all__ = [
    "BackendFormat",
    "ModelTokenStats",
    "RandomRoutingConfig",
    "RandomRoutingLLMBackend",
    "RandomRoutingPresets",
    "RandomRoutingTier",
    "RoutingStats",
]
