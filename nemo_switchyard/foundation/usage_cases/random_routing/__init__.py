"""Random routing — V2 usage case.

Drop-in replacement for V1's ``NemoSwitchyardRouteLLMStrategy`` with
``router_type="random"``, built on the V2 four-role chain.  Rolls a
weighted coin per request and delegates to one of two inner
:class:`LLMBackend` tiers — no RouteLLM, no HuggingFace, no LiteLLM.

The backend fits into the standard V2 chain::

    [RequestProcessor*] → RandomRoutingLLMBackend → [ResponseProcessor*] → ResponseTranslator

Configuration is a single :class:`RandomRoutingConfig` value with two
:class:`BackendTier` entries.  Each tier picks its own wire
format via :class:`BackendFormat` — strong and weak can mix OpenAI
Chat Completions and Anthropic-native ``/v1/messages`` freely, because
each tier's inner :class:`LLMBackend` owns its own format
normalisation via :class:`ChatRequestTranslationEngine`.

Token usage and latency are recorded by :class:`StatsResponseProcessor`
and :class:`StatsLLMBackend` downstream in the chain (when
``enable_stats=True`` in the config).

See ``docs/random_routing_v2_design.md`` for the full design rationale.
"""

# Backend + config moved to ``foundation/infra/backends/`` — they are
# generic infra (the multi-tier router base class lives there too).
# Re-exported here for back-compat with existing
# ``from nemo_switchyard.foundation.usage_cases.random_routing import …``
# call sites.
from nemo_switchyard.foundation.infra.backends.backend_tier import (
    BackendFormat,
    BackendTier,
)
from nemo_switchyard.foundation.infra.backends.random_routing_llm_backend import (
    CTX_RANDOM_ROUTING_TIER,
    RandomRoutingLLMBackend,
)
from nemo_switchyard.foundation.infra.factories.random_routing import (
    RandomRoutingConfig,
)
from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_presets import (
    RandomRoutingPresets,
)
from nemo_switchyard.foundation.usage_cases.random_routing.random_routing_stats import (
    ModelTokenStats,
    RoutingStats,
)

__all__ = [
    "CTX_RANDOM_ROUTING_TIER",
    "BackendFormat",
    "ModelTokenStats",
    "RandomRoutingConfig",
    "RandomRoutingLLMBackend",
    "RandomRoutingPresets",
    "BackendTier",
    "RoutingStats",
]
