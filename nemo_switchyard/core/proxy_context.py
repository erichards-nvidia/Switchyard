"""ProxyContext for sharing data between strategies in the chain."""

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Metadata key constants
# ---------------------------------------------------------------------------
# Use these instead of bare strings to avoid silent typos and to make
# cross-strategy key contracts discoverable at import time.

#: Stores a deep-copy of the incoming request dict.
#: Written by :class:`~nemo_switchyard.strategy.request_buffer.NemoSwitchyardRequestBufferStrategy`.
CTX_ORIGINAL_REQUEST = "original_request"

#: Model that was actually used for the LLM call, after any routing/override.
#: Written by OpenAIClientStrategy, RouteLLMStrategy, and OrchestratorStrategy.
CTX_PROXY_ACTUAL_MODEL = "_proxy_actual_model"

#: Routing metadata dict produced by RouteLLMStrategy (score, thresholds, etc.).
CTX_ROUTING = "_routing"

#: Routing decision dict produced by PluginRouterStrategy.
CTX_ROUTING_DECISION = "routing_decision"

#: Original inbound format stored by OpenAI-to-Anthropic translation strategy.
CTX_ORIGINAL_FORMAT = "_original_format"

#: Original model name stored by OpenAI-to-Anthropic translation strategy.
CTX_ORIGINAL_MODEL = "_original_model"

#: Target wire format chosen by a router (e.g. random routing, RouteLLM).
#: Written by router :class:`RequestProcessor` implementations on the IGW
#: path; read by :class:`FormatTranslateRequestProcessor`. Value is a
#: :class:`ChatRequestType` member or absent (no translation needed).
CTX_TARGET_FORMAT = "_target_format"


@dataclass
class ProxyContext:
    """
    Shared context passed through the strategy chain.

    This is a generic metadata container that strategies can use to share data.
    The proxy creates it at the start of each request and passes it to all strategies.

    Prefer the module-level ``CTX_*`` constants over bare string keys to avoid
    silent typos and make cross-strategy contracts discoverable.

    Example:
        from nemo_switchyard.core.proxy_context import CTX_ORIGINAL_REQUEST
        ctx.metadata[CTX_ORIGINAL_REQUEST] = kwargs.copy()
        ctx.metadata["my_custom_data"] = {"key": "value"}
    """

    metadata: dict[str, Any] = field(default_factory=dict)
