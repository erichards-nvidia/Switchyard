"""Strategy subpackage for NemoSwitchyard.

The deprecated Agents SDK orchestrator strategy lives in
:mod:`nemo_switchyard.deprecated.agents_sdk` and is still re-exported
from the top-level :mod:`nemo_switchyard` package for backward
compatibility.
"""

from nemo_switchyard.strategy.anthropic_to_openai import (
    NemoSwitchyardAnthropicToOpenAIStrategy,
)
from nemo_switchyard.strategy.base import NemoSwitchyardStrategy
from nemo_switchyard.strategy.debug import NemoSwitchyardDebugStrategy
from nemo_switchyard.strategy.latency_routing import (
    NemoSwitchyardLatencyRoutingStrategy,
)
from nemo_switchyard.strategy.model_comparison import (
    NemoSwitchyardModelComparisonStrategy,
)
from nemo_switchyard.strategy.nemo_switchyard_latency_service_routing_strategy import (
    NemoSwitchyardLatencyServiceRoutingStrategy,
)
from nemo_switchyard.strategy.noop import NemoSwitchyardNoOpStrategy
from nemo_switchyard.strategy.openai_client import (
    NemoSwitchyardOpenAIClientStrategy,
)
from nemo_switchyard.strategy.openai_to_anthropic import (
    NemoSwitchyardOpenAIToAnthropicStrategy,
)
from nemo_switchyard.strategy.orchestrator.langgraph import (
    NemoSwitchyardLangGraphOrchestratorStrategy,
)
from nemo_switchyard.strategy.plugin_router import (
    NemoSwitchyardPluginRouterStrategy,
)
from nemo_switchyard.strategy.request_buffer import (
    NemoSwitchyardRequestBufferStrategy,
)
from nemo_switchyard.strategy.request_preparation_mixin import RequestPreparationMixin
from nemo_switchyard.strategy.routellm import (
    NemoSwitchyardRouteLLMStrategy,
)
from nemo_switchyard.strategy.stats import NemoSwitchyardStatsStrategy
from nemo_switchyard.strategy.streaming_data_logging import (
    NemoSwitchyardStreamingDataLoggingStrategy,
)

__all__ = [
    "NemoSwitchyardStrategy",
    "NemoSwitchyardRouteLLMStrategy",
    "NemoSwitchyardOpenAIClientStrategy",
    "NemoSwitchyardStatsStrategy",
    "NemoSwitchyardAnthropicToOpenAIStrategy",
    "NemoSwitchyardOpenAIToAnthropicStrategy",
    "NemoSwitchyardStreamingDataLoggingStrategy",
    "NemoSwitchyardNoOpStrategy",
    "NemoSwitchyardDebugStrategy",
    "NemoSwitchyardRequestBufferStrategy",
    "NemoSwitchyardModelComparisonStrategy",
    "NemoSwitchyardPluginRouterStrategy",
    "NemoSwitchyardLangGraphOrchestratorStrategy",
    "NemoSwitchyardLatencyRoutingStrategy",
    "NemoSwitchyardLatencyServiceRoutingStrategy",
    "RequestPreparationMixin",
]
