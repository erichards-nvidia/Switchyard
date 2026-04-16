"""Config subpackage — strategy configuration dataclasses.

Deprecated Agents SDK config types (``ModelDescriptor``,
``NemoSwitchyardAgentsSdkOrchestratorStrategyConfig``, ``SpecialistAgentSpec``,
``OrchestratorRoles``) live in :mod:`nemo_switchyard.deprecated.agents_sdk`
and are still re-exported from the top-level :mod:`nemo_switchyard`
package for backward compatibility.
"""

from nemo_switchyard.config.debug import (
    NemoSwitchyardDebugStrategyConfig,
)
from nemo_switchyard.config.latency_routing import (
    NemoSwitchyardLatencyRoutingStrategyConfig,
)
from nemo_switchyard.config.model_comparison import (
    NemoSwitchyardModelComparisonStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_latency_service_routing_strategy_config import (
    NemoSwitchyardLatencyServiceRoutingStrategyConfig,
)
from nemo_switchyard.config.openai_client import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.config.orchestrator.langgraph import (
    LangGraphCheckpointerConfig,
    LangGraphNodeConfig,
    MCPServerSpec,
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
)
from nemo_switchyard.config.plugin_router import (
    PluginRouterStrategyConfig,
)
from nemo_switchyard.config.routellm import (
    ModelBackendConfig,
    ModelConfig,
    NemoSwitchyardRouteLLMStrategyConfig,
    ReasoningEffortPolicy,
    RouteLLMConfigPreset,
)
from nemo_switchyard.config.stats import (
    NemoSwitchyardStatsStrategyConfig,
)
from nemo_switchyard.config.streaming_data_logging import (
    LogFormatterType,
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)
from nemo_switchyard.config.translator import (
    NemoSwitchyardTranslatorStrategyConfig,
)

__all__ = [
    "NemoSwitchyardDebugStrategyConfig",
    "NemoSwitchyardLatencyRoutingStrategyConfig",
    "NemoSwitchyardModelComparisonStrategyConfig",
    "NemoSwitchyardOpenAIClientStrategyConfig",
    "LangGraphCheckpointerConfig",
    "LangGraphNodeConfig",
    "MCPServerSpec",
    "NemoSwitchyardLangGraphOrchestratorStrategyConfig",
    "PluginRouterStrategyConfig",
    "ModelBackendConfig",
    "ModelConfig",
    "NemoSwitchyardRouteLLMStrategyConfig",
    "ReasoningEffortPolicy",
    "RouteLLMConfigPreset",
    "NemoSwitchyardStatsStrategyConfig",
    "LogFormatterType",
    "NemoSwitchyardStreamingDataLoggingStrategyConfig",
    "NemoSwitchyardLatencyRoutingStrategyConfig",
    "NemoSwitchyardLatencyServiceRoutingStrategyConfig",
    "NemoSwitchyardTranslatorStrategyConfig",
]
