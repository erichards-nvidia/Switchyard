"""
NemoSwitchyard - A chainable LLM proxy service with strategy pattern.

This library provides an extensible LLM proxy with support for
intelligent model routing via RouteLLM and extensible strategy chains.
"""

from nemo_switchyard.config.nemo_switchyard_latency_routing_strategy_config import (
    NemoSwitchyardLatencyRoutingStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_model_comparison_strategy_config import (
    NemoSwitchyardModelComparisonStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_orchestrator_strategy_config import (
    ModelDescriptor,
    NemoSwitchyardOrchestratorStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_routellm_strategy_config import (
    ModelBackendConfig,
    NemoSwitchyardRouteLLMStrategyConfig,
    ReasoningEffortPolicy,
)
from nemo_switchyard.config.nemo_switchyard_stats_strategy_config import (
    NemoSwitchyardStatsStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_streaming_data_logging_strategy_config import (
    LogEntryProcessorType,
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_translator_strategy_config import (
    NemoSwitchyardTranslatorStrategyConfig,
)
from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.core.nemo_switchyard_exceptions import (
    NemoSwitchyardConfigError,
    NemoSwitchyardError,
    NemoSwitchyardStrategyError,
    NemoSwitchyardStrategyNotFoundError,
)
from nemo_switchyard.core.nemo_switchyard_recipes import NemoSwitchyardRecipes, RecipeName
from nemo_switchyard.processor import (
    LogEntryProcessor,
    MessageHistoryProcessor,
    PairProcessor,
    ProcessorInput,
)
from nemo_switchyard.strategy import (
    NemoSwitchyardAnthropicToOpenAIStrategy,
    NemoSwitchyardLatencyRoutingStrategy,
    NemoSwitchyardModelComparisonStrategy,
    NemoSwitchyardNoOpStrategy,
    NemoSwitchyardOpenAIToAnthropicStrategy,
    NemoSwitchyardOrchestratorStrategy,
    NemoSwitchyardRequestBufferStrategy,
    NemoSwitchyardRouteLLMStrategy,
    NemoSwitchyardStatsStrategy,
    NemoSwitchyardStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
)

__all__ = [
    # Main classes
    "NemoSwitchyard",
    "NemoSwitchyardRecipes",
    "RecipeName",
    # Strategy classes
    "NemoSwitchyardStrategy",
    "NemoSwitchyardRouteLLMStrategy",
    "NemoSwitchyardStatsStrategy",
    "NemoSwitchyardAnthropicToOpenAIStrategy",
    "NemoSwitchyardOpenAIToAnthropicStrategy",
    "NemoSwitchyardStreamingDataLoggingStrategy",
    "NemoSwitchyardNoOpStrategy",
    "NemoSwitchyardModelComparisonStrategy",
    "NemoSwitchyardOrchestratorStrategy",
    "NemoSwitchyardRequestBufferStrategy",
    # Processor classes
    "LogEntryProcessor",
    "ProcessorInput",
    "MessageHistoryProcessor",
    "PairProcessor",
    # Strategy configs
    "ModelBackendConfig",
    "ReasoningEffortPolicy",
    "NemoSwitchyardRouteLLMStrategyConfig",
    "NemoSwitchyardStatsStrategyConfig",
    "NemoSwitchyardTranslatorStrategyConfig",
    "NemoSwitchyardStreamingDataLoggingStrategyConfig",
    "LogEntryProcessorType",
    "NemoSwitchyardModelComparisonStrategyConfig",
    "NemoSwitchyardOpenAIClientStrategyConfig",
    "NemoSwitchyardLatencyRoutingStrategy",
    "NemoSwitchyardLatencyRoutingStrategyConfig",
    "NemoSwitchyardOrchestratorStrategyConfig",
    "ModelDescriptor",
    # Exceptions
    "NemoSwitchyardError",
    "NemoSwitchyardConfigError",
    "NemoSwitchyardStrategyError",
    "NemoSwitchyardStrategyNotFoundError",
]

__version__ = "0.1.0"
