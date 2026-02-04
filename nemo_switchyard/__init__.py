"""
NemoSwitchyard - A chainable LLM proxy service with strategy pattern.

This library provides a drop-in replacement for LiteLLM with support for
intelligent model routing via RouteLLM and extensible strategy chains.
"""

from nemo_switchyard.nemo_switchyard import NemoSwitchyard
from nemo_switchyard.nemo_switchyard_routellm_strategy_config import NemoSwitchyardRouteLLMStrategyConfig
from nemo_switchyard.nemo_switchyard_stats_strategy_config import NemoSwitchyardStatsStrategyConfig
from nemo_switchyard.nemo_switchyard_translator_strategy_config import NemoSwitchyardTranslatorStrategyConfig
from nemo_switchyard.nemo_switchyard_rl_data_logging_strategy_config import (
    NemoSwitchyardRLDataLoggingStrategyConfig,
    RLDataFormat,
)
from nemo_switchyard.nemo_switchyard_streaming_data_logging_strategy_config import (
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
    LogEntryProcessorType,
)
from nemo_switchyard.processor import (
    LogEntryProcessor,
    ProcessorInput,
    MessageHistoryProcessor,
    PairProcessor,
)
from nemo_switchyard.nemo_switchyard_model_comparison_strategy_config import (
    NemoSwitchyardModelComparisonStrategyConfig,
)
from nemo_switchyard.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.nemo_switchyard_exceptions import (
    NemoSwitchyardError,
    NemoSwitchyardConfigError,
    NemoSwitchyardStrategyError,
    NemoSwitchyardStrategyNotFoundError,
)
from nemo_switchyard.strategy import (
    NemoSwitchyardStrategy,
    NemoSwitchyardRouteLLMStrategy,
    NemoSwitchyardStatsStrategy,
    NemoSwitchyardAnthropicToOpenAIStrategy,
    NemoSwitchyardOpenAIToAnthropicStrategy,
    NemoSwitchyardRLDataLoggingStrategy,
    NemoSwitchyardStreamingDataLoggingStrategy,
    NemoSwitchyardNoOpStrategy,
    NemoSwitchyardModelComparisonStrategy,
    NemoSwitchyardRequestBufferStrategy,
)


def __getattr__(name: str):
    """Lazy import for classes with optional dependencies."""
    if name == "NemoSwitchyardLiteLLMStrategy":
        from nemo_switchyard.strategy import NemoSwitchyardLiteLLMStrategy
        return NemoSwitchyardLiteLLMStrategy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # Main classes
    "NemoSwitchyard",
    # Strategy classes
    "NemoSwitchyardStrategy",
    "NemoSwitchyardRouteLLMStrategy",
    "NemoSwitchyardLiteLLMStrategy",
    "NemoSwitchyardStatsStrategy",
    "NemoSwitchyardAnthropicToOpenAIStrategy",
    "NemoSwitchyardOpenAIToAnthropicStrategy",
    "NemoSwitchyardRLDataLoggingStrategy",
    "NemoSwitchyardStreamingDataLoggingStrategy",
    "NemoSwitchyardNoOpStrategy",
    "NemoSwitchyardModelComparisonStrategy",
    "NemoSwitchyardRequestBufferStrategy",
    # Processor classes
    "LogEntryProcessor",
    "ProcessorInput",
    "MessageHistoryProcessor",
    "PairProcessor",
    # Strategy configs
    "NemoSwitchyardRouteLLMStrategyConfig",
    "NemoSwitchyardStatsStrategyConfig",
    "NemoSwitchyardTranslatorStrategyConfig",
    "NemoSwitchyardRLDataLoggingStrategyConfig",
    "RLDataFormat",
    "NemoSwitchyardStreamingDataLoggingStrategyConfig",
    "LogEntryProcessorType",
    "NemoSwitchyardModelComparisonStrategyConfig",
    "NemoSwitchyardOpenAIClientStrategyConfig",
    # Exceptions
    "NemoSwitchyardError",
    "NemoSwitchyardConfigError",
    "NemoSwitchyardStrategyError",
    "NemoSwitchyardStrategyNotFoundError",
]

__version__ = "0.1.0"
