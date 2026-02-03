"""Strategy subpackage for NemoSwitchyard.

Strategies with optional dependencies use lazy imports to avoid ImportError
when the optional package is not installed. Access them via:
    from nemo_switchyard.strategy import NemoSwitchyardLiteLLMStrategy

This will raise ImportError with a helpful message if litellm is not installed.
"""

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy
from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import NemoSwitchyardRouteLLMStrategy
from nemo_switchyard.strategy.nemo_switchyard_openai_client_strategy import NemoSwitchyardOpenAIClientStrategy
from nemo_switchyard.strategy.nemo_switchyard_stats_strategy import NemoSwitchyardStatsStrategy
from nemo_switchyard.strategy.nemo_switchyard_anthropic_to_openai_strategy import NemoSwitchyardAnthropicToOpenAIStrategy
from nemo_switchyard.strategy.nemo_switchyard_openai_to_anthropic_strategy import NemoSwitchyardOpenAIToAnthropicStrategy
from nemo_switchyard.strategy.nemo_switchyard_rl_data_logging_strategy import NemoSwitchyardRLDataLoggingStrategy
from nemo_switchyard.strategy.nemo_switchyard_streaming_data_logging_strategy import NemoSwitchyardStreamingDataLoggingStrategy
from nemo_switchyard.strategy.nemo_switchyard_noop_strategy import NemoSwitchyardNoOpStrategy
from nemo_switchyard.strategy.nemo_switchyard_debug_strategy import NemoSwitchyardDebugStrategy
from nemo_switchyard.strategy.nemo_switchyard_request_buffer_strategy import NemoSwitchyardRequestBufferStrategy
from nemo_switchyard.strategy.nemo_switchyard_model_comparison_strategy import NemoSwitchyardModelComparisonStrategy


def __getattr__(name: str):
    """Lazy import for strategies with optional dependencies."""
    if name == "NemoSwitchyardLiteLLMStrategy":
        try:
            from nemo_switchyard.strategy.nemo_switchyard_litellm_strategy import (
                NemoSwitchyardLiteLLMStrategy,
            )
            return NemoSwitchyardLiteLLMStrategy
        except ImportError as e:
            raise ImportError(
                f"NemoSwitchyardLiteLLMStrategy requires litellm. "
                f"Install with: pip install nemo-switchyard[litellm]"
            ) from e
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "NemoSwitchyardStrategy",
    "NemoSwitchyardRouteLLMStrategy",
    "NemoSwitchyardLiteLLMStrategy",
    "NemoSwitchyardOpenAIClientStrategy",
    "NemoSwitchyardStatsStrategy",
    "NemoSwitchyardAnthropicToOpenAIStrategy",
    "NemoSwitchyardOpenAIToAnthropicStrategy",
    "NemoSwitchyardRLDataLoggingStrategy",
    "NemoSwitchyardStreamingDataLoggingStrategy",
    "NemoSwitchyardNoOpStrategy",
    "NemoSwitchyardDebugStrategy",
    "NemoSwitchyardRequestBufferStrategy",
    "NemoSwitchyardModelComparisonStrategy",
]
