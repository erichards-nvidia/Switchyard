"""
AdaptiveLLMProxy - A chainable LLM proxy service with strategy pattern.

This library provides a drop-in replacement for LiteLLM with support for
intelligent model routing via RouteLLM and extensible strategy chains.
"""

from adaptive_llm_proxy.adaptive_llm_proxy import AdaptiveLLMProxy
from adaptive_llm_proxy.adaptive_llm_proxy_config import AdaptiveLLMProxyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_strategy_enum import AdaptiveLLMProxyStrategyEnum
from adaptive_llm_proxy.adaptive_llm_proxy_routellm_strategy_config import AdaptiveLLMProxyRouteLLMStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_stats_strategy_config import AdaptiveLLMProxyStatsStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_translator_strategy_config import AdaptiveLLMProxyTranslatorStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_rl_data_logging_strategy_config import (
    AdaptiveLLMProxyRLDataLoggingStrategyConfig,
    RLDataFormat,
)
from adaptive_llm_proxy.adaptive_llm_proxy_exceptions import (
    AdaptiveLLMProxyError,
    AdaptiveLLMProxyConfigError,
    AdaptiveLLMProxyStrategyError,
    AdaptiveLLMProxyStrategyNotFoundError,
    AdaptiveLLMProxyYAMLError,
)
from adaptive_llm_proxy.strategy import (
    AdaptiveLLMProxyStrategy,
    AdaptiveLLMProxyRouteLLMStrategy,
    AdaptiveLLMProxyLiteLLMStrategy,
    AdaptiveLLMProxyStatsStrategy,
    AdaptiveLLMProxyAnthropicToOpenAIStrategy,
    AdaptiveLLMProxyOpenAIToAnthropicStrategy,
    AdaptiveLLMProxyRLDataLoggingStrategy,
)

__all__ = [
    # Main classes
    "AdaptiveLLMProxy",
    "AdaptiveLLMProxyConfig",
    "AdaptiveLLMProxyStrategyEnum",
    # Strategy classes
    "AdaptiveLLMProxyStrategy",
    "AdaptiveLLMProxyRouteLLMStrategy",
    "AdaptiveLLMProxyLiteLLMStrategy",
    "AdaptiveLLMProxyStatsStrategy",
    "AdaptiveLLMProxyAnthropicToOpenAIStrategy",
    "AdaptiveLLMProxyOpenAIToAnthropicStrategy",
    "AdaptiveLLMProxyRLDataLoggingStrategy",
    # Strategy configs
    "AdaptiveLLMProxyRouteLLMStrategyConfig",
    "AdaptiveLLMProxyStatsStrategyConfig",
    "AdaptiveLLMProxyTranslatorStrategyConfig",
    "AdaptiveLLMProxyRLDataLoggingStrategyConfig",
    "RLDataFormat",
    # Exceptions
    "AdaptiveLLMProxyError",
    "AdaptiveLLMProxyConfigError",
    "AdaptiveLLMProxyStrategyError",
    "AdaptiveLLMProxyStrategyNotFoundError",
    "AdaptiveLLMProxyYAMLError",
]

__version__ = "0.1.0"
