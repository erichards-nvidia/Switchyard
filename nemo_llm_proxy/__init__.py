"""
NemoLLMProxy - A chainable LLM proxy service with strategy pattern.

This library provides a drop-in replacement for LiteLLM with support for
intelligent model routing via RouteLLM and extensible strategy chains.
"""

from .nemo_llm_proxy import NemoLLMProxy
from .nemo_llm_proxy_config import NemoLLMProxyConfig
from .nemo_llm_proxy_strategy_enum import NemoLLMProxyStrategyEnum
from .nemo_llm_proxy_routellm_strategy_config import NemoLLMProxyRouteLLMStrategyConfig
from .nemo_llm_proxy_stats_strategy_config import NemoLLMProxyStatsStrategyConfig
from .nemo_llm_proxy_translator_strategy_config import NemoLLMProxyTranslatorStrategyConfig
from .nemo_llm_proxy_exceptions import (
    NemoLLMProxyError,
    NemoLLMProxyConfigError,
    NemoLLMProxyStrategyError,
    NemoLLMProxyStrategyNotFoundError,
    NemoLLMProxyYAMLError,
)

__all__ = [
    # Main classes
    "NemoLLMProxy",
    "NemoLLMProxyConfig",
    "NemoLLMProxyStrategyEnum",
    # Strategy configs
    "NemoLLMProxyRouteLLMStrategyConfig",
    "NemoLLMProxyStatsStrategyConfig",
    "NemoLLMProxyTranslatorStrategyConfig",
    # Exceptions
    "NemoLLMProxyError",
    "NemoLLMProxyConfigError",
    "NemoLLMProxyStrategyError",
    "NemoLLMProxyStrategyNotFoundError",
    "NemoLLMProxyYAMLError",
]

__version__ = "0.1.0"
