"""Main configuration for AdaptiveLLMProxy."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import yaml

from adaptive_llm_proxy.adaptive_llm_proxy_exceptions import AdaptiveLLMProxyYAMLError, AdaptiveLLMProxyConfigError
from adaptive_llm_proxy.adaptive_llm_proxy_strategy_enum import AdaptiveLLMProxyStrategyEnum
from adaptive_llm_proxy.adaptive_llm_proxy_routellm_strategy_config import AdaptiveLLMProxyRouteLLMStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_stats_strategy_config import AdaptiveLLMProxyStatsStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_translator_strategy_config import AdaptiveLLMProxyTranslatorStrategyConfig
from adaptive_llm_proxy.adaptive_llm_proxy_rl_data_logging_strategy_config import AdaptiveLLMProxyRLDataLoggingStrategyConfig


# Mapping from strategy enum to its config class
# Note: LITELLM strategy doesn't need config - it uses standard LiteLLM env vars
STRATEGY_CONFIG_CLASSES: dict[AdaptiveLLMProxyStrategyEnum, type] = {
    AdaptiveLLMProxyStrategyEnum.ROUTELLM: AdaptiveLLMProxyRouteLLMStrategyConfig,
    AdaptiveLLMProxyStrategyEnum.STATS: AdaptiveLLMProxyStatsStrategyConfig,
    AdaptiveLLMProxyStrategyEnum.ANTHROPIC_TO_OPENAI: AdaptiveLLMProxyTranslatorStrategyConfig,
    AdaptiveLLMProxyStrategyEnum.OPENAI_TO_ANTHROPIC: AdaptiveLLMProxyTranslatorStrategyConfig,
    AdaptiveLLMProxyStrategyEnum.RL_DATA_LOGGING: AdaptiveLLMProxyRLDataLoggingStrategyConfig,
}


@dataclass
class AdaptiveLLMProxyConfig:
    """
    Main configuration for AdaptiveLLMProxy.
    
    Attributes:
        strategies: List of strategy enums in execution order.
        strategy_configs: Mapping from strategy enum to its configuration.
    """
    
    strategies: list[AdaptiveLLMProxyStrategyEnum]
    strategy_configs: dict[AdaptiveLLMProxyStrategyEnum, Any] = field(default_factory=dict)
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "AdaptiveLLMProxyConfig":
        """
        Load configuration from a YAML file.
        
        The YAML file should have the following structure:
        
        ```yaml
        strategies:
          - routellm
        
        strategy_configs:
          routellm:
            router_type: mf
            strong_model: gpt-4
            weak_model: gpt-3.5-turbo
            threshold: 0.5
        ```
        
        Args:
            path: Path to the YAML configuration file.
            
        Returns:
            AdaptiveLLMProxyConfig instance.
            
        Raises:
            AdaptiveLLMProxyYAMLError: If the file cannot be read or parsed.
            AdaptiveLLMProxyConfigError: If the configuration is invalid.
        """
        path = Path(path)
        
        try:
            with open(path, "r") as f:
                data = yaml.safe_load(f)
        except FileNotFoundError:
            raise AdaptiveLLMProxyYAMLError(f"Configuration file not found: {path}")
        except yaml.YAMLError as e:
            raise AdaptiveLLMProxyYAMLError(f"Error parsing YAML file {path}: {e}")
        
        if data is None:
            raise AdaptiveLLMProxyConfigError("Configuration file is empty")
        
        # Parse strategies list
        strategies_raw = data.get("strategies", [])
        if not strategies_raw:
            raise AdaptiveLLMProxyConfigError("No strategies specified in configuration")
        
        strategies: list[AdaptiveLLMProxyStrategyEnum] = []
        for strategy_name in strategies_raw:
            try:
                strategy_enum = AdaptiveLLMProxyStrategyEnum(strategy_name)
                strategies.append(strategy_enum)
            except ValueError:
                valid_strategies = [e.value for e in AdaptiveLLMProxyStrategyEnum]
                raise AdaptiveLLMProxyConfigError(
                    f"Unknown strategy '{strategy_name}'. "
                    f"Valid strategies are: {valid_strategies}"
                )
        
        # Parse strategy configs
        strategy_configs_raw = data.get("strategy_configs", {})
        strategy_configs: dict[AdaptiveLLMProxyStrategyEnum, Any] = {}
        
        for strategy_enum in strategies:
            strategy_name = strategy_enum.value
            if strategy_name in strategy_configs_raw:
                config_data = strategy_configs_raw[strategy_name]
                config_class = STRATEGY_CONFIG_CLASSES.get(strategy_enum)
                
                if config_class is not None:
                    try:
                        strategy_configs[strategy_enum] = config_class(**config_data)
                    except TypeError as e:
                        raise AdaptiveLLMProxyConfigError(
                            f"Invalid configuration for strategy '{strategy_name}': {e}"
                        )
                else:
                    # Store raw config for unknown strategies
                    strategy_configs[strategy_enum] = config_data
        
        return cls(strategies=strategies, strategy_configs=strategy_configs)
