"""Server configuration for NemoLLMProxy."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import yaml

from ..nemo_llm_proxy_exceptions import NemoLLMProxyYAMLError, NemoLLMProxyConfigError
from ..nemo_llm_proxy_strategy_enum import NemoLLMProxyStrategyEnum
from ..nemo_llm_proxy_config import NemoLLMProxyConfig, STRATEGY_CONFIG_CLASSES


@dataclass
class NemoLLMProxyServerConfig:
    """
    Server configuration for NemoLLMProxy.
    
    Combines server settings (host, port) with the proxy configuration
    (strategies and their configs).
    
    Attributes:
        host: Host address to bind to (default: "0.0.0.0").
        port: Port number to bind to (default: 4000).
        proxy_config: The underlying NemoLLMProxyConfig for strategy chain.
    """
    
    proxy_config: NemoLLMProxyConfig
    host: str = "0.0.0.0"
    port: int = 4000
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "NemoLLMProxyServerConfig":
        """
        Load server configuration from a YAML file.
        
        The YAML file should have the following structure:
        
        ```yaml
        server:
          host: "0.0.0.0"
          port: 4000
        
        strategies:
          - routellm
          - litellm
        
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
            NemoLLMProxyServerConfig instance.
            
        Raises:
            NemoLLMProxyYAMLError: If the file cannot be read or parsed.
            NemoLLMProxyConfigError: If the configuration is invalid.
        """
        path = Path(path)
        
        try:
            with open(path, "r") as f:
                data = yaml.safe_load(f)
        except FileNotFoundError:
            raise NemoLLMProxyYAMLError(f"Configuration file not found: {path}")
        except yaml.YAMLError as e:
            raise NemoLLMProxyYAMLError(f"Error parsing YAML file {path}: {e}")
        
        if data is None:
            raise NemoLLMProxyConfigError("Configuration file is empty")
        
        # Extract server config
        server_data = data.get("server", {})
        host = server_data.get("host", "0.0.0.0")
        port = server_data.get("port", 4000)
        
        # Parse strategies list
        strategies_raw = data.get("strategies", [])
        if not strategies_raw:
            raise NemoLLMProxyConfigError("No strategies specified in configuration")
        
        strategies: list[NemoLLMProxyStrategyEnum] = []
        for strategy_name in strategies_raw:
            try:
                strategy_enum = NemoLLMProxyStrategyEnum(strategy_name)
                strategies.append(strategy_enum)
            except ValueError:
                valid_strategies = [e.value for e in NemoLLMProxyStrategyEnum]
                raise NemoLLMProxyConfigError(
                    f"Unknown strategy '{strategy_name}'. "
                    f"Valid strategies are: {valid_strategies}"
                )
        
        # Parse strategy configs
        strategy_configs_raw = data.get("strategy_configs", {})
        strategy_configs: dict[NemoLLMProxyStrategyEnum, Any] = {}
        
        for strategy_enum in strategies:
            strategy_name = strategy_enum.value
            if strategy_name in strategy_configs_raw:
                config_data = strategy_configs_raw[strategy_name]
                config_class = STRATEGY_CONFIG_CLASSES.get(strategy_enum)
                
                if config_class is not None:
                    try:
                        strategy_configs[strategy_enum] = config_class(**config_data)
                    except TypeError as e:
                        raise NemoLLMProxyConfigError(
                            f"Invalid configuration for strategy '{strategy_name}': {e}"
                        )
                else:
                    # Store raw config for strategies without a config class
                    strategy_configs[strategy_enum] = config_data
        
        # Create the proxy config
        proxy_config = NemoLLMProxyConfig(
            strategies=strategies,
            strategy_configs=strategy_configs
        )
        
        return cls(
            host=host,
            port=port,
            proxy_config=proxy_config,
        )
