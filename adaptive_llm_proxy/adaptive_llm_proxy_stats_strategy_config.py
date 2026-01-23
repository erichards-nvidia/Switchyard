"""Configuration for the Stats tracking strategy."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import yaml

from adaptive_llm_proxy.adaptive_llm_proxy_exceptions import AdaptiveLLMProxyYAMLError


@dataclass
class AdaptiveLLMProxyStatsStrategyConfig:
    """
    Configuration for AdaptiveLLMProxyStatsStrategy.
    
    This config controls how the stats strategy logs and tracks token usage.
    
    Attributes:
        log_per_request: If True, log stats for each request to console.
        include_model_info: If True, track stats per model.
        include_timestamps: If True, include timestamps in stats.
    """
    
    log_per_request: bool = False
    include_model_info: bool = True
    include_timestamps: bool = False
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "AdaptiveLLMProxyStatsStrategyConfig":
        """
        Load configuration from a YAML file.
        
        Args:
            path: Path to the YAML configuration file.
            
        Returns:
            AdaptiveLLMProxyStatsStrategyConfig instance.
            
        Raises:
            AdaptiveLLMProxyYAMLError: If the file cannot be read or parsed.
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
            data = {}
        
        return cls(**data)
