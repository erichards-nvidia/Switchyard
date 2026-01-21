"""Configuration for the Stats tracking strategy."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import yaml

from .nemo_llm_proxy_exceptions import NemoLLMProxyYAMLError


@dataclass
class NemoLLMProxyStatsStrategyConfig:
    """
    Configuration for NemoLLMProxyStatsStrategy.
    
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
    def from_yaml(cls, path: Union[str, Path]) -> "NemoLLMProxyStatsStrategyConfig":
        """
        Load configuration from a YAML file.
        
        Args:
            path: Path to the YAML configuration file.
            
        Returns:
            NemoLLMProxyStatsStrategyConfig instance.
            
        Raises:
            NemoLLMProxyYAMLError: If the file cannot be read or parsed.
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
            data = {}
        
        return cls(**data)
