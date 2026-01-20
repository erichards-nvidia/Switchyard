"""Configuration for the LiteLLM strategy."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import yaml

from .nemo_llm_proxy_exceptions import NemoLLMProxyYAMLError


@dataclass
class NemoLLMProxyLiteLLMStrategyConfig:
    """
    Configuration for NemoLLMProxyLiteLLMStrategy.
    
    This config allows customizing LiteLLM behavior for the proxy.
    LiteLLM supports 100+ LLM providers with a unified interface.
    
    Attributes:
        model: The model to use (e.g., "gpt-4", "claude-3-opus", "azure/gpt-4").
            Defaults to None, allowing the model to be specified per-request.
        api_base: Custom API base URL. Useful for self-hosted models or proxies.
        api_key: API key for the LLM provider. If None, LiteLLM uses env vars.
        timeout: Request timeout in seconds.
        max_retries: Maximum number of retry attempts on failure.
        drop_params: If True, drop unsupported params instead of raising errors.
        metadata: Additional metadata to include with requests.
    """
    
    model: Optional[str] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    timeout: Optional[float] = None
    max_retries: int = 2
    drop_params: bool = True
    metadata: dict = field(default_factory=dict)
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "NemoLLMProxyLiteLLMStrategyConfig":
        """
        Load configuration from a YAML file.
        
        Args:
            path: Path to the YAML configuration file.
            
        Returns:
            NemoLLMProxyLiteLLMStrategyConfig instance.
            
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
