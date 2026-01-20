"""Configuration for the RouteLLM strategy."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import yaml

from .nemo_llm_proxy_exceptions import NemoLLMProxyYAMLError


@dataclass
class NemoLLMProxyRouteLLMStrategyConfig:
    """
    Configuration for NemoLLMProxyRouteLLMStrategy.
    
    Attributes:
        router_type: The RouteLLM router type to use (e.g., "mf", "bert", "sw_ranking").
        strong_model: The strong/expensive model to route complex queries to.
        weak_model: The weak/cheap model to route simple queries to.
        threshold: The routing threshold (0.0-1.0). Higher values route more to weak model.
        api_base: Custom API base URL for the LLM backend (e.g., NVIDIA inference API).
        api_key: API key for the backend. If None, uses OPENAI_API_KEY env var.
    """
    
    router_type: str = "mf"
    strong_model: str = "gpt-4"
    weak_model: str = "gpt-3.5-turbo"
    threshold: float = 0.5
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "NemoLLMProxyRouteLLMStrategyConfig":
        """
        Load configuration from a YAML file.
        
        Args:
            path: Path to the YAML configuration file.
            
        Returns:
            NemoLLMProxyRouteLLMStrategyConfig instance.
            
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
