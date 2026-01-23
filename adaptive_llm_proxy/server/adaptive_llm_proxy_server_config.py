"""Server configuration for AdaptiveLLMProxy."""

from dataclasses import dataclass
from enum import Enum


class ApiFormat(Enum):
    """API format for the server to serve."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


@dataclass
class AdaptiveLLMProxyServerConfig:
    """
    Server configuration for AdaptiveLLMProxy.
    
    Attributes:
        host: Host address to bind to (default: "0.0.0.0").
        port: Port number to bind to (default: 4000).
        api_format: API format to serve - "openai" or "anthropic" (default: "openai").
    """
    
    host: str = "0.0.0.0"
    port: int = 4000
    api_format: ApiFormat = ApiFormat.OPENAI
