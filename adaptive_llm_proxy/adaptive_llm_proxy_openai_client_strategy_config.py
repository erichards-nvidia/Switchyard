"""Configuration for the OpenAI Client strategy."""

import os
from dataclasses import dataclass


@dataclass
class AdaptiveLLMProxyOpenAIClientStrategyConfig:
    """
    Configuration for AdaptiveLLMProxyOpenAIClientStrategy.

    This config controls how the OpenAI client connects to the API.
    Values fall back to environment variables if not explicitly set.

    Attributes:
        api_key: OpenAI API key. Falls back to OPENAI_API_KEY env var.
        base_url: Base URL for API requests. Falls back to OPENAI_BASE_URL env var.
        timeout: Request timeout in seconds. None uses the client default.
    """

    api_key: str | None = None
    base_url: str | None = None
    timeout: float | None = None

    def get_api_key(self) -> str | None:
        """Get API key from config or environment variable."""
        return self.api_key or os.environ.get("OPENAI_API_KEY")

    def get_base_url(self) -> str | None:
        """Get base URL from config or environment variable."""
        return self.base_url or os.environ.get("OPENAI_BASE_URL")
