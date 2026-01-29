"""Configuration for the OpenAI Client strategy."""

from dataclasses import dataclass


@dataclass
class AdaptiveLLMProxyOpenAIClientStrategyConfig:
    """
    Configuration for AdaptiveLLMProxyOpenAIClientStrategy.

    This config controls how the OpenAI client connects to the API.

    Attributes:
        api_key: OpenAI API key.
        base_url: Base URL for API requests.
        model: Model name to use. If set, overrides the model in incoming requests.
        timeout: Request timeout in seconds. None uses the client default.
    """

    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    timeout: float | None = None
