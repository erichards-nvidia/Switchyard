"""Configuration for the OpenAI Client strategy."""

from dataclasses import dataclass


@dataclass
class NemoSwitchyardOpenAIClientStrategyConfig:
    """
    Configuration for NemoSwitchyardOpenAIClientStrategy.

    This config controls how the OpenAI client connects to the API.

    Attributes:
        api_key: OpenAI API key.
        base_url: Base URL for API requests.
        model: Model name to use. If set, overrides the model in incoming requests.
        timeout: Request timeout in seconds. None uses the client default.
        include_stream_usage: If True, adds stream_options.include_usage=True to
            streaming requests to get token usage in the final chunk. Some backends
            may not support this option. Default: True.
    """

    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    timeout: float | None = None
    include_stream_usage: bool = True
    default_max_tokens: int | None = None
