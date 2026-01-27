"""Configuration for the Debug strategy."""

from dataclasses import dataclass


@dataclass
class AdaptiveLLMProxyDebugStrategyConfig:
    """
    Configuration for AdaptiveLLMProxyDebugStrategy.

    This config controls how the debug strategy prints request/response data.

    Attributes:
        enabled: Whether debug printing is enabled.
        truncate_content: Max content length before truncation (None = no truncation).
        pretty_print: Whether to use indented JSON formatting.
    """

    enabled: bool = False
    truncate_content: int | None = None  # No truncation by default
    pretty_print: bool = True
