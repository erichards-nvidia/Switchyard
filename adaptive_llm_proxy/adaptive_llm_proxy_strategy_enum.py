"""Strategy enum registry for AdaptiveLLMProxy."""

from enum import Enum


class AdaptiveLLMProxyStrategyEnum(Enum):
    """
    Enum representing available proxy strategies.
    
    Each strategy type has a unique enum value that can be used
    in configuration to specify which strategies to apply.
    """
    
    ROUTELLM = "routellm"
    LITELLM = "litellm"
    STATS = "stats"
    ANTHROPIC_TO_OPENAI = "anthropic_to_openai"
    OPENAI_TO_ANTHROPIC = "openai_to_anthropic"
    # Future strategies can be added here:
    # CACHE = "cache"
    # LOGGING = "logging"
    # RATE_LIMIT = "rate_limit"
