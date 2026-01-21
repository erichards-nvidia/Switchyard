"""Custom exceptions for AdaptiveLLMProxy."""


class AdaptiveLLMProxyError(Exception):
    """Base exception for all AdaptiveLLMProxy errors."""
    pass


class AdaptiveLLMProxyConfigError(AdaptiveLLMProxyError):
    """Raised when there is a configuration error."""
    pass


class AdaptiveLLMProxyStrategyError(AdaptiveLLMProxyError):
    """Raised when a strategy encounters an error."""
    pass


class AdaptiveLLMProxyStrategyNotFoundError(AdaptiveLLMProxyError):
    """Raised when a requested strategy is not found in the registry."""
    pass


class AdaptiveLLMProxyYAMLError(AdaptiveLLMProxyConfigError):
    """Raised when there is an error loading or parsing a YAML file."""
    pass
