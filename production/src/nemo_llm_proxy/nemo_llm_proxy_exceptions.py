"""Custom exceptions for NemoLLMProxy."""


class NemoLLMProxyError(Exception):
    """Base exception for all NemoLLMProxy errors."""
    pass


class NemoLLMProxyConfigError(NemoLLMProxyError):
    """Raised when there is a configuration error."""
    pass


class NemoLLMProxyStrategyError(NemoLLMProxyError):
    """Raised when a strategy encounters an error."""
    pass


class NemoLLMProxyStrategyNotFoundError(NemoLLMProxyError):
    """Raised when a requested strategy is not found in the registry."""
    pass


class NemoLLMProxyYAMLError(NemoLLMProxyConfigError):
    """Raised when there is an error loading or parsing a YAML file."""
    pass
