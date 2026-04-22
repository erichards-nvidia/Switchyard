"""Custom exceptions for NemoSwitchyard."""


class NemoSwitchyardError(Exception):
    """Base exception for all NemoSwitchyard errors."""

    pass


class NemoSwitchyardConfigError(NemoSwitchyardError):
    """Raised when there is a configuration error."""

    pass


class NemoSwitchyardStrategyError(NemoSwitchyardError):
    """Raised when a strategy encounters an error."""

    pass


class NemoSwitchyardStrategyNotFoundError(NemoSwitchyardError):
    """Raised when a requested strategy is not found in the registry."""

    pass
