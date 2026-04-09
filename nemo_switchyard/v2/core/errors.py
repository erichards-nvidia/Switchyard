"""
Error hierarchy for the v2 chain architecture.

All chain errors inherit from ``SwitchyardError``. The server maps each
subclass to an HTTP status code in one place — no scattered try/except.

The chain executor (Phase 4) uses ``is_retriable()`` to decide whether
a failed backend call should be retried.
"""

from __future__ import annotations


class SwitchyardError(Exception):
    """Base for all v2 chain errors."""


class ProviderError(SwitchyardError):
    """Upstream LLM returned an error.

    Wraps OpenAI SDK errors, httpx errors, and any other provider failure.
    Preserves the upstream status code when available.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RoutingError(SwitchyardError):
    """Routing decision failed.

    The classifier errored, no model matched, or the router couldn't
    make a decision.
    """


class TranslationError(SwitchyardError):
    """Format conversion failed.

    Malformed JSON, unexpected schema, or incompatible format during
    Anthropic <-> OpenAI or Responses <-> Chat Completions translation.
    """


class ValidationError(SwitchyardError):
    """Bad or missing data encountered in the chain.

    A middleware received data it couldn't process — missing model,
    invalid parameters, unexpected types. The generic "something was
    wrong with the request" error for middleware failures.
    """


class TimeoutError(SwitchyardError):
    """A pipeline stage exceeded its timeout.

    Raised by the chain executor when a forward, backend, or backward
    middleware doesn't complete within its allowed time.
    """

    def __init__(self, stage: str, timeout_s: float) -> None:
        super().__init__(f"{stage} timed out after {timeout_s}s")
        self.stage = stage
        self.timeout_s = timeout_s


class RetriesExhausted(SwitchyardError):
    """Backend failed after all retry attempts.

    The ``source`` attribute holds the last exception from the final
    retry attempt.
    """

    def __init__(self, attempts: int, source: Exception) -> None:
        super().__init__(f"Backend failed after {attempts} attempts: {source}")
        self.attempts = attempts
        self.source = source


class ConfigError(SwitchyardError):
    """Invalid configuration at startup.

    Bad YAML/config values, missing required fields, unknown middleware
    types, unset environment variables referenced in config.
    """


class StreamError(SwitchyardError):
    """Stream interrupted mid-flight.

    The HTTP response has already started (status 200 sent). This error
    must be emitted as an SSE error event, not an HTTP error response.
    """


class MiddlewareError(SwitchyardError):
    """Unexpected error from a middleware.

    Wraps exceptions that aren't ``SwitchyardError`` subclasses — the
    raw ``KeyError``, ``AttributeError``, etc. that leak from middleware
    internals. The chain executor catches non-SwitchyardError exceptions
    and wraps them in this so the server layer never sees raw internals.

    Use ``source`` to access the original exception and ``stage`` to
    identify where in the chain it happened.
    """

    def __init__(self, stage: str, middleware: str, source: Exception) -> None:
        super().__init__(
            f"{stage} middleware {middleware!r} raised {type(source).__name__}: {source}"
        )
        self.stage = stage
        self.middleware = middleware
        self.source = source


# ---------------------------------------------------------------------------
# Retriability
# ---------------------------------------------------------------------------

# Imports for is_retriable — these are optional dependencies at runtime,
# but the function needs to check isinstance against them.
_RETRIABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def is_retriable(exc: Exception) -> bool:
    """Return whether ``exc`` is a transient failure worth retrying.

    Only transient failures justify retries. Permanent errors (bad
    credentials, invalid request) fail identically on every attempt.
    """
    import asyncio as _asyncio

    # Our own timeout — always retry
    if isinstance(exc, TimeoutError):
        return True

    # asyncio.TimeoutError (not ours) — also transient
    if isinstance(exc, _asyncio.TimeoutError):
        return True

    # Connection errors — transient by nature
    try:
        import httpx
        if isinstance(exc, (httpx.ConnectError, httpx.ReadTimeout)):
            return True
    except ImportError:
        pass

    # OpenAI SDK errors — check status code
    try:
        import openai
        if isinstance(exc, openai.APITimeoutError):
            return True
        if isinstance(exc, openai.APIConnectionError):
            return True
        if isinstance(exc, openai.APIStatusError):
            return exc.status_code in _RETRIABLE_STATUS_CODES
    except ImportError:
        pass

    # Our ProviderError — check status code
    if isinstance(exc, ProviderError) and exc.status_code is not None:
        return exc.status_code in _RETRIABLE_STATUS_CODES

    return False
