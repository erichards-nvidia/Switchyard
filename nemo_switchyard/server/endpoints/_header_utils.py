"""Shared helpers for HTTP header handling across endpoint modules."""

from __future__ import annotations

from typing import Any

SENSITIVE_HEADERS = frozenset({
    "authorization", "cookie", "set-cookie", "x-api-key", "proxy-authorization",
})


def redact_headers(headers: Any) -> dict[str, str]:
    """Convert request headers to a dict, redacting sensitive values.

    A header is redacted when its lower-cased name is in ``SENSITIVE_HEADERS``
    or contains ``"token"`` or ``"secret"``.
    """
    redacted: dict[str, str] = {}
    for name, value in headers.items():
        lower = name.lower()
        if lower in SENSITIVE_HEADERS or "token" in lower or "secret" in lower:
            redacted[name] = "[REDACTED]"
        else:
            redacted[name] = value
    return redacted
