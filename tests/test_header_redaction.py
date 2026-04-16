"""Tests for `_redact_headers` helper in the OpenAI and Anthropic endpoints.

Both endpoints define an identical `_redact_headers` helper that converts incoming
`starlette.datastructures.Headers` (or any mapping) into a dict, scrubbing
sensitive values so they can be safely captured on `request_dict["_proxy_headers"]`
for trace logging.
"""

from __future__ import annotations

import pytest

from nemo_switchyard.server.endpoints.anthropic_endpoint import (
    _redact_headers as anthropic_redact,
)
from nemo_switchyard.server.endpoints.openai_endpoint import (
    _redact_headers as openai_redact,
)

REDACTORS = [
    pytest.param(openai_redact, id="openai"),
    pytest.param(anthropic_redact, id="anthropic"),
]


@pytest.mark.parametrize("redact", REDACTORS)
def test_passthrough_headers_are_preserved(redact):
    headers = {
        "content-type": "application/json",
        "user-agent": "claude-code/1.2",
        "x-request-id": "abc-123",
    }
    out = redact(headers)
    assert out == headers


@pytest.mark.parametrize("redact", REDACTORS)
def test_known_sensitive_headers_are_redacted(redact):
    headers = {
        "authorization": "Bearer sk-secret-xyz",
        "cookie": "session=abc",
        "set-cookie": "session=abc",
        "x-api-key": "key-123",
        "proxy-authorization": "Basic foo",
    }
    out = redact(headers)
    for name in headers:
        assert out[name] == "[REDACTED]", f"{name} was not redacted"


@pytest.mark.parametrize("redact", REDACTORS)
def test_sensitive_match_is_case_insensitive(redact):
    headers = {"Authorization": "Bearer sk-123", "X-API-Key": "abc"}
    out = redact(headers)
    assert out["Authorization"] == "[REDACTED]"
    assert out["X-API-Key"] == "[REDACTED]"


@pytest.mark.parametrize("redact", REDACTORS)
def test_substring_token_triggers_redaction(redact):
    # Any header whose name contains "token" should be redacted.
    headers = {
        "x-access-token": "tok-1",
        "refresh-token": "tok-2",
        "X-CSRF-Token": "tok-3",
    }
    out = redact(headers)
    assert out["x-access-token"] == "[REDACTED]"
    assert out["refresh-token"] == "[REDACTED]"
    assert out["X-CSRF-Token"] == "[REDACTED]"


@pytest.mark.parametrize("redact", REDACTORS)
def test_substring_secret_triggers_redaction(redact):
    headers = {"x-client-secret": "shh", "app-secret-key": "shh2"}
    out = redact(headers)
    assert out["x-client-secret"] == "[REDACTED]"
    assert out["app-secret-key"] == "[REDACTED]"


@pytest.mark.parametrize("redact", REDACTORS)
def test_empty_headers(redact):
    assert redact({}) == {}


@pytest.mark.parametrize("redact", REDACTORS)
def test_mixed_headers_keeps_non_sensitive(redact):
    headers = {
        "content-type": "application/json",
        "authorization": "Bearer sk-xyz",
        "x-request-id": "r-1",
        "x-access-token": "t-1",
    }
    out = redact(headers)
    assert out["content-type"] == "application/json"
    assert out["x-request-id"] == "r-1"
    assert out["authorization"] == "[REDACTED]"
    assert out["x-access-token"] == "[REDACTED]"


@pytest.mark.parametrize("redact", REDACTORS)
def test_works_with_starlette_headers(redact):
    """Accepts any mapping exposing `.items()` — including starlette Headers."""
    from starlette.datastructures import Headers

    raw = Headers({"content-type": "application/json", "authorization": "Bearer x"})
    out = redact(raw)
    assert out["content-type"] == "application/json"
    assert out["authorization"] == "[REDACTED]"
