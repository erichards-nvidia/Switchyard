"""Tests for nemo_switchyard.v2.core.errors — Phase 3 of the refactor."""

import asyncio

import httpx
import openai
import pytest

from nemo_switchyard.v2 import (
    ConfigError,
    MiddlewareError,
    ProviderError,
    RetriesExhausted,
    RoutingError,
    StreamError,
    SwitchyardError,
    TimeoutError,
    TranslationError,
    ValidationError,
    is_retriable,
)


def _make_openai_status_error(status_code: int) -> openai.APIStatusError:
    """Create an APIStatusError with a properly formed httpx.Response."""
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(status_code=status_code, request=request)
    return openai.APIStatusError(message="error", response=response, body=None)


# ---------------------------------------------------------------------------
# Hierarchy
# ---------------------------------------------------------------------------


class TestHierarchy:
    @pytest.mark.parametrize("cls", [
        ProviderError,
        RoutingError,
        TranslationError,
        ValidationError,
        TimeoutError,
        RetriesExhausted,
        ConfigError,
        StreamError,
        MiddlewareError,
    ])
    def test_all_inherit_from_switchyard_error(self, cls: type):
        assert issubclass(cls, SwitchyardError)

    def test_switchyard_error_is_exception(self):
        assert issubclass(SwitchyardError, Exception)

    def test_catch_all_with_base(self):
        """A single except SwitchyardError catches everything."""
        with pytest.raises(SwitchyardError):
            raise ProviderError("upstream broke", status_code=502)


# ---------------------------------------------------------------------------
# ProviderError
# ---------------------------------------------------------------------------


class TestProviderError:
    def test_with_status_code(self):
        e = ProviderError("rate limited", status_code=429)
        assert str(e) == "rate limited"
        assert e.status_code == 429

    def test_without_status_code(self):
        e = ProviderError("connection refused")
        assert e.status_code is None


# ---------------------------------------------------------------------------
# MiddlewareError
# ---------------------------------------------------------------------------


class TestMiddlewareError:
    def test_fields(self):
        cause = KeyError("missing_key")
        e = MiddlewareError("forward", "MyForward", cause)
        assert e.stage == "forward"
        assert e.middleware == "MyForward"
        assert e.source is cause

    def test_message_includes_details(self):
        cause = AttributeError("no such attr")
        e = MiddlewareError("backend", "OpenAIBackend", cause)
        assert "backend" in str(e)
        assert "OpenAIBackend" in str(e)
        assert "AttributeError" in str(e)

    def test_catchable_as_switchyard_error(self):
        """MiddlewareError is caught by except SwitchyardError."""
        with pytest.raises(SwitchyardError):
            raise MiddlewareError("backward", "Stats", ValueError("bad"))

    def test_not_retriable(self):
        """Unexpected middleware errors are not retriable by default."""
        e = MiddlewareError("forward", "MyForward", KeyError("x"))
        assert is_retriable(e) is False


# ---------------------------------------------------------------------------
# TimeoutError
# ---------------------------------------------------------------------------


class TestTimeoutError:
    def test_fields(self):
        e = TimeoutError("backend", 300.0)
        assert e.stage == "backend"
        assert e.timeout_s == 300.0
        assert "backend" in str(e)
        assert "300" in str(e)


# ---------------------------------------------------------------------------
# RetriesExhausted
# ---------------------------------------------------------------------------


class TestRetriesExhausted:
    def test_fields(self):
        cause = ProviderError("bad gateway", status_code=502)
        e = RetriesExhausted(3, cause)
        assert e.attempts == 3
        assert e.source is cause
        assert "3 attempts" in str(e)


# ---------------------------------------------------------------------------
# is_retriable
# ---------------------------------------------------------------------------


class TestIsRetriable:
    def test_our_timeout_is_retriable(self):
        assert is_retriable(TimeoutError("backend", 300.0)) is True

    def test_asyncio_timeout_is_retriable(self):
        assert is_retriable(asyncio.TimeoutError()) is True

    def test_httpx_connect_error_is_retriable(self):
        assert is_retriable(httpx.ConnectError("refused")) is True

    def test_httpx_read_timeout_is_retriable(self):
        assert is_retriable(httpx.ReadTimeout("timed out")) is True

    def test_openai_timeout_is_retriable(self):
        e = openai.APITimeoutError(request=None)  # type: ignore[arg-type]
        assert is_retriable(e) is True

    def test_openai_connection_error_is_retriable(self):
        e = openai.APIConnectionError(request=None)  # type: ignore[arg-type]
        assert is_retriable(e) is True

    @pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
    def test_openai_retriable_status_codes(self, status_code: int):
        assert is_retriable(_make_openai_status_error(status_code)) is True

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
    def test_openai_non_retriable_status_codes(self, status_code: int):
        assert is_retriable(_make_openai_status_error(status_code)) is False

    @pytest.mark.parametrize("status_code", [429, 502])
    def test_provider_error_retriable_codes(self, status_code: int):
        assert is_retriable(ProviderError("x", status_code=status_code)) is True

    @pytest.mark.parametrize("status_code", [400, 401, 403])
    def test_provider_error_non_retriable_codes(self, status_code: int):
        assert is_retriable(ProviderError("x", status_code=status_code)) is False

    def test_provider_error_no_status_code_not_retriable(self):
        assert is_retriable(ProviderError("connection refused")) is False

    def test_routing_error_not_retriable(self):
        assert is_retriable(RoutingError("classifier failed")) is False

    def test_translation_error_not_retriable(self):
        assert is_retriable(TranslationError("bad json")) is False

    def test_validation_error_not_retriable(self):
        assert is_retriable(ValidationError("missing model")) is False

    def test_config_error_not_retriable(self):
        assert is_retriable(ConfigError("bad yaml")) is False

    def test_generic_exception_not_retriable(self):
        assert is_retriable(Exception("unknown")) is False

    def test_value_error_not_retriable(self):
        assert is_retriable(ValueError("bad value")) is False
