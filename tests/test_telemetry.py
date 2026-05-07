# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for outbound telemetry version headers."""

from __future__ import annotations

import importlib.metadata
from typing import Any
from unittest.mock import patch

import pytest

from switchyard.lib.backends.backend_tier import BackendFormat, BackendTier
from switchyard.lib.backends.multi_llm_backend import MultiLLMBackend
from switchyard.lib.stats_accumulator import StatsAccumulator
from switchyard.telemetry import (
    HEADER_NAME,
    LEGACY_OPT_OUT_ENVVAR,
    OPT_OUT_ENVVAR,
    _get_version,
    get_telemetry_headers,
)


@pytest.fixture(autouse=True)
def _reset_telemetry_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(OPT_OUT_ENVVAR, raising=False)
    monkeypatch.delenv(LEGACY_OPT_OUT_ENVVAR, raising=False)
    _get_version.cache_clear()
    yield
    _get_version.cache_clear()


def test_get_telemetry_headers_uses_switchyard_package_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package_names: list[str] = []

    def fake_version(package_name: str) -> str:
        package_names.append(package_name)
        return "1.2.3"

    monkeypatch.setattr(importlib.metadata, "version", fake_version)

    assert get_telemetry_headers() == {HEADER_NAME: "1.2.3"}
    assert package_names == ["switchyard"]


@pytest.mark.parametrize("envvar", [OPT_OUT_ENVVAR, LEGACY_OPT_OUT_ENVVAR])
@pytest.mark.parametrize("value", ["1", "true", "yes", "TRUE", "on"])
def test_get_telemetry_headers_respects_opt_out_envvars(
    monkeypatch: pytest.MonkeyPatch,
    envvar: str,
    value: str,
) -> None:
    monkeypatch.setenv(envvar, value)

    assert get_telemetry_headers() == {}


@pytest.mark.parametrize("value", ["", "0", "false", "no", " FALSE "])
def test_get_telemetry_headers_ignores_falsey_opt_out_values(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "9.8.7")
    monkeypatch.setenv(OPT_OUT_ENVVAR, value)

    assert get_telemetry_headers() == {HEADER_NAME: "9.8.7"}


def test_get_telemetry_headers_falls_back_to_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_package_not_found(_package_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError

    monkeypatch.setattr(importlib.metadata, "version", raise_package_not_found)

    assert get_telemetry_headers() == {HEADER_NAME: "unknown"}


def test_openai_llm_client_passes_default_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "1.2.3")
    captured: list[tuple[str, dict[str, Any]]] = []

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(("sync", kwargs))

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(("async", kwargs))

    with patch("switchyard.lib.llm_client.OpenAI", FakeOpenAI), patch(
        "switchyard.lib.llm_client.AsyncOpenAI",
        FakeAsyncOpenAI,
    ):
        from switchyard.lib.llm_client import OpenAILLMClient

        OpenAILLMClient(api_key="sk-test", base_url="https://llm.test/v1", timeout=3.0)

    assert captured == [
        (
            "sync",
            {
                "api_key": "sk-test",
                "base_url": "https://llm.test/v1",
                "timeout": 3.0,
                "default_headers": {HEADER_NAME: "1.2.3"},
            },
        ),
        (
            "async",
            {
                "api_key": "sk-test",
                "base_url": "https://llm.test/v1",
                "timeout": 3.0,
                "default_headers": {HEADER_NAME: "1.2.3"},
            },
        ),
    ]


def test_openai_llm_client_passes_empty_default_headers_when_opted_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(OPT_OUT_ENVVAR, "1")
    captured: list[dict[str, Any]] = []

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

    with patch("switchyard.lib.llm_client.OpenAI", FakeOpenAI), patch(
        "switchyard.lib.llm_client.AsyncOpenAI",
        FakeAsyncOpenAI,
    ):
        from switchyard.lib.llm_client import OpenAILLMClient

        OpenAILLMClient(api_key="sk-test")

    assert captured == [
        {"api_key": "sk-test", "default_headers": {}},
        {"api_key": "sk-test", "default_headers": {}},
    ]


def test_multi_llm_anthropic_backend_passes_default_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "2.0.0")
    tier = BackendTier(
        model="claude-sonnet-4-6",
        backend_format=BackendFormat.ANTHROPIC,
        api_key="sk-ant",
        base_url="https://api.anthropic.com/v1",
        timeout=30.0,
    )

    with patch("anthropic.AsyncAnthropic") as mock_async_anth, patch(
        "switchyard.lib.backends.anthropic_native_llm_backend.AnthropicNativeLLMBackend",
    ) as mock_backend_cls:
        mock_async_anth.return_value = "client"
        mock_backend_cls.return_value = "backend"
        result = MultiLLMBackend._build_anthropic_backend(tier)

    assert result == "backend"
    mock_async_anth.assert_called_once_with(
        api_key="sk-ant",
        base_url="https://api.anthropic.com",
        timeout=30.0,
        default_headers={HEADER_NAME: "2.0.0"},
    )


def test_claude_code_native_builder_passes_default_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "3.0.0")

    with (
        patch("anthropic.AsyncAnthropic") as mock_client,
        patch(
            "switchyard.lib.backends.anthropic_native_llm_backend."
            "AnthropicNativeLLMBackend",
        ),
        patch(
            "switchyard.lib.backends.backend_format_resolver."
            "probe_anthropic_messages_support_sync",
            return_value=True,
        ),
    ):
        from switchyard.cli.launchers.claude_code_launcher import _build_claude_switchyard

        _build_claude_switchyard(
            model="claude-sonnet-4-6",
            api_key="sk-ant",
            base_url="https://api.anthropic.com/v1",
            timeout=None,
            reasoning_effort=None,
            stats=StatsAccumulator(),
        )

    mock_client.assert_called_once_with(
        api_key="sk-ant",
        base_url="https://api.anthropic.com",
        default_headers={HEADER_NAME: "3.0.0"},
    )
