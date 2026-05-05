# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from switchyard.lib.backends import (
    backend_format_resolver as resolver_mod,
)
from switchyard.lib.backends.backend_tier import (
    BackendFormat,
    BackendTier,
)


class _RecordingProbe:
    def __init__(self, result: bool) -> None:
        self.result = result
        self.calls: list[dict[str, str]] = []

    def __call__(self, *, base_url: str, api_key: str) -> bool:
        self.calls.append({"base_url": base_url, "api_key": api_key})
        return self.result


def test_explicit_format_does_not_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_probe(*, base_url: str, api_key: str) -> bool:  # noqa: ARG001
        pytest.fail("explicit backend formats should not probe")

    monkeypatch.setattr(
        resolver_mod,
        "probe_anthropic_messages_support_sync",
        fail_probe,
    )

    resolution = resolver_mod.BackendFormatResolver.resolve(
        BackendTier(model="m", backend_format=BackendFormat.ANTHROPIC),
    )

    assert resolution.backend_format is BackendFormat.ANTHROPIC
    assert resolution.reason == "backend format is explicitly configured"


def test_auto_format_uses_anthropic_when_messages_probe_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = _RecordingProbe(result=True)
    monkeypatch.setattr(
        resolver_mod,
        "probe_anthropic_messages_support_sync",
        probe,
    )

    resolution = resolver_mod.BackendFormatResolver.resolve(
        BackendTier(
            model="anthropic/claude-test",
            backend_format=BackendFormat.AUTO,
            base_url="https://provider.test/v1",
            api_key="sk-test",
        ),
    )

    assert resolution.backend_format is BackendFormat.ANTHROPIC
    assert probe.calls == [{
        "base_url": "https://provider.test/v1",
        "api_key": "sk-test",
    }]


def test_auto_format_uses_openai_for_non_anthropic_model_without_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_probe(*, base_url: str, api_key: str) -> bool:  # noqa: ARG001
        pytest.fail("non-Anthropic model ids should not probe /v1/messages")

    monkeypatch.setattr(
        resolver_mod,
        "probe_anthropic_messages_support_sync",
        fail_probe,
    )

    resolution = resolver_mod.BackendFormatResolver.resolve(
        BackendTier(
            model="openai/gpt-5.2",
            backend_format=BackendFormat.AUTO,
            base_url="https://provider.test/v1",
            api_key="sk-test",
        ),
    )

    assert resolution.backend_format is BackendFormat.OPENAI
    assert "OpenAI Chat Completions" in resolution.reason


def test_auto_format_uses_openai_when_messages_probe_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = _RecordingProbe(result=False)
    monkeypatch.setattr(
        resolver_mod,
        "probe_anthropic_messages_support_sync",
        probe,
    )

    resolution = resolver_mod.BackendFormatResolver.resolve(
        BackendTier(
            model="anthropic/claude-test",
            backend_format=BackendFormat.AUTO,
            base_url="https://provider.test/v1",
            api_key="sk-test",
        ),
    )

    assert resolution.backend_format is BackendFormat.OPENAI
    assert probe.calls == [{
        "base_url": "https://provider.test/v1",
        "api_key": "sk-test",
    }]


def test_auto_format_requires_base_url() -> None:
    with pytest.raises(ValueError, match="requires base_url"):
        resolver_mod.BackendFormatResolver.resolve(
            BackendTier(
                model="m",
                backend_format=BackendFormat.AUTO,
                api_key="sk-test",
            ),
        )


def test_auto_format_requires_api_key() -> None:
    with pytest.raises(ValueError, match="requires api_key"):
        resolver_mod.BackendFormatResolver.resolve(
            BackendTier(
                model="m",
                backend_format=BackendFormat.AUTO,
                base_url="https://provider.test/v1",
            ),
        )
