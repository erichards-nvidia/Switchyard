# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for cascade factory classifier construction."""

from __future__ import annotations

from switchyard.lib.factories.cascade.config import ClassifierConfig
from switchyard.lib.factories.cascade.factory import _build_classifier


def test_no_classifier_when_config_absent() -> None:
    assert _build_classifier(None) is None


def test_bedrock_claude_classifier_disables_reasoning() -> None:
    classifier = _build_classifier(
        ClassifierConfig(model="aws/anthropic/bedrock-claude-sonnet-4-6", api_key="sk"),
    )
    assert classifier is not None
    assert classifier._disable_reasoning is False


def test_deepseek_classifier_keeps_reasoning_disabled() -> None:
    classifier = _build_classifier(
        ClassifierConfig(model="nvidia/deepseek-ai/deepseek-v4-flash", api_key="sk"),
    )
    assert classifier is not None
    assert classifier._disable_reasoning is True
