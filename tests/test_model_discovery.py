# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from switchyard.cli.model_catalog.model_discovery import (
    choose_default_claude_model,
    choose_default_codex_model,
    claude_model_candidates,
    codex_model_candidates,
)


def test_choose_default_claude_model_prefers_opus_47():
    models = [
        "azure/anthropic/claude-sonnet-4-6",
        "aws/anthropic/bedrock-claude-opus-4-6",
        "aws/anthropic/bedrock-claude-opus-4-7",
        "nvidia/moonshotai/kimi-k2.6",
    ]

    assert (
        choose_default_claude_model(models)
        == "aws/anthropic/bedrock-claude-opus-4-7"
    )
    assert claude_model_candidates(models)[0] == "aws/anthropic/bedrock-claude-opus-4-7"


def test_choose_default_claude_model_falls_back_to_sonnet():
    models = [
        "nvidia/moonshotai/kimi-k2.6",
        "azure/anthropic/claude-sonnet-4-6",
    ]

    assert choose_default_claude_model(models) == "azure/anthropic/claude-sonnet-4-6"


def test_choose_default_codex_model_prefers_gpt_55():
    models = [
        "openai/openai/openai/gpt-5.2",
        "openai/openai/openai/gpt-5.5",
        "openai/openai/openai/gpt-4.1",
        "aws/anthropic/bedrock-claude-opus-4-7",
    ]

    assert choose_default_codex_model(models) == "openai/openai/openai/gpt-5.5"
    assert codex_model_candidates(models)[0] == "openai/openai/openai/gpt-5.5"


def test_choose_default_codex_model_prefers_newer_gpt_5_when_no_55():
    models = [
        "openai/openai/openai/gpt-5.2",
        "openai/openai/openai/gpt-5.4",
        "openai/openai/openai/gpt-5.3-codex",
    ]

    assert choose_default_codex_model(models) == "openai/openai/openai/gpt-5.4"
