# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for :class:`OpenAILLMClient`."""

from openai import AsyncOpenAI

from switchyard.lib.llm_client import OpenAILLMClient


def test_constructs_only_the_async_client() -> None:
    """Only the async client is built.

    Backends call ``acompletion`` exclusively, so a sync ``OpenAI`` client
    would only allocate a second, never-used httpx connection pool (1000
    connections by default) per instance.
    """
    client = OpenAILLMClient(api_key="test-key")
    assert isinstance(client.async_client, AsyncOpenAI)
    assert not hasattr(client, "client")


def test_max_retries_reaches_the_sdk_client() -> None:
    """``max_retries`` is forwarded to the underlying SDK client."""
    client = OpenAILLMClient(api_key="test-key", max_retries=0)
    assert client.async_client.max_retries == 0
