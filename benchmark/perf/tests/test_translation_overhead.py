"""Tests for translation layer overhead (future extension)."""

import pytest


@pytest.mark.perf
@pytest.mark.skip(reason="Translation strategies not yet integrated into perf suite")
def test_message_translation_scaling():
    """Test how translation scales with message count.

    This test will be implemented once translation strategies
    (AnthropicToOpenAI, OpenAIToAnthropic) are added to the
    instrumented chain.
    """
    pass


@pytest.mark.perf
@pytest.mark.skip(reason="Translation strategies not yet integrated into perf suite")
def test_tool_definition_translation():
    """Test tool translation overhead.

    This test will measure the overhead of translating tool
    definitions with varying complexity and count.
    """
    pass


@pytest.mark.perf
@pytest.mark.skip(reason="Translation strategies not yet integrated into perf suite")
def test_anthropic_to_openai_translation_overhead():
    """Measure Anthropic -> OpenAI translation overhead."""
    pass


@pytest.mark.perf
@pytest.mark.skip(reason="Translation strategies not yet integrated into perf suite")
def test_openai_to_anthropic_translation_overhead():
    """Measure OpenAI -> Anthropic translation overhead."""
    pass
