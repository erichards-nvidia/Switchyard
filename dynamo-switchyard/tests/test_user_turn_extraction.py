# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RouteLLMRouter features.

Tests user-turn extraction, tail truncation, and routing stats using a real
Llama 3 tokenizer.  No RouteLLM controller or Dynamo runtime needed.

Requires: transformers (for AutoTokenizer).
"""

import pytest

from dynamo.nemo_switchyard.routers.routellm_router import (
    RouteLLMRouter,
    RouteLLMRouterConfig,
    RoutingStats,
)

# Use Llama 3.1 8B tokenizer — available on HF without gating.
# Falls back to a smaller model if not cached.
MODEL_PATH = "meta-llama/Llama-3.1-8B-Instruct"


def _make_config(**kwargs):
    """Build a RouteLLMRouterConfig without argparse."""
    cfg = RouteLLMRouterConfig.__new__(RouteLLMRouterConfig)
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


@pytest.fixture(scope="module")
def router():
    """Create a RouteLLMRouter with a real tokenizer but no RouteLLM controller."""
    from transformers import AutoTokenizer

    config = _make_config(
        routellm_algorithm="bert",
        routellm_threshold=0.5,
        routellm_strong_pool="strong",
        routellm_weak_pool="weak",
        model_path=MODEL_PATH,
    )
    r = RouteLLMRouter(config)
    r.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    r._discover_user_turn_header()
    return r


def _tokenize_conversation(router, messages):
    """Render messages through the chat template and return token_ids."""
    return router.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
    )


class TestUserTurnHeaderDiscovery:
    def test_header_discovered(self, router):
        """The probe should find a non-empty header pattern."""
        assert router._user_turn_header is not None
        assert len(router._user_turn_header) > 0

    def test_header_contains_user_marker(self, router):
        """The header should contain something identifying the user role."""
        assert "user" in router._user_turn_header.lower()


class TestSingleTurn:
    def test_single_user_message(self, router):
        """Single-turn: extraction should return the user message."""
        token_ids = _tokenize_conversation(router, [
            {"role": "user", "content": "What is quantum computing?"},
        ])
        result = router._extract_last_user_turn(token_ids)
        assert "quantum computing" in result
        # Should NOT contain system prompt or template markup
        assert "<<<SWITCHYARD" not in result


class TestMultiTurn:
    def test_two_turn_extracts_last(self, router):
        """Multi-turn: should extract only the last user message."""
        token_ids = _tokenize_conversation(router, [
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm doing well, thanks!"},
            {"role": "user", "content": "Explain general relativity"},
        ])
        result = router._extract_last_user_turn(token_ids)
        assert "general relativity" in result
        # Should NOT contain the first user message
        assert "Hello" not in result
        assert "how are you" not in result

    def test_three_turn_extracts_last(self, router):
        """Three turns: only the final user message matters."""
        token_ids = _tokenize_conversation(router, [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a programming language."},
            {"role": "user", "content": "What about JavaScript?"},
            {"role": "assistant", "content": "JavaScript is used for web development."},
            {"role": "user", "content": "Compare their type systems"},
        ])
        result = router._extract_last_user_turn(token_ids)
        assert "type systems" in result
        assert "What is Python" not in result
        assert "What about JavaScript" not in result


class TestToolCalling:
    def test_after_tool_result(self, router):
        """Tool-calling: should extract the user question, not tool output."""
        token_ids = _tokenize_conversation(router, [
            {"role": "user", "content": "What's the weather in NYC?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "NYC"}',
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": '{"temp": 72, "condition": "sunny"}',
            },
            {"role": "assistant", "content": "It's 72F and sunny in NYC."},
            {"role": "user", "content": "Now book me a flight to London"},
        ])
        result = router._extract_last_user_turn(token_ids)
        assert "flight to London" in result
        # Should not contain tool call noise
        assert "get_weather" not in result
        assert "sunny" not in result


class TestWithSystemPrompt:
    def test_system_prompt_excluded(self, router):
        """System prompt should not leak into extracted content."""
        token_ids = _tokenize_conversation(router, [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Write a Python function for fibonacci"},
        ])
        result = router._extract_last_user_turn(token_ids)
        assert "fibonacci" in result
        assert "helpful coding assistant" not in result


class TestFallback:
    def test_no_header_falls_back(self, router):
        """When header discovery failed, fall back to full text."""
        # Temporarily clear the header
        saved = router._user_turn_header
        router._user_turn_header = None
        try:
            token_ids = _tokenize_conversation(router, [
                {"role": "user", "content": "test message"},
            ])
            result = router._extract_last_user_turn(token_ids)
            assert "test message" in result
        finally:
            router._user_turn_header = saved


# ======================================================================
# Tail truncation
# ======================================================================


class TestTailTruncation:
    def test_no_truncation_when_disabled(self, router):
        """max_routing_tokens=0 means no truncation."""
        text = "a " * 5000  # ~5000 tokens
        result = router._truncate_for_classifier(text)
        assert result == text

    def test_truncation_keeps_tail(self):
        """Truncated text should keep the tail (most recent content)."""
        from transformers import AutoTokenizer

        config = _make_config(
            routellm_algorithm="bert",
            routellm_threshold=0.5,
            routellm_strong_pool="strong",
            routellm_weak_pool="weak",
            model_path=MODEL_PATH,
            routellm_max_routing_tokens=10,
        )
        r = RouteLLMRouter(config)
        r.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

        # Build text where the tail is distinctive
        text = "The quick brown fox " * 50 + "IMPORTANT_TAIL_CONTENT"
        result = r._truncate_for_classifier(text)
        assert "IMPORTANT_TAIL_CONTENT" in result
        # Should be shorter than original
        assert len(result) < len(text)

    def test_no_truncation_when_under_limit(self):
        """Text shorter than limit should pass through unchanged."""
        from transformers import AutoTokenizer

        config = _make_config(
            routellm_algorithm="bert",
            routellm_threshold=0.5,
            routellm_strong_pool="strong",
            routellm_weak_pool="weak",
            model_path=MODEL_PATH,
            routellm_max_routing_tokens=1000,
        )
        r = RouteLLMRouter(config)
        r.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

        text = "Short text"
        result = r._truncate_for_classifier(text)
        assert result == text


# ======================================================================
# Routing stats
# ======================================================================


class TestRoutingStats:
    def test_empty_stats(self):
        stats = RoutingStats()
        d = stats.to_dict()
        assert d["total_requests"] == 0
        assert d["strong"]["count"] == 0
        assert d["weak"]["count"] == 0

    def test_record_strong(self):
        stats = RoutingStats()
        stats.record("strong", "strong", 5.0)
        d = stats.to_dict()
        assert d["total_requests"] == 1
        assert d["strong"]["count"] == 1
        assert d["strong"]["pct"] == 100.0
        assert d["weak"]["count"] == 0

    def test_record_mixed(self):
        stats = RoutingStats()
        stats.record("strong", "strong", 5.0)
        stats.record("weak", "strong", 3.0)
        stats.record("weak", "strong", 7.0)
        d = stats.to_dict()
        assert d["total_requests"] == 3
        assert d["strong"]["count"] == 1
        assert d["weak"]["count"] == 2
        assert d["strong"]["pct"] == pytest.approx(33.3, abs=0.1)
        assert d["weak"]["pct"] == pytest.approx(66.7, abs=0.1)

    def test_overhead_tracking(self):
        stats = RoutingStats()
        stats.record("strong", "strong", 2.0)
        stats.record("weak", "strong", 8.0)
        d = stats.to_dict()
        assert d["overhead_ms"]["min"] == 2.0
        assert d["overhead_ms"]["max"] == 8.0
        assert d["overhead_ms"]["avg"] == 5.0

    def test_get_routing_stats_disabled(self):
        """get_routing_stats returns None when stats are disabled."""
        config = _make_config(
            routellm_algorithm="bert",
            routellm_threshold=0.5,
            routellm_strong_pool="strong",
            routellm_weak_pool="weak",
            model_path=MODEL_PATH,
            routellm_enable_stats=False,
        )
        r = RouteLLMRouter(config)
        assert r.get_routing_stats() is None
